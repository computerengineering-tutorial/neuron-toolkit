"""FastMCP stdio server for the ONNX-to-PyTorch progressive reconstruction harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_SRC = SCRIPT_DIR.parents[3] / "src"
for p in (str(SCRIPT_DIR), str(REPO_SRC)):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from memory_store import ActiveMemoryStore  # noqa: E402
from onnx_harness import (  # noqa: E402
    bisect_cli_report,
    build_function_inspection,
    build_overview_report,
    build_top_level_ir,
    cut_slice_summary,
    diff_onnx_vs_pt_report,
    discover_motifs_report,
    eval_edge_report,
    inspect_clusters_report,
    inspect_function_bindings_report,
    micro_resimplify_report,
    probe_shapes_report,
    profile_summary_report,
    record_harness_telemetry,
    scaffold_pytorch_report,
    simplify_model_report,
    summarize_quantized_ops,
    trace_graph_report,
)

from neuron_toolkit.eval.auditor import run_independent_audit  # noqa: E402
from neuron_toolkit.viz import diff_functions, node_window_to_mermaid  # noqa: E402

mcp = FastMCP("onnx-to-pytorch-harness")


@mcp.tool()
def onnx_overview(
    model_path: str,
    threshold: float = 0.70,
    max_nodes: int = 120,
    expand_subgraphs: bool = False,
) -> str:
    """Return top-level Mermaid (with attributes), FunctionProto inner node counts, and Lite-ML similarity clusters/diffs."""
    res = build_overview_report(
        model_path,
        threshold=threshold,
        max_nodes=max_nodes,
        expand_subgraphs=expand_subgraphs,
    )
    record_harness_telemetry("mcp:onnx_overview", model_path, res)
    return res


@mcp.tool()
def inspect_function_block(
    model_path: str,
    function_name: str,
    diff_against: str | None = None,
    fmt: str = "ir",
) -> str:
    """Progressively inspect one custom FunctionProto: compact IR and/or Mermaid with attributes, bindings, and optional git diff."""
    return build_function_inspection(model_path, function_name, diff_against=diff_against, fmt=fmt)


@mcp.tool()
def diff_onnx_functions(model_path: str, func_a: str, func_b: str) -> str:
    """Return git-style structural diff and similarity score between two FunctionProtos."""
    return diff_functions(model_path, func_a, func_b).unified_diff


@mcp.tool()
def inspect_graph_window(model_path: str, center: str, hops: int = 2) -> str:
    """Return a k-hop Mermaid subgraph around a top-level node name or edge tensor name."""
    return node_window_to_mermaid(model_path, center, hops=hops, include_attrs=True, include_edge_labels=True)


@mcp.tool()
def cut_onnx_slice(
    model_path: str,
    start_edges: list[str] | None = None,
    end_edges: list[str] | None = None,
    function_name: str | None = None,
    call_node: str | None = None,
    save_path: str | None = None,
) -> str:
    """Cut an ONNX subgraph (or extract a FunctionProto with bound weights), save it, and return JSON input/output/weight specs."""
    res = cut_slice_summary(
        model_path,
        start_edges=start_edges,
        end_edges=end_edges,
        function_name=function_name,
        call_node=call_node,
        save_path=save_path,
    )
    return json.dumps(res, indent=2)


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    src_str = str(REPO_SRC)
    if src_str not in existing.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
    return env


@mcp.tool()
def verify_pytorch_file(file_path: str) -> str:
    """Execute a Python test/verification file using @test_from_onnx and return pass/fail + cosine telemetry."""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, file_path],
        capture_output=True,
        text=True,
        timeout=180,
        env=_subproc_env(),
        check=False,
    )
    out = (proc.stdout or "") + ("\nSTDERR:\n" + proc.stderr if proc.stderr else "")
    return f"exit_code={proc.returncode}\n{out.strip()}"


@mcp.tool()
def run_pytest_file(file_path: str) -> str:
    """Run pytest (--no-cov) on a reconstructed PyTorch verification file."""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "--no-cov", "-q", file_path],
        capture_output=True,
        text=True,
        timeout=180,
        env=_subproc_env(),
        check=False,
    )
    out = (proc.stdout or "") + ("\nSTDERR:\n" + proc.stderr if proc.stderr else "")
    return f"exit_code={proc.returncode}\n{out.strip()}"


@mcp.tool()
def memory_note(
    model_slug: str,
    category: str,
    title: str,
    content: str,
    tags: list[str] | None = None,
) -> str:
    """Record or update an active memory lead, convention, or failure note in .neuron_memory/<model_slug>."""
    store = ActiveMemoryStore(model_slug)
    return json.dumps(store.add_or_update_note(category=category, title=title, content=content, tags=tags), indent=2)


@mcp.tool()
def memory_save_block(
    model_slug: str,
    block_name: str,
    status: str,
    code_snippet: str = "",
    weight_map_json: str | None = None,
    metrics_json: str | None = None,
    notes: str = "",
    receipt_path: str | None = None,
    allow_empty: bool = False,
) -> str:
    """Save or update a PyTorch block's status, verified snippet, weight map, and verification metrics (receipt-gated for <top_level>)."""
    store = ActiveMemoryStore(model_slug)
    rec = store.save_block(
        block_name=block_name,
        status=status,
        code_snippet=code_snippet,
        weight_map=json.loads(weight_map_json) if weight_map_json else None,
        metrics=json.loads(metrics_json) if metrics_json else None,
        notes=notes,
        receipt_path=receipt_path,
        allow_empty=allow_empty,
    )
    return json.dumps(rec, indent=2)


@mcp.tool()
def memory_query(model_slug: str, query: str = "", category: str | None = None) -> str:
    """Search active memory leads and tracked blocks by keyword or category."""
    store = ActiveMemoryStore(model_slug)
    return json.dumps(store.query(query, category=category), indent=2)


@mcp.tool()
def inspect_quantized_layers(model_path: str) -> str:
    """List DynamicQuantizeMatMul / DequantizeLinear nodes with their bound INT8/UINT8 weight, scale, and zero_point specs."""
    return json.dumps(summarize_quantized_ops(model_path), indent=2)


@mcp.tool()
def memory_status(model_slug: str) -> str:
    """Return a compact summary of active memory leads and block verification progress."""
    store = ActiveMemoryStore(model_slug)
    return store.status_summary()


@mcp.tool()
def discover_model_motifs(model_path: str) -> str:
    """Discover architectural block motifs in raw or simplified ONNX models using SignatureEngine."""
    return discover_motifs_report(model_path)


@mcp.tool()
def trace_graph_entity(model_path: str, target: str, mode: str = "tensor", depth: int = 2) -> str:
    """Trace ancestors/descendants and tensor stats around a tensor, node, or op using NeuronQuery."""
    return trace_graph_report(model_path, target, mode=mode, depth=depth)


@mcp.tool()
def profile_model_summary(model_path: str) -> str:
    """Return parameter counts, dtype breakdown, FLOPs/MACs, and largest initializer stats."""
    return profile_summary_report(model_path)


@mcp.tool()
def simplify_onnx_model(model_path: str, output_path: str | None = None) -> str:
    """Simplify a raw ONNX model via NeuronGraph.compile() before progressive reconstruction."""
    return simplify_model_report(model_path, output_path)


@mcp.tool()
def inspect_function_bindings(model_path: str, target: str) -> str:
    """Inspect dynamic ports, extracted DynamicQuantizeMatMul/Linear/Conv/Norm weights, and constants via NeuronFunction."""
    return inspect_function_bindings_report(model_path, target)


@mcp.tool()
def inspect_clusters(model_path: str, threshold: float = 0.70) -> str:
    """Batch-inspect all similarity clusters (representative compact IR + git diffs for variants) in one call."""
    return inspect_clusters_report(model_path, threshold=threshold)


@mcp.tool()
def scaffold_pytorch_file(
    model_path: str,
    output_path: str | None = None,
    split: bool = False,
    model_name: str | None = None,
) -> str:
    """Generate a topological PyTorch scaffold (single-file or 3-file standalone split)."""
    res = scaffold_pytorch_report(model_path, output_path, split=split, model_name=model_name)
    record_harness_telemetry("mcp:scaffold_pytorch_file", model_path, res)
    return res


@mcp.tool()
def inspect_top_level(
    model_path: str,
    start: int = 0,
    end: int | None = None,
    stage: int | None = None,
    expand_subgraphs: bool = False,
) -> str:
    """Return compact prefix-stripped topological IR of top-level graph nodes with pagination & subgraph expansion."""
    res = build_top_level_ir(
        model_path,
        start=start,
        end=end,
        stage=stage,
        expand_subgraphs=expand_subgraphs,
    )
    record_harness_telemetry("mcp:inspect_top_level", model_path, res)
    return res


@mcp.tool()
def probe_model_shapes(model_path: str, shape_overrides_json: str = "", max_edges: int = 80) -> str:
    """Run one ORT pass on boundary-safe inputs and return concrete runtime shapes, dtypes, and min/max telemetry."""
    overrides = json.loads(shape_overrides_json) if shape_overrides_json else None
    return probe_shapes_report(model_path, shape_overrides=overrides, max_edges=max_edges)


@mcp.tool()
def bisect_pytorch_module(
    model_path: str,
    py_file: str,
    builder_expr: str,
    edge_to_module_json: str,
    shape_overrides_json: str = "",
) -> str:
    """Binary-search PyTorch submodule hook outputs against ONNX intermediate edges to isolate divergence."""
    overrides = json.loads(shape_overrides_json) if shape_overrides_json else None
    return bisect_cli_report(
        model_path,
        py_file,
        builder_expr,
        edge_to_module_json,
        shape_overrides=overrides,
    )


@mcp.tool()
def export_model_weights(
    py_file: str,
    builder_expr: str,
    output_path: str,
    dequantize: bool = False,
) -> str:
    """Instantiate a reconstructed PyTorch module from py_file and export weights (.pt or .safetensors)."""
    import importlib.util

    from neuron_toolkit.eval import export_pytorch_weights

    spec = importlib.util.spec_from_file_location("_export_target", str(py_file))
    if spec is None or spec.loader is None:
        msg = f"Cannot import Python file: {py_file}"
        raise ImportError(msg)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    builder = eval(builder_expr, vars(mod))  # noqa: S307
    pt_mod = builder() if callable(builder) and not hasattr(builder, "forward") else builder
    manifest = export_pytorch_weights(pt_mod, output_path, dequantize=dequantize)
    return json.dumps(manifest, indent=2)


@mcp.tool()
def memory_init_dag(model_path: str, model_slug: str = "") -> str:
    """Initialize bottom-up FunctionProto + top_level dependency DAG in active memory for an ONNX model."""
    slug = model_slug or Path(model_path).stem
    store = ActiveMemoryStore(slug)
    return json.dumps(store.init_dag_from_model(model_path), indent=2)


@mcp.tool()
def memory_next_block(model_slug: str) -> str:
    """Return unblocked pending/in_progress blocks whose child dependencies are already verified."""
    store = ActiveMemoryStore(model_slug)
    return json.dumps(store.next_unblocked_blocks(), indent=2)


@mcp.tool()
def eval_onnx_edge(model_path: str, edge_name: str, shape_overrides_json: str = "") -> str:
    """Run ORT once and inspect exact shape, dtype, min/max/mean/std, and sample values for edge_name."""
    overrides = json.loads(shape_overrides_json) if shape_overrides_json else None
    res = eval_edge_report(model_path, edge_name, shape_overrides=overrides)
    record_harness_telemetry("mcp:eval_onnx_edge", model_path, res)
    return res


@mcp.tool()
def diff_onnx_vs_pytorch_edge(
    model_path: str,
    py_file: str,
    edge_name: str,
    expr: str,
    shape_overrides_json: str = "",
) -> str:
    """Compare one ONNX intermediate edge against a PyTorch expression/callable and show top-5 worst elementwise diff indices."""
    overrides = json.loads(shape_overrides_json) if shape_overrides_json else None
    res = diff_onnx_vs_pt_report(model_path, py_file, edge_name=edge_name, expr=expr, shape_overrides=overrides)
    record_harness_telemetry("mcp:diff_onnx_vs_pytorch_edge", model_path, res)
    return res


@mcp.tool()
def micro_resimplify_onnx(
    model_path: str,
    rule_ids_json: str = "",
    output_path: str | None = None,
) -> str:
    """Apply targeted compiler micro-resimplification to tighten unfused ONNX subgraphs mid-reconstruction."""
    rules = json.loads(rule_ids_json) if rule_ids_json else None
    return micro_resimplify_report(model_path, rules=rules, output_path=output_path)


@mcp.tool()
def audit_pytorch_model(
    py_path: str,
    weights_path: str,
    simplified_onnx_path: str,
    raw_onnx_path: str | None = None,
    config_path: str | None = None,
    model_class: str | None = None,
    check_export: bool = False,
    check_grad: bool = False,
    receipt_out: str | None = None,
) -> str:
    """Run Zero-Trust Independent Auditor (AST purity, strict=True reload, 3-way adversarial fuzz, signed audit receipt)."""
    receipt = run_independent_audit(
        py_path=py_path,
        weights_path=weights_path,
        simplified_onnx_path=simplified_onnx_path,
        raw_onnx_path=raw_onnx_path,
        config_path=config_path,
        model_class=model_class,
        check_export=check_export,
        check_grad=check_grad,
        receipt_out=receipt_out,
    )
    summary = {k: v for k, v in receipt.items() if k != "cases"}
    return json.dumps(summary, indent=2)


if __name__ == "__main__":
    mcp.run()
