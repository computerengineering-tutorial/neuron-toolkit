"""Progressive ONNX analysis, Mermaid export, Lite-ML similarity/diff, and cut harness."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx

if TYPE_CHECKING:
    import numpy as np

from neuron_toolkit.eval.onnx_test import cut_onnx_subgraph
from neuron_toolkit.graph import NeuronGraph
from neuron_toolkit.viz import (
    compute_function_similarity,
    diff_functions,
    find_similar_top_level_nodes,
    function_to_mermaid,
    inspect_functions_summary,
    node_window_to_mermaid,
    to_mermaid,
)


def _common_slash_prefix(names: list[str]) -> str:
    """Find a common slash-delimited prefix across long hierarchical tensor/node names."""
    parts_list = [n.split("/") for n in names if "/" in n]
    if len(parts_list) < 2:
        return ""
    prefix: list[str] = []
    for segs in zip(*parts_list, strict=False):
        if len(set(segs)) == 1:
            prefix.append(segs[0])
        else:
            break
    return ("/".join(prefix) + "/") if prefix else ""


def _short_name(name: str, prefix: str) -> str:
    if prefix and name.startswith(prefix):
        return name[len(prefix) :]
    return name


def _extract_const_tensor(node: onnx.NodeProto) -> onnx.TensorProto | None:
    """Decode an ONNX Constant node into a TensorProto (supporting value, value_int*, value_float*)."""
    import numpy as np

    for a in node.attribute:
        if a.name == "value":
            return a.t
        if a.name == "value_int":
            return onnx.numpy_helper.from_array(np.array(a.i, dtype=np.int64))
        if a.name == "value_ints":
            return onnx.numpy_helper.from_array(np.array(list(a.ints), dtype=np.int64))
        if a.name == "value_float":
            return onnx.numpy_helper.from_array(np.array(a.f, dtype=np.float32))
        if a.name == "value_floats":
            return onnx.numpy_helper.from_array(np.array(list(a.floats), dtype=np.float32))
    return None


def _format_attrs(node: onnx.NodeProto, call_node: onnx.NodeProto | None = None) -> str:
    call_attrs = {a.name: a for a in call_node.attribute} if call_node is not None else {}
    parts: list[str] = []
    for a in node.attribute:
        ref = getattr(a, "ref_attr_name", "")
        src = call_attrs.get(ref) if ref else a
        if ref and src is None:
            parts.append(f"{a.name}=${ref}")
            continue
        target = src if src is not None else a
        prefix = f"{a.name}(${ref})=" if ref else f"{a.name}="
        if target.type == onnx.AttributeProto.INT:
            parts.append(f"{prefix}{target.i}")
        elif target.type == onnx.AttributeProto.FLOAT:
            parts.append(f"{prefix}{target.f:.6g}")
        elif target.type == onnx.AttributeProto.STRING:
            parts.append(f"{prefix}{target.s.decode('utf-8', errors='replace')!r}")
        elif target.type == onnx.AttributeProto.INTS:
            parts.append(f"{prefix}{list(target.ints)}")
        elif target.type == onnx.AttributeProto.FLOATS:
            parts.append(f"{prefix}{[round(x, 4) for x in target.floats]}")
    return (" {" + ", ".join(parts) + "}") if parts else ""


def _build_const_and_init_maps(
    model: onnx.ModelProto,
) -> tuple[dict[str, onnx.TensorProto], dict[str, onnx.TensorProto]]:
    init_map = {i.name: i for i in model.graph.initializer}
    const_map: dict[str, onnx.TensorProto] = {}
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output:
            t = _extract_const_tensor(n)
            if t is not None:
                const_map[n.output[0]] = t
    return init_map, const_map


def _format_shape_tag(shape_info: dict[str, Any] | None, edge: str) -> str:
    if not shape_info or edge not in shape_info:
        return ""
    info = shape_info[edge]
    if isinstance(info, tuple) and len(info) == 2:
        sh, dt = info
        if isinstance(sh, (list, tuple)) and sh:
            return f":{dt or '?'}[{','.join(str(d) for d in sh)}]"
        if dt:
            return f":{dt}"
    return ""


def _format_nodes_ir(
    nodes: list[onnx.NodeProto],
    init_map: dict[str, onnx.TensorProto],
    const_map: dict[str, onnx.TensorProto],
    *,
    prefix: str = "",
    custom_fn_names: set[str] | None = None,
    call_node: onnx.NodeProto | None = None,
    shape_info: dict[str, Any] | None = None,
) -> list[str]:
    lines: list[str] = []
    fn_set = custom_fn_names or set()
    for idx, n in enumerate(nodes):
        if n.op_type == "Constant":
            continue
        op = f"{n.domain}::{n.op_type}" if n.domain and n.domain != "ai.onnx" else n.op_type
        inps: list[str] = []
        bound_count = 0
        is_custom_call = n.op_type in fn_set
        for inp in n.input:
            if not inp:
                inps.append("_")
                continue
            t = init_map.get(inp) or const_map.get(inp)
            if t is not None:
                if is_custom_call:
                    bound_count += 1
                    continue
                arr = onnx.numpy_helper.to_array(t)
                if arr.size <= 6:
                    inps.append(f"{_short_name(inp, prefix)}={arr.tolist()}")
                else:
                    dt = onnx.TensorProto.DataType.Name(t.data_type)
                    inps.append(f"{_short_name(inp, prefix)}[{dt}{list(t.dims)}]")
            else:
                inps.append(_short_name(inp, prefix))
        if is_custom_call and bound_count:
            inps.append(f"...+{bound_count} bound weights/consts")
        outs = ", ".join(
            f"{_short_name(o, prefix)}{_format_shape_tag(shape_info, o)}" if o else "_"
            for o in n.output
        )
        attrs = _format_attrs(n, call_node=call_node)
        lines.append(f"[{idx}] {op}({', '.join(inps)}) -> ({outs}){attrs}")
    return lines


def _format_subgraph_section(nodes: Sequence[onnx.NodeProto]) -> list[str]:
    """Summarize nested ONNX ``If`` / ``Loop`` / ``Scan`` subgraphs cleanly."""
    lines: list[str] = []
    for n in nodes:
        if n.op_type not in ("If", "Loop", "Scan"):
            continue
        lines.append(f"Control-flow `{n.op_type}` node `{n.name or n.op_type}`:")
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH and a.g is not None:
                sub = a.g
                lines.append(
                    f"  branch `{a.name}`: inputs={[i.name for i in sub.input]} -> outputs={[o.name for o in sub.output]} ({len(sub.node)} nodes)"
                )
                lines.extend(f"    {ln}" for ln in _format_nodes_ir(list(sub.node), {}, {}))
    return lines


def build_overview_report(
    model_path: str | Path,
    *,
    threshold: float = 0.70,
    max_nodes: int = 120,
    with_diffs: bool = False,
    expand_subgraphs: bool = False,
) -> str:
    """Build compact token-efficient overview: top-level Mermaid, function counts, ML clusters."""
    from neuron_toolkit.functions import (
        detect_kv_cache_pairs,
        extract_control_flow_subgraphs,
    )

    graph = NeuronGraph.load(str(model_path), load_external_data=False)
    model = graph._backend.model
    funcs = inspect_functions_summary(graph)
    sim = compute_function_similarity(graph, similarity_threshold=threshold)
    top_groups = find_similar_top_level_nodes(graph, similarity_threshold=threshold)
    kv_pairs = detect_kv_cache_pairs(model)
    cf_nodes = extract_control_flow_subgraphs(model)

    lines: list[str] = [
        f"# ONNX Progressive Overview: {model_path}",
        f"Top-level nodes: {len(model.graph.node)} | Initializers: {len(model.graph.initializer)} | Custom Functions: {len(funcs)}",
        f"Inputs: {graph.inputs}",
        f"Outputs: {graph.outputs}",
        "",
        "## 1. Top-Level Mermaid (compact, constants collapsed)",
        "```mermaid",
        to_mermaid(
            graph,
            max_nodes=max_nodes,
            include_attrs=True,
            include_shapes=False,
            include_edge_labels=False,
            collapse_constants=True,
            mark_functions=True,
        ),
        "```",
        "",
        "## 2. Custom Function Inventory (use `inspect-func` one block at a time)",
    ]
    for f in funcs:
        nested = f" | nested={f['nested_functions']}" if f["nested_functions"] else ""
        lines.append(
            f"- **{f['name']}** (`{f['domain']}`): inner_nodes={f['inner_nodes']}, "
            f"expanded={f['expanded_nodes']}, calls={f['call_count']}, "
            f"inputs={f['num_inputs']}, outputs={f['num_outputs']}{nested}"
        )

    lines.append("")
    lines.append(f"## 3. Lite-ML Function Similarity Clusters (threshold={threshold:.2f})")
    for cl in sim["clusters"]:
        lines.append(
            f"- **Cluster {cl.cluster_id}** (rep=`{cl.representative}`, avg_sim={cl.avg_similarity * 100:.1f}%): {cl.members}"
        )
        for pair in cl.diffs_vs_representative:
            other = pair.item_b if pair.item_a == cl.representative else pair.item_a
            lines.append(
                f"  - vs `{other}`: sim={pair.similarity * 100:.1f}% (wl={pair.wl_cosine:.2f}, seq={pair.sequence_ratio:.2f}) | {pair.op_delta_summary}"
            )
            if with_diffs:
                diff_res = diff_functions(graph, cl.representative, other)
                lines.extend(["```diff", diff_res.unified_diff, "```"])

    if top_groups:
        lines.append("")
        lines.append("## 4. Similar Top-Level Node Groups")
        for grp in top_groups[:8]:
            sample_names = [n["name"].split("/")[-1] for n in grp["nodes"][:4]]
            lines.append(
                f"- `{grp['family']}`: count={grp['count']}, avg_sim={grp['avg_similarity'] * 100:.1f}%, "
                f"variants={grp['op_variants']}, examples={sample_names}"
            )

    if kv_pairs:
        lines.extend([
            "",
            "## 5. Detected KV-Cache State Pairs",
            *[f"- `{kv.past_input}` -> `{kv.present_output}` via `{kv.update_op}` (axis={kv.axis})" for kv in kv_pairs],
        ])

    if cf_nodes:
        lines.append("")
        lines.append("## 6. Control-Flow Subgraphs (`If` / `Loop` / `Scan`)")
        for cf in cf_nodes:
            bdesc = {b: meta["num_nodes"] for b, meta in cf.branches.items()}
            lines.append(f"- `{cf.node_name}` (`{cf.op_type}`): branches={bdesc}")
        if expand_subgraphs:
            lines.append("")
            lines.extend(_format_subgraph_section(list(model.graph.node)))

    return "\n".join(lines)


def build_function_inspection(
    model_path: str | Path,
    function_name: str,
    *,
    diff_against: str | None = None,
    include_weights_meta: bool = True,
    fmt: str = "ir",
) -> str:
    """Return compact IR and/or Mermaid, full call-site port bindings (incl. nested), and optional git diff."""
    graph = NeuronGraph.load(str(model_path), load_external_data=False)
    model = graph._backend.model
    fn_map = {f.name: f for f in model.functions}
    if function_name not in fn_map:
        msg = f"Function '{function_name}' not found. Available: {sorted(fn_map)}"
        raise KeyError(msg)
    fn = fn_map[function_name]

    init_map, const_map = _build_const_and_init_maps(model)
    sites = graph.call_sites(function_name, include_nested=True)
    site0 = sites[0] if sites else None
    call_node = site0.node if site0 is not None else next((n for n in model.graph.node if n.op_type == function_name), None)

    # Inline both inner FunctionProto Constant nodes and small call-site scalar constants
    fn_inline_consts: dict[str, onnx.TensorProto] = {}
    for inner_n in fn.node:
        if inner_n.op_type == "Constant" and inner_n.output:
            t = _extract_const_tensor(inner_n)
            if t is not None:
                fn_inline_consts[inner_n.output[0]] = t
    if site0 is not None:
        for b in site0.bindings:
            if b.value is not None and b.value.size <= 6:
                fn_inline_consts[b.formal_name] = onnx.numpy_helper.from_array(b.value)
    elif call_node is not None:
        for f_in, actual in zip(fn.input, call_node.input, strict=False):
            t = init_map.get(actual) or const_map.get(actual)
            if t is not None and onnx.numpy_helper.to_array(t).size <= 6:
                fn_inline_consts[f_in] = t

    lines = [
        f"# Function Inspection: {function_name}",
        f"Domain: `{fn.domain or 'ai.onnx'}` | Inner nodes: {len(fn.node)} | Inputs: {len(fn.input)} | Outputs: {len(fn.output)}",
    ]

    if fmt in ("ir", "both"):
        lines.extend(["", "## Compact Topological IR (small & inner constants inlined)", "```text"])
        lines.extend(
            _format_nodes_ir(
                list(fn.node),
                {},
                fn_inline_consts,
                custom_fn_names=set(fn_map),
                call_node=call_node,
            )
        )
        lines.append("```")

    if fmt in ("mermaid", "both"):
        lines.extend([
            "",
            "## Mermaid Body (with attributes & edge labels)",
            "```mermaid",
            function_to_mermaid(model, function_name, include_attrs=True, include_edge_labels=True),
            "```",
        ])

    if diff_against and diff_against in fn_map and diff_against != function_name:
        diff_res = diff_functions(model, diff_against, function_name)
        lines.extend(["", f"## Git Diff vs `{diff_against}`", "```diff", diff_res.unified_diff, "```"])

    if include_weights_meta and site0 is not None:
        all_names = [b.actual_name for b in site0.bindings if b.actual_name]
        prefix = _common_slash_prefix(all_names)
        dyn_ports: list[str] = []
        weight_ports: list[str] = []
        scalar_ports: list[str] = []
        for b in site0.bindings:
            if b.kind == "dynamic":
                dyn_ports.append(f"  [{b.port_index}] `{b.formal_name}` <- `{_short_name(b.actual_name, prefix)}`")
            elif b.value is not None:
                if b.value.size <= 6:
                    scalar_ports.append(f"  [{b.port_index}] `{b.formal_name}` = {b.value.tolist()} ({b.dtype})")
                else:
                    weight_ports.append(
                        f"  [{b.port_index}] `{b.formal_name}` <- `{_short_name(b.actual_name, prefix)}` {b.dtype}{list(b.shape or ())}"
                    )
        lines.extend(["", f"## First Call Site (`{site0.name}`) Grouped Bindings (prefix={prefix or 'none'})"])
        lines.append(f"Dynamic Inputs ({len(dyn_ports)}):")
        lines.extend(dyn_ports)
        lines.append(f"Learned Weights ({len(weight_ports)}):")
        lines.extend(weight_ports)
        lines.append(f"Scalar/Shape Constants ({len(scalar_ports)}):")
        lines.extend(scalar_ports)

    return "\n".join(lines)


def build_top_level_ir(
    model_path: str | Path,
    *,
    start: int = 0,
    end: int | None = None,
    stage: int | None = None,
    page_size: int = 150,
    expand_subgraphs: bool = False,
) -> str:
    """Return compact prefix-stripped topological IR of top-level nodes with pagination & subgraph expansion."""
    graph = NeuronGraph.load(str(model_path), load_external_data=False)
    model = graph._backend.model
    init_map, const_map = _build_const_and_init_maps(model)
    names = [i.name for i in model.graph.input] + [o.name for o in model.graph.output]
    all_nodes = list(model.graph.node)
    for n in all_nodes:
        names.extend(x for x in n.input if x)
        names.extend(x for x in n.output if x)
    prefix = _common_slash_prefix(names)
    s_info = graph.shape_info

    total_nodes = len(all_nodes)
    eff_start = max(0, int(stage) * page_size if stage is not None else int(start))
    eff_end = total_nodes if (end is None and stage is None and total_nodes <= page_size) else (
        min(total_nodes, int(end) if end is not None else eff_start + page_size)
    )
    sliced_nodes = all_nodes[eff_start:eff_end]

    in_desc = [
        f"{_short_name(i.name, prefix)}{_format_shape_tag(s_info, i.name)}"
        for i in model.graph.input
        if i.name not in init_map
    ]
    out_desc = [
        f"{_short_name(o.name, prefix)}{_format_shape_tag(s_info, o.name)}"
        for o in model.graph.output
    ]

    page_note = (
        f"Nodes: {eff_start}..{eff_end} of {total_nodes}"
        + (f" (paginated; pass --range {eff_end}:{min(total_nodes, eff_end + page_size)} or --stage {eff_end // max(1, page_size)})" if eff_end < total_nodes or eff_start > 0 else "")
    )
    lines = [
        f"# Top-Level Graph IR: {model_path}",
        page_note,
        f"Common prefix stripped: `{prefix or 'none'}`",
        f"Inputs: {in_desc}",
        f"Outputs: {out_desc}",
        "",
        "```text",
        *_format_nodes_ir(
            sliced_nodes,
            init_map,
            const_map,
            prefix=prefix,
            custom_fn_names={f.name for f in model.functions},
            shape_info=s_info,
        ),
        "```",
    ]
    if expand_subgraphs:
        cf_lines = _format_subgraph_section(sliced_nodes)
        if cf_lines:
            lines.extend(["", "## Expanded Control-Flow Subgraphs", *cf_lines])
    return "\n".join(lines)


def cut_slice_summary(
    model_path: str | Path,
    *,
    start_edges: list[str] | None = None,
    end_edges: list[str] | None = None,
    function_name: str | None = None,
    call_node: str | None = None,
    save_path: str | None = None,
) -> dict[str, Any]:
    """Cut an ONNX slice/function, save it, and return compact metadata (no raw weight blobs)."""
    cut_model, saved_path, weights = cut_onnx_subgraph(
        model_path,
        start_edges=start_edges,
        end_edges=end_edges,
        function_name=function_name,
        call_node=call_node,
        save_path=save_path,
    )
    inits = {i.name for i in cut_model.graph.initializer}
    inputs_meta = [
        {
            "name": i.name,
            "dtype": onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type),
            "shape": [d.dim_value or d.dim_param or "?" for d in i.type.tensor_type.shape.dim],
        }
        for i in cut_model.graph.input
        if i.name not in inits
    ]
    outputs_meta = [
        {
            "name": o.name,
            "dtype": onnx.TensorProto.DataType.Name(o.type.tensor_type.elem_type),
            "shape": [d.dim_value or d.dim_param or "?" for d in o.type.tensor_type.shape.dim],
        }
        for o in cut_model.graph.output
    ]
    weights_meta = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype)}
        for k, v in list(weights.items())[:60]
    }
    return {
        "saved_path": str(saved_path) if saved_path else None,
        "node_count": len(cut_model.graph.node),
        "inputs": inputs_meta,
        "outputs": outputs_meta,
        "weight_count": len(weights),
        "weights_meta": weights_meta,
    }


def summarize_quantized_ops(model_path: str | Path) -> dict[str, Any]:
    """Recursively summarize quantized ops across top-level and nested FunctionProtos."""
    model = onnx.load(str(model_path), load_external_data=False)
    init_map = {i.name: i for i in model.graph.initializer}
    fn_map = {f.name: f for f in model.functions}
    _QUANT_OPS = {
        "DynamicQuantizeMatMul",
        "QuantizedLinear",
        "DynamicQuantLinear",
        "DequantizeLinear",
        "QuantizeLinear",
        "QLinearMatMul",
        "QLinearConv",
    }

    def _collect_recursive(
        nodes: list[onnx.NodeProto],
        scope: str,
        param_map: dict[str, str] | None = None,
        depth: int = 0,
    ) -> list[dict[str, Any]]:
        if depth > 6:
            return []
        found: list[dict[str, Any]] = []
        for n in nodes:
            if n.op_type in _QUANT_OPS:
                inputs_info = []
                for inp in n.input:
                    actual = param_map.get(inp, inp) if param_map else inp
                    if actual in init_map:
                        t = init_map[actual]
                        inputs_info.append(
                            {
                                "port": inp,
                                "tensor": actual,
                                "shape": list(t.dims),
                                "dtype": onnx.TensorProto.DataType.Name(t.data_type),
                            }
                        )
                    else:
                        inputs_info.append({"port": inp, "tensor": actual, "dynamic": True})
                found.append({"scope": scope, "op_type": n.op_type, "name": n.name, "inputs": inputs_info})
            if n.op_type in fn_map:
                fn = fn_map[n.op_type]
                sub_pmap = {
                    f_in: (param_map.get(arg, arg) if param_map else arg)
                    for f_in, arg in zip(fn.input, n.input, strict=False)
                }
                sub_scope = f"{scope} -> {n.name or n.op_type} ({fn.name})" if scope != "<top_level>" else f"{n.name or n.op_type} ({fn.name})"
                found.extend(_collect_recursive(list(fn.node), sub_scope, sub_pmap, depth + 1))
        return found

    records = _collect_recursive(list(model.graph.node), "<top_level>")
    return {"model_path": str(model_path), "quantized_op_count": len(records), "ops": records}


def format_quant_table(model_path: str | Path) -> str:
    """Format quantized ops as a compact 1-line-per-op table."""
    summary = summarize_quantized_ops(model_path)
    lines = [f"Quantized Ops: {summary['quantized_op_count']} ({summary['model_path']})"]
    for idx, op in enumerate(summary["ops"]):
        weights = [
            f"{i['port']}={i.get('dtype','?')}{i.get('shape','?')}"
            for i in op["inputs"]
            if not i.get("dynamic")
        ]
        lines.append(f"[{idx}] {op['scope']} :: {op['op_type']} | {', '.join(weights)}")
    return "\n".join(lines)


def discover_motifs_report(model_path: str | Path) -> str:
    """Discover architectural motifs in raw OR simplified ONNX (top-level, FunctionProtos, and fused macros)."""
    from neuron_toolkit.compiler.architectures.signature_engine import (
        ArchitectureCatalog,
        SignatureEngine,
    )

    model = onnx.load(str(model_path), load_external_data=False)
    catalog = ArchitectureCatalog()
    catalog.load()
    engine = SignatureEngine(catalog=catalog)
    matches = engine.discover_subgraphs(model)

    lines = [f"# Architectural Motifs ({model_path})", f"Catalog signatures: {len(catalog.list_signatures())}"]
    # Also detect already-synthesized neuron.functions macro blocks
    fn_names = {f.name for f in model.functions}
    macro_calls: dict[str, list[str]] = {}
    for n in model.graph.node:
        if n.op_type in fn_names:
            macro_calls.setdefault(n.op_type, []).append(n.name or n.op_type)
    for fn in model.functions:
        for n in fn.node:
            if n.op_type in fn_names:
                macro_calls.setdefault(f"{fn.name} -> {n.op_type}", []).append(n.name or n.op_type)

    if matches:
        lines.append("## Raw SignatureEngine Matches")
        for sig_name, occurrences in sorted(matches.items()):
            lines.append(f"- **{sig_name}**: count={len(occurrences)}")
            lines.extend(
                f"  - root=`{inst.get('root_node')}` conf={inst.get('confidence')} ops={inst.get('matched_ops')}"
                for inst in occurrences[:5]
            )
    if macro_calls:
        lines.append("## Synthesized Macro Function Calls")
        for m_name, c_list in sorted(macro_calls.items()):
            lines.append(f"- **{m_name}**: calls={len(c_list)} examples={c_list[:4]}")
    if not matches and not macro_calls:
        lines.append("No SignatureEngine motifs or custom FunctionProto macros matched.")
    return "\n".join(lines)


def trace_graph_report(
    model_path: str | Path,
    target: str,
    *,
    mode: str = "tensor",
    depth: int = 2,
) -> str:
    """Trace upstream/downstream nodes around a tensor, node name, or op type using NeuronQuery."""
    from neuron_toolkit.exporter import compute_weight_stats

    graph = NeuronGraph.load(str(model_path))
    q = graph.query()
    if mode == "tensor":
        sel = q.find_by_tensor(target)
    elif mode == "op":
        sel = q.op(target)
    else:
        sel = q.name(target)

    lines = [f"# NeuronQuery Trace ({mode}={target!r}, depth={depth})", f"Matched nodes: {sel.count()}"]
    if sel.is_empty():
        return "\n".join(lines)

    lines.extend(
        f"- Node `{n.name or n.op_type}` (`{n.op_type}`): in={list(n.input)[:6]} -> out={list(n.output)}"
        for n in sel.all()[:10]
    )

    anc = sel.ancestors(max_depth=depth)
    desc = sel.descendants(max_depth=depth)
    lines.append(f"Ancestors (<= {depth} hops): count={anc.count()}, ops={anc.op_types()}")
    lines.append(f"Descendants (<= {depth} hops): count={desc.count()}, ops={desc.op_types()}")

    tmap = graph.tensor_map
    if mode == "tensor" and target in tmap:
        stats = compute_weight_stats(tmap[target])
        lines.append(f"Weight stats `{target}`: {stats}")
    s_info = graph.shape_info
    if mode == "tensor" and target in s_info:
        lines.append(f"Shape info `{target}`: {s_info[target]}")
    return "\n".join(lines)


def profile_summary_report(model_path: str | Path) -> str:
    """Return compact FLOPs/MACs/params and weight statistics via FLOPsProfiler."""
    from neuron_toolkit.exporter import compute_weight_stats
    from neuron_toolkit.profiler import FLOPsProfiler

    graph = NeuronGraph.load(str(model_path))
    summary = FLOPsProfiler.profile(graph)
    tmap = graph.tensor_map
    total_params = int(sum(arr.size for arr in tmap.values()))
    dtypes: dict[str, int] = {}
    for arr in tmap.values():
        dt = str(arr.dtype)
        dtypes[dt] = dtypes.get(dt, 0) + int(arr.size)

    lines = [
        f"# Model Profile Summary: {model_path}",
        f"Nodes: {len(graph.nodes)} | Initializers: {len(tmap)} | Total Init Elements: {total_params:,}",
        f"Dtype breakdown: {dtypes}",
        (
            f"FLOPsSummary (dynamic dims assumed=1): total_flops={summary.total_flops:,} | "
            f"total_macs={summary.total_macs:,} | "
            f"total_params={summary.total_params:,} | "
            f"total_bytes={summary.total_bytes:,}"
        ),
    ]
    # Top 5 largest tensors with stats
    largest = sorted(tmap.items(), key=lambda kv: kv[1].size, reverse=True)[:5]
    lines.append("Largest initializers:")
    for name, arr in largest:
        st = compute_weight_stats(arr).get("stats", {})
        lines.append(
            f"  - `{name}` shape={list(arr.shape)} dtype={arr.dtype} "
            f"min={st.get('min')} max={st.get('max')} zero_frac={st.get('zero_fraction'):.4f}"
        )
    return "\n".join(lines)


def simplify_model_report(model_path: str | Path, output_path: str | Path | None = None) -> str:
    """Run NeuronGraph.compile() to simplify raw ONNX before reconstruction."""
    graph = NeuronGraph.load(str(model_path))
    before_nodes = len(graph.nodes)
    compiled = graph.compile()
    after_nodes = len(compiled.nodes)
    out_p = Path(output_path) if output_path else Path(".neuron_cache/simplified") / (Path(model_path).stem + "_simplified.onnx")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    compiled.save(str(out_p))
    return (
        f"# ONNX Simplification Report\n"
        f"Input: {model_path} ({before_nodes} nodes)\n"
        f"Output: {out_p} ({after_nodes} nodes)\n"
        f"Functions: {len(compiled._backend.model.functions)}"
    )


def inspect_function_bindings_report(model_path: str | Path, target: str) -> str:
    """Inspect semantic weights, dynamic ports, and LayerNorms for a FunctionProto or call node."""
    graph = NeuronGraph.load(str(model_path))
    sites = graph.call_sites(target, include_nested=True)
    if not sites:
        sites = [s for s in graph.call_sites(include_nested=True) if s.name == target]
    if not sites:
        msg = f"No FunctionProto or call site matching {target!r}."
        raise KeyError(msg)

    site = sites[0]
    fn = site.function
    dyn = [(b.port_index, b.formal_name, b.actual_name) for b in site.dynamic_ports]
    qlinears = site.extract_quantized_linears(recursive=True)
    linears = site.extract_linears(recursive=True)
    convs = site.extract_convs(recursive=True)
    bns = site.extract_batchnorms(recursive=True)
    gns = site.extract_groupnorms(recursive=True)
    norms = site.extract_layernorms(recursive=True)
    ropes = site.extract_rotary_embeddings(recursive=True)
    consts = site.extract_constants(min_numel=1, recursive=True)

    lines = [
        f"# Function Call-Site Semantic Bindings: `{site.name}` ({fn.name})",
        f"Inner ops: {fn.query().op_types()}",
        f"Dynamic input ports ({len(dyn)}): {dyn}",
    ]
    if qlinears:
        lines.append(f"Quantized Linears ({len(qlinears)}):")
        lines.extend(
            f"  [{i}] {qw.name}: w_q={list(qw.weight_q.shape)} {qw.weight_q.dtype}, "
            f"bias={list(qw.bias.shape) if qw.bias is not None else None}"
            for i, qw in enumerate(qlinears)
        )
    if linears:
        lines.append(f"Float Linears ({len(linears)}):")
        lines.extend(
            f"  [{i}] {lw.name} ({lw.op_type}): w={list(lw.weight.shape)}, bias={list(lw.bias.shape) if lw.bias is not None else None}"
            for i, lw in enumerate(linears)
        )
    if convs:
        lines.append(f"Convs ({len(convs)}):")
        lines.extend(
            f"  [{i}] {cw.name}: w={list(cw.weight.shape)}, strides={cw.strides}, pads={cw.pads}, dilations={cw.dilations}, groups={cw.groups}"
            for i, cw in enumerate(convs)
        )
    if bns:
        lines.append(f"BatchNorms ({len(bns)}):")
        lines.extend(f"  [{i}] {bw.name}: w={list(bw.weight.shape)}, eps={bw.epsilon}" for i, bw in enumerate(bns))
    if gns:
        lines.append(f"GroupNorms ({len(gns)}):")
        lines.extend(f"  [{i}] {gw.name}: w={list(gw.weight.shape)}, groups={gw.num_groups}, eps={gw.epsilon}" for i, gw in enumerate(gns))
    if ropes:
        lines.append(f"RotaryEmbeddings ({len(ropes)}):")
        lines.extend(
            f"  [{i}] {rw.name}: interleaved={rw.interleaved}, freqs={list(rw.freqs.shape) if rw.freqs is not None else None}"
            for i, rw in enumerate(ropes)
        )
    lines.append(f"Norms ({len(norms)}):")
    lines.extend(
        f"  [{i}] {ln.name} ({ln.op_type}): w={list(ln.weight.shape)}, eps={ln.epsilon}"
        for i, ln in enumerate(norms)
    )
    lines.append(f"Parameter Constants ({len(consts)}):")
    lines.extend(f"  - `{name}` shape={list(arr.shape)} dtype={arr.dtype}" for name, arr in consts[:30])
    if len(consts) > 30:
        lines.append(f"  ... (+{len(consts) - 30} more constants)")
    return "\n".join(lines)


def inspect_clusters_report(model_path: str | Path, *, threshold: float = 0.70) -> str:
    """Batch-inspect all similarity clusters: representative compact IR + git diffs for variants."""
    graph = NeuronGraph.load(str(model_path))
    sim = compute_function_similarity(graph, similarity_threshold=threshold)
    lines = [f"# Similarity Clusters Batch Inspection ({model_path}, threshold={threshold:.2f})"]
    for cl in sim["clusters"]:
        lines.extend([
            "",
            f"## Cluster {cl.cluster_id}: rep=`{cl.representative}` | members={cl.members}",
            build_function_inspection(model_path, cl.representative, include_weights_meta=False, fmt="ir"),
        ])
        for pair in cl.diffs_vs_representative:
            other = pair.item_b if pair.item_a == cl.representative else pair.item_a
            diff_res = diff_functions(graph, cl.representative, other)
            lines.extend([
                f"### Variant Diff: `{cl.representative}` vs `{other}` ({pair.similarity * 100:.1f}%)",
                "```diff",
                diff_res.unified_diff,
                "```",
            ])
    return "\n".join(lines)


def _py_ident(name: str, fallback: str = "x") -> str:
    import re

    tail = name.rsplit("/", maxsplit=1)[-1].split(":", maxsplit=1)[0]
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", tail).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned


_KNOWN_BLOCK_IMPORTS: tuple[tuple[str, str], ...] = (
    ("SkipSimplifiedLayerNormalization", "SkipRMSNorm"),
    ("SkipLayerNormalization", "SkipLayerNorm"),
    ("SkipLayerNorm", "SkipLayerNorm"),
    ("SkipRMSNorm", "SkipRMSNorm"),
    ("RMSNormalization", "RMSNorm"),
    ("RMSNorm", "RMSNorm"),
    ("FeedForwardSwiGLU", "FeedForwardSwiGLU"),
    ("FeedForward", "FeedForward"),
    ("GatedUnit", "GatedUnit"),
    ("SplitQKV", "SplitQKV"),
    ("MergeHeads", "MergeHeads"),
    ("RotaryEmbedding", "RotaryEmbedding"),
    ("ResidualBlock", "ResidualBlock"),
    ("MultiFieldEmbedding", "MultiFieldEmbedding"),
    ("AttentionKeyPaddingMask", "AttentionKeyPaddingMask"),
    ("AxialRearrange", "AxialRearrange"),
    ("LogitsSoftCap", "LogitsSoftCap"),
    ("SoftmaxMatMul", "SoftmaxMatMul"),
    ("ScaledDotProductAttention", "ScaledDotProductAttention"),
    ("MultiHeadLatentAttention", "MultiHeadLatentAttention"),
    ("MultiHeadAttention", "MultiHeadAttention"),
    ("GroupedQueryAttention", "GroupedQueryAttention"),
    ("DifferentialAttention", "DifferentialAttention"),
    ("HighwayBlock", "HighwayBlock"),
    ("SqueezeExcitation", "SqueezeExcitation"),
    ("SpatialGatingUnit", "SpatialGatingUnit"),
    ("ViTPatchEmbedding", "ViTPatchEmbedding"),
    ("ShiftedWindowAttention", "ShiftedWindowAttention"),
    ("MambaSSM", "MambaSSM"),
    ("AudioLogMelCompressor", "AudioLogMelCompressor"),
    ("SequenceClassifierHead", "SequenceClassifierHead"),
    ("MultiTaskDecoderHead", "MultiTaskDecoderHead"),
    ("DeepMLPNormAct", "DeepMLPNormAct"),
    ("Linear", "Linear"),
)


def scaffold_pytorch_report(
    model_path: str | Path,
    output_path: str | Path | None = None,
    *,
    split: bool = False,
    model_name: str | None = None,
) -> str:
    """Generate a topological PyTorch scaffold (single-file OR decoupled 3-file ``--split``)."""
    from neuron_toolkit.compiler.exporters.pytorch_codegen import (
        generate_decoupled_pytorch_project,
        synthesize_pytorch_code,
    )

    graph = NeuronGraph.load(str(model_path))
    model = graph._backend.model
    stem = model_name or (Path(output_path).stem if output_path else f"{Path(model_path).stem}_model")

    if split:
        if output_path:
            out_dir = Path(output_path) if Path(output_path).suffix == "" else Path(output_path).parent
            paths, bundle = generate_decoupled_pytorch_project(
                model,
                out_dir,
                model_name=stem,
                onnx_path_hint=str(model_path),
            )
            return (
                f"3-file decoupled PyTorch project written to {out_dir} "
                f"(auto_emitted={bundle.auto_scaffolded_nodes}/{bundle.total_nodes}):\n"
                f"  - model:  {paths['model_py']}\n"
                f"  - loader: {paths['loader_py']}\n"
                f"  - tests:  {paths['test_py']}"
            )
        bundle = synthesize_pytorch_code(model, model_name=stem, onnx_path_hint=str(model_path))
        return (
            f"=== {stem}.py ===\n{bundle.model_py}\n"
            f"=== {stem}_onnx_loader.py ===\n{bundle.loader_py}\n"
            f"=== test_{stem}_parity.py ===\n{bundle.test_py}"
        )

    sim = compute_function_similarity(graph, similarity_threshold=0.70)
    reps = [cl.representative for cl in sim["clusters"]]
    bundle = synthesize_pytorch_code(model, model_name=stem, onnx_path_hint=str(model_path))

    # Build topological order map for all top-level and nested call sites
    top_calls = graph.call_sites(include_nested=False)
    all_calls = graph.call_sites(include_nested=True)
    top_order = {c.name: idx for idx, c in enumerate(top_calls)}
    fn_map = {f.name: f for f in model.functions}

    imported_blocks: set[str] = set()
    block_stubs = []
    for cl in sim["clusters"]:
        rep = cl.representative
        matched_block = next((cls_n for pfx, cls_n in _KNOWN_BLOCK_IMPORTS if rep.startswith(pfx)), None)
        if matched_block:
            imported_blocks.add(matched_block)
            cls_name = matched_block
        else:
            cls_name = "".join(part.capitalize() for part in rep.split("_")[:2]) or "Block"

        member_set = set(cl.members)
        top_matches = [c for c in top_calls if c.op_type in member_set]
        if top_matches:
            ordered_names = [c.name for c in sorted(top_matches, key=lambda c: top_order.get(c.name, 10**9))]
            sample_site = top_matches[0]
            target_arg = f"call_nodes={ordered_names!r}"
        else:
            nested_matches = [c for c in all_calls if c.op_type in member_set]
            sample_site = nested_matches[0] if nested_matches else None
            target_arg = f"function_name={rep!r}"

        port_args = ""
        if sample_site is not None:
            dyn_ports = sample_site.dynamic_ports
            if len(dyn_ports) > 1:
                port_args += f", input_ports={[b.port_index for b in dyn_ports]!r}"
            fn_proto = fn_map.get(sample_site.op_type)
            if fn_proto is not None and len(fn_proto.output) > 1:
                port_args += ", output_ports=[0]"

        if matched_block:
            body = f"    return {matched_block}.from_call_site(call_site)"
        else:
            body = (
                f"    # TODO: replace Identity with {cls_name}.from_call_site(call_site)\n"
                f"    return nn.Identity()"
            )

        block_stubs.append(
            f"@SUITE.register\n"
            f"@test_from_onnx(ONNX_PATH, {target_arg}{port_args}, min_cosine=0.999, atol=1e-3, rtol=1e-3)\n"
            f"def verify_{_py_ident(rep).lower()}(call_site: FunctionCallSite) -> nn.Module:\n"
            f"{body}\n"
        )

    pb_import = (
        f"from neuron_toolkit.eval.pytorch_blocks import {', '.join(sorted(imported_blocks))}\n"
        if imported_blocks
        else ""
    )

    code = f'''"""Auto-scaffolded PyTorch reconstruction & verification suite for {model_path} ({bundle.auto_scaffolded_nodes}/{bundle.total_nodes} top ops auto-lowered)."""

{bundle.model_py}

# --- Verification Helpers & Cluster Stubs ---
import pytest
from neuron_toolkit import FunctionCallSite, NeuronGraph
from neuron_toolkit.eval import OnnxVerificationSuite, export_pytorch_weights, test_from_onnx
{pb_import}
ONNX_PATH = {str(model_path)!r}
ReconstructedModel = {bundle.model_class_name}
SUITE = OnnxVerificationSuite({stem!r})

{chr(10).join(block_stubs)}

@SUITE.register
@test_from_onnx(
    ONNX_PATH,
    start_edges={graph.inputs!r},
    end_edges={graph.outputs!r},
    input_ports={graph.inputs!r},
    min_cosine=0.999,
    atol=1e-3,
    rtol=1e-3,
)
def verify_full_model() -> nn.Module:
    return ReconstructedModel(ModelConfig())


@pytest.mark.parametrize(("name", "verifier"), SUITE.targets, ids=[t[0] for t in SUITE.targets])
def test_onnx_parity(name: str, verifier: object) -> None:
    report = verifier.verify()  # type: ignore[attr-defined]
    if not report.all_passed:
        raise AssertionError(report.summary())


if __name__ == "__main__":
    import sys

    sys.exit(SUITE.main())
'''
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(code, encoding="utf-8")
        return f"Scaffold written to {out_p} ({len(reps)} cluster stubs + {bundle.auto_scaffolded_nodes}/{bundle.total_nodes} deterministic ops)."
    return code


def probe_shapes_report(
    model_path: str | Path,
    *,
    shape_overrides: dict[str, list[int]] | None = None,
    max_edges: int = 80,
) -> str:
    """Run one ORT pass on boundary-safe inputs and capture concrete runtime shapes/dtypes/stats."""
    import numpy as np
    from onnx import TensorProto

    from neuron_toolkit.eval.onnx_test import (
        _generate_inputs_for_cut_model,
        _run_cut_onnx,
        strip_undefined_value_info,
    )

    graph = NeuronGraph.load(str(model_path))
    model = graph._backend.model
    inps = _generate_inputs_for_cut_model(model, shape_overrides=shape_overrides)

    probe = strip_undefined_value_info(model)
    try:
        probe = onnx.shape_inference.infer_shapes(probe)
    except Exception:
        pass
    vi_map = {
        vi.name: vi
        for vi in probe.graph.value_info
        if vi.type.tensor_type.elem_type != TensorProto.UNDEFINED
    }

    inits = {i.name for i in probe.graph.initializer}
    existing_outs = {o.name for o in probe.graph.output}
    edge_order = list(inps.keys()) + [
        out
        for n in probe.graph.node
        if n.op_type != "Constant"
        for out in n.output
        if out and out not in inits
    ]
    for edge in edge_order:
        if edge not in inps and edge not in existing_outs:
            if edge in vi_map:
                vi = onnx.ValueInfoProto()
                vi.CopyFrom(vi_map[edge])
                probe.graph.output.append(vi)
                existing_outs.add(edge)

    try:
        outs = _run_cut_onnx(probe, inps)
    except Exception:
        # Fall back to probing only graph outputs on UNDEFINED-stripped model
        outs = _run_cut_onnx(strip_undefined_value_info(model), inps)

    lines = [
        f"# Live ORT Shape Probe: {model_path}",
        f"Probe inputs: { {k: (list(v.shape), str(v.dtype)) for k, v in inps.items()} }",
        "",
        "Captured Edge Telemetry:",
    ]
    shown = 0
    for edge in edge_order:
        if edge in inps:
            arr = inps[edge]
        elif edge in outs:
            arr = outs[edge]
        else:
            continue
        arr_np = np.asarray(arr)
        stat = f"min={float(arr_np.min()):.4g} max={float(arr_np.max()):.4g}" if arr_np.size > 0 and np.issubdtype(arr_np.dtype, np.number) else ""
        lines.append(f"  - `{edge}`: shape={list(arr_np.shape)} dtype={arr_np.dtype} {stat}".rstrip())
        shown += 1
        if shown >= max_edges:
            lines.append(f"  ... (truncated at {max_edges} edges)")
            break
    return "\n".join(lines)


def bisect_cli_report(
    model_path: str | Path,
    py_file: str | Path,
    builder_expr: str,
    edge_map_json: str,
    *,
    shape_overrides: dict[str, list[int]] | None = None,
    rtol: float = 1e-3,
    atol: float = 1e-3,
    min_cosine: float = 0.999,
) -> str:
    """Load a PyTorch module from a Python file and bisect against ONNX edges using hooks."""
    import importlib.util

    from neuron_toolkit.eval.bisector import bisect_with_hooks
    from neuron_toolkit.eval.onnx_test import _generate_inputs_for_cut_model

    spec = importlib.util.spec_from_file_location("_bisect_target", str(py_file))
    if spec is None or spec.loader is None:
        msg = f"Cannot import Python file: {py_file}"
        raise ImportError(msg)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    builder = eval(builder_expr, vars(mod))  # noqa: S307
    pt_mod = builder() if callable(builder) and not hasattr(builder, "forward") else builder

    onnx_model = onnx.load(str(model_path), load_external_data=False)
    inps = _generate_inputs_for_cut_model(onnx_model, shape_overrides=shape_overrides)
    edge_map = json.loads(edge_map_json)
    rep = bisect_with_hooks(
        model_path,
        pt_mod,
        inps,
        edge_map,
        rtol=rtol,
        atol=atol,
        min_cosine=min_cosine,
    )
    return rep.summary()


def _eval_single_onnx_edge(
    model_path: str | Path,
    edge_name: str,
    *,
    shape_overrides: dict[str, list[int]] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Run ONNX model once (exposing ``edge_name`` if intermediate) and return ``(inputs, edge_array)``."""
    import numpy as np
    from onnx import TensorProto, helper

    from neuron_toolkit.compiler.base import clone_model_preserving_external
    from neuron_toolkit.eval.input_specs import (
        generate_numpy_inputs,
        infer_model_input_specs,
    )
    from neuron_toolkit.eval.onnx_test import _run_cut_onnx, strip_undefined_value_info

    model = onnx.load(str(model_path))
    specs = infer_model_input_specs(model, shape_overrides=shape_overrides)
    inps = generate_numpy_inputs(specs, seed=42)
    if edge_name in inps:
        return inps, np.asarray(inps[edge_name])

    probe = strip_undefined_value_info(model)
    try:
        probe = onnx.shape_inference.infer_shapes(probe)
    except Exception:
        pass
    existing_outs = {o.name for o in probe.graph.output}
    if edge_name not in existing_outs:
        vi_map = {vi.name: vi for vi in probe.graph.value_info}
        if edge_name in vi_map and vi_map[edge_name].type.tensor_type.elem_type != TensorProto.UNDEFINED:
            vi = onnx.ValueInfoProto()
            vi.CopyFrom(vi_map[edge_name])
        else:
            vi = helper.make_tensor_value_info(edge_name, TensorProto.FLOAT, None)
        probe.graph.output.append(vi)

    outs = _run_cut_onnx(probe, inps)
    if edge_name not in outs:
        msg = f"Edge {edge_name!r} not found in ONNX outputs or intermediate activations. Available sample: {list(outs)[:15]}"
        raise KeyError(msg)
    return inps, np.asarray(outs[edge_name])


def eval_edge_report(
    model_path: str | Path,
    edge_name: str,
    *,
    shape_overrides: dict[str, list[int]] | None = None,
    preview_n: int = 8,
) -> str:
    """Inspect exact ORT runtime shape, dtype, summary stats, and sample values for ``edge_name``."""
    import numpy as np

    _, arr = _eval_single_onnx_edge(model_path, edge_name, shape_overrides=shape_overrides)
    sample = arr.ravel()[:preview_n].tolist()
    if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
        arr_f = arr.astype(np.float64)
        stats = (
            f"min={float(np.min(arr_f)):.6g} max={float(np.max(arr_f)):.6g} "
            f"mean={float(np.mean(arr_f)):.6g} std={float(np.std(arr_f)):.6g}"
        )
    else:
        stats = f"unique={len(np.unique(arr))}"
    return (
        f"# Eval Edge: {edge_name}\n"
        f"shape={list(arr.shape)} dtype={arr.dtype} {stats}\n"
        f"first_{min(preview_n, arr.size)}: {sample}"
    )


def diff_onnx_vs_pt_report(
    model_path: str | Path,
    py_file: str | Path,
    *,
    edge_name: str,
    expr: str,
    shape_overrides: dict[str, list[int]] | None = None,
) -> str:
    """Compare one ONNX edge tensor against a PyTorch expression/callable and list top-5 worst diff coords."""
    import importlib.util

    import numpy as np
    import torch

    inps, o_arr = _eval_single_onnx_edge(model_path, edge_name, shape_overrides=shape_overrides)
    p = Path(py_file).resolve()
    if str(p.parent) not in sys.path:
        sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location("_diff_pt_target", str(p))
    if spec is None or spec.loader is None:
        msg = f"Cannot import {py_file}"
        raise ImportError(msg)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    torch_inps = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in inps.items()}
    env = dict(vars(mod))
    env["inputs"] = torch_inps
    env["ordered_inputs"] = list(torch_inps.values())
    val = eval(expr, env)  # noqa: S307
    if callable(val):
        with torch.no_grad():
            if hasattr(val, "eval"):
                val.eval()
            val = val(*list(torch_inps.values()))
    if isinstance(val, (tuple, list)):
        val = val[0]
    p_arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)

    if o_arr.shape != p_arr.shape:
        return f"SHAPE MISMATCH for edge {edge_name!r}: onnx={list(o_arr.shape)} vs pytorch={list(p_arr.shape)}"

    o_f = o_arr.astype(np.float64)
    p_f = p_arr.astype(np.float64)
    diff = np.abs(o_f - p_f)
    flat_o, flat_p = o_f.ravel(), p_f.ravel()
    cos = float(np.dot(flat_o, flat_p) / max(np.linalg.norm(flat_o) * np.linalg.norm(flat_p), 1e-12))
    rel_l2 = float(np.linalg.norm((o_f - p_f).ravel()) / max(np.linalg.norm(flat_o), 1e-12))
    p50 = float(np.percentile(diff, 50.0))
    p99 = float(np.percentile(diff, 99.0))
    max_d = float(np.max(diff))

    top_k = min(5, diff.size)
    worst_flat = np.argpartition(diff.ravel(), -top_k)[-top_k:]
    worst_sorted = worst_flat[np.argsort(-diff.ravel()[worst_flat])]
    worst_lines = []
    for fi in worst_sorted:
        coord = tuple(int(c) for c in np.unravel_index(int(fi), diff.shape))
        worst_lines.append(
            f"  - idx={list(coord)}: onnx={o_f.ravel()[fi]:.6g} pt={p_f.ravel()[fi]:.6g} abs_diff={diff.ravel()[fi]:.3e}"
        )

    return "\n".join([
        f"# Diff ONNX ({edge_name}) vs PyTorch",
        f"shape={list(o_arr.shape)} cosine={cos:.6f} rel_l2={rel_l2:.3e} p50={p50:.3e} p99={p99:.3e} max_diff={max_d:.3e}",
        "Top-5 worst coordinates:",
        *worst_lines,
    ])


def micro_resimplify_report(
    model_path: str | Path,
    *,
    rules: list[str] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Apply targeted compiler micro-resimplification to a model and save optional output."""
    from neuron_toolkit.compiler.pipeline import NeuronCompiler

    raw = onnx.load(str(model_path))
    before_n = len(raw.graph.node)
    opt = NeuronCompiler.micro_resimplify(raw, rule_ids=rules)
    after_n = len(opt.graph.node)
    saved_msg = ""
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(opt, str(out_p))
        saved_msg = f" -> saved to {out_p}"
    return f"Micro-resimplify complete: {before_n} -> {after_n} top-level nodes (functions={len(opt.functions)}){saved_msg}"


def record_harness_telemetry(command: str, model_path: str, response_text: str) -> dict[str, Any]:
    """Compute byte/token footprint and optionally append telemetry JSONL when NEURON_TELEMETRY_PATH is set."""
    import datetime
    import os

    out_bytes = len(response_text.encode("utf-8"))
    rec = {
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "command": command,
        "model_path": str(model_path),
        "bytes": out_bytes,
        "est_tokens": max(1, out_bytes // 4),
    }
    tel_env = os.environ.get("NEURON_TELEMETRY_PATH", "").strip()
    if tel_env:
        tp = Path(tel_env)
        tp.parent.mkdir(parents=True, exist_ok=True)
        with tp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Progressive ONNX-to-PyTorch Harness CLI.")
    parser.add_argument("--telemetry", action="store_true", help="Print byte/token budget footer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ov = sub.add_parser("overview")
    p_ov.add_argument("model_path")
    p_ov.add_argument("--threshold", type=float, default=0.70)
    p_ov.add_argument("--max-nodes", type=int, default=120)
    p_ov.add_argument("--with-diffs", action="store_true")
    p_ov.add_argument("--expand-subgraphs", action="store_true")

    p_top = sub.add_parser("inspect-top")
    p_top.add_argument("model_path")
    p_top.add_argument("--range", dest="node_range", default=None, help="Node slice start:end")
    p_top.add_argument("--stage", type=int, default=None, help="Page index (150 nodes per page)")
    p_top.add_argument("--expand-subgraphs", action="store_true")

    p_fn = sub.add_parser("inspect-func")
    p_fn.add_argument("model_path")
    p_fn.add_argument("function_name")
    p_fn.add_argument("--diff-against", default=None)
    p_fn.add_argument("--format", choices=["ir", "mermaid", "both"], default="ir")

    p_df = sub.add_parser("diff-funcs")
    p_df.add_argument("model_path")
    p_df.add_argument("func_a")
    p_df.add_argument("func_b")

    p_win = sub.add_parser("window")
    p_win.add_argument("model_path")
    p_win.add_argument("center")
    p_win.add_argument("--hops", type=int, default=2)

    p_cut = sub.add_parser("cut")
    p_cut.add_argument("model_path")
    p_cut.add_argument("--start", nargs="+", default=None)
    p_cut.add_argument("--end", nargs="+", default=None)
    p_cut.add_argument("--func", default=None)
    p_cut.add_argument("--call-node", default=None)
    p_cut.add_argument("--save", default=None)

    p_q = sub.add_parser("quant-summary")
    p_q.add_argument("model_path")
    p_q.add_argument("--format", choices=["table", "json"], default="table")

    sub.add_parser("discover-motifs").add_argument("model_path")

    p_tr = sub.add_parser("trace")
    p_tr.add_argument("model_path")
    p_tr.add_argument("target")
    p_tr.add_argument("--mode", choices=["tensor", "node", "op"], default="tensor")
    p_tr.add_argument("--depth", type=int, default=2)

    sub.add_parser("profile").add_argument("model_path")

    p_simp = sub.add_parser("simplify")
    p_simp.add_argument("model_path")
    p_simp.add_argument("--output", default=None)

    p_bind = sub.add_parser("fn-bindings")
    p_bind.add_argument("model_path")
    p_bind.add_argument("target")

    p_cl = sub.add_parser("inspect-clusters")
    p_cl.add_argument("model_path")
    p_cl.add_argument("--threshold", type=float, default=0.70)

    p_sc = sub.add_parser("scaffold")
    p_sc.add_argument("model_path")
    p_sc.add_argument("--output", default=None)
    p_sc.add_argument("--split", action="store_true", help="Emit 3 decoupled files (<stem>.py, <stem>_onnx_loader.py, test_<stem>_parity.py)")
    p_sc.add_argument("--model-name", default=None)

    p_ps = sub.add_parser("probe-shapes")
    p_ps.add_argument("model_path")
    p_ps.add_argument("--shapes", default=None, help="JSON dict of input_name -> shape list")
    p_ps.add_argument("--max-edges", type=int, default=80)

    p_bi = sub.add_parser("bisect")
    p_bi.add_argument("model_path")
    p_bi.add_argument("py_file")
    p_bi.add_argument("--builder", required=True, help="Expression in py_file returning nn.Module")
    p_bi.add_argument("--map", required=True, help="JSON mapping {onnx_edge: submodule_name}")
    p_bi.add_argument("--shapes", default=None)

    p_ee = sub.add_parser("eval-edge")
    p_ee.add_argument("model_path")
    p_ee.add_argument("edge_name")
    p_ee.add_argument("--shapes", default=None)

    p_dp = sub.add_parser("diff-onnx-vs-pt")
    p_dp.add_argument("model_path")
    p_dp.add_argument("py_file")
    p_dp.add_argument("--edge", required=True)
    p_dp.add_argument("--expr", required=True)
    p_dp.add_argument("--shapes", default=None)

    p_mr = sub.add_parser("micro-resimplify")
    p_mr.add_argument("model_path")
    p_mr.add_argument("--rules", default=None, help="Comma-separated rule IDs")
    p_mr.add_argument("--output", default=None)

    args = parser.parse_args()
    out_text = ""
    if args.cmd == "overview":
        out_text = build_overview_report(
            args.model_path,
            threshold=args.threshold,
            max_nodes=args.max_nodes,
            with_diffs=args.with_diffs,
            expand_subgraphs=args.expand_subgraphs,
        )
    elif args.cmd == "inspect-top":
        start, end = 0, None
        if args.node_range and ":" in args.node_range:
            s_s, e_s = args.node_range.split(":", 1)
            start = int(s_s) if s_s else 0
            end = int(e_s) if e_s else None
        out_text = build_top_level_ir(
            args.model_path,
            start=start,
            end=end,
            stage=args.stage,
            expand_subgraphs=args.expand_subgraphs,
        )
    elif args.cmd == "inspect-func":
        out_text = build_function_inspection(
            args.model_path,
            args.function_name,
            diff_against=args.diff_against,
            fmt=args.format,
        )
    elif args.cmd == "diff-funcs":
        out_text = diff_functions(args.model_path, args.func_a, args.func_b).unified_diff
    elif args.cmd == "window":
        out_text = node_window_to_mermaid(args.model_path, args.center, hops=args.hops)
    elif args.cmd == "cut":
        out_text = json.dumps(
            cut_slice_summary(
                args.model_path,
                start_edges=args.start,
                end_edges=args.end,
                function_name=args.func,
                call_node=args.call_node,
                save_path=args.save,
            ),
            indent=2,
        )
    elif args.cmd == "quant-summary":
        out_text = (
            format_quant_table(args.model_path)
            if args.format == "table"
            else json.dumps(summarize_quantized_ops(args.model_path), indent=2)
        )
    elif args.cmd == "discover-motifs":
        out_text = discover_motifs_report(args.model_path)
    elif args.cmd == "trace":
        out_text = trace_graph_report(args.model_path, args.target, mode=args.mode, depth=args.depth)
    elif args.cmd == "profile":
        out_text = profile_summary_report(args.model_path)
    elif args.cmd == "simplify":
        out_text = simplify_model_report(args.model_path, args.output)
    elif args.cmd == "fn-bindings":
        out_text = inspect_function_bindings_report(args.model_path, args.target)
    elif args.cmd == "inspect-clusters":
        out_text = inspect_clusters_report(args.model_path, threshold=args.threshold)
    elif args.cmd == "scaffold":
        out_text = scaffold_pytorch_report(args.model_path, args.output, split=args.split, model_name=args.model_name)
    elif args.cmd == "probe-shapes":
        overrides = json.loads(args.shapes) if args.shapes else None
        out_text = probe_shapes_report(args.model_path, shape_overrides=overrides, max_edges=args.max_edges)
    elif args.cmd == "bisect":
        overrides = json.loads(args.shapes) if args.shapes else None
        out_text = bisect_cli_report(args.model_path, args.py_file, args.builder, args.map, shape_overrides=overrides)
    elif args.cmd == "eval-edge":
        overrides = json.loads(args.shapes) if args.shapes else None
        out_text = eval_edge_report(args.model_path, args.edge_name, shape_overrides=overrides)
    elif args.cmd == "diff-onnx-vs-pt":
        overrides = json.loads(args.shapes) if args.shapes else None
        out_text = diff_onnx_vs_pt_report(args.model_path, args.py_file, edge_name=args.edge, expr=args.expr, shape_overrides=overrides)
    elif args.cmd == "micro-resimplify":
        r_list = [r.strip() for r in args.rules.split(",") if r.strip()] if args.rules else None
        out_text = micro_resimplify_report(args.model_path, rules=r_list, output_path=args.output)

    tel = record_harness_telemetry(args.cmd, getattr(args, "model_path", ""), out_text)
    print(out_text)
    if args.telemetry:
        print(f"\n[telemetry] bytes={tel['bytes']} est_tokens={tel['est_tokens']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
