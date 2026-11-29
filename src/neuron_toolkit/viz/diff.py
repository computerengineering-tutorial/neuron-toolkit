"""Git-diff style structural graph and FunctionProto comparison."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from neuron_toolkit.viz.mermaid import _resolve_model_proto, format_onnx_attributes
from neuron_toolkit.viz.similarity import (
    _canonical_nodes_for_ml,
    _tfidf_cosine_matrix,
    extract_wl_tokens,
)

if TYPE_CHECKING:
    import onnx

    from neuron_toolkit.graph import NeuronGraph


@dataclass
class GraphDiffResult:
    """Structured git-style diff between two ONNX FunctionProtos or graphs."""

    name_a: str
    name_b: str
    similarity: float
    node_count_a: int
    node_count_b: int
    input_count_a: int
    input_count_b: int
    output_count_a: int
    output_count_b: int
    added_ops: list[str] = field(default_factory=list)
    removed_ops: list[str] = field(default_factory=list)
    modified_nodes: list[str] = field(default_factory=list)
    unified_diff: str = ""


def _canonical_node_lines(
    nodes: list[object],
    input_names: list[str],
    output_names: list[str],
) -> list[str]:
    """Serialize nodes into deterministic canonical strings with normalized edge IDs."""
    ordered = _canonical_nodes_for_ml(nodes)
    internal_outs = {
        out for n in ordered for out in getattr(n, "output", []) if out
    }
    wire_map: dict[str, str] = {}

    for idx, inp in enumerate(input_names):
        if inp and inp not in wire_map:
            wire_map[inp] = f"in_{idx}"
    ext_counter = len(wire_map)
    for n in ordered:
        for inp in getattr(n, "input", []):
            if inp and inp not in internal_outs and inp not in wire_map:
                wire_map[inp] = f"in_{ext_counter}"
                ext_counter += 1

    out_set = set(output_names)
    t_counter = 0
    for n in ordered:
        for out in getattr(n, "output", []):
            if out and out not in wire_map:
                if out in out_set:
                    wire_map[out] = f"out_{output_names.index(out)}"
                else:
                    wire_map[out] = f"t_{t_counter}"
                    t_counter += 1

    lines: list[str] = []
    for idx, n in enumerate(ordered):
        domain = getattr(n, "domain", "") or ""
        op_type = getattr(n, "op_type", "Unknown")
        op_tag = f"{domain}::{op_type}" if domain else op_type
        in_wires = [wire_map.get(i, i or "_") for i in getattr(n, "input", [])]
        # Preserve middle wiring summaries on large nodes so call-site diffs stay visible
        if len(in_wires) > 8:
            mid_hash = f"mid={len(in_wires) - 6}:{','.join(in_wires[3:-3][:3])}"
            in_str = f"{', '.join(in_wires[:3])}, [{mid_hash}], {', '.join(in_wires[-3:])}"
        else:
            in_str = ", ".join(in_wires)
        out_wires = [wire_map.get(o, o or "_") for o in getattr(n, "output", [])]
        out_str = ", ".join(out_wires)
        attrs = format_onnx_attributes(n, max_attrs=5, max_val_len=28)
        attr_part = f" {{{', '.join(attrs)}}}" if attrs else ""
        lines.append(f"[{idx}] {op_tag}({in_str}) -> ({out_str}){attr_part}")
    return lines


def _compute_pair_diff(
    name_a: str,
    nodes_a: list[object],
    inputs_a: list[str],
    outputs_a: list[str],
    name_b: str,
    nodes_b: list[object],
    inputs_b: list[str],
    outputs_b: list[str],
    *,
    context_lines: int = 3,
) -> GraphDiffResult:
    """Build git-diff output and similarity score for two canonicalized node lists."""
    lines_a = _canonical_node_lines(nodes_a, inputs_a, outputs_a)
    lines_b = _canonical_node_lines(nodes_b, inputs_b, outputs_b)

    bag_a, seq_a = extract_wl_tokens(nodes_a)
    bag_b, seq_b = extract_wl_tokens(nodes_b)
    wl_cos = float(_tfidf_cosine_matrix([bag_a, bag_b])[0, 1])
    seq_ratio = difflib.SequenceMatcher(None, seq_a, seq_b).ratio()
    in_sim = min(len(inputs_a), len(inputs_b)) / max(1, len(inputs_a), len(inputs_b))
    out_sim = min(len(outputs_a), len(outputs_b)) / max(1, len(outputs_a), len(outputs_b))
    similarity = round(0.45 * wl_cos + 0.40 * seq_ratio + 0.15 * (0.7 * in_sim + 0.3 * out_sim), 4)

    diff_iter = list(
        difflib.unified_diff(
            lines_a,
            lines_b,
            fromfile=f"a/{name_a}",
            tofile=f"b/{name_b}",
            n=context_lines,
            lineterm="",
        )
    )

    added_ops: list[str] = []
    removed_ops: list[str] = []
    modified_nodes: list[str] = []

    matcher = difflib.SequenceMatcher(None, lines_a, lines_b)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            span = min(i2 - i1, j2 - j1)
            modified_nodes.extend(
                f"~ {lines_a[i1 + k]}  ==>  {lines_b[j1 + k]}" for k in range(span)
            )
            removed_ops.extend(lines_a[i1 + span : i2])
            added_ops.extend(lines_b[j1 + span : j2])
        elif tag == "delete":
            removed_ops.extend(lines_a[i1:i2])
        elif tag == "insert":
            added_ops.extend(lines_b[j1:j2])

    header = (
        f"@@ similarity={similarity * 100:.1f}% | "
        f"nodes: {len(nodes_a)} -> {len(nodes_b)} | "
        f"inputs: {len(inputs_a)} -> {len(inputs_b)} | "
        f"outputs: {len(outputs_a)} -> {len(outputs_b)} @@"
    )
    if diff_iter:
        # Inject rich summary header right after +++ line
        formatted_lines = [diff_iter[0], diff_iter[1], header, *diff_iter[2:]]
        if modified_nodes:
            formatted_lines.append("# Aligned node modifications:")
            formatted_lines.extend(f"#   {m}" for m in modified_nodes)
        unified_diff = "\n".join(formatted_lines)
    else:
        unified_diff = f"--- a/{name_a}\n+++ b/{name_b}\n{header}\n(identical canonical structure)"

    return GraphDiffResult(
        name_a=name_a,
        name_b=name_b,
        similarity=similarity,
        node_count_a=len(nodes_a),
        node_count_b=len(nodes_b),
        input_count_a=len(inputs_a),
        input_count_b=len(inputs_b),
        output_count_a=len(outputs_a),
        output_count_b=len(outputs_b),
        added_ops=added_ops,
        removed_ops=removed_ops,
        modified_nodes=modified_nodes,
        unified_diff=unified_diff,
    )


def diff_functions(
    source: NeuronGraph | onnx.ModelProto | str | Path,
    func_a: str,
    func_b: str,
    *,
    context_lines: int = 3,
) -> GraphDiffResult:
    """Return a git-style structural diff between two FunctionProtos in a model."""
    model = _resolve_model_proto(source)
    if model is None:
        msg = "diff_functions requires an ONNX ModelProto or ONNX-backed NeuronGraph."
        raise ValueError(msg)

    fn_map = {fn.name: fn for fn in model.functions}
    if func_a not in fn_map:
        msg = f"Function '{func_a}' not found. Available: {sorted(fn_map)}"
        raise KeyError(msg)
    if func_b not in fn_map:
        msg = f"Function '{func_b}' not found. Available: {sorted(fn_map)}"
        raise KeyError(msg)

    fa = fn_map[func_a]
    fb = fn_map[func_b]
    return _compute_pair_diff(
        fa.name,
        list(fa.node),
        list(fa.input),
        list(fa.output),
        fb.name,
        list(fb.node),
        list(fb.input),
        list(fb.output),
        context_lines=context_lines,
    )


def diff_graphs(
    graph_a: NeuronGraph | onnx.ModelProto | str | Path,
    graph_b: NeuronGraph | onnx.ModelProto | str | Path,
    *,
    name_a: str = "model_a",
    name_b: str = "model_b",
    ignore_constants: bool = True,
    context_lines: int = 3,
) -> GraphDiffResult:
    """Return a git-style structural diff and similarity between two graphs."""
    ma = _resolve_model_proto(graph_a)
    mb = _resolve_model_proto(graph_b)
    if ma is None or mb is None:
        msg = "diff_graphs requires ONNX ModelProtos, paths, or ONNX-backed NeuronGraphs."
        raise ValueError(msg)

    nodes_a = [n for n in ma.graph.node if not (ignore_constants and n.op_type == "Constant")]
    nodes_b = [n for n in mb.graph.node if not (ignore_constants and n.op_type == "Constant")]
    inits_a = {i.name for i in ma.graph.initializer}
    inits_b = {i.name for i in mb.graph.initializer}
    inputs_a = [i.name for i in ma.graph.input if i.name not in inits_a]
    inputs_b = [i.name for i in mb.graph.input if i.name not in inits_b]
    outputs_a = [o.name for o in ma.graph.output]
    outputs_b = [o.name for o in mb.graph.output]

    return _compute_pair_diff(
        name_a,
        nodes_a,
        inputs_a,
        outputs_a,
        name_b,
        nodes_b,
        inputs_b,
        outputs_b,
        context_lines=context_lines,
    )
