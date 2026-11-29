"""Mermaid visualization, attribute formatting, and progressive function inspection."""

from __future__ import annotations

import collections
import html
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import onnx

    from neuron_toolkit.graph import NeuronGraph


def _sanitize_mermaid_text(text: str) -> str:
    """Escape characters that break Mermaid node/edge labels."""
    escaped = html.escape(str(text), quote=False)
    return escaped.replace('"', "'").replace("\n", " ")


def format_onnx_attributes(
    node: object,
    *,
    max_attrs: int = 6,
    max_val_len: int = 36,
) -> list[str]:
    """Format ONNX or generic node attributes as compact ``key=value`` strings."""
    raw_attrs = getattr(node, "attribute", None)
    if raw_attrs is None:
        return []

    formatted: list[str] = []
    # Support both ONNX AttributeProto sequence and dict-like attributes
    if isinstance(raw_attrs, dict):
        items = sorted(raw_attrs.items(), key=lambda kv: str(kv[0]))
        for key, val in items[:max_attrs]:
            sval = str(val)
            if len(sval) > max_val_len:
                sval = sval[: max_val_len - 3] + "..."
            formatted.append(f"{key}={sval}")
        if len(items) > max_attrs:
            formatted.append(f"+{len(items) - max_attrs} more")
        return formatted

    attrs_sorted = sorted(raw_attrs, key=lambda a: getattr(a, "name", ""))
    for attr in attrs_sorted[:max_attrs]:
        name = getattr(attr, "name", "")
        if not name:
            continue
        val_str = "?"
        try:
            if hasattr(attr, "HasField"):
                if attr.HasField("i"):
                    val_str = str(attr.i)
                elif attr.HasField("f"):
                    val_str = f"{attr.f:.6g}"
                elif attr.HasField("s"):
                    decoded = attr.s.decode("utf-8", errors="replace")
                    val_str = f"'{decoded}'"
                elif attr.HasField("t"):
                    t = attr.t
                    dims = list(getattr(t, "dims", []))
                    dtype = getattr(t, "data_type", "?")
                    val_str = f"tensor(dt={dtype}, shape={dims})"
                elif attr.HasField("g"):
                    val_str = f"graph({getattr(attr.g, 'name', '')})"
                elif getattr(attr, "ints", None):
                    vals = list(attr.ints)
                    val_str = str(vals if len(vals) <= 6 else [*vals[:5], "..."])
                elif getattr(attr, "floats", None):
                    vals = [round(float(x), 4) for x in attr.floats]
                    val_str = str(vals if len(vals) <= 6 else [*vals[:5], "..."])
                elif getattr(attr, "strings", None):
                    vals = [s.decode("utf-8", errors="replace") for s in attr.strings]
                    val_str = str(vals[:4])
                elif getattr(attr, "ref_attr_name", ""):
                    val_str = f"${attr.ref_attr_name}"
        except Exception:
            val_str = "?"

        if len(val_str) > max_val_len:
            val_str = val_str[: max_val_len - 3] + "..."
        formatted.append(f"{name}={val_str}")

    if len(attrs_sorted) > max_attrs:
        formatted.append(f"+{len(attrs_sorted) - max_attrs} more")
    return formatted


def _resolve_model_proto(source: NeuronGraph | onnx.ModelProto | str | Path) -> onnx.ModelProto | None:
    """Extract underlying ONNX ModelProto if available."""
    if isinstance(source, (str, Path)):
        import onnx

        return onnx.load(str(source), load_external_data=False)
    if hasattr(source, "graph") and hasattr(source, "functions"):
        return source  # type: ignore[return-value]
    backend = getattr(source, "_backend", None)
    if backend is not None and hasattr(backend, "model"):
        return backend.model
    return None


def _short_shape_label(shape_info: dict[str, Any], tensor_name: str) -> str:
    """Format shape/dtype summary from shape_info mapping when available."""
    info = shape_info.get(tensor_name)
    if not info:
        return ""
    if isinstance(info, tuple) and len(info) == 2:
        shape_or_rank, dtype = info
        if isinstance(shape_or_rank, (list, tuple)):
            return f"{list(shape_or_rank)} {dtype or ''}".strip()
        if shape_or_rank is not None:
            return f"rank={shape_or_rank} {dtype or ''}".strip()
        if dtype:
            return str(dtype)
    return ""


def _build_function_index(model: onnx.ModelProto | None) -> dict[str, onnx.FunctionProto]:
    """Map FunctionProto name (and domain::name) to FunctionProto."""
    if model is None:
        return {}
    index: dict[str, Any] = {}
    for fn in getattr(model, "functions", []):
        index[fn.name] = fn
        if fn.domain:
            index[f"{fn.domain}::{fn.name}"] = fn
    return index


def _expanded_node_count(
    fn_name: str,
    fn_index: dict[str, Any],
    visited: set[str] | None = None,
) -> int:
    """Recursively count expanded inner nodes for a FunctionProto."""
    fn = fn_index.get(fn_name)
    if fn is None:
        return 0
    seen = set(visited or ())
    if fn.name in seen:
        return len(fn.node)
    seen.add(fn.name)
    total = 0
    for node in fn.node:
        sub_fn = fn_index.get(node.op_type) or fn_index.get(f"{node.domain}::{node.op_type}")
        if sub_fn is not None:
            total += _expanded_node_count(sub_fn.name, fn_index, seen)
        else:
            total += 1
    return total


def inspect_functions_summary(
    source: NeuronGraph | onnx.ModelProto | str | Path,
) -> list[dict[str, Any]]:
    """Return structured inventory and inner node counts for all custom FunctionProtos."""
    model = _resolve_model_proto(source)
    if model is None or not getattr(model, "functions", None):
        return []

    fn_index = _build_function_index(model)
    call_sites: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for node in model.graph.node:
        if node.op_type in fn_index or f"{node.domain}::{node.op_type}" in fn_index:
            call_sites[node.op_type].append(
                {
                    "caller": "<top_level>",
                    "node_name": node.name or "",
                    "inputs": len(node.input),
                    "outputs": list(node.output),
                }
            )
    for fn in model.functions:
        for node in fn.node:
            if node.op_type in fn_index or f"{node.domain}::{node.op_type}" in fn_index:
                call_sites[node.op_type].append(
                    {
                        "caller": fn.name,
                        "node_name": node.name or "",
                        "inputs": len(node.input),
                        "outputs": list(node.output),
                    }
                )

    summaries: list[dict[str, Any]] = []
    for fn in model.functions:
        op_counts = collections.Counter(
            f"{n.domain}::{n.op_type}" if n.domain else n.op_type for n in fn.node
        )
        nested = sorted({n.op_type for n in fn.node if n.op_type in fn_index})
        sites = call_sites.get(fn.name, [])
        top_level_calls = sum(1 for s in sites if s["caller"] == "<top_level>")
        summaries.append(
            {
                "name": fn.name,
                "domain": fn.domain or "ai.onnx",
                "inner_nodes": len(fn.node),
                "expanded_nodes": _expanded_node_count(fn.name, fn_index),
                "call_count": len(sites),
                "top_level_calls": top_level_calls,
                "num_inputs": len(fn.input),
                "num_outputs": len(fn.output),
                "nested_functions": nested,
                "attributes": list(fn.attribute),
                "op_histogram": dict(op_counts.most_common()),
                "call_sites": sites,
            }
        )
    return summaries


def to_mermaid(
    graph: NeuronGraph,
    max_nodes: int = 150,
    *,
    include_attrs: bool = True,
    include_shapes: bool = False,
    include_edge_labels: bool = False,
    collapse_constants: bool = False,
    mark_functions: bool = True,
) -> str:
    """Generate a Mermaid flowchart diagram from a NeuronGraph with optional attributes and function markers."""
    lines = ["flowchart TD"]
    model = _resolve_model_proto(graph)
    fn_index = _build_function_index(model)
    shape_info = getattr(graph, "shape_info", {}) or {}
    tensor_map = getattr(graph, "tensor_map", {}) or {}

    for idx, inp in enumerate(graph.inputs):
        safe_inp = _sanitize_mermaid_text(str(inp))
        shape_str = _short_shape_label(shape_info, str(inp)) if include_shapes else ""
        label = f"Input: {safe_inp}" + (f" [{shape_str}]" if shape_str else "")
        lines.append(f'    in_{idx}(["{label}"])')

    raw_nodes = list(graph.nodes)
    if collapse_constants:
        raw_nodes = [n for n in raw_nodes if getattr(n, "op_type", "") != "Constant"]

    nodes_to_render = raw_nodes[:max_nodes]
    producer_map: dict[str, str] = {}
    custom_node_ids: list[str] = []

    for i, node in enumerate(nodes_to_render):
        node_id = f"node_{i}"
        op_type = getattr(node, "op_type", "Unknown")
        domain = getattr(node, "domain", "") or ""
        name = getattr(node, "name", "") or f"node_{i}"
        is_custom_fn = op_type in fn_index or f"{domain}::{op_type}" in fn_index

        parts = [f"{domain}::{op_type}" if domain else op_type]
        if is_custom_fn:
            fn_obj = fn_index.get(op_type) or fn_index.get(f"{domain}::{op_type}")
            inner_cnt = len(fn_obj.node) if fn_obj is not None else 0
            parts[0] = f"{parts[0]} (fn:{inner_cnt} inner)"
            custom_node_ids.append(node_id)
        if name:
            parts.append(f"({_sanitize_mermaid_text(name)})")

        if include_attrs:
            attr_strs = format_onnx_attributes(node)
            if attr_strs:
                parts.append(f"[{_sanitize_mermaid_text(', '.join(attr_strs))}]")

        if include_shapes:
            outs = [o for o in getattr(node, "output", []) if o]
            out_shapes = [_short_shape_label(shape_info, o) for o in outs]
            out_shapes = [s for s in out_shapes if s]
            if out_shapes:
                parts.append(f"out:{_sanitize_mermaid_text(', '.join(out_shapes[:2]))}")

        if collapse_constants:
            const_inps = [x for x in getattr(node, "input", []) if x in tensor_map]
            if const_inps:
                parts.append(f"weights={len(const_inps)}")

        label = "\\n".join(parts)
        if mark_functions and is_custom_fn:
            lines.append(f'    {node_id}[["{label}"]]')
        else:
            lines.append(f'    {node_id}["{label}"]')

        for out in getattr(node, "output", []):
            if out:
                producer_map[out] = node_id

    for idx, inp in enumerate(graph.inputs):
        for i, node in enumerate(nodes_to_render):
            if inp in getattr(node, "input", []):
                if include_edge_labels:
                    safe_e = _sanitize_mermaid_text(str(inp))
                    lines.append(f'    in_{idx} -->|"{safe_e}"| node_{i}')
                else:
                    lines.append(f"    in_{idx} --> node_{i}")

    for i, node in enumerate(nodes_to_render):
        node_id = f"node_{i}"
        for inp in getattr(node, "input", []):
            if inp in producer_map and producer_map[inp] != node_id:
                if include_edge_labels:
                    safe_e = _sanitize_mermaid_text(str(inp))
                    lines.append(f'    {producer_map[inp]} -->|"{safe_e}"| {node_id}')
                else:
                    lines.append(f"    {producer_map[inp]} --> {node_id}")

    for idx, out in enumerate(graph.outputs):
        safe_out = _sanitize_mermaid_text(str(out))
        out_id = f"out_{idx}"
        shape_str = _short_shape_label(shape_info, str(out)) if include_shapes else ""
        label = f"Output: {safe_out}" + (f" [{shape_str}]" if shape_str else "")
        lines.append(f'    {out_id}(["{label}"])')
        if out in producer_map:
            if include_edge_labels:
                lines.append(f'    {producer_map[out]} -->|"{safe_out}"| {out_id}')
            else:
                lines.append(f"    {producer_map[out]} --> {out_id}")

    if len(raw_nodes) > max_nodes:
        lines.append(f'    trunc["... (+{len(raw_nodes) - max_nodes} more nodes)"]')

    if mark_functions and custom_node_ids:
        lines.append("    classDef customFunc fill:#fef3c7,stroke:#d97706,stroke-width:2px;")
        lines.append(f"    class {','.join(custom_node_ids)} customFunc;")

    return "\n".join(lines)


def function_to_mermaid(
    source: NeuronGraph | onnx.ModelProto | str | Path,
    function_name: str,
    *,
    include_attrs: bool = True,
    include_edge_labels: bool = True,
    max_nodes: int = 200,
) -> str:
    """Export a single custom ONNX FunctionProto body as a Mermaid flowchart."""
    model = _resolve_model_proto(source)
    if model is None:
        msg = "function_to_mermaid requires an ONNX ModelProto or ONNX-backed NeuronGraph."
        raise ValueError(msg)

    fn_index = _build_function_index(model)
    fn = fn_index.get(function_name)
    if fn is None:
        available = sorted({f.name for f in model.functions})
        msg = f"Function '{function_name}' not found. Available: {available}"
        raise KeyError(msg)

    lines = [
        "flowchart TD",
        f'    %% FunctionProto: {fn.domain or "ai.onnx"}::{fn.name} ({len(fn.node)} inner nodes, {len(fn.input)} inputs, {len(fn.output)} outputs)',
    ]

    # Render function input ports cleanly (group large weight/param tail if >12 inputs, unless wired directly)
    in_id_map: dict[str, str] = {}
    for idx, inp in enumerate(fn.input):
        in_id = f"fin_{idx}"
        in_id_map[inp] = in_id
        lines.append(f'    {in_id}(["in[{idx}]: {_sanitize_mermaid_text(inp)}"])')

    nodes_to_render = list(fn.node)[:max_nodes]
    producer_map: dict[str, str] = {}
    custom_node_ids: list[str] = []

    for i, node in enumerate(nodes_to_render):
        node_id = f"fnode_{i}"
        op_type = node.op_type
        domain = node.domain or ""
        is_nested = op_type in fn_index or f"{domain}::{op_type}" in fn_index
        header = f"{domain}::{op_type}" if domain else op_type
        if is_nested:
            sub_fn = fn_index.get(op_type) or fn_index.get(f"{domain}::{op_type}")
            inner_cnt = len(sub_fn.node) if sub_fn is not None else 0
            header = f"{header} (fn:{inner_cnt} inner)"
            custom_node_ids.append(node_id)

        parts = [f"[{i}] {header}"]
        if node.name:
            parts.append(f"({_sanitize_mermaid_text(node.name)})")
        if include_attrs:
            attr_strs = format_onnx_attributes(node)
            if attr_strs:
                parts.append(f"[{_sanitize_mermaid_text(', '.join(attr_strs))}]")

        label = "\\n".join(parts)
        if is_nested:
            lines.append(f'    {node_id}[["{label}"]]')
        else:
            lines.append(f'    {node_id}["{label}"]')

        for out in node.output:
            if out:
                producer_map[out] = node_id

    for i, node in enumerate(nodes_to_render):
        node_id = f"fnode_{i}"
        for inp in node.input:
            if not inp:
                continue
            src = producer_map.get(inp) or in_id_map.get(inp)
            if src and src != node_id:
                if include_edge_labels:
                    safe_e = _sanitize_mermaid_text(inp)
                    lines.append(f'    {src} -->|"{safe_e}"| {node_id}')
                else:
                    lines.append(f"    {src} --> {node_id}")

    for idx, out in enumerate(fn.output):
        out_id = f"fout_{idx}"
        safe_out = _sanitize_mermaid_text(out)
        lines.append(f'    {out_id}(["out[{idx}]: {safe_out}"])')
        if out in producer_map:
            if include_edge_labels:
                lines.append(f'    {producer_map[out]} -->|"{safe_out}"| {out_id}')
            else:
                lines.append(f"    {producer_map[out]} --> {out_id}")

    if len(fn.node) > max_nodes:
        lines.append(f'    trunc["... (+{len(fn.node) - max_nodes} more nodes)"]')

    if custom_node_ids:
        lines.append("    classDef customFunc fill:#fef3c7,stroke:#d97706,stroke-width:2px;")
        lines.append(f"    class {','.join(custom_node_ids)} customFunc;")

    return "\n".join(lines)


def node_window_to_mermaid(
    source: NeuronGraph | onnx.ModelProto | str | Path,
    center: str,
    hops: int = 2,
    *,
    include_attrs: bool = True,
    include_edge_labels: bool = True,
    include_constants: bool = False,
) -> str:
    """Export a k-hop neighborhood around a node name or tensor edge name as Mermaid."""
    model = _resolve_model_proto(source)
    if model is None:
        msg = "node_window_to_mermaid requires an ONNX ModelProto or ONNX-backed NeuronGraph."
        raise ValueError(msg)

    nodes = list(model.graph.node)
    inits = {init.name for init in model.graph.initializer}
    fn_index = _build_function_index(model)

    producer: dict[str, int] = {}
    consumers: dict[str, list[int]] = collections.defaultdict(list)
    seed_indices: set[int] = set()

    for idx, n in enumerate(nodes):
        if center in (n.name, n.op_type):
            seed_indices.add(idx)
        for out in n.output:
            if out:
                producer[out] = idx
                if out == center:
                    seed_indices.add(idx)
        for inp in n.input:
            if inp:
                consumers[inp].append(idx)
                if inp == center:
                    seed_indices.add(idx)

    if not seed_indices:
        msg = f"Center node or edge '{center}' not found in graph."
        raise KeyError(msg)

    visited = set(seed_indices)
    frontier = set(seed_indices)
    for _ in range(max(0, hops)):
        nxt: set[int] = set()
        for idx in frontier:
            n = nodes[idx]
            if not include_constants and n.op_type == "Constant":
                continue
            for inp in n.input:
                if inp in producer:
                    p = producer[inp]
                    if p not in visited:
                        nxt.add(p)
            for out in n.output:
                for c in consumers.get(out, []):
                    if c not in visited:
                        nxt.add(c)
        visited.update(nxt)
        frontier = nxt

    ordered = [i for i in range(len(nodes)) if i in visited]
    if not include_constants:
        ordered = [i for i in ordered if nodes[i].op_type != "Constant" or i in seed_indices]

    lines = ["flowchart TD", f"    %% Window around '{_sanitize_mermaid_text(center)}' (hops={hops}, nodes={len(ordered)})"]
    id_map = {idx: f"w_{idx}" for idx in ordered}
    ext_inputs: dict[str, str] = {}
    ext_idx = 0

    for idx in ordered:
        n = nodes[idx]
        nid = id_map[idx]
        domain = n.domain or ""
        is_fn = n.op_type in fn_index or f"{domain}::{n.op_type}" in fn_index
        header = f"{domain}::{n.op_type}" if domain else n.op_type
        if is_fn:
            sub_fn = fn_index.get(n.op_type) or fn_index.get(f"{domain}::{n.op_type}")
            header = f"{header} (fn:{len(sub_fn.node) if sub_fn else 0} inner)"
        parts = [f"[{idx}] {header}"]
        if n.name:
            parts.append(f"({_sanitize_mermaid_text(n.name)})")
        if include_attrs:
            attrs = format_onnx_attributes(n)
            if attrs:
                parts.append(f"[{_sanitize_mermaid_text(', '.join(attrs))}]")
        label = "\\n".join(parts)
        if is_fn:
            lines.append(f'    {nid}[["{label}"]]')
        else:
            lines.append(f'    {nid}["{label}"]')

    for idx in ordered:
        n = nodes[idx]
        nid = id_map[idx]
        for inp in n.input:
            if not inp or inp in inits:
                continue
            p_idx = producer.get(inp)
            if p_idx is not None and p_idx in id_map:
                src = id_map[p_idx]
            else:
                if inp not in ext_inputs:
                    eid = f"ext_{ext_idx}"
                    ext_idx += 1
                    ext_inputs[inp] = eid
                    lines.append(f'    {eid}(["ext: {_sanitize_mermaid_text(inp)}"])')
                src = ext_inputs[inp]
            if include_edge_labels:
                lines.append(f'    {src} -->|"{_sanitize_mermaid_text(inp)}"| {nid}')
            else:
                lines.append(f"    {src} --> {nid}")

    return "\n".join(lines)
