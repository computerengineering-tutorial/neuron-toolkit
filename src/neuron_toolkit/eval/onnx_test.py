"""Decorator-driven ONNX subgraph cutting, weight loading, and PyTorch cross-verification."""
# ruff: noqa: PT028

from __future__ import annotations

import collections
import functools
import hashlib
import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph

log = logging.getLogger("neuron_toolkit.eval.onnx_test")


@dataclass
class OnnxCaseOutputMetric:
    """Numerical comparison metrics for one output tensor in a testcase."""

    name: str
    onnx_shape: tuple[int, ...]
    pytorch_shape: tuple[int, ...]
    shape_match: bool
    max_abs_diff: float
    mae: float
    mse: float
    cosine_similarity: float
    all_close: bool
    passed: bool


@dataclass
class OnnxTestCaseResult:
    """Result for a single testcase in an @test_from_onnx suite."""

    case_name: str
    passed: bool
    outputs: dict[str, OnnxCaseOutputMetric] = field(default_factory=dict)
    error: str | None = None


@dataclass
class OnnxTestSuiteReport:
    """Aggregated verification report across all testcases for a cut ONNX subgraph."""

    target_name: str
    cut_onnx_path: str | None
    all_passed: bool
    weight_load_report: dict[str, list[str]] = field(default_factory=dict)
    cases: list[OnnxTestCaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Alias for ``all_passed``."""
        return self.all_passed

    def summary(self) -> str:
        """Format a compact human- and agent-readable verification summary."""
        lines = [
            f"=== @test_from_onnx: {self.target_name} ===",
            f"Cut ONNX: {self.cut_onnx_path or '<in-memory>'}",
            f"Status:   {'PASSED' if self.all_passed else 'FAILED'} ({sum(1 for c in self.cases if c.passed)}/{len(self.cases)} cases)",
        ]
        if self.weight_load_report:
            loaded = len(self.weight_load_report.get("loaded", []))
            missing = len(self.weight_load_report.get("missing", []))
            lines.append(f"Weights:  loaded={loaded}, unmapped_module_params={missing}")
        for case in self.cases:
            status = "PASS" if case.passed else "FAIL"
            lines.append(f"  [{status}] {case.case_name}")
            if case.error:
                lines.append(f"         error: {case.error}")
            for out_name, m in case.outputs.items():
                lines.append(
                    f"         {out_name}: shape_match={m.shape_match} "
                    f"cos={m.cosine_similarity:.6f} max_diff={m.max_abs_diff:.3e} "
                    f"mse={m.mse:.3e} close={m.all_close}"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "target_name": self.target_name,
            "cut_onnx_path": self.cut_onnx_path,
            "all_passed": self.all_passed,
            "weight_load_report": self.weight_load_report,
            "cases": [
                {
                    "case_name": c.case_name,
                    "passed": c.passed,
                    "error": c.error,
                    "outputs": {
                        k: {
                            "onnx_shape": list(v.onnx_shape),
                            "pytorch_shape": list(v.pytorch_shape),
                            "shape_match": v.shape_match,
                            "max_abs_diff": v.max_abs_diff,
                            "mae": v.mae,
                            "mse": v.mse,
                            "cosine_similarity": v.cosine_similarity,
                            "all_close": v.all_close,
                            "passed": v.passed,
                        }
                        for k, v in c.outputs.items()
                    },
                }
                for c in self.cases
            ],
        }


def _load_model_proto(model: str | Path | onnx.ModelProto | NeuronGraph) -> onnx.ModelProto:
    """Resolve path, ModelProto, or NeuronGraph into a fresh ONNX ModelProto."""
    if isinstance(model, (str, Path)):
        return onnx.load(str(model))
    if isinstance(model, onnx.ModelProto):
        from neuron_toolkit.compiler.base import clone_model_preserving_external

        return clone_model_preserving_external(model)
    if hasattr(model, "_backend") and hasattr(model._backend, "model"):
        from neuron_toolkit.compiler.base import clone_model_preserving_external

        return clone_model_preserving_external(model._backend.model)
    msg = f"Unsupported model source for ONNX cutting: {type(model)}"
    raise TypeError(msg)


def _prune_unused_functions_in_place(model: onnx.ModelProto) -> None:
    """Keep only FunctionProtos reachable from graph.node."""
    fn_map = {fn.name: fn for fn in model.functions}
    used: set[str] = set()
    queue = collections.deque(n.op_type for n in model.graph.node if n.op_type in fn_map)
    while queue:
        fname = queue.popleft()
        if fname in used:
            continue
        used.add(fname)
        for n in fn_map[fname].node:
            if n.op_type in fn_map and n.op_type not in used:
                queue.append(n.op_type)
    kept = [fn for fn in model.functions if fn.name in used]
    del model.functions[:]
    model.functions.extend(kept)


def _extract_constant_array(node: onnx.NodeProto) -> np.ndarray | None:
    """Decode an ONNX Constant node supporting value, value_int*, and value_float*."""
    for attr in node.attribute:
        if attr.name == "value":
            return numpy_helper.to_array(attr.t)
        if attr.name == "value_int":
            return np.array(attr.i, dtype=np.int64)
        if attr.name == "value_ints":
            return np.array(list(attr.ints), dtype=np.int64)
        if attr.name == "value_float":
            return np.array(attr.f, dtype=np.float32)
        if attr.name == "value_floats":
            return np.array(list(attr.floats), dtype=np.float32)
    return None


def _bind_ref_attrs(
    node: onnx.NodeProto,
    call_attrs: Mapping[str, onnx.AttributeProto],
    fn_defaults: Mapping[str, onnx.AttributeProto],
) -> None:
    """Resolve ``ref_attr_name`` attributes on a copied FunctionProto node into concrete attributes."""
    if not any(getattr(a, "ref_attr_name", "") for a in node.attribute):
        return
    bound_attrs: list[onnx.AttributeProto] = []
    for attr in node.attribute:
        ref = getattr(attr, "ref_attr_name", "")
        if not ref:
            bound_attrs.append(attr)
            continue
        src = call_attrs.get(ref) or fn_defaults.get(ref)
        if src is not None:
            new_attr = onnx.AttributeProto()
            new_attr.CopyFrom(src)
            new_attr.name = attr.name
            new_attr.ClearField("ref_attr_name")
            bound_attrs.append(new_attr)
        else:
            bound_attrs.append(attr)
    del node.attribute[:]
    node.attribute.extend(bound_attrs)


def _trace_nested_call_actuals(
    model: onnx.ModelProto,
    function_name: str,
    call_node: str | None,
) -> tuple[onnx.NodeProto | None, list[str] | None, dict[str, np.ndarray]]:
    """Find call node and resolve formal-to-actual inputs + inline parent constants across nesting."""
    fn_map = {fn.name: fn for fn in model.functions}

    # Check top-level first
    for n in model.graph.node:
        if n.op_type == function_name and (call_node is None or n.name == call_node):
            return n, list(n.input), {}

    # Recursive DFS through parent FunctionProtos
    def _dfs(
        cur_fn: onnx.FunctionProto,
        cur_map: dict[str, str],
        cur_consts: dict[str, np.ndarray],
        depth: int,
    ) -> tuple[onnx.NodeProto | None, list[str] | None, dict[str, np.ndarray]]:
        if depth > 6:
            return None, None, {}
        local_consts = dict(cur_consts)
        for cn in cur_fn.node:
            if cn.op_type == "Constant" and cn.output:
                arr = _extract_constant_array(cn)
                if arr is not None:
                    local_consts[cn.output[0]] = arr

        for inner_n in cur_fn.node:
            if inner_n.op_type == function_name and (call_node is None or inner_n.name == call_node):
                actuals = [cur_map.get(inp, inp) if inp in cur_map or inp in local_consts else "" for inp in inner_n.input]
                return inner_n, actuals, local_consts
            if inner_n.op_type in fn_map:
                sub_fn = fn_map[inner_n.op_type]
                sub_map: dict[str, str] = {}
                for f_in, arg in zip(sub_fn.input, inner_n.input, strict=False):
                    if arg in cur_map:
                        sub_map[f_in] = cur_map[arg]
                    elif arg in local_consts:
                        sub_map[f_in] = arg
                found_node, found_actuals, found_consts = _dfs(sub_fn, sub_map, local_consts, depth + 1)
                if found_node is not None:
                    return found_node, found_actuals, found_consts
        return None, None, {}

    for top_n in model.graph.node:
        if top_n.op_type in fn_map:
            top_fn = fn_map[top_n.op_type]
            init_map = dict(zip(top_fn.input, top_n.input, strict=False))
            found_node, found_actuals, found_consts = _dfs(top_fn, init_map, {}, 1)
            if found_node is not None:
                return found_node, found_actuals, found_consts
    return None, None, {}


def _extract_function_as_model(
    model: onnx.ModelProto,
    function_name: str,
    call_node: str | None = None,
) -> tuple[onnx.ModelProto, dict[str, str]]:
    """Extract a FunctionProto into a standalone ModelProto, binding call-site weights and ref_attrs."""
    fn_map = {fn.name: fn for fn in model.functions}
    if function_name not in fn_map:
        msg = f"Function '{function_name}' not found in model. Available: {sorted(fn_map)}"
        raise KeyError(msg)
    fn = fn_map[function_name]

    init_map = {init.name: init for init in model.graph.initializer}
    const_map: dict[str, np.ndarray] = {}
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output:
            arr = _extract_constant_array(n)
            if arr is not None:
                const_map[n.output[0]] = arr

    vi_map: dict[str, onnx.ValueInfoProto] = {}
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        vi_map[vi.name] = vi
    # Enrich vi_map via shape_inference when boundary intermediate dtypes are missing
    try:
        from neuron_toolkit.compiler.base import clone_model_preserving_external

        probe_vi_m = clone_model_preserving_external(model)
        kept_fns = [f for f in probe_vi_m.functions if f.domain != "custom.pytorch"]
        del probe_vi_m.functions[:]
        probe_vi_m.functions.extend(kept_fns)
        inferred_m = onnx.shape_inference.infer_shapes(probe_vi_m)
        for vi in list(inferred_m.graph.value_info) + list(inferred_m.graph.input) + list(inferred_m.graph.output):
            if vi.name not in vi_map or vi_map[vi.name].type.tensor_type.elem_type == TensorProto.UNDEFINED:
                vi_map[vi.name] = vi
    except Exception:  # noqa: S110
        pass

    matched_call_node, bound_actuals, parent_consts = _trace_nested_call_actuals(
        model, function_name, call_node
    )
    if parent_consts:
        const_map = {**const_map, **parent_consts}

    graph_inputs: list[onnx.ValueInfoProto] = []
    graph_initializers: list[onnx.TensorProto] = []
    rename_map: dict[str, str] = {}
    port_to_parent_edge: dict[str, str] = {}
    init_aliases: dict[str, str] = {}

    for idx, f_inp in enumerate(fn.input):
        actual = bound_actuals[idx] if bound_actuals and idx < len(bound_actuals) else ""
        if actual and actual in init_map:
            init_copy = onnx.TensorProto()
            init_copy.CopyFrom(init_map[actual])
            init_copy.name = f_inp
            graph_initializers.append(init_copy)
            init_aliases[f_inp] = actual
        elif actual and actual in const_map:
            graph_initializers.append(numpy_helper.from_array(const_map[actual], name=f_inp))
            init_aliases[f_inp] = actual
        else:
            if actual and actual in vi_map:
                vi = onnx.ValueInfoProto()
                vi.CopyFrom(vi_map[actual])
                vi.name = f_inp
            else:
                vi = helper.make_tensor_value_info(f_inp, TensorProto.UNDEFINED, None)
            graph_inputs.append(vi)
            if actual:
                port_to_parent_edge[f_inp] = actual

    # Seed outputs with UNDEFINED so shape_inference infers true non-float dtypes (INT64/BOOL/etc.)
    graph_outputs = [
        helper.make_tensor_value_info(out, TensorProto.UNDEFINED, None)
        for out in fn.output
    ]

    call_attrs = {a.name: a for a in matched_call_node.attribute} if matched_call_node is not None else {}
    fn_defaults = {a.name: a for a in getattr(fn, "attribute_proto", [])}

    # Instantiate function body directly at top level so ORT executes it cleanly
    nodes = [onnx.NodeProto() for _ in fn.node]
    for dst, src in zip(nodes, fn.node, strict=True):
        dst.CopyFrom(src)
        _bind_ref_attrs(dst, call_attrs, fn_defaults)
        for k, inp in enumerate(dst.input):
            if inp in rename_map:
                dst.input[k] = rename_map[inp]

    new_graph = helper.make_graph(
        nodes,
        name=f"cut_{function_name}",
        inputs=graph_inputs,
        outputs=graph_outputs,
        initializer=graph_initializers,
    )
    extracted = helper.make_model(
        new_graph,
        opset_imports=model.opset_import,
        ir_version=model.ir_version,
        functions=model.functions,
    )
    _prune_unused_functions_in_place(extracted)

    # Infer true input/output dtypes on extracted graph before defaulting remaining UNDEFINED -> FLOAT
    try:
        inferred_ext = onnx.shape_inference.infer_shapes(extracted)
        inf_vi = {
            v.name: v
            for v in list(inferred_ext.graph.input) + list(inferred_ext.graph.output) + list(inferred_ext.graph.value_info)
        }
        for vi in list(extracted.graph.input) + list(extracted.graph.output):
            if vi.type.tensor_type.elem_type == TensorProto.UNDEFINED and vi.name in inf_vi:
                src_v = inf_vi[vi.name]
                if src_v.type.tensor_type.elem_type != TensorProto.UNDEFINED:
                    vi.CopyFrom(src_v)
    except Exception:  # noqa: S110
        pass

    for vi in list(extracted.graph.input) + list(extracted.graph.output):
        if vi.type.tensor_type.elem_type == TensorProto.UNDEFINED:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT

    if init_aliases:
        import json

        alias_meta = extracted.metadata_props.add()
        alias_meta.key = "neuron_init_aliases"
        alias_meta.value = json.dumps(init_aliases)
    return extracted, port_to_parent_edge


def _resolve_edges_list(
    model: onnx.ModelProto,
    points: str | Sequence[str],
    *,
    is_start: bool,
) -> list[str]:
    """Resolve edge names or node names into tensor edge names."""
    items = [points] if isinstance(points, str) else list(points)
    node_by_name = {n.name: n for n in model.graph.node if n.name}
    inits = {init.name for init in model.graph.initializer}
    edges: list[str] = []
    for pt in items:
        if pt in node_by_name:
            node = node_by_name[pt]
            candidates = node.input if is_start else node.output
            for edge in candidates:
                if edge and (not is_start or edge not in inits) and edge not in edges:
                    edges.append(edge)
        elif pt and pt not in inits and pt not in edges:
            edges.append(pt)
    return edges


def cut_onnx_subgraph(
    model: str | Path | onnx.ModelProto | NeuronGraph,
    start_edges: str | Sequence[str] | None = None,
    end_edges: str | Sequence[str] | None = None,
    *,
    function_name: str | None = None,
    call_node: str | None = None,
    save_path: str | Path | None = None,
    save_dir: str | Path | None = ".neuron_cache/cuts",
) -> tuple[onnx.ModelProto, Path | None, dict[str, np.ndarray]]:
    """Cut an ONNX subgraph between start/end edges (or extract a FunctionProto) and save it.

    Returns:
        ``(cut_model, saved_path, extracted_weights)``
    """
    import tempfile

    proto = _load_model_proto(model)
    port_to_parent_edge: dict[str, str] = {}

    if function_name:
        cut_model, port_to_parent_edge = _extract_function_as_model(
            proto, function_name, call_node=call_node
        )
        slug_raw = f"fn_{function_name}_{call_node or 'default'}"
    else:
        if not start_edges or not end_edges:
            msg = "Provide either (start_edges, end_edges) or function_name to cut an ONNX subgraph."
            raise ValueError(msg)
        in_edges = _resolve_edges_list(proto, start_edges, is_start=True)
        out_edges = _resolve_edges_list(proto, end_edges, is_start=False)
        if not in_edges or not out_edges:
            msg = f"Could not resolve valid cut edges from start={start_edges!r}, end={end_edges!r}."
            raise ValueError(msg)

        # Ensure extract_model has ValueInfoProto entries for boundary tensors
        known_vi = {
            vi.name
            for vi in list(proto.graph.input) + list(proto.graph.output) + list(proto.graph.value_info)
        }
        for edge in in_edges + out_edges:
            if edge not in known_vi:
                proto.graph.value_info.append(
                    helper.make_tensor_value_info(edge, TensorProto.FLOAT, None)
                )
                known_vi.add(edge)

        with tempfile.TemporaryDirectory(prefix="neuron_cut_") as td:
            in_p = str(Path(td) / "full.onnx")
            out_p = str(Path(td) / "cut.onnx")
            from neuron_toolkit.compiler.base import is_external_tensor

            use_ext = any(is_external_tensor(i) for i in proto.graph.initializer) or proto.ByteSize() >= 1_800_000_000
            if use_ext:
                onnx.save_model(proto, in_p, save_as_external_data=True, all_tensors_to_one_file=True, location="full.onnx.data")
            else:
                onnx.save(proto, in_p)
            onnx.utils.extract_model(
                input_path=in_p,
                output_path=out_p,
                input_names=in_edges,
                output_names=out_edges,
                check_model=False,
                infer_shapes=False,
            )
            cut_model = onnx.load(out_p)
            # Deterministically preserve user-requested input/output ordering (extract_model uses set ordering)
            in_order = {name: idx for idx, name in enumerate(in_edges)}
            out_order = {name: idx for idx, name in enumerate(out_edges)}
            reordered_in = sorted(cut_model.graph.input, key=lambda vi: in_order.get(vi.name, len(in_order)))
            reordered_out = sorted(cut_model.graph.output, key=lambda vi: out_order.get(vi.name, len(out_order)))
            del cut_model.graph.input[:]
            cut_model.graph.input.extend(reordered_in)
            del cut_model.graph.output[:]
            cut_model.graph.output.extend(reordered_out)
            # Preserve FunctionProtos referenced by cut nodes
            if proto.functions and not cut_model.functions:
                cut_model.functions.extend(proto.functions)
            _prune_unused_functions_in_place(cut_model)

        slug_seed = "|".join(in_edges) + "->" + "|".join(out_edges)
        slug_raw = f"slice_{hashlib.sha256(slug_seed.encode('utf-8')).hexdigest()[:12]}"

    for vi_list in (cut_model.graph.input, cut_model.graph.output):
        for vi in vi_list:
            if vi.type.tensor_type.elem_type == TensorProto.UNDEFINED:
                vi.type.tensor_type.elem_type = TensorProto.FLOAT
    # Remove intermediate value_info entries with UNDEFINED elem_type so ORT infers true dtypes (e.g. INT64 Shape)
    valid_vi = [
        vi for vi in cut_model.graph.value_info if vi.type.tensor_type.elem_type != TensorProto.UNDEFINED
    ]
    if len(valid_vi) != len(cut_model.graph.value_info):
        del cut_model.graph.value_info[:]
        cut_model.graph.value_info.extend(valid_vi)
    for inp in cut_model.graph.input:
        if inp.name not in port_to_parent_edge and inp.name not in {i.name for i in cut_model.graph.initializer}:
            port_to_parent_edge[inp.name] = inp.name
    import json

    meta_entry = cut_model.metadata_props.add()
    meta_entry.key = "neuron_port_map"
    meta_entry.value = json.dumps(port_to_parent_edge)

    final_path: Path | None = None
    if save_path is not None:
        final_path = Path(save_path)
    elif save_dir is not None:
        safe_slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in slug_raw)[:80]
        final_path = Path(save_dir) / f"{safe_slug}.onnx"

    if final_path is not None:
        final_path.parent.mkdir(parents=True, exist_ok=True)
        from neuron_toolkit.compiler.base import is_external_tensor

        if any(is_external_tensor(i) for i in cut_model.graph.initializer) or cut_model.ByteSize() >= 1_800_000_000:
            onnx.save_model(
                cut_model,
                str(final_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{final_path.name}.data",
            )
        else:
            onnx.save(cut_model, str(final_path))

    weights = extract_onnx_weights(cut_model)
    for prop in cut_model.metadata_props:
        if prop.key == "neuron_init_aliases":
            for port_name, orig_name in json.loads(prop.value).items():
                if port_name in weights and orig_name not in weights:
                    weights[orig_name] = weights[port_name]
    return cut_model, final_path, weights


def extract_onnx_weights(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """Extract all initializers and Constant node tensors from an ONNX ModelProto."""
    weights: dict[str, np.ndarray] = {}
    for init in model.graph.initializer:
        weights[init.name] = numpy_helper.to_array(init)
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output:
            arr = _extract_constant_array(node)
            if arr is not None:
                weights[node.output[0]] = arr
    return weights


def load_onnx_weights_into_module(
    module: Any,
    weights: Mapping[str, np.ndarray],
    weight_map: Mapping[str, str] | Callable[[Any, dict[str, np.ndarray]], None] | None = None,
    *,
    strict: bool = False,
    auto_transpose_2d: bool = True,
) -> dict[str, list[str]]:
    """Load ONNX weight arrays into a PyTorch ``nn.Module`` via explicit map or name/shape match."""
    import torch

    if callable(weight_map):
        weight_map(module, dict(weights))
        return {"loaded": list(weights.keys()), "missing": [], "unexpected": []}

    if not isinstance(module, torch.nn.Module):
        return {"loaded": [], "missing": [], "unexpected": []}

    params_and_buffers: dict[str, torch.Tensor] = {
        **dict(module.named_parameters()),
        **dict(module.named_buffers()),
    }

    loaded: list[str] = []
    assigned_targets: set[str] = set()

    def _assign(target_name: str, arr: np.ndarray) -> bool:
        target = params_and_buffers.get(target_name)
        if target is None:
            return False
        np_arr = np.asarray(arr)
        if tuple(np_arr.shape) != tuple(target.shape):
            if auto_transpose_2d and np_arr.ndim == 2 and tuple(np_arr.T.shape) == tuple(target.shape):
                np_arr = np_arr.T
            else:
                return False
        with torch.no_grad():
            tensor = torch.from_numpy(np.array(np_arr, copy=True, order="C")).to(
                device=target.device, dtype=target.dtype
            )
            target.copy_(tensor)
        assigned_targets.add(target_name)
        loaded.append(target_name)
        return True

    unexpected: list[str] = []
    if isinstance(weight_map, Mapping):
        for onnx_key, torch_key in weight_map.items():
            matched_arr = weights.get(onnx_key)
            if matched_arr is None:
                # Suffix fallback
                matched_arr = next(
                    (v for k, v in weights.items() if k.endswith(onnx_key)),
                    None,
                )
            if matched_arr is None or not _assign(torch_key, matched_arr):
                unexpected.append(onnx_key)
    else:
        # Automatic exact or suffix match with shape agreement
        for p_name in params_and_buffers:
            if p_name in weights and _assign(p_name, weights[p_name]):
                continue
            for w_name, w_arr in weights.items():
                if (w_name.endswith(p_name) or p_name.endswith(w_name)) and _assign(p_name, w_arr):
                    break

    missing = sorted(k for k in params_and_buffers if k not in assigned_targets)
    if strict and (missing or unexpected):
        msg = f"Weight load mismatch. Missing={missing}, Unexpected={unexpected}"
        raise ValueError(msg)
    return {"loaded": loaded, "missing": missing, "unexpected": unexpected}


def _seed_inputs_from_parent(
    parent_model: str | Path | onnx.ModelProto | NeuronGraph,
    cut_model: onnx.ModelProto,
    *,
    batch_size: int = 1,
    default_dynamic_dim: int = 16,
    seed: int = 42,
) -> dict[str, np.ndarray] | None:
    """Run the parent ONNX model once with valid dummy inputs to capture exact cut-boundary tensors."""
    import json

    port_map_raw = next(
        (m.value for m in cut_model.metadata_props if m.key == "neuron_port_map"),
        None,
    )
    port_map: dict[str, str] = json.loads(port_map_raw) if port_map_raw else {}
    if not port_map:
        return None
    try:
        from neuron_toolkit.compiler.base import clone_model_preserving_external

        proto = _load_model_proto(parent_model)
        parent_inputs = _generate_inputs_for_cut_model(
            proto, batch_size=batch_size, default_dynamic_dim=default_dynamic_dim, seed=seed
        )
        parent_in_names = {i.name for i in proto.graph.input}
        if all(edge in parent_in_names for edge in port_map.values()):
            return {port: parent_inputs[edge] for port, edge in port_map.items()}

        probe = clone_model_preserving_external(proto)
        # Strip UNDEFINED (elem_type=0) value_info entries so ORT accepts intermediate probes
        kept_vi = [
            vi for vi in probe.graph.value_info if vi.type.tensor_type.elem_type != TensorProto.UNDEFINED
        ]
        del probe.graph.value_info[:]
        probe.graph.value_info.extend(kept_vi)
        existing_outs = {o.name for o in probe.graph.output}
        vi_map = {vi.name: vi for vi in probe.graph.value_info}
        cut_in_types = {i.name: i.type.tensor_type.elem_type for i in cut_model.graph.input}
        for port, edge in port_map.items():
            if edge not in existing_outs and edge not in parent_in_names:
                vi = onnx.ValueInfoProto()
                if edge in vi_map:
                    vi.CopyFrom(vi_map[edge])
                    if vi.type.tensor_type.elem_type == TensorProto.UNDEFINED:
                        vi.type.tensor_type.elem_type = cut_in_types.get(port, TensorProto.FLOAT) or TensorProto.FLOAT
                else:
                    dt = cut_in_types.get(port, TensorProto.FLOAT) or TensorProto.FLOAT
                    vi = helper.make_tensor_value_info(edge, dt, None)
                probe.graph.output.append(vi)
                existing_outs.add(edge)

        parent_outs = _run_cut_onnx(probe, parent_inputs)
        seeded: dict[str, np.ndarray] = {}
        for port, edge in port_map.items():
            if edge in parent_inputs:
                seeded[port] = parent_inputs[edge]
            elif edge in parent_outs:
                seeded[port] = parent_outs[edge]
            else:
                return None
    except Exception:
        return None
    else:
        return seeded


def _generate_inputs_for_cut_model(
    model: onnx.ModelProto,
    *,
    batch_size: int = 1,
    default_dynamic_dim: int = 16,
    seed: int = 42,
    shape_overrides: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, np.ndarray]:
    """Generate boundary-safe random inputs matching a cut ONNX model's signature."""
    from neuron_toolkit.eval.input_specs import (
        generate_numpy_inputs,
        infer_model_input_specs,
    )

    specs = infer_model_input_specs(
        model,
        batch_size=batch_size,
        default_dynamic_dim=default_dynamic_dim,
        shape_overrides=shape_overrides,
    )
    return generate_numpy_inputs(specs, seed=seed)


def strip_undefined_value_info(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return a copy of ``model`` with ``TensorProto.UNDEFINED`` value_info entries removed for ORT."""
    from neuron_toolkit.compiler.base import clone_model_preserving_external

    cleaned = clone_model_preserving_external(model)
    kept_vi = [
        vi for vi in cleaned.graph.value_info if vi.type.tensor_type.elem_type != onnx.TensorProto.UNDEFINED
    ]
    del cleaned.graph.value_info[:]
    cleaned.graph.value_info.extend(kept_vi)
    return cleaned


def open_ort_session_safe(
    model_or_path: onnx.ModelProto | str | Path,
    *,
    providers: Sequence[str] | None = None,
) -> Any:
    """Open an ``ort.InferenceSession`` safely, stripping UNDEFINED value_info and handling >2GB models."""
    import tempfile
    import onnxruntime as ort

    prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
    if isinstance(model_or_path, (str, Path)):
        p = Path(model_or_path)
        proto = onnx.load(str(p), load_external_data=False)
        has_undef = any(
            vi.type.tensor_type.elem_type == onnx.TensorProto.UNDEFINED for vi in proto.graph.value_info
        )
        if not has_undef:
            return ort.InferenceSession(str(p), providers=prov)
        # Re-load with external data only if small enough, or copy external data into tempdir
        proto_full = onnx.load(str(p), load_external_data=True)
        cleaned = strip_undefined_value_info(proto_full)
    else:
        cleaned = strip_undefined_value_info(model_or_path)

    if cleaned.ByteSize() < 1_900_000_000:
        return ort.InferenceSession(cleaned.SerializeToString(), providers=prov)

    with tempfile.TemporaryDirectory(prefix="neuron_ort_") as tmpdir:
        tmp_onnx = Path(tmpdir) / "model.onnx"
        onnx.save_model(
            cleaned,
            str(tmp_onnx),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=1024,
        )
        return ort.InferenceSession(str(tmp_onnx), providers=prov)


def _run_cut_onnx(model: onnx.ModelProto, inputs_dict: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Execute cut ONNX model via ORT (with HybridRunner fallback for custom.pytorch)."""
    has_custom_pytorch = any(
        n.domain == "custom.pytorch"
        for n in model.graph.node
    ) or any(
        n.domain == "custom.pytorch"
        for fn in model.functions
        for n in fn.node
    )
    if has_custom_pytorch:
        from neuron_toolkit.runtime.runner import HybridRunner

        runner = HybridRunner(model)
        return {k: np.asarray(v) for k, v in runner.run(dict(inputs_dict)).items()}

    sess = open_ort_session_safe(model)
    sess_inputs = [i.name for i in sess.get_inputs()]
    feed: dict[str, np.ndarray] = {}
    used: set[str] = set()
    for name in sess_inputs:
        if name in inputs_dict:
            feed[name] = np.asarray(inputs_dict[name])
            used.add(name)
            continue
        # Suffix or single-input fallback
        matched = next(
            ((k, v) for k, v in inputs_dict.items() if k not in used and (k in name or name in k)),
            None,
        )
        if matched is not None:
            feed[name] = np.asarray(matched[1])
            used.add(matched[0])
        elif len(inputs_dict) == 1 and len(sess_inputs) == 1:
            feed[name] = np.asarray(next(iter(inputs_dict.values())))
        else:
            # Positional fallback
            rem = [(k, v) for k, v in inputs_dict.items() if k not in used]
            if rem:
                feed[name] = np.asarray(rem[0][1])
                used.add(rem[0][0])
    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, feed)
    return {name: np.asarray(val) for name, val in zip(out_names, outs, strict=True)}


def _filter_pytorch_inputs(
    inputs_dict: Mapping[str, np.ndarray],
    input_ports: Sequence[int | str] | None,
) -> dict[str, np.ndarray]:
    """Select only the specified positional indices or tensor/port names from ``inputs_dict``."""
    if input_ports is None:
        return dict(inputs_dict)
    keys = list(inputs_dict.keys())
    selected: dict[str, np.ndarray] = {}
    for port in input_ports:
        if isinstance(port, int):
            if 0 <= port < len(keys):
                k = keys[port]
                selected[k] = inputs_dict[k]
        elif port in inputs_dict:
            selected[port] = inputs_dict[port]
    return selected


def _filter_onnx_outputs(
    outputs_dict: Mapping[str, np.ndarray],
    output_ports: Sequence[int | str] | None,
) -> dict[str, np.ndarray]:
    """Select only the specified positional indices or output names from ``outputs_dict``."""
    if output_ports is None:
        return dict(outputs_dict)
    keys = list(outputs_dict.keys())
    selected: dict[str, np.ndarray] = {}
    for port in output_ports:
        if isinstance(port, int):
            if 0 <= port < len(keys):
                k = keys[port]
                selected[k] = outputs_dict[k]
        elif port in outputs_dict:
            selected[port] = outputs_dict[port]
    return selected


def _resolve_call_node_names(
    model: str | Path | onnx.ModelProto | NeuronGraph,
    call_nodes: Sequence[str] | str,
) -> list[str]:
    """Resolve explicit call-node names or wildcard/prefix pattern into concrete call-node names (top-level or nested)."""
    from fnmatch import fnmatch

    proto = _load_model_proto(model)
    fn_names = {f.name for f in proto.functions}
    candidates = [n.name for n in proto.graph.node if n.op_type in fn_names and n.name]
    nested_candidates = [
        inner.name
        for fn in proto.functions
        for inner in fn.node
        if inner.op_type in fn_names and inner.name
    ]
    all_candidates = candidates + [c for c in nested_candidates if c not in candidates]
    if isinstance(call_nodes, str):
        pat = call_nodes
        if "*" in pat or "?" in pat:
            top_m = [c for c in candidates if fnmatch(c, pat)]
            return top_m or [c for c in all_candidates if fnmatch(c, pat)]
        top_m = [c for c in candidates if c.startswith(pat)]
        return top_m or [c for c in all_candidates if c.startswith(pat)]
    return list(call_nodes)


def _run_pytorch_target(
    target: Any,
    inputs_dict: Mapping[str, np.ndarray],
    *,
    device: str | Any = "cpu",
) -> dict[str, np.ndarray]:
    """Execute PyTorch nn.Module or callable with numpy->torch conversion on ``device``."""
    import torch

    dev = torch.device(device)

    def _to_tensor(val: Any) -> torch.Tensor:
        arr = np.asarray(val)
        if str(arr.dtype) == "bfloat16":
            return torch.from_numpy(arr.astype(np.float32)).to(device=dev, dtype=torch.bfloat16)
        return torch.from_numpy(np.array(arr, copy=True)).to(device=dev)

    def _to_numpy(t: Any) -> np.ndarray:
        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bfloat16:
                return t.detach().cpu().float().numpy()
            return t.detach().cpu().numpy()
        return np.asarray(t)

    if hasattr(target, "to"):
        target = target.to(dev)

    callable_obj = getattr(target, "forward", target)
    sig = inspect.signature(callable_obj)
    sig_params = list(sig.parameters.keys())
    has_var_args = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    unused = dict(inputs_dict)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}

    # Match by parameter name first, then positionally
    for p in sig_params:
        if p in unused:
            kwargs[p] = _to_tensor(unused.pop(p))
    for k in list(unused):
        if has_var_args or len(args) + len(kwargs) < len(sig_params) or not sig_params:
            args.append(_to_tensor(unused.pop(k)))

    with torch.no_grad():
        if hasattr(target, "eval"):
            target.eval()
        raw_out = target(*args, **kwargs)

    if isinstance(raw_out, torch.Tensor):
        return {"output_0": _to_numpy(raw_out)}
    if isinstance(raw_out, (tuple, list)):
        return {f"output_{i}": _to_numpy(t) for i, t in enumerate(raw_out)}
    if isinstance(raw_out, Mapping):
        return {str(k): _to_numpy(v) for k, v in raw_out.items()}
    return {"output_0": np.asarray(raw_out)}


def _compare_tensor_dicts(
    onnx_outs: Mapping[str, np.ndarray],
    pt_outs: Mapping[str, np.ndarray],
    *,
    rtol: float,
    atol: float,
    min_cosine: float,
) -> tuple[dict[str, OnnxCaseOutputMetric], bool]:
    """Compare ONNX and PyTorch output dictionaries with cosine, MAE, MSE, and allclose."""
    metrics: dict[str, OnnxCaseOutputMetric] = {}
    onnx_items = list(onnx_outs.items())
    pt_items = list(pt_outs.items())
    all_ok = len(onnx_items) > 0 and len(pt_items) > 0

    for idx, (o_name, o_val) in enumerate(onnx_items):
        p_val = pt_outs.get(o_name)
        if p_val is None and idx < len(pt_items):
            p_val = pt_items[idx][1]
        if p_val is None:
            all_ok = False
            continue

        o_arr = np.asarray(o_val, dtype=np.float64)
        p_arr = np.asarray(p_val, dtype=np.float64)
        shape_match = o_arr.shape == p_arr.shape
        if not shape_match:
            metrics[o_name] = OnnxCaseOutputMetric(
                name=o_name,
                onnx_shape=o_arr.shape,
                pytorch_shape=p_arr.shape,
                shape_match=False,
                max_abs_diff=float("inf"),
                mae=float("inf"),
                mse=float("inf"),
                cosine_similarity=0.0,
                all_close=False,
                passed=False,
            )
            all_ok = False
            continue

        has_inf = bool(np.isinf(o_arr).any() or np.isinf(p_arr).any())
        if has_inf:
            inf_match = bool(
                np.array_equal(np.isposinf(o_arr), np.isposinf(p_arr))
                and np.array_equal(np.isneginf(o_arr), np.isneginf(p_arr))
            )
            fin_mask = np.isfinite(o_arr) & np.isfinite(p_arr)
            if not inf_match:
                max_diff = float("inf")
                mae = float("inf")
                mse = float("inf")
                cos_sim = 0.0
                is_close = False
            elif fin_mask.any():
                o_fin = o_arr[fin_mask]
                p_fin = p_arr[fin_mask]
                diff_fin = np.abs(o_fin - p_fin)
                max_diff = float(np.max(diff_fin))
                mae = float(np.mean(diff_fin))
                mse = float(np.mean((o_fin - p_fin) ** 2))
                no = float(np.linalg.norm(o_fin))
                np_norm = float(np.linalg.norm(p_fin))
                is_close = bool(np.allclose(o_fin, p_fin, rtol=rtol, atol=atol))
                if no > 0.0 and np_norm > 0.0:
                    cos_sim = float(np.dot(o_fin, p_fin) / (no * np_norm))
                elif is_close and no <= atol and np_norm <= atol:
                    cos_sim = 1.0
                else:
                    cos_sim = 1.0 if no == np_norm else 0.0
            else:
                max_diff = 0.0
                mae = 0.0
                mse = 0.0
                cos_sim = 1.0
                is_close = True
        else:
            diff = np.abs(o_arr - p_arr)
            max_diff = float(np.max(diff)) if diff.size else 0.0
            mae = float(np.mean(diff)) if diff.size else 0.0
            mse = float(np.mean((o_arr - p_arr) ** 2)) if diff.size else 0.0

            o_flat = o_arr.ravel()
            p_flat = p_arr.ravel()
            no = float(np.linalg.norm(o_flat))
            np_norm = float(np.linalg.norm(p_flat))
            is_close = bool(np.allclose(o_arr, p_arr, rtol=rtol, atol=atol))
            if no > 0.0 and np_norm > 0.0:
                cos_sim = float(np.dot(o_flat, p_flat) / (no * np_norm))
            elif is_close and no <= atol and np_norm <= atol:
                cos_sim = 1.0
            else:
                cos_sim = 1.0 if no == np_norm else 0.0

        passed = bool(shape_match and cos_sim >= min_cosine and is_close)
        if not passed:
            all_ok = False

        metrics[o_name] = OnnxCaseOutputMetric(
            name=o_name,
            onnx_shape=o_arr.shape,
            pytorch_shape=p_arr.shape,
            shape_match=shape_match,
            max_abs_diff=max_diff,
            mae=mae,
            mse=mse,
            cosine_similarity=cos_sim,
            all_close=is_close,
            passed=passed,
        )

    return metrics, all_ok


def test_from_onnx(
    model: str | Path | onnx.ModelProto | NeuronGraph,
    start_edges: str | Sequence[str] | None = None,
    end_edges: str | Sequence[str] | None = None,
    *,
    function_name: str | None = None,
    call_node: str | None = None,
    call_nodes: Sequence[str] | str | None = None,
    input_ports: Sequence[int | str] | None = None,
    output_ports: Sequence[int | str] | None = None,
    save_path: str | Path | None = None,
    save_dir: str | Path | None = ".neuron_cache/cuts",
    weight_map: Mapping[str, str] | Callable[[Any, dict[str, np.ndarray]], None] | None = None,
    test_cases: Sequence[dict[str, Any]] | Callable[[], Sequence[dict[str, Any]]] | None = None,
    trials: int = 2,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    min_cosine: float = 0.999,
    seed: int = 42,
    device: str = "cpu",
    raise_on_fail: bool = True,
) -> Callable[[Any], Any]:
    """Decorator to cut an ONNX subgraph, save it, load weights, and verify a PyTorch module across multiple testcases.

    Supports decorating either:
      1. A PyTorch ``nn.Module`` class (adds ``.verify()``, ``.add_case()``, ``.cut_onnx_path``, ``.onnx_weights``).
      2. A factory / test function returning a PyTorch ``nn.Module`` or callable (optionally taking ``weights`` or ``call_site``).
    """

    def decorator(target: Any) -> Any:
        extra_cases: list[dict[str, Any]] = []

        def _prepare(
            fn_override: str | None = None, call_override: str | None = None
        ) -> tuple[onnx.ModelProto, Path | None, dict[str, np.ndarray]]:
            eff_fn = fn_override or function_name
            eff_call = call_override or call_node
            if eff_call and not eff_fn:
                proto = _load_model_proto(model)
                matched = next((n for n in proto.graph.node if n.name == eff_call), None)
                if matched is not None:
                    eff_fn = matched.op_type
            return cut_onnx_subgraph(
                model=model,
                start_edges=start_edges,
                end_edges=end_edges,
                function_name=eff_fn,
                call_node=eff_call,
                save_path=save_path if call_nodes is None else None,
                save_dir=save_dir,
            )

        def _resolve_call_site_obj(call_name: str | None) -> Any:
            if not call_name and not function_name:
                return None
            from neuron_toolkit.functions import find_call_sites

            sites = find_call_sites(model, include_nested=True)
            if call_name:
                return next((s for s in sites if s.name == call_name), None)
            if function_name:
                return next((s for s in sites if s.op_type == function_name), None)
            return None

        def _wants_call_site(sig: inspect.Signature, params: list[str]) -> str | None:
            for p_name in params:
                if p_name in ("call_site", "site"):
                    return p_name
                ann = sig.parameters[p_name].annotation
                if ann is not inspect.Parameter.empty and "FunctionCallSite" in str(ann):
                    return p_name
            return None

        def _instantiate_target(
            weights: dict[str, np.ndarray],
            instance: Any | None = None,
            call_site_obj: Any | None = None,
        ) -> tuple[Any, dict[str, list[str]]]:
            if instance is not None:
                mod = instance
            elif isinstance(target, type):
                sig = inspect.signature(target.__init__)
                params = [p for p in sig.parameters if p != "self"]
                cs_param = _wants_call_site(sig, params)
                if cs_param is not None and call_site_obj is not None:
                    mod = target(**{cs_param: call_site_obj})
                elif "weights" in params:
                    mod = target(weights=weights)
                elif "onnx_weights" in params:
                    mod = target(onnx_weights=weights)
                elif len(params) == 1 and sig.parameters[params[0]].default is inspect.Parameter.empty:
                    mod = target(weights)
                else:
                    mod = target()
            else:
                sig = inspect.signature(target)
                params = list(sig.parameters.keys())
                cs_param = _wants_call_site(sig, params)
                if cs_param is not None and call_site_obj is not None:
                    mod = target(**{cs_param: call_site_obj})
                elif "weights" in params:
                    mod = target(weights=weights)
                elif "onnx_weights" in params:
                    mod = target(onnx_weights=weights)
                elif len(params) == 1 and sig.parameters[params[0]].default is inspect.Parameter.empty:
                    mod = target(weights)
                else:
                    mod = target()

            w_report = load_onnx_weights_into_module(mod, weights, weight_map=weight_map)
            return mod, w_report

        def _resolve_cases(override_cases: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
            cases: list[dict[str, Any]] = []
            if override_cases is not None:
                cases.extend(override_cases)
            else:
                if test_cases is not None:
                    resolved = test_cases() if callable(test_cases) else test_cases
                    cases.extend(resolved)
                cases.extend(extra_cases)
            if not cases:
                cases.extend(
                    {"name": f"auto_trial_{idx}", "seed": seed + idx}
                    for idx in range(max(1, trials))
                )
            return cases

        def run_verification(
            *,
            instance: Any | None = None,
            cases_override: Sequence[dict[str, Any]] | None = None,
            raise_error: bool | None = None,
        ) -> OnnxTestSuiteReport:
            target_calls: list[str | None] = (
                _resolve_call_node_names(model, call_nodes) if call_nodes is not None else [call_node]
            )
            if not target_calls:
                target_calls = [call_node]

            cases = _resolve_cases(cases_override)
            case_results: list[OnnxTestCaseResult] = []
            all_passed = True
            last_saved_p: Path | None = None
            last_w_report: dict[str, list[str]] = {}

            for t_call in target_calls:
                cut_model, saved_p, weights = _prepare(call_override=t_call)
                last_saved_p = saved_p
                call_site_obj = _resolve_call_site_obj(t_call)
                mod, w_report = _instantiate_target(
                    weights, instance=instance, call_site_obj=call_site_obj
                )
                last_w_report = w_report

                for idx, case in enumerate(cases):
                    base_name = str(case.get("name", f"case_{idx}"))
                    cname = f"{t_call}:{base_name}" if (t_call and len(target_calls) > 1) else base_name
                    c_rtol = float(case.get("rtol", rtol))
                    c_atol = float(case.get("atol", atol))
                    c_min_cos = float(case.get("min_cosine", min_cosine))

                    if "inputs" in case and case["inputs"] is not None:
                        raw_in = case["inputs"]
                        inputs_dict = raw_in() if callable(raw_in) else dict(raw_in)
                    else:
                        b_sz = int(case.get("batch_size", 1))
                        d_dim = int(case.get("default_dynamic_dim", 16))
                        c_seed = int(case.get("seed", seed + idx))
                        inputs_dict = (
                            _seed_inputs_from_parent(
                                model,
                                cut_model,
                                batch_size=b_sz,
                                default_dynamic_dim=d_dim,
                                seed=c_seed,
                            )
                            if not case.get("shape_overrides")
                            else None
                        )
                        if inputs_dict is None:
                            inputs_dict = _generate_inputs_for_cut_model(
                                cut_model,
                                batch_size=b_sz,
                                default_dynamic_dim=d_dim,
                                seed=c_seed,
                                shape_overrides=case.get("shape_overrides"),
                            )

                    try:
                        onnx_outs = _filter_onnx_outputs(_run_cut_onnx(cut_model, inputs_dict), output_ports)
                        pt_inputs = _filter_pytorch_inputs(inputs_dict, input_ports)
                        pt_outs = _run_pytorch_target(mod, pt_inputs, device=device)
                        metrics, case_ok = _compare_tensor_dicts(
                            onnx_outs,
                            pt_outs,
                            rtol=c_rtol,
                            atol=c_atol,
                            min_cosine=c_min_cos,
                        )
                        if not case_ok:
                            all_passed = False
                        case_results.append(
                            OnnxTestCaseResult(case_name=cname, passed=case_ok, outputs=metrics)
                        )
                    except Exception as exc:
                        all_passed = False
                        case_results.append(
                            OnnxTestCaseResult(case_name=cname, passed=False, error=str(exc))
                        )

            report = OnnxTestSuiteReport(
                target_name=getattr(target, "__name__", str(target)),
                cut_onnx_path=str(last_saved_p) if last_saved_p else None,
                all_passed=all_passed,
                weight_load_report=last_w_report,
                cases=case_results,
            )
            should_raise = raise_on_fail if raise_error is None else raise_error
            if should_raise and not report.all_passed:
                raise AssertionError(report.summary())
            return report

        def add_case(
            name: str | None = None,
            *,
            inputs: Mapping[str, np.ndarray] | Callable[[], Mapping[str, np.ndarray]] | None = None,
            batch_size: int = 1,
            default_dynamic_dim: int = 16,
            seed: int = 42,
            shape_overrides: Mapping[str, Sequence[int]] | None = None,
            rtol: float | None = None,
            atol: float | None = None,
            min_cosine: float | None = None,
        ) -> Callable[[Any], Any]:
            """Attach an additional testcase to this @test_from_onnx suite."""
            case_dict: dict[str, Any] = {
                "name": name or f"case_{len(extra_cases)}",
                "batch_size": batch_size,
                "default_dynamic_dim": default_dynamic_dim,
                "seed": seed,
            }
            if inputs is not None:
                case_dict["inputs"] = inputs
            if shape_overrides is not None:
                case_dict["shape_overrides"] = shape_overrides
            if rtol is not None:
                case_dict["rtol"] = rtol
            if atol is not None:
                case_dict["atol"] = atol
            if min_cosine is not None:
                case_dict["min_cosine"] = min_cosine
            extra_cases.append(case_dict)

            def _passthrough(obj: Any) -> Any:
                return obj

            return _passthrough

        if isinstance(target, type):
            target.verify = staticmethod(  # type: ignore[attr-defined]
                lambda instance=None, test_cases=None, raise_error=None: run_verification(
                    instance=instance,
                    cases_override=test_cases,
                    raise_error=raise_error,
                )
            )
            target.add_case = staticmethod(add_case)  # type: ignore[attr-defined]
            target.cut_onnx = staticmethod(_prepare)  # type: ignore[attr-defined]
            return target

        @functools.wraps(target)
        def wrapper(*, raise_error: bool | None = None, test_cases_override: Sequence[dict[str, Any]] | None = None) -> OnnxTestSuiteReport:
            report = run_verification(cases_override=test_cases_override, raise_error=raise_error)
            wrapper.last_report = report  # type: ignore[attr-defined]
            wrapper.cut_onnx_path = report.cut_onnx_path  # type: ignore[attr-defined]
            return report

        wrapper.verify = wrapper  # type: ignore[attr-defined]
        wrapper.add_case = add_case  # type: ignore[attr-defined]
        wrapper.cut_onnx = _prepare  # type: ignore[attr-defined]
        wrapper.last_report = None  # type: ignore[attr-defined]
        wrapper.cut_onnx_path = None  # type: ignore[attr-defined]
        return wrapper

    return decorator


# Prevent pytest from collecting the decorator factory itself as a test case when imported into test_*.py
test_from_onnx.__test__ = False  # type: ignore[attr-defined]


class OnnxVerificationSuite:
    """Collector and automated runner for multiple ``@test_from_onnx`` verification targets."""

    __test__ = False

    def __init__(self, name: str = "onnx_suite") -> None:
        self.name = name
        self._targets: list[tuple[str, Any]] = []

    def register(self, target: Any, name: str | None = None) -> Any:
        """Register a ``@test_from_onnx`` decorated function or class (works as a decorator too)."""
        label = name or getattr(target, "__name__", f"block_{len(self._targets)}")
        self._targets.append((label, target))
        return target

    @property
    def targets(self) -> list[tuple[str, Any]]:
        """Registered ``(label, verifier)`` pairs (handy for ``@pytest.mark.parametrize``)."""
        return list(self._targets)

    def run(self, *, raise_on_fail: bool = True, print_summary: bool = True) -> list[OnnxTestSuiteReport]:
        """Execute all registered verifiers and optionally raise on first aggregated failure."""
        reports: list[OnnxTestSuiteReport] = []
        any_failed = False
        for label, tgt in self._targets:
            rep = tgt.verify(raise_error=False)
            reports.append(rep)
            if print_summary:
                print(f"[{label}] {rep.summary()}")
            if not rep.all_passed:
                any_failed = True
        if raise_on_fail and any_failed:
            failed_names = [lbl for (lbl, _), r in zip(self._targets, reports, strict=True) if not r.all_passed]
            msg = f"OnnxVerificationSuite({self.name!r}) failed for: {failed_names}"
            raise AssertionError(msg)
        return reports

    def main(self) -> int:
        """CLI entrypoint helper: run all registered targets and exit non-zero on failure."""
        self.run(raise_on_fail=True, print_summary=True)
        return 0
