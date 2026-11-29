"""Unified ONNX model input specification inference and boundary-safe tensor generation."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

_ELEM_TYPE_TO_STR: dict[int, str] = {
    TensorProto.FLOAT: "float32",
    TensorProto.FLOAT16: "float16",
    TensorProto.BFLOAT16: "bfloat16",
    TensorProto.DOUBLE: "float64",
    TensorProto.INT64: "int64",
    TensorProto.INT32: "int32",
    TensorProto.INT16: "int16",
    TensorProto.INT8: "int8",
    TensorProto.UINT8: "uint8",
    TensorProto.BOOL: "bool",
}


def _extract_const_array(node: onnx.NodeProto) -> np.ndarray | None:
    """Decode an ONNX Constant node without allocating unnecessary copies."""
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


@dataclass
class InputTensorSpec:
    """Inferred shape, dtype, value range, and semantic role for one ONNX graph input."""

    name: str
    shape: list[int]
    elem_type: int
    dtype_str: str
    dynamic_axes: list[int] = field(default_factory=list)
    high_bound: int = 8
    min_spatial: tuple[int, ...] = ()
    divisible_by: int = 1
    min_last_dim: int = 0
    is_mask: bool = False
    is_kv_cache: bool = False


def infer_model_input_specs(
    model: onnx.ModelProto,
    *,
    batch_size: int = 1,
    default_dynamic_dim: int = 16,
    shape_overrides: Mapping[str, Sequence[int]] | None = None,
) -> list[InputTensorSpec]:
    """Infer safe concrete input shapes, index bounds, masks, and spatial minimums from an ONNX graph."""
    graph = model.graph
    init_names = {init.name for init in graph.initializer}
    output_names = {out.name for out in graph.output}

    # Avoid materializing huge initializers just for shape queries; only load small 1D/shape constants.
    init_shapes: dict[str, list[int]] = {init.name: [int(d) for d in init.dims] for init in graph.initializer}
    const_arrays: dict[str, np.ndarray] = {}
    for init in graph.initializer:
        numel = 1
        for d in init.dims:
            numel *= max(1, int(d))
        if numel <= 1024:
            with contextlib.suppress(Exception):
                const_arrays[init.name] = numpy_helper.to_array(init)
    for n in graph.node:
        if n.op_type == "Constant" and n.output:
            arr = _extract_const_array(n)
            if arr is not None:
                const_arrays[n.output[0]] = arr
                init_shapes[n.output[0]] = [int(d) for d in arr.shape]

    producer_node: dict[str, onnx.NodeProto] = {}
    for n in graph.node:
        for o in n.output:
            if o:
                producer_node[o] = n

    def _trace_to_input(edge: str, max_hops: int = 8) -> str | None:
        cur = edge
        for _ in range(max_hops):
            prod = producer_node.get(cur)
            if prod is None:
                return cur
            if prod.op_type in ("Identity", "Cast", "Reshape", "Squeeze", "Unsqueeze", "Slice") and prod.input:
                cur = prod.input[0]
            else:
                return None
        return None

    index_bounds: dict[str, int] = {}
    mask_inputs: set[str] = set()
    inferred_ranks: dict[str, int] = {}
    divisible_last_dim: dict[str, int] = {}
    min_last_dim: dict[str, int] = {}
    min_spatial_map: dict[str, list[int]] = {}
    rank_preserving = {
        "Identity",
        "Cast",
        "Slice",
        "Relu",
        "Gelu",
        "Sigmoid",
        "Tanh",
        "Neg",
        "Mul",
        "Add",
        "Sub",
        "Div",
    }

    def _record_rank(edge: str, rank: int) -> None:
        inferred_ranks[edge] = max(inferred_ranks.get(edge, 2), rank)
        cur = edge
        for _ in range(6):
            p = producer_node.get(cur)
            if p is None or p.op_type not in rank_preserving or not p.input:
                break
            cur = p.input[0]
            if cur and cur not in init_names:
                inferred_ranks[cur] = max(inferred_ranks.get(cur, 2), rank)

    for n in graph.node:
        op = n.op_type
        if op == "Gather" and len(n.input) >= 2 and n.input[0] in init_shapes:
            axis = next((int(a.i) for a in n.attribute if a.name == "axis"), 0)
            sh = init_shapes[n.input[0]]
            if -len(sh) <= axis < len(sh) and sh[axis] > 0:
                src = _trace_to_input(n.input[1])
                if src:
                    bound = int(sh[axis])
                    index_bounds[src] = min(index_bounds.get(src, bound), bound)
        elif op in ("GatherND", "ScatterND") and len(n.input) >= 2 and n.input[0] in init_shapes:
            data_sh = init_shapes[n.input[0]]
            if data_sh and data_sh[0] > 0:
                src = _trace_to_input(n.input[1])
                if src:
                    bound = int(min(d for d in data_sh if d > 0))
                    index_bounds[src] = min(index_bounds.get(src, bound), bound)
        elif (op == "Where" and n.input) or (op.startswith("AttentionKeyPaddingMask") and n.input):
            src = _trace_to_input(n.input[0])
            if src:
                mask_inputs.add(src)

        for idx, n_inp in enumerate(n.input):
            if not n_inp or n_inp in init_names:
                continue
            if op == "Transpose":
                perm = next((list(a.ints) for a in n.attribute if a.name == "perm"), None)
                if perm:
                    _record_rank(n_inp, len(perm))
            elif op == "Conv" and idx == 0 and len(n.input) >= 2 and n.input[1] in init_shapes:
                w_sh = init_shapes[n.input[1]]
                _record_rank(n_inp, len(w_sh))
                k_sh = next((list(a.ints) for a in n.attribute if a.name == "kernel_shape"), w_sh[2:])
                dils = next((list(a.ints) for a in n.attribute if a.name == "dilations"), [1] * len(k_sh))
                src = _trace_to_input(n_inp)
                if src and k_sh:
                    eff_k = [
                        int(dils[i] if i < len(dils) else 1) * (int(k) - 1) + 1 for i, k in enumerate(k_sh)
                    ]
                    prev_s = min_spatial_map.get(src, [1] * len(eff_k))
                    min_spatial_map[src] = [
                        max(prev_s[i] if i < len(prev_s) else 1, eff_k[i]) for i in range(len(eff_k))
                    ]
            elif op == "Split" and idx == 0:
                ax = next((int(a.i) for a in n.attribute if a.name == "axis"), 0)
                if ax >= 0:
                    _record_rank(n_inp, ax + 1)
            elif op == "Reshape" and idx == 0 and len(n.input) >= 2 and n.input[1] in const_arrays:
                t_sh = [int(x) for x in const_arrays[n.input[1]].ravel().tolist()]
                allowzero = next((int(a.i) for a in n.attribute if a.name == "allowzero"), 0)
                if allowzero == 0:
                    zero_count = sum(1 for v in t_sh if v == 0)
                    if zero_count > 0:
                        _record_rank(n_inp, zero_count + (1 if len(t_sh) > zero_count else 0))
                    tail = [v for v in t_sh[zero_count:] if v > 0]
                    if tail and -1 in t_sh[zero_count:]:
                        prod = 1
                        for v in tail:
                            prod *= v
                        if prod > 1:
                            divisible_last_dim[n_inp] = max(divisible_last_dim.get(n_inp, 1), prod)
            elif op == "Slice" and idx == 0 and len(n.input) >= 3 and n.input[2] in const_arrays:
                ends = const_arrays[n.input[2]].ravel().tolist()
                finite_ends = [int(v) for v in ends if 0 < int(v) < 65536]
                if finite_ends:
                    m_end = max(finite_ends)
                    min_last_dim[n_inp] = max(min_last_dim.get(n_inp, 0), m_end)
                    if n.output:
                        min_last_dim[n.output[0]] = max(min_last_dim.get(n.output[0], 0), m_end)
            elif op in ("Mul", "Add", "Sub", "Div") and len(n.input) >= 2:
                other = n.input[1 - idx] if idx < 2 else ""
                if other and other in min_last_dim:
                    min_last_dim[n_inp] = max(min_last_dim.get(n_inp, 0), min_last_dim[other])
            elif op == "Shape" and idx == 0 and n.output:
                for cand in graph.node:
                    if cand.op_type == "Gather" and len(cand.input) >= 2 and cand.input[0] == n.output[0]:
                        g_idx = const_arrays.get(cand.input[1])
                        if g_idx is not None and g_idx.size >= 1:
                            max_ax = max(abs(int(v)) + (1 if int(v) >= 0 else 0) for v in g_idx.ravel().tolist())
                            _record_rank(n_inp, max_ax)
            elif op == "RotaryEmbedding" or op.startswith("RotaryEmbedding_"):
                if idx == 0:
                    _record_rank(n_inp, 4)
            elif op == "Attention" and idx in (0, 1, 2):
                _record_rank(n_inp, 3)

    for _ in range(3):
        for n in graph.node:
            if n.op_type in ("Mul", "Add", "Sub", "Div") and len(n.input) >= 2 and n.output:
                a, b, out = n.input[0], n.input[1], n.output[0]
                known = max(min_last_dim.get(a, 0), min_last_dim.get(b, 0), min_last_dim.get(out, 0))
                if known > 0:
                    for edge in (a, b, out):
                        if edge and edge not in init_names:
                            min_last_dim[edge] = max(min_last_dim.get(edge, 0), known)

    specs: list[InputTensorSpec] = []
    for inp in graph.input:
        if inp.name in init_names or not inp.type.HasField("tensor_type"):
            continue
        tt = inp.type.tensor_type
        elem_type = int(tt.elem_type or TensorProto.FLOAT)
        dtype_str = _ELEM_TYPE_TO_STR.get(elem_type, "float32")
        has_shape = tt.HasField("shape")
        dims = list(tt.shape.dim) if has_shape else []
        dynamic_axes: list[int] = []
        spatial_mins = tuple(min_spatial_map.get(inp.name, ()))

        if shape_overrides and inp.name in shape_overrides:
            shape = [int(d) for d in shape_overrides[inp.name]]
            for ax, d in enumerate(dims):
                if d.dim_value <= 0:
                    dynamic_axes.append(ax)
        elif has_shape and len(dims) == 0:
            # Explicit 0-D scalar (e.g. If condition bool or Loop termination scalar)
            shape = []
        elif not has_shape:
            rank = inferred_ranks.get(inp.name, 2)
            shape = [batch_size] + [default_dynamic_dim] * (rank - 1)
            dynamic_axes = list(range(rank))
            min_d = max(default_dynamic_dim, min_last_dim.get(inp.name, 0))
            mult = divisible_last_dim.get(inp.name, 1)
            if mult > 1:
                min_d = ((min_d + mult - 1) // mult) * mult
            shape[-1] = min_d
        else:
            shape = []
            for idx, d in enumerate(dims):
                if d.dim_value > 0:
                    shape.append(int(d.dim_value))
                else:
                    dynamic_axes.append(idx)
                    val = batch_size if idx == 0 else default_dynamic_dim
                    # Apply spatial lower-bound if NCHW Conv input has dynamic spatial dim
                    if spatial_mins and len(dims) == len(spatial_mins) + 2 and idx >= 2:
                        val = max(val, spatial_mins[idx - 2])
                    shape.append(val)
            if shape and dims[-1].dim_value <= 0:
                min_d = max(shape[-1], min_last_dim.get(inp.name, 0))
                mult = divisible_last_dim.get(inp.name, 1)
                if mult > 1:
                    min_d = ((min_d + mult - 1) // mult) * mult
                shape[-1] = min_d

        lname = inp.name.lower()
        is_mask = inp.name in mask_inputs or any(tok in lname for tok in ("mask", "padding", "causal"))
        is_kv = any(tok in lname for tok in ("past_key", "past_value", "kv_cache", "past_kv")) or (
            lname.startswith("past") and any(o.lower().startswith("present") for o in output_names)
        )
        high_bound = max(1, min(index_bounds.get(inp.name, 8), 1024))
        specs.append(
            InputTensorSpec(
                name=inp.name,
                shape=shape,
                elem_type=elem_type,
                dtype_str=dtype_str,
                dynamic_axes=dynamic_axes,
                high_bound=high_bound,
                min_spatial=spatial_mins,
                divisible_by=divisible_last_dim.get(inp.name, 1),
                min_last_dim=min_last_dim.get(inp.name, 0),
                is_mask=is_mask,
                is_kv_cache=is_kv,
            )
        )
    return specs


def generate_numpy_inputs(
    specs: Sequence[InputTensorSpec],
    *,
    seed: int = 42,
    mode: str = "normal",
    high_mag_scale: float = 10.0,
) -> dict[str, np.ndarray]:
    """Generate deterministic NumPy input tensors from ``InputTensorSpec`` list.

    Modes:
      - ``"normal"``: standard Gaussian floats / bounded integers / binary masks.
      - ``"zeros"``: all-zeros tensor edge case.
      - ``"high_mag"``: scaled float inputs ``[-scale, scale]`` stressing dynamic quantization.
      - ``"asymmetric_mask"``: non-uniform padding patterns across batch rows ``[0]*k + [1]*(T-k)``.
      - ``"boundary_indices"``: boundary index values ``0`` and ``high_bound - 1`` alternating.
    """
    rng = np.random.default_rng(seed)
    inputs: dict[str, np.ndarray] = {}

    for spec in specs:
        shape = list(spec.shape)
        et = spec.elem_type
        hb = max(1, spec.high_bound)

        if et in (TensorProto.INT64, TensorProto.INT32, TensorProto.INT16):
            np_dt: Any = (
                np.int64 if et == TensorProto.INT64 else (np.int32 if et == TensorProto.INT32 else np.int16)
            )
            if mode == "zeros":
                inputs[spec.name] = np.zeros(shape, dtype=np_dt)
            elif mode == "boundary_indices":
                flat_n = int(np.prod(shape)) if shape else 1
                pat = np.array([0 if i % 2 == 0 else hb - 1 for i in range(flat_n)], dtype=np_dt)
                inputs[spec.name] = pat.reshape(shape)
            else:
                inputs[spec.name] = rng.integers(0, hb, size=shape, dtype=np_dt)
            continue

        if et in (TensorProto.INT8, TensorProto.UINT8):
            np_dt = np.int8 if et == TensorProto.INT8 else np.uint8
            lo, hi = (-128, 127) if et == TensorProto.INT8 else (0, 255)
            inputs[spec.name] = (
                np.zeros(shape, dtype=np_dt)
                if mode == "zeros"
                else rng.integers(lo, min(hi + 1, lo + max(2, hb)), size=shape, dtype=np_dt)
            )
            continue

        if et == TensorProto.BOOL:
            if mode == "zeros":
                inputs[spec.name] = np.zeros(shape, dtype=bool)
            elif mode == "asymmetric_mask" and len(shape) >= 2:
                arr_b = np.zeros(shape, dtype=bool)
                t_dim = shape[-1]
                for r in range(shape[0]):
                    cut = (r + 1) * max(1, t_dim // max(2, shape[0] + 1))
                    arr_b[r, ..., cut:] = True
                inputs[spec.name] = arr_b
            else:
                inputs[spec.name] = rng.choice([True, False], size=shape)
            continue

        # Float / Half / BFloat16 / Double
        if et == TensorProto.FLOAT16:
            flt_dt: Any = np.float16
        elif et == TensorProto.DOUBLE:
            flt_dt = np.float64
        else:
            # FLOAT and BFLOAT16 (bfloat16 converted to ort/torch via float32 or ml_dtypes when supported)
            flt_dt = np.float32
            if et == TensorProto.BFLOAT16:
                try:
                    import ml_dtypes

                    flt_dt = ml_dtypes.bfloat16
                except ImportError:
                    flt_dt = np.float32

        if mode == "zeros":
            inputs[spec.name] = np.zeros(shape, dtype=flt_dt)
        elif spec.is_mask:
            if mode == "asymmetric_mask" and len(shape) >= 2:
                arr_m = np.zeros(shape, dtype=flt_dt)
                t_dim = shape[-1]
                for r in range(shape[0]):
                    cut = max(1, ((r + 1) * t_dim) // max(2, shape[0] + 1))
                    arr_m[r, ..., cut:] = 1.0
                inputs[spec.name] = arr_m
            else:
                inputs[spec.name] = rng.choice([0.0, 1.0], size=shape).astype(flt_dt)
        else:
            raw = rng.standard_normal(size=shape)
            if mode == "high_mag":
                raw = np.clip(raw * (high_mag_scale / 2.0), -high_mag_scale, high_mag_scale)
            inputs[spec.name] = raw.astype(flt_dt)

    return inputs


__all__ = [
    "InputTensorSpec",
    "generate_numpy_inputs",
    "infer_model_input_specs",
]
