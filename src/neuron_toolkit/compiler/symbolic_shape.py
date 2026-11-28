"""Lightweight Symbolic Dimension Propagation Engine for ONNX Graphs.

Resolves unknown ONNX dims (e.g. ``unk__35``, ``None``) through dynamic ``Shape``,
``Gather``, ``Slice``, ``Concat``, ``Transpose``, ``Reshape``, ``Linear``, ``Conv``,
and elementwise broadcast chains without invoking heavy constraint solvers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import onnx
from onnx import helper

SymDim = int | str | None


def _is_concrete_pos_int(d: SymDim) -> bool:
    return isinstance(d, int) and not isinstance(d, bool) and d > 0


def _merge_sym_dim(a: SymDim, b: SymDim) -> SymDim:
    """Merge two corresponding dims along a broadcasted/concatenated axis."""
    if a == b:
        return a
    if _is_concrete_pos_int(a) and not _is_concrete_pos_int(b):
        if b == 1:
            return a
        return a if b is None or (isinstance(b, str) and b.startswith("unk__")) else a
    if _is_concrete_pos_int(b) and not _is_concrete_pos_int(a):
        return b if a is None or a == 1 or (isinstance(a, str) and a.startswith("unk__")) else b
    if isinstance(a, str) and not a.startswith("unk__") and (b is None or (isinstance(b, str) and b.startswith("unk__"))):
        return a
    if isinstance(b, str) and not b.startswith("unk__") and (a is None or (isinstance(a, str) and a.startswith("unk__"))):
        return b
    return a if a is not None else b


def _broadcast_shapes(s1: list[SymDim], s2: list[SymDim]) -> list[SymDim]:
    """Compute NumPy-broadcasted symbolic output shape from two input shapes."""
    r = max(len(s1), len(s2))
    p1 = [1] * (r - len(s1)) + list(s1)
    p2 = [1] * (r - len(s2)) + list(s2)
    out: list[SymDim] = []
    for d1, d2 in zip(p1, p2):
        if d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        elif d1 == d2:
            out.append(d1)
        elif _is_concrete_pos_int(d1):
            out.append(d1)
        elif _is_concrete_pos_int(d2):
            out.append(d2)
        else:
            out.append(_merge_sym_dim(d1, d2))
    return out


class SymbolicShapeEngine:
    """Propagates concrete integers and symbolic dimension tokens through an ONNX graph."""

    def __init__(
        self,
        model: onnx.ModelProto,
        init_arrays: dict[str, np.ndarray],
        base_shapes: dict[str, list[SymDim]] | None = None,
    ) -> None:
        self.model = model
        self.init_arrays = init_arrays
        self.shapes: dict[str, list[SymDim]] = {
            k: list(v) for k, v in (base_shapes or {}).items() if v
        }
        # Track 1D shape/integer tensor values as lists of SymDim (for Shape->Gather->Concat)
        self.sym_values: dict[str, list[SymDim]] = {}

    @staticmethod
    def _norm_attr_map(node: onnx.NodeProto) -> dict[str, Any]:
        return {a.name: helper.get_attribute_value(a) for a in node.attribute}

    @staticmethod
    def _is_unk(d: SymDim) -> bool:
        return d is None or (isinstance(d, str) and d.startswith("unk__"))

    def _seed_inputs_and_inits(self) -> None:
        graph = self.model.graph
        init_names = {i.name for i in graph.initializer}
        for init in graph.initializer:
            self.shapes[init.name] = [int(d) for d in init.dims]
        for name, arr in self.init_arrays.items():
            self.shapes[name] = [int(d) for d in arr.shape]
            if arr.ndim <= 1 and arr.size <= 32 and np.issubdtype(arr.dtype, np.integer):
                self.sym_values[name] = [int(v) for v in arr.reshape(-1).tolist()]

        for idx, vi in enumerate(graph.input):
            if vi.name in init_names or not vi.type.HasField("tensor_type"):
                continue
            tt = vi.type.tensor_type
            if not tt.HasField("shape"):
                continue
            dims: list[SymDim] = []
            for ax, d in enumerate(tt.shape.dim):
                if d.HasField("dim_value") and d.dim_value > 0:
                    dims.append(int(d.dim_value))
                elif d.HasField("dim_param") and d.dim_param:
                    dims.append(str(d.dim_param))
                else:
                    dims.append(f"sym_{idx}_{ax}")
            if dims:
                self.shapes[vi.name] = dims

    def propagate(self) -> tuple[dict[str, list[SymDim]], dict[str, list[SymDim]]]:
        """Run multi-pass forward propagation and return (tensor_shapes, sym_values)."""
        self._seed_inputs_and_inits()
        graph = self.model.graph
        elem_preserve_ops = {
            "Identity", "Cast", "Relu", "Gelu", "FastGelu", "Sigmoid", "Tanh",
            "SiLU", "Swish", "ScaledSiLU", "HardSwish", "Mish", "Softmax",
            "LayerNormalization", "RMSNormalization", "RMSNorm", "GroupNormalization",
            "BatchNormalization", "Cos", "Sin", "Neg", "Sqrt", "Reciprocal",
            "Exp", "Log", "Abs", "Clip", "Dropout", "Erf", "Relu6", "Not",
            "DynamicQuantizeLinear", "QuantizeLinear", "DequantizeLinear",
            "RotaryEmbedding", "PartialRotaryEmbedding", "LogitsSoftCap",
            "SoftmaxMatMul",
        }
        bcast_ops = {
            "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max",
            "Equal", "Greater", "Less", "And", "Or", "Xor", "Where",
        }

        for _ in range(4):
            changed = False
            for n in graph.node:
                if not n.output:
                    continue
                out0 = n.output[0]
                op = n.op_type
                attrs = self._norm_attr_map(n)

                # Value propagation on integer/shape vectors
                if op == "Identity" and len(n.input) >= 1 and n.input[0] in self.sym_values:
                    val = list(self.sym_values[n.input[0]])
                    if self.sym_values.get(out0) != val:
                        self.sym_values[out0] = val
                        changed = True
                elif op == "Cast" and len(n.input) >= 1 and n.input[0] in self.sym_values:
                    val = list(self.sym_values[n.input[0]])
                    if self.sym_values.get(out0) != val:
                        self.sym_values[out0] = val
                        changed = True
                elif op == "Shape" and len(n.input) >= 1 and n.input[0] in self.shapes:
                    sh_val = list(self.shapes[n.input[0]])
                    start = int(attrs.get("start", 0))
                    end = attrs.get("end")
                    sh_slice = sh_val[start : (int(end) if end is not None else None)]
                    if self.sym_values.get(out0) != sh_slice:
                        self.sym_values[out0] = sh_slice
                        changed = True
                    new_sh = [len(sh_slice)]
                    if self._should_update_shape(out0, new_sh):
                        self.shapes[out0] = new_sh
                        changed = True
                elif op == "Gather" and len(n.input) >= 2:
                    data_sv = self.sym_values.get(n.input[0])
                    idx_sv = self.sym_values.get(n.input[1])
                    axis = int(attrs.get("axis", 0))
                    if data_sv is not None and idx_sv is not None and axis == 0:
                        picked: list[SymDim] = []
                        ok = True
                        for iv in idx_sv:
                            if isinstance(iv, int) and -len(data_sv) <= iv < len(data_sv):
                                picked.append(data_sv[iv])
                            else:
                                ok = False
                                break
                        if ok and self.sym_values.get(out0) != picked:
                            self.sym_values[out0] = picked
                            changed = True
                elif op in ("Squeeze", "Unsqueeze") and len(n.input) >= 1 and n.input[0] in self.sym_values:
                    sv = list(self.sym_values[n.input[0]])
                    if self.sym_values.get(out0) != sv:
                        self.sym_values[out0] = sv
                        changed = True
                elif op == "Concat" and len(n.input) >= 1:
                    axis = int(attrs.get("axis", 0))
                    if axis == 0 and all(
                        (i in self.sym_values or self.shapes.get(i) == [1]) for i in n.input if i
                    ):
                        joined: list[SymDim] = []
                        for i in n.input:
                            if not i:
                                continue
                            if i in self.sym_values:
                                joined.extend(self.sym_values[i])
                            else:
                                joined.append(None)
                        if any(_is_concrete_pos_int(v) or (isinstance(v, str) and v) for v in joined):
                            if self.sym_values.get(out0) != joined:
                                self.sym_values[out0] = joined
                                changed = True
                elif op == "Slice" and len(n.input) >= 3 and n.input[0] in self.sym_values:
                    sv = self.sym_values[n.input[0]]
                    st = self.sym_values.get(n.input[1])
                    en = self.sym_values.get(n.input[2])
                    if st and en and len(st) == 1 and len(en) == 1 and isinstance(st[0], int) and isinstance(en[0], int):
                        s_i, e_i = int(st[0]), int(en[0])
                        sliced = sv[s_i:e_i]
                        if self.sym_values.get(out0) != sliced:
                            self.sym_values[out0] = sliced
                            changed = True

                # Tensor shape propagation
                in0_sh = self.shapes.get(n.input[0]) if n.input else None

                if op in elem_preserve_ops and in0_sh is not None:
                    if op == "Where" and len(n.input) == 3:
                        pass  # handled under bcast_ops
                    elif self._should_update_shape(out0, in0_sh):
                        self.shapes[out0] = list(in0_sh)
                        changed = True

                if op in bcast_ops and n.input:
                    valid_inps = [self.shapes[i] for i in n.input if i in self.shapes]
                    if len(valid_inps) == len([i for i in n.input if i]):
                        merged = valid_inps[0]
                        fornxt = valid_inps[1:]
                        for osh in fornxt:
                            merged = _broadcast_shapes(merged, osh)
                        if self._should_update_shape(out0, merged):
                            self.shapes[out0] = merged
                            changed = True

                elif op in ("Linear", "MatMul", "Gemm", "DynamicQuantLinear", "QuantizedLinear") and len(n.input) >= 2:
                    a_sh = self.shapes.get(n.input[0])
                    b_sh = self.shapes.get(n.input[1])
                    if a_sh is not None and b_sh is not None and len(a_sh) >= 1 and len(b_sh) >= 2:
                        if len(a_sh) == 1 and len(b_sh) == 2:
                            res_sh = [b_sh[1]]
                        elif len(b_sh) == 2:
                            trans_b = int(attrs.get("transB", 0)) if op == "Gemm" else 0
                            last_d = b_sh[0] if trans_b else b_sh[1]
                            res_sh = list(a_sh[:-1]) + [last_d]
                        else:
                            b_prefix = _broadcast_shapes(a_sh[:-2], b_sh[:-2])
                            res_sh = b_prefix + [a_sh[-2], b_sh[-1]]
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op == "Transpose" and in0_sh is not None:
                    perm = attrs.get("perm")
                    if perm is None:
                        perm = list(reversed(range(len(in0_sh))))
                    if len(perm) == len(in0_sh):
                        res_sh = [in0_sh[p] for p in perm]
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op == "Unsqueeze" and in0_sh is not None:
                    axes = attrs.get("axes")
                    if axes is None and len(n.input) >= 2:
                        axes = self.sym_values.get(n.input[1])
                    if axes is not None and all(isinstance(a, int) for a in axes):
                        new_rank = len(in0_sh) + len(axes)
                        norm_axes = sorted(a if a >= 0 else a + new_rank for a in axes)
                        if all(0 <= a < new_rank for a in norm_axes):
                            res_sh = []
                            it = iter(in0_sh)
                            ax_set = set(norm_axes)
                            for pos in range(new_rank):
                                res_sh.append(1 if pos in ax_set else next(it))
                            if self._should_update_shape(out0, res_sh):
                                self.shapes[out0] = res_sh
                                changed = True

                elif op == "Squeeze" and in0_sh is not None:
                    axes = attrs.get("axes")
                    if axes is None and len(n.input) >= 2:
                        axes = self.sym_values.get(n.input[1])
                    if axes is None:
                        res_sh = [d for d in in0_sh if d != 1]
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True
                    elif all(isinstance(a, int) for a in axes):
                        rank = len(in0_sh)
                        ax_set = {a if a >= 0 else a + rank for a in axes}
                        res_sh = [d for idx, d in enumerate(in0_sh) if idx not in ax_set]
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op == "Concat" and n.input and all(i in self.shapes for i in n.input if i):
                    axis = int(attrs.get("axis", 0))
                    in_shapes = [self.shapes[i] for i in n.input if i]
                    rank = len(in_shapes[0])
                    if rank > 0 and all(len(s) == rank for s in in_shapes):
                        ax = axis if axis >= 0 else axis + rank
                        if 0 <= ax < rank:
                            res_sh = list(in_shapes[0])
                            for s in in_shapes[1:]:
                                for k in range(rank):
                                    if k != ax:
                                        res_sh[k] = _merge_sym_dim(res_sh[k], s[k])
                            ax_dims = [s[ax] for s in in_shapes]
                            if all(_is_concrete_pos_int(d) for d in ax_dims):
                                res_sh[ax] = sum(int(d) for d in ax_dims)
                            elif any(self._is_unk(d) for d in ax_dims):
                                res_sh[ax] = None
                            else:
                                res_sh[ax] = "+".join(str(d) for d in ax_dims)
                            if self._should_update_shape(out0, res_sh):
                                self.shapes[out0] = res_sh
                                changed = True

                elif op == "Reshape" and in0_sh is not None and len(n.input) >= 2:
                    t_spec = self.sym_values.get(n.input[1])
                    if t_spec is not None and t_spec:
                        res_sh = self._resolve_reshape(in0_sh, t_spec)
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op == "Slice" and in0_sh is not None and len(n.input) >= 3:
                    res_sh = self._resolve_slice_shape(in0_sh, n)
                    if res_sh is not None and self._should_update_shape(out0, res_sh):
                        self.shapes[out0] = res_sh
                        changed = True

                elif op == "Expand" and in0_sh is not None and len(n.input) >= 2:
                    t_spec = self.sym_values.get(n.input[1])
                    if t_spec is not None:
                        res_sh = _broadcast_shapes(in0_sh, t_spec)
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op == "Conv" and in0_sh is not None and len(n.input) >= 2:
                    w_sh = self.shapes.get(n.input[1])
                    if w_sh is not None and len(in0_sh) >= 3 and len(w_sh) == len(in0_sh):
                        res_sh = self._resolve_conv_shape(in0_sh, w_sh, attrs)
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op == "Split" and in0_sh is not None:
                    axis = int(attrs.get("axis", 0))
                    rank = len(in0_sh)
                    ax = axis if axis >= 0 else axis + rank
                    if 0 <= ax < rank:
                        split_sizes = attrs.get("split")
                        if split_sizes is None and len(n.input) >= 2:
                            split_sizes = self.sym_values.get(n.input[1])
                        num_out = len(n.output)
                        if split_sizes and len(split_sizes) == num_out:
                            for idx, o in enumerate(n.output):
                                if o:
                                    rsh = list(in0_sh)
                                    rsh[ax] = split_sizes[idx]
                                    if self._should_update_shape(o, rsh):
                                        self.shapes[o] = rsh
                                        changed = True
                        elif num_out > 0 and _is_concrete_pos_int(in0_sh[ax]) and int(in0_sh[ax]) % num_out == 0:
                            chunk = int(in0_sh[ax]) // num_out
                            for o in n.output:
                                if o:
                                    rsh = list(in0_sh)
                                    rsh[ax] = chunk
                                    if self._should_update_shape(o, rsh):
                                        self.shapes[o] = rsh
                                        changed = True

                elif op == "MergeHeads" and in0_sh is not None and len(in0_sh) == 4:
                    b, h, s, d = in0_sh
                    if _is_concrete_pos_int(h) and _is_concrete_pos_int(d):
                        res_sh = [b, s, int(h) * int(d)]
                        if self._should_update_shape(out0, res_sh):
                            self.shapes[out0] = res_sh
                            changed = True

                elif op.startswith("SplitQKV"):
                    # [B, S, QKV] -> 3x [B, H, S, head_dim] sharing identical S dim
                    num_h = attrs.get("num_heads")
                    h_dim: SymDim = int(num_h) if isinstance(num_h, int) and num_h > 0 else f"_sqkv_h_{id(n)}"
                    if in0_sh is not None and len(in0_sh) == 3:
                        b, s, qkv_d = in0_sh
                        dh: SymDim = None
                        if _is_concrete_pos_int(qkv_d) and isinstance(num_h, int) and num_h > 0 and int(qkv_d) % (3 * num_h) == 0:
                            dh = int(qkv_d) // (3 * num_h)
                    else:
                        b, s, dh = f"_sqkv_b_{id(n)}", f"_sqkv_s_{id(n)}", f"_sqkv_d_{id(n)}"
                    for o in n.output:
                        if o and self._should_update_shape(o, [b, h_dim, s, dh]):
                            self.shapes[o] = [b, h_dim, s, dh]
                            changed = True

                elif op.startswith("FeedForward") and in0_sh is not None:
                    w_sh = self.shapes.get(n.input[-1]) if len(n.input) >= 2 else None
                    if w_sh and len(w_sh) == 2:
                        res_sh = list(in0_sh[:-1]) + [w_sh[1]]
                    else:
                        res_sh = list(in0_sh)
                    if self._should_update_shape(out0, res_sh):
                        self.shapes[out0] = res_sh
                        changed = True

            if not changed:
                break

        return self.shapes, self.sym_values

    def _should_update_shape(self, tensor: str, new_sh: list[SymDim]) -> bool:
        if not new_sh:
            return False
        old_sh = self.shapes.get(tensor)
        if old_sh is None or len(old_sh) != len(new_sh):
            return True
        for o, nw in zip(old_sh, new_sh):
            if _is_concrete_pos_int(nw) and not _is_concrete_pos_int(o):
                return True
            if self._is_unk(o) and not self._is_unk(nw):
                return True
        return False

    def _resolve_reshape(self, in_sh: list[SymDim], spec: list[SymDim]) -> list[SymDim]:
        resolved: list[SymDim] = []
        neg_idx = -1
        for idx, d in enumerate(spec):
            if d == 0 and idx < len(in_sh):
                resolved.append(in_sh[idx])
            elif d == -1:
                neg_idx = idx
                resolved.append(None)
            else:
                resolved.append(d)

        if neg_idx >= 0:
            # Exact cancellation: if all concrete dims match or unknown dims align, solve -1 cleanly
            if all(_is_concrete_pos_int(d) for d in in_sh) and all(
                _is_concrete_pos_int(d) for i, d in enumerate(resolved) if i != neg_idx
            ):
                total = math.prod(int(d) for d in in_sh)
                known = math.prod(int(d) for i, d in enumerate(resolved) if i != neg_idx)
                if known > 0 and total % known == 0:
                    resolved[neg_idx] = total // known
            else:
                # Symbolic product cancellation (e.g. [sym_0, sym_1, 32] -> [-1, 32] => sym_0*sym_1)
                in_concrete = [int(d) for d in in_sh if _is_concrete_pos_int(d)]
                in_syms = [d for d in in_sh if isinstance(d, str)]
                out_concrete = [
                    int(d) for i, d in enumerate(resolved) if i != neg_idx and _is_concrete_pos_int(d)
                ]
                out_syms = [
                    d for i, d in enumerate(resolved) if i != neg_idx and isinstance(d, str)
                ]
                in_p = math.prod(in_concrete) if in_concrete else 1
                out_p = math.prod(out_concrete) if out_concrete else 1
                rem_syms = list(in_syms)
                can_cancel = True
                for s in out_syms:
                    if s in rem_syms:
                        rem_syms.remove(s)
                    else:
                        can_cancel = False
                        break
                if can_cancel and out_p > 0 and in_p % out_p == 0:
                    rem_int = in_p // out_p
                    if not rem_syms:
                        resolved[neg_idx] = rem_int
                    elif rem_int == 1 and len(rem_syms) == 1:
                        resolved[neg_idx] = rem_syms[0]
                    else:
                        parts = [str(s) for s in rem_syms] + ([str(rem_int)] if rem_int > 1 else [])
                        resolved[neg_idx] = "*".join(parts)
        return resolved

    def _resolve_slice_shape(self, in_sh: list[SymDim], n: onnx.NodeProto) -> list[SymDim] | None:
        st_sv = self.sym_values.get(n.input[1])
        en_sv = self.sym_values.get(n.input[2])
        rank = len(in_sh)
        ax_sv = (
            self.sym_values.get(n.input[3])
            if len(n.input) >= 4 and n.input[3]
            else (list(range(len(st_sv))) if st_sv is not None else None)
        )
        if st_sv is None or en_sv is None:
            if ax_sv is not None and all(isinstance(a, int) for a in ax_sv):
                res = list(in_sh)
                for a_raw in ax_sv:
                    ax = int(a_raw) if int(a_raw) >= 0 else int(a_raw) + rank
                    if 0 <= ax < rank:
                        res[ax] = None
                return res
            return [None] * rank
        step_sv = self.sym_values.get(n.input[4]) if len(n.input) >= 5 and n.input[4] else [1] * len(st_sv)
        if ax_sv is None or step_sv is None:
            return [None] * rank
        res = list(in_sh)
        for s_raw, e_raw, a_raw, st_raw in zip(st_sv, en_sv, ax_sv, step_sv):
            if not isinstance(a_raw, int):
                return [None] * rank
            ax = a_raw if a_raw >= 0 else a_raw + rank
            if not (0 <= ax < rank):
                continue
            if isinstance(s_raw, int) and isinstance(e_raw, int) and isinstance(st_raw, int) and st_raw != 0:
                if _is_concrete_pos_int(in_sh[ax]):
                    dim = int(in_sh[ax])
                    s_norm = max(0, min(dim, s_raw if s_raw >= 0 else s_raw + dim))
                    e_norm = max(0, min(dim, e_raw if e_raw >= 0 else e_raw + dim))
                    span = max(0, e_norm - s_norm)
                    res[ax] = (span + abs(st_raw) - 1) // abs(st_raw)
                elif e_raw >= 9223372036854775000 and s_raw == 0 and st_raw == 1:
                    res[ax] = in_sh[ax]
                elif s_raw >= 0 and e_raw >= 0 and e_raw < 9223372036854775000 and st_raw == 1:
                    res[ax] = max(0, e_raw - s_raw)
                else:
                    res[ax] = None
            elif s_raw == 0 and st_raw == 1 and isinstance(e_raw, str) and not e_raw.startswith("unk__"):
                res[ax] = e_raw
            else:
                res[ax] = None
        return res

    def _resolve_conv_shape(
        self, in_sh: list[SymDim], w_sh: list[SymDim], attrs: dict[str, Any]
    ) -> list[SymDim]:
        c_out = w_sh[0]
        k_sh = list(attrs.get("kernel_shape") or w_sh[2:])
        spatial = len(k_sh)
        strides = list(attrs.get("strides") or [1] * spatial)
        dilations = list(attrs.get("dilations") or [1] * spatial)
        pads = list(attrs.get("pads") or [0] * (2 * spatial))
        auto_pad = str(attrs.get("auto_pad", "NOTSET"))
        res: list[SymDim] = [in_sh[0], c_out]
        for i in range(spatial):
            in_d = in_sh[2 + i]
            if _is_concrete_pos_int(in_d) and _is_concrete_pos_int(k_sh[i]):
                s_i = int(strides[i]) if i < len(strides) else 1
                if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                    res.append((int(in_d) + s_i - 1) // s_i)
                else:
                    p_b = int(pads[i]) if i < len(pads) else 0
                    p_e = int(pads[i + spatial]) if i + spatial < len(pads) else 0
                    dil = int(dilations[i]) if i < len(dilations) else 1
                    eff_k = dil * (int(k_sh[i]) - 1) + 1
                    res.append(max(1, (int(in_d) + p_b + p_e - eff_k) // s_i + 1))
            else:
                res.append(None)
        return res
