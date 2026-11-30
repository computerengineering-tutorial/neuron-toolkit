"""Canonical Op-to-PyTorch Emitter Registry and 3-file standalone PyTorch code generator."""

from __future__ import annotations

import contextlib
import keyword
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper

from neuron_toolkit.eval.pytorch_blocks import export_standalone_blocks

_KNOWN_MACRO_PREFIXES: tuple[tuple[str, str], ...] = (
    ("ResidualBlock", "ResidualBlock"),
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
    ("AttentionKeyPaddingMask", "AttentionKeyPaddingMask"),
    ("AxialRearrange", "AxialRearrange"),
    ("MultiFieldEmbedding", "MultiFieldEmbedding"),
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


def _py_ident(raw: str, fallback: str = "x") -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", raw.strip("/"))
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = fallback
    if s[0].isdigit():
        s = f"t_{s}"
    if keyword.iskeyword(s) or s in {"self", "cls", "True", "False", "None"}:
        s = f"{s}_v"
    return s


def _semantic_attr_name(node: onnx.NodeProto, fallback: str) -> str:
    raw = node.name or (node.output[0] if node.output else fallback)
    parts = [p for p in re.split(r"[/.]+", raw) if p]
    if len(parts) >= 2:
        cand = "_".join(parts[-2:])
    elif parts:
        cand = parts[0]
    else:
        cand = fallback
    ident = _py_ident(cand, fallback).lower()
    return ident[:48]


def _extract_const_arr(node: onnx.NodeProto) -> np.ndarray | None:
    for a in node.attribute:
        if a.name == "value":
            return numpy_helper.to_array(a.t)
        if a.name == "value_int":
            return np.array(a.i, dtype=np.int64)
        if a.name == "value_ints":
            return np.array(list(a.ints), dtype=np.int64)
        if a.name == "value_float":
            return np.array(a.f, dtype=np.float32)
        if a.name == "value_floats":
            return np.array(list(a.floats), dtype=np.float32)
    return None


def _norm_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in node.attribute:
        if a.type == AttributeProto.INT:
            out[a.name] = int(a.i)
        elif a.type == AttributeProto.FLOAT:
            out[a.name] = float(a.f)
        elif a.type == AttributeProto.STRING:
            out[a.name] = a.s.decode("utf-8", errors="replace")
        elif a.type == AttributeProto.INTS:
            out[a.name] = [int(v) for v in a.ints]
        elif a.type == AttributeProto.FLOATS:
            out[a.name] = [float(v) for v in a.floats]
        elif a.type == AttributeProto.TENSOR:
            out[a.name] = numpy_helper.to_array(a.t)
    return out


_ONNX_DTYPE_TO_TORCH: dict[int, str] = {
    TensorProto.FLOAT: "torch.float32",
    TensorProto.FLOAT16: "torch.float16",
    TensorProto.BFLOAT16: "torch.bfloat16",
    TensorProto.DOUBLE: "torch.float64",
    TensorProto.INT64: "torch.int64",
    TensorProto.INT32: "torch.int32",
    TensorProto.INT16: "torch.int16",
    TensorProto.INT8: "torch.int8",
    TensorProto.UINT8: "torch.uint8",
    TensorProto.BOOL: "torch.bool",
}


@dataclass
class EmitterState:
    """Mutable lowering context accumulated while emitting PyTorch code for a graph."""

    model: onnx.ModelProto
    init_shapes: dict[str, tuple[int, ...]]
    small_consts: dict[str, np.ndarray]
    edge_shapes: dict[str, list[Any]]
    fn_map: dict[str, onnx.FunctionProto]
    env: dict[str, str] = field(default_factory=dict)
    init_lines: list[str] = field(default_factory=list)
    forward_lines: list[str] = field(default_factory=list)
    used_blocks: set[str] = field(default_factory=set)
    needs_dynamic_quant: bool = False
    registered_buffers: dict[str, tuple[tuple[int, ...], str, str]] = field(default_factory=dict)
    weight_specs: list[dict[str, Any]] = field(default_factory=list)
    custom_classes: dict[str, str] = field(default_factory=dict)
    used_attrs: set[str] = field(default_factory=set)
    used_vars: set[str] = field(default_factory=set)
    shape_sources: dict[str, str] = field(default_factory=dict)
    dim_exprs: dict[str, list[str]] = field(default_factory=dict)
    auto_scaffolded_nodes: int = 0
    total_nodes: int = 0

    def alloc_attr(self, base: str) -> str:
        name = _py_ident(base, "layer")
        if name not in self.used_attrs:
            self.used_attrs.add(name)
            return name
        idx = 1
        while f"{name}_{idx}" in self.used_attrs:
            idx += 1
        out = f"{name}_{idx}"
        self.used_attrs.add(out)
        return out

    def alloc_var(self, base: str) -> str:
        name = _py_ident(base, "v")
        if name not in self.used_vars:
            self.used_vars.add(name)
            return name
        idx = 1
        while f"{name}_{idx}" in self.used_vars:
            idx += 1
        out = f"{name}_{idx}"
        self.used_vars.add(out)
        return out

    def ensure_edge_expr(self, edge: str) -> str:
        """Resolve an ONNX edge name (activation, initializer, or inline Constant) into a Python expression."""
        if not edge:
            return "None"
        if edge in self.env:
            return self.env[edge]
        # Register ONNX initializer or inline constant as persistent buffer on the module
        if edge in self.small_consts and self.small_consts[edge].ndim == 0:
            val = self.small_consts[edge].item()
            if isinstance(val, (bool, np.bool_)):
                return "True" if bool(val) else "False"
            if isinstance(val, (int, np.integer)):
                return str(int(val))
            return repr(float(val))
        buf_name = self.alloc_attr(f"buf_{_py_ident(edge, 'c')}")
        sh = self.init_shapes.get(edge, ())
        arr = self.small_consts.get(edge)
        torch_dt = "torch.float32"
        if arr is not None:
            dt_str = str(arr.dtype)
            if dt_str == "int64":
                torch_dt = "torch.int64"
            elif dt_str == "int32":
                torch_dt = "torch.int32"
            elif dt_str == "int8":
                torch_dt = "torch.int8"
            elif dt_str == "uint8":
                torch_dt = "torch.uint8"
            elif dt_str == "bool":
                torch_dt = "torch.bool"
            elif dt_str == "float16":
                torch_dt = "torch.float16"
        self.init_lines.append(f"        self.register_buffer({buf_name!r}, torch.zeros({list(sh)}, dtype={torch_dt}))")
        self.registered_buffers[edge] = (sh, torch_dt, buf_name)
        self.weight_specs.append({"kind": "buffer", "attr": buf_name, "onnx_tensor": edge})
        self.env[edge] = f"self.{buf_name}"
        return self.env[edge]


OpEmitterFn = Callable[[onnx.NodeProto, EmitterState], bool]


class PyTorchOpEmitterRegistry:
    """Canonical Op-to-PyTorch Emitter Registry unifying standard ONNX ops & macro blocks."""

    def __init__(self) -> None:
        self._emitters: dict[str, OpEmitterFn] = {}
        self._register_builtins()

    def register(self, *op_types: str) -> Callable[[OpEmitterFn], OpEmitterFn]:
        def _dec(fn: OpEmitterFn) -> OpEmitterFn:
            for op in op_types:
                self._emitters[op] = fn
            return fn

        return _dec

    def emit(self, node: onnx.NodeProto, state: EmitterState) -> bool:
        """Emit PyTorch source lines for ``node``. Return True if deterministically emitted."""
        fn = self._emitters.get(node.op_type)
        if fn is not None and fn(node, state):
            return True
        return self._emit_function_or_fallback(node, state)

    def _emit_function_or_fallback(self, node: onnx.NodeProto, state: EmitterState) -> bool:
        matched_cls = next((cls_n for pfx, cls_n in _KNOWN_MACRO_PREFIXES if node.op_type.startswith(pfx)), None)
        macro_ctors = {
            "GatedUnit": 'GatedUnit(activation="relu")',
            "LogitsSoftCap": "LogitsSoftCap(cap=50.0)",
            "SoftmaxMatMul": "SoftmaxMatMul()",
            "ScaledDotProductAttention": "ScaledDotProductAttention()",
        }
        if matched_cls == "RMSNorm":
            return self._emit_rmsnorm(node, state)
        if matched_cls in ("SkipLayerNorm", "SkipRMSNorm"):
            return self._emit_skip_norm(node, state, rms=(matched_cls == "SkipRMSNorm"))
        if matched_cls == "Linear":
            return self._emit_linear_fn(node, state)
        if matched_cls in macro_ctors:
            state.used_blocks.add(matched_cls)
            return self._emit_macro_module(node, state, matched_cls, macro_ctors[matched_cls])

        # Unknown FunctionProto or exotic op -> clean stub module class
        fn_proto = state.fn_map.get(node.op_type)
        cls_name = _py_ident(node.op_type, "CustomBlock")
        if cls_name[0].islower():
            cls_name = cls_name[0].upper() + cls_name[1:]
        dyn_cnt = sum(1 for inp in node.input if inp and inp not in state.init_shapes and inp not in state.small_consts)
        dyn_cnt = max(1, dyn_cnt)
        if cls_name not in state.custom_classes:
            sig_args = ", ".join(f"x{i}: torch.Tensor" for i in range(dyn_cnt))
            out_cnt = max(1, len(node.output))
            ret_expr = "x0" if out_cnt == 1 else "(" + ", ".join("x0" for _ in range(out_cnt)) + ")"
            doc = f'"""TODO(llm-glue): Reconstruct ONNX op ``{node.op_type}`` ({len(fn_proto.node) if fn_proto else 1} nodes)."""'
            state.custom_classes[cls_name] = (
                f"class {cls_name}(nn.Module):\n"
                f"    {doc}\n\n"
                f"    def __init__(self, config: ModelConfig) -> None:\n"
                f"        super().__init__()\n"
                f"        self.config = config\n\n"
                f"    def forward(self, {sig_args}) -> Any:\n"
                f"        return {ret_expr}\n"
            )
        attr = state.alloc_attr(_semantic_attr_name(node, cls_name.lower()))
        state.init_lines.append(f"        self.{attr} = {cls_name}(config)")
        dyn_args = [
            state.ensure_edge_expr(inp)
            for inp in node.input
            if inp and inp not in state.init_shapes and inp not in state.small_consts
        ]
        if not dyn_args and node.input:
            dyn_args = [state.ensure_edge_expr(node.input[0])]
        lhs_vars = [state.alloc_var(f"v_{attr}_{i}" if i else attr) for i, _ in enumerate(node.output)]
        for o, v in zip(node.output, lhs_vars, strict=False):
            if o:
                state.env[o] = v
        if lhs_vars:
            state.forward_lines.append(f"        {', '.join(lhs_vars)} = self.{attr}({', '.join(dyn_args)})  # TODO: {node.op_type}")
        return False

    def _emit_macro_module(self, node: onnx.NodeProto, state: EmitterState, _block: str, ctor_expr: str) -> bool:
        attr = state.alloc_attr(_semantic_attr_name(node, _block.lower()))
        state.init_lines.append(f"        self.{attr} = {ctor_expr}")
        dyn_args = [
            state.ensure_edge_expr(inp)
            for inp in node.input
            if inp and inp not in state.init_shapes and inp not in state.small_consts
        ]
        lhs_vars = [state.alloc_var(f"{attr}_{i}" if i else attr) for i, _ in enumerate(node.output)]
        for o, v in zip(node.output, lhs_vars, strict=False):
            if o:
                state.env[o] = v
        if lhs_vars:
            state.forward_lines.append(f"        {', '.join(lhs_vars)} = self.{attr}({', '.join(dyn_args)})")
        return True

    def _emit_rmsnorm(self, node: onnx.NodeProto, state: EmitterState) -> bool:
        if len(node.input) < 2 or not node.output:
            return False
        attrs = _norm_attrs(node)
        eps = float(attrs.get("epsilon", 1e-6))
        w_name = node.input[1]
        w_sh = state.init_shapes.get(w_name, (64,))
        dim = int(w_sh[-1]) if w_sh else 64
        state.used_blocks.add("RMSNorm")
        attr = state.alloc_attr(_semantic_attr_name(node, "rms_norm"))
        state.init_lines.append(f"        self.{attr} = RMSNorm({dim}, eps={eps!r})")
        state.weight_specs.append({"kind": "norm", "attr": attr, "weight": w_name, "bias": None})
        x_expr = state.ensure_edge_expr(node.input[0])
        v = state.alloc_var(attr)
        state.env[node.output[0]] = v
        state.forward_lines.append(f"        {v} = self.{attr}({x_expr})")
        return True

    def _emit_skip_norm(self, node: onnx.NodeProto, state: EmitterState, *, rms: bool = False) -> bool:
        if len(node.input) < 3 or not node.output:
            return False
        attrs = _norm_attrs(node)
        eps = float(attrs.get("epsilon", 1e-5))
        w_name = node.input[2]
        b_name = node.input[3] if len(node.input) >= 4 and node.input[3] else None
        dim = int(state.init_shapes.get(w_name, (64,))[-1])
        ret_res = len(node.output) >= 4 and bool(node.output[3])
        cls_name = "SkipRMSNorm" if rms else "SkipLayerNorm"
        state.used_blocks.add(cls_name)
        attr = state.alloc_attr(_semantic_attr_name(node, "skip_norm"))
        state.init_lines.append(f"        self.{attr} = {cls_name}({dim}, eps={eps!r}, return_residual={ret_res!r})")
        state.weight_specs.append({"kind": "skip_norm", "attr": attr, "weight": w_name, "bias": b_name})
        x_expr = state.ensure_edge_expr(node.input[0])
        skip_expr = state.ensure_edge_expr(node.input[1])
        if ret_res:
            v_out = state.alloc_var(f"{attr}_out")
            v_res = state.alloc_var(f"{attr}_res")
            state.env[node.output[0]] = v_out
            state.env[node.output[3]] = v_res
            state.forward_lines.append(f"        {v_out}, {v_res} = self.{attr}({x_expr}, {skip_expr})")
        else:
            v_out = state.alloc_var(attr)
            state.env[node.output[0]] = v_out
            state.forward_lines.append(f"        {v_out} = self.{attr}({x_expr}, {skip_expr})")
        return True

    def _emit_linear_fn(self, node: onnx.NodeProto, state: EmitterState) -> bool:
        if len(node.input) < 2 or not node.output:
            return False
        w_name = node.input[1]
        b_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
        w_sh = state.init_shapes.get(w_name)
        if not w_sh or len(w_sh) != 2:
            return False
        in_f, out_f = int(w_sh[0]), int(w_sh[1])
        attr = state.alloc_attr(_semantic_attr_name(node, "linear"))
        state.init_lines.append(f"        self.{attr} = nn.Linear({in_f}, {out_f}, bias={b_name is not None})")
        state.weight_specs.append(
            {"kind": "linear", "attr": attr, "weight": w_name, "bias": b_name, "trans_b": False}
        )
        v = state.alloc_var(attr)
        state.env[node.output[0]] = v
        state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(node.input[0])})")
        return True

    def _register_builtins(self) -> None:
        @self.register("Conv")
        def _conv(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            w_name = node.input[1]
            b_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
            attrs = _norm_attrs(node)
            groups = int(attrs.get("group", 1))
            # Handle dynamic/computed weight tensors (e.g. DequantizeLinear -> Conv) cleanly via F.conv*
            if w_name not in state.init_shapes:
                w_expr = state.ensure_edge_expr(w_name)
                b_expr = state.ensure_edge_expr(b_name) if b_name else "None"
                strides = tuple(int(v) for v in attrs.get("strides", [1, 1]))
                dils = tuple(int(v) for v in attrs.get("dilations", [1, 1]))
                pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
                x_expr = state.ensure_edge_expr(node.input[0])
                v = state.alloc_var(_semantic_attr_name(node, "conv"))
                state.env[node.output[0]] = v
                spatial = len(strides)
                conv_fn = "F.conv1d" if spatial == 1 else "F.conv2d"
                asym = len(pads) == 2 * spatial and any(pads[i] != pads[i + spatial] for i in range(spatial))
                if asym:
                    f_pads = tuple(val for pair in reversed([(pads[i], pads[i + spatial]) for i in range(spatial)]) for val in pair)
                    x_expr = f"F.pad({x_expr}, {f_pads!r})"
                    p_arg: Any = 0 if spatial == 1 else (0, 0)
                else:
                    p_arg = pads[0] if spatial == 1 else (pads[0], pads[1] if len(pads) > 1 else pads[0])
                s_arg = strides[0] if spatial == 1 else strides
                d_arg = dils[0] if spatial == 1 else dils
                state.forward_lines.append(
                    f"        {v} = {conv_fn}({x_expr}, {w_expr}, bias={b_expr}, stride={s_arg!r}, padding={p_arg!r}, dilation={d_arg!r}, groups={groups})"
                )
                return True
            w_sh = state.init_shapes[w_name]
            out_c, in_per_g = int(w_sh[0]), int(w_sh[1])
            attrs = _norm_attrs(node)
            groups = int(attrs.get("group", 1))
            in_c = in_per_g * groups
            spatial = max(1, len(w_sh) - 2)
            k_sh = tuple(int(v) for v in w_sh[2:])
            strides = tuple(int(v) for v in attrs.get("strides", [1] * spatial))
            dils = tuple(int(v) for v in attrs.get("dilations", [1] * spatial))
            pads = [int(v) for v in attrs.get("pads", [0] * (2 * spatial))]
            asym = any(pads[i] != pads[i + spatial] for i in range(spatial))
            conv_cls = "nn.Conv1d" if spatial == 1 else "nn.Conv2d"
            pad_arg = (0 if spatial == 1 else (0, 0)) if asym else (pads[0] if spatial == 1 else (pads[0], pads[1]))
            k_arg = k_sh[0] if spatial == 1 else k_sh
            s_arg = strides[0] if spatial == 1 else strides
            d_arg = dils[0] if spatial == 1 else dils
            attr = state.alloc_attr(_semantic_attr_name(node, f"conv{spatial}d"))
            state.init_lines.append(
                f"        self.{attr} = {conv_cls}({in_c}, {out_c}, kernel_size={k_arg!r}, stride={s_arg!r}, "
                f"padding={pad_arg!r}, dilation={d_arg!r}, groups={groups}, bias={b_name is not None})"
            )
            state.weight_specs.append({"kind": "conv", "attr": attr, "weight": w_name, "bias": b_name})
            x_expr = state.ensure_edge_expr(node.input[0])
            if asym:
                f_pads = tuple(v for pair in reversed([(pads[i], pads[i + spatial]) for i in range(spatial)]) for v in pair)
                x_expr = f"F.pad({x_expr}, {f_pads!r})"
            v = state.alloc_var(attr)
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = self.{attr}({x_expr})")
            return True

        @self.register("BatchNormalization")
        def _bn(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 5 or not node.output or node.input[1] not in state.init_shapes:
                return False
            num_f = int(state.init_shapes[node.input[1]][0])
            attrs = _norm_attrs(node)
            eps = float(attrs.get("epsilon", 1e-5))
            in_sh = state.edge_shapes.get(node.input[0]) or state.edge_shapes.get(node.output[0])
            if in_sh is not None and len(in_sh) in (2, 3):
                bn_cls = "nn.BatchNorm1d"
            elif in_sh is not None and len(in_sh) == 5:
                bn_cls = "nn.BatchNorm3d"
            else:
                bn_cls = "nn.BatchNorm2d"
            attr = state.alloc_attr(_semantic_attr_name(node, "bn"))
            state.init_lines.append(f"        self.{attr} = {bn_cls}({num_f}, eps={eps!r})")
            state.weight_specs.append({
                "kind": "batchnorm",
                "attr": attr,
                "weight": node.input[1],
                "bias": node.input[2],
                "running_mean": node.input[3],
                "running_var": node.input[4],
            })
            v = state.alloc_var(attr)
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(node.input[0])})")
            return True

        @self.register("GroupNormalization")
        def _gn(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output or node.input[1] not in state.init_shapes:
                return False
            num_c = int(state.init_shapes[node.input[1]][0])
            attrs = _norm_attrs(node)
            num_g = int(attrs.get("num_groups", 1))
            eps = float(attrs.get("epsilon", 1e-5))
            attr = state.alloc_attr(_semantic_attr_name(node, "gn"))
            state.init_lines.append(f"        self.{attr} = nn.GroupNorm({num_g}, {num_c}, eps={eps!r})")
            state.weight_specs.append({
                "kind": "norm",
                "attr": attr,
                "weight": node.input[1],
                "bias": node.input[2] if len(node.input) >= 3 and node.input[2] else None,
            })
            v = state.alloc_var(attr)
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(node.input[0])})")
            return True

        @self.register("LayerNormalization")
        def _ln(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output or node.input[1] not in state.init_shapes:
                return False
            w_sh = state.init_shapes[node.input[1]]
            b_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
            attrs = _norm_attrs(node)
            eps = float(attrs.get("epsilon", 1e-5))
            norm_sh = list(w_sh) if len(w_sh) > 1 else int(w_sh[0])
            attr = state.alloc_attr(_semantic_attr_name(node, "ln"))
            state.init_lines.append(f"        self.{attr} = nn.LayerNorm({norm_sh!r}, eps={eps!r}, bias={b_name is not None})")
            state.weight_specs.append({"kind": "norm", "attr": attr, "weight": node.input[1], "bias": b_name})
            v = state.alloc_var(attr)
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(node.input[0])})")
            return True

        @self.register("RMSNormalization", "RMSNorm")
        def _rms(node: onnx.NodeProto, state: EmitterState) -> bool:
            return self._emit_rmsnorm(node, state)

        @self.register("SkipLayerNormalization", "SkipSimplifiedLayerNormalization")
        def _skip_ln(node: onnx.NodeProto, state: EmitterState) -> bool:
            return self._emit_skip_norm(node, state, rms=("Simplified" in node.op_type))

        @self.register("MatMul", "Gemm")
        def _linear_or_matmul(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            w_name = node.input[1]
            attrs = _norm_attrs(node)
            if w_name in state.init_shapes and len(state.init_shapes[w_name]) == 2:
                w_sh = state.init_shapes[w_name]
                trans_b = bool(attrs.get("transB", 0)) if node.op_type == "Gemm" else False
                out_f, in_f = (int(w_sh[0]), int(w_sh[1])) if trans_b else (int(w_sh[1]), int(w_sh[0]))
                b_name = node.input[2] if (node.op_type == "Gemm" and len(node.input) >= 3 and node.input[2]) else None
                attr = state.alloc_attr(_semantic_attr_name(node, "fc"))
                state.init_lines.append(f"        self.{attr} = nn.Linear({in_f}, {out_f}, bias={b_name is not None})")
                state.weight_specs.append(
                    {"kind": "linear", "attr": attr, "weight": w_name, "bias": b_name, "trans_b": trans_b}
                )
                v = state.alloc_var(attr)
                state.env[node.output[0]] = v
                state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(node.input[0])})")
                return True
            a_expr = state.ensure_edge_expr(node.input[0])
            b_expr = state.ensure_edge_expr(w_name)
            if node.op_type == "Gemm" and bool(attrs.get("transB", 0)):
                b_expr = f"{b_expr}.transpose(-2, -1)"
            v = state.alloc_var("mm")
            state.env[node.output[0]] = v
            if node.op_type == "Gemm" and len(node.input) >= 3 and node.input[2]:
                c_expr = state.ensure_edge_expr(node.input[2])
                state.forward_lines.append(f"        {v} = torch.matmul({a_expr}, {b_expr}) + {c_expr}")
            else:
                state.forward_lines.append(f"        {v} = torch.matmul({a_expr}, {b_expr})")
            return True

        @self.register("DynamicQuantizeMatMul")
        def _dqmm(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 3 or not node.output or node.input[1] not in state.init_shapes:
                return False
            w_name, sc_name = node.input[1], node.input[2]
            zp_name = node.input[3] if len(node.input) >= 4 and node.input[3] else None
            b_name = node.input[4] if len(node.input) >= 5 and node.input[4] else None
            w_sh = state.init_shapes[w_name]
            in_f, out_f = int(w_sh[0]), int(w_sh[1])
            state.needs_dynamic_quant = True
            attr = state.alloc_attr(_semantic_attr_name(node, "qfc"))
            state.init_lines.append(
                f"        self.{attr} = DynamicQuantizedLinear({in_f}, {out_f}, has_bias={b_name is not None}, simulate_dynamic_quant=True)"
            )
            state.weight_specs.append({
                "kind": "dq_linear",
                "attr": attr,
                "weight_q": w_name,
                "weight_scale": sc_name,
                "weight_zero_point": zp_name,
                "bias": b_name,
            })
            v = state.alloc_var(attr)
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(node.input[0])})")
            return True

        # Elementwise & unary activations
        simple_unary = {
            "Relu": "F.relu({x})",
            "Relu6": "F.relu6({x})",
            "Sigmoid": "torch.sigmoid({x})",
            "Tanh": "torch.tanh({x})",
            "SiLU": "F.silu({x})",
            "Swish": "F.silu({x})",
            "ScaledSiLU": "F.silu({x})",
            "HardSwish": "F.hardswish({x})",
            "Mish": "F.mish({x})",
            "Gelu": "F.gelu({x})",
            "FastGelu": "F.gelu({x}, approximate='tanh')",
            "Erf": "torch.erf({x})",
            "Sqrt": "torch.sqrt({x})",
            "Exp": "torch.exp({x})",
            "Log": "torch.log({x})",
            "Abs": "torch.abs({x})",
            "Neg": "-({x})",
            "Sin": "torch.sin({x})",
            "Cos": "torch.cos({x})",
            "Not": "torch.logical_not({x})",
            "Identity": "{x}",
            "Dropout": "{x}",
        }
        for op_n, tmpl in simple_unary.items():

            def _make_unary(template: str) -> OpEmitterFn:
                def _fn(node: onnx.NodeProto, state: EmitterState) -> bool:
                    if not node.input or not node.output:
                        return False
                    x_e = state.ensure_edge_expr(node.input[0])
                    if template == "{x}":
                        state.env[node.output[0]] = x_e
                        return True
                    v = state.alloc_var(node.op_type.lower())
                    state.env[node.output[0]] = v
                    state.forward_lines.append(f"        {v} = " + template.format(x=x_e))
                    return True

                return _fn

            self._emitters[op_n] = _make_unary(tmpl)

        @self.register("LeakyRelu")
        def _lrelu(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            alpha = float(_norm_attrs(node).get("alpha", 0.01))
            v = state.alloc_var("lrelu")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = F.leaky_relu({state.ensure_edge_expr(node.input[0])}, negative_slope={alpha!r})")
            return True

        @self.register("BiasGelu")
        def _bgelu(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            v = state.alloc_var("bias_gelu")
            state.env[node.output[0]] = v
            state.forward_lines.append(
                f"        {v} = F.gelu({state.ensure_edge_expr(node.input[0])} + {state.ensure_edge_expr(node.input[1])})"
            )
            return True

        @self.register("Softmax", "LogSoftmax")
        def _softmax(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            axis = int(_norm_attrs(node).get("axis", -1))
            fn_name = "F.log_softmax" if node.op_type == "LogSoftmax" else "F.softmax"
            v = state.alloc_var(node.op_type.lower())
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = {fn_name}({state.ensure_edge_expr(node.input[0])}, dim={axis})")
            return True

        @self.register("Clip")
        def _clip(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            min_e = state.ensure_edge_expr(node.input[1]) if len(node.input) >= 2 and node.input[1] else "None"
            max_e = state.ensure_edge_expr(node.input[2]) if len(node.input) >= 3 and node.input[2] else "None"
            v = state.alloc_var("clip")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = torch.clamp({state.ensure_edge_expr(node.input[0])}, min={min_e}, max={max_e})")
            return True

        # Binary ops
        bin_ops = {
            "Add": "({a} + {b})",
            "Sub": "({a} - {b})",
            "Mul": "({a} * {b})",
            "Div": "({a} / {b})",
            "Pow": "torch.pow({a}, {b})",
            "Min": "torch.minimum({a}, {b})",
            "Max": "torch.maximum({a}, {b})",
            "Equal": "({a} == {b})",
            "Greater": "({a} > {b})",
            "Less": "({a} < {b})",
            "And": "torch.logical_and({a}, {b})",
            "Or": "torch.logical_or({a}, {b})",
            "Xor": "torch.logical_xor({a}, {b})",
        }
        for op_n, tmpl in bin_ops.items():

            def _make_bin(template: str) -> OpEmitterFn:
                def _fn(node: onnx.NodeProto, state: EmitterState) -> bool:
                    if len(node.input) < 2 or not node.output:
                        return False
                    a_e = state.ensure_edge_expr(node.input[0])
                    b_e = state.ensure_edge_expr(node.input[1])
                    v = state.alloc_var(node.op_type.lower())
                    state.env[node.output[0]] = v
                    state.forward_lines.append(f"        {v} = " + template.format(a=a_e, b=b_e))
                    return True

                return _fn

            self._emitters[op_n] = _make_bin(tmpl)

        @self.register("Where")
        def _where(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 3 or not node.output:
                return False
            c_e = state.ensure_edge_expr(node.input[0])
            x_e = state.ensure_edge_expr(node.input[1])
            y_e = state.ensure_edge_expr(node.input[2])
            v = state.alloc_var("where")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = torch.where({c_e}.bool(), {x_e}, {y_e})")
            return True

        @self.register("Cast")
        def _cast(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            to_id = int(_norm_attrs(node).get("to", TensorProto.FLOAT))
            dt = _ONNX_DTYPE_TO_TORCH.get(to_id, "torch.float32")
            v = state.alloc_var("cast")
            state.env[node.output[0]] = v
            if node.input[0] in state.dim_exprs:
                state.dim_exprs[node.output[0]] = list(state.dim_exprs[node.input[0]])
            state.forward_lines.append(f"        {v} = {state.ensure_edge_expr(node.input[0])}.to({dt})")
            return True

        # Pooling ops
        @self.register("GlobalAveragePool")
        def _gap(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            v = state.alloc_var("gap")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = {x_e}.mean(dim=tuple(range(2, {x_e}.ndim)), keepdim=True)")
            return True

        @self.register("MaxPool", "AveragePool")
        def _pool(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            attrs = _norm_attrs(node)
            k_sh = tuple(int(x) for x in attrs.get("kernel_shape", [2, 2]))
            strides = tuple(int(x) for x in attrs.get("strides", k_sh))
            pads = [int(x) for x in attrs.get("pads", [0] * (2 * len(k_sh)))]
            spatial = len(k_sh)
            fn_p = "F.max_pool1d" if (node.op_type == "MaxPool" and spatial == 1) else (
                "F.max_pool2d" if node.op_type == "MaxPool" else (
                    "F.avg_pool1d" if spatial == 1 else "F.avg_pool2d"
                )
            )
            k_a = k_sh[0] if spatial == 1 else k_sh
            s_a = strides[0] if spatial == 1 else strides
            p_a = pads[0] if spatial == 1 else (pads[0], pads[1])
            v = state.alloc_var("pool")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = {fn_p}({state.ensure_edge_expr(node.input[0])}, kernel_size={k_a!r}, stride={s_a!r}, padding={p_a!r})")
            return True

        # Shape & tensor movement ops (pure tensor ops, zero .tolist()/.item())
        @self.register("Transpose")
        def _transpose(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            perm = _norm_attrs(node).get("perm")
            x_e = state.ensure_edge_expr(node.input[0])
            v = state.alloc_var("tr")
            state.env[node.output[0]] = v
            if perm:
                state.forward_lines.append(f"        {v} = {x_e}.permute({', '.join(str(p) for p in perm)})")
            else:
                state.forward_lines.append(f"        {v} = {x_e}.permute(*reversed(range({x_e}.ndim)))")
            return True

        @self.register("Flatten")
        def _flatten(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            axis = int(_norm_attrs(node).get("axis", 1))
            v = state.alloc_var("flat")
            state.env[node.output[0]] = v
            x_e = state.ensure_edge_expr(node.input[0])
            if axis == 0:
                state.forward_lines.append(f"        {v} = {x_e}.reshape(1, -1)")
            else:
                state.forward_lines.append(f"        {v} = torch.flatten({x_e}, start_dim={axis})")
            return True

        @self.register("Unsqueeze")
        def _unsq(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            axes = _norm_attrs(node).get("axes")
            if axes is None and len(node.input) >= 2 and node.input[1] in state.small_consts:
                axes = [int(v) for v in state.small_consts[node.input[1]].ravel().tolist()]
            if axes is None:
                return False
            v = state.alloc_var("unsq")
            state.env[node.output[0]] = v
            if node.input[0] in state.dim_exprs:
                state.dim_exprs[node.output[0]] = list(state.dim_exprs[node.input[0]])
            cur = x_e
            for ax in sorted(axes):
                cur = f"{cur}.unsqueeze({int(ax)})"
            state.forward_lines.append(f"        {v} = {cur}")
            return True

        @self.register("Squeeze")
        def _sq(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            axes = _norm_attrs(node).get("axes")
            if axes is None and len(node.input) >= 2 and node.input[1] in state.small_consts:
                axes = [int(v) for v in state.small_consts[node.input[1]].ravel().tolist()]
            v = state.alloc_var("sq")
            state.env[node.output[0]] = v
            if node.input[0] in state.dim_exprs:
                state.dim_exprs[node.output[0]] = list(state.dim_exprs[node.input[0]])
            if axes is None:
                state.forward_lines.append(f"        {v} = {x_e}.squeeze()")
            else:
                cur = x_e
                for ax in sorted(axes, reverse=True):
                    cur = f"{cur}.squeeze({int(ax)})"
                state.forward_lines.append(f"        {v} = {cur}")
            return True

        @self.register("Where")
        def _where(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 3 or not node.output:
                return False
            c_e = state.ensure_edge_expr(node.input[0])
            x_e = state.ensure_edge_expr(node.input[1])
            y_e = state.ensure_edge_expr(node.input[2])
            v = state.alloc_var("wh")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = torch.where({c_e}.bool(), {x_e}, {y_e})")
            return True

        @self.register("Shape")
        def _shape(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            v = state.alloc_var("sh")
            state.env[node.output[0]] = v
            state.shape_sources[node.output[0]] = x_e
            in_sh = state.edge_shapes.get(node.input[0])
            if in_sh is not None:
                state.dim_exprs[node.output[0]] = [f"{x_e}.shape[{i}]" for i in range(len(in_sh))]
            state.forward_lines.append(f"        {v} = torch.as_tensor({x_e}.shape, dtype=torch.int64, device={x_e}.device)")
            return True

        @self.register("Range")
        def _range(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 3 or not node.output:
                return False
            s_e = state.ensure_edge_expr(node.input[0])
            l_e = state.ensure_edge_expr(node.input[1])
            d_e = state.ensure_edge_expr(node.input[2])
            v = state.alloc_var("rng")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = torch.arange({s_e}, {l_e}, {d_e})")
            return True

        @self.register("Tile")
        def _tile(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            rep_arr = state.small_consts.get(node.input[1])
            v = state.alloc_var("tile")
            state.env[node.output[0]] = v
            if rep_arr is not None:
                reps = [int(r) for r in rep_arr.ravel().tolist()]
                state.forward_lines.append(f"        {v} = {x_e}.repeat({', '.join(str(r) for r in reps)})")
            else:
                r_e = state.ensure_edge_expr(node.input[1])
                state.forward_lines.append(f"        {v} = {x_e}.repeat(*{r_e})")
            return True

        @self.register("Expand")
        def _expand(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            sh_arr = state.small_consts.get(node.input[1])
            v = state.alloc_var("exp")
            state.env[node.output[0]] = v
            if sh_arr is not None:
                dims = [int(d) for d in sh_arr.ravel().tolist()]
                dims_tuple = ", ".join(str(d) for d in dims) + ("," if len(dims) == 1 else "")
                state.forward_lines.append(
                    f"        {v} = torch.as_tensor({x_e}).expand(torch.broadcast_shapes(torch.as_tensor({x_e}).shape, ({dims_tuple})))"
                )
            elif node.input[1] in state.dim_exprs:
                dims_expr = ", ".join(state.dim_exprs[node.input[1]]) + ("," if len(state.dim_exprs[node.input[1]]) == 1 else "")
                state.forward_lines.append(
                    f"        {v} = torch.as_tensor({x_e}).expand(torch.broadcast_shapes(torch.as_tensor({x_e}).shape, ({dims_expr})))"
                )
            else:
                sh_e = state.ensure_edge_expr(node.input[1])
                state.forward_lines.append(f"        {v} = torch.as_tensor({x_e}).expand(*{sh_e})")
            return True

        @self.register("Slice")
        def _slice(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 3 or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            starts = state.small_consts.get(node.input[1])
            ends = state.small_consts.get(node.input[2])
            axes = state.small_consts.get(node.input[3]) if len(node.input) >= 4 and node.input[3] else None
            steps = state.small_consts.get(node.input[4]) if len(node.input) >= 5 and node.input[4] else None
            if starts is None or ends is None:
                return False
            st_list = [int(s) for s in starts.ravel().tolist()]
            en_list = [int(e) for e in ends.ravel().tolist()]
            ax_list = [int(a) for a in axes.ravel().tolist()] if axes is not None else list(range(len(st_list)))
            sp_list = [int(p) for p in steps.ravel().tolist()] if steps is not None else [1] * len(st_list)
            if any(p != 1 for p in sp_list):
                return False
            v = state.alloc_var("slc")
            state.env[node.output[0]] = v
            if (
                node.input[0] in state.shape_sources
                and len(st_list) == 1
                and ax_list == [0]
                and en_list[0] > st_list[0]
            ):
                src_expr = state.shape_sources[node.input[0]]
                state.dim_exprs[node.output[0]] = [
                    f"{src_expr}.shape[{idx}]" for idx in range(st_list[0], en_list[0])
                ]
            cur = x_e
            for st, en, ax in zip(st_list, en_list, ax_list, strict=False):
                # Clamp huge INT_MAX/INT_MIN ONNX slice bounds cleanly
                en_expr = f"{cur}.shape[{ax}]" if en >= 2**31 - 1 else str(en)
                st_expr = "0" if st <= -(2**31) else str(st)
                if ax == 0:
                    cur = f"{cur}[{st_expr}:{en_expr}]"
                else:
                    prefix = ", ".join(":" for _ in range(ax))
                    cur = f"{cur}[{prefix}, {st_expr}:{en_expr}]"
            state.forward_lines.append(f"        {v} = {cur}")
            return True

        @self.register("Reshape")
        def _reshape(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            x_e = state.ensure_edge_expr(node.input[0])
            sh_arr = state.small_consts.get(node.input[1])
            if sh_arr is not None:
                target_dims = [int(d) for d in sh_arr.ravel().tolist()]
                # Replace ONNX allowzero=0 '0' dims with symbolic x.shape[i] expressions
                dim_exprs = [
                    (f"{x_e}.shape[{i}]" if d == 0 else str(d))
                    for i, d in enumerate(target_dims)
                ]
            elif node.input[1] in state.dim_exprs:
                dim_exprs = [
                    (f"{x_e}.shape[{i}]" if d == "0" else d)
                    for i, d in enumerate(state.dim_exprs[node.input[1]])
                ]
            else:
                return False
            v = state.alloc_var("rsh")
            state.env[node.output[0]] = v
            state.forward_lines.append(f"        {v} = {x_e}.reshape({', '.join(dim_exprs)})")
            return True

        @self.register("Concat")
        def _concat(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            axis = int(_norm_attrs(node).get("axis", 0))
            parts = ", ".join(state.ensure_edge_expr(i) for i in node.input if i)
            v = state.alloc_var("cat")
            state.env[node.output[0]] = v
            if axis == 0:
                combined_dims: list[str] = []
                can_track = True
                for inp in node.input:
                    if not inp:
                        continue
                    if inp in state.dim_exprs:
                        combined_dims.extend(state.dim_exprs[inp])
                    elif inp in state.small_consts and state.small_consts[inp].ndim == 1:
                        combined_dims.extend(str(int(d)) for d in state.small_consts[inp].ravel().tolist())
                    else:
                        can_track = False
                        break
                if can_track and combined_dims:
                    state.dim_exprs[node.output[0]] = combined_dims
            state.forward_lines.append(f"        {v} = torch.cat([{parts}], dim={axis})")
            return True

        @self.register("Split")
        def _split(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            attrs = _norm_attrs(node)
            axis = int(attrs.get("axis", 0))
            x_e = state.ensure_edge_expr(node.input[0])
            split_sizes = attrs.get("split")
            if split_sizes is None and len(node.input) >= 2 and node.input[1] in state.small_consts:
                split_sizes = [int(s) for s in state.small_consts[node.input[1]].ravel().tolist()]
            lhs = [state.alloc_var(f"sp_{i}") for i, _ in enumerate(node.output)]
            for o, var in zip(node.output, lhs, strict=False):
                if o:
                    state.env[o] = var
            if split_sizes:
                state.forward_lines.append(f"        {', '.join(lhs)} = torch.split({x_e}, {list(split_sizes)!r}, dim={axis})")
            else:
                state.forward_lines.append(f"        {', '.join(lhs)} = torch.chunk({x_e}, {len(node.output)}, dim={axis})")
            return True

        @self.register("Gather")
        def _gather(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            axis = int(_norm_attrs(node).get("axis", 0))
            data_name, idx_name = node.input[0], node.input[1]
            # Idiomatic nn.Embedding when data is 2D initializer weight and axis == 0
            if axis == 0 and data_name in state.init_shapes and len(state.init_shapes[data_name]) == 2:
                vocab, emb_d = state.init_shapes[data_name]
                attr = state.alloc_attr(_semantic_attr_name(node, "embedding"))
                state.init_lines.append(f"        self.{attr} = nn.Embedding({int(vocab)}, {int(emb_d)})")
                state.weight_specs.append({"kind": "embedding", "attr": attr, "weight": data_name})
                v = state.alloc_var(attr)
                state.env[node.output[0]] = v
                state.forward_lines.append(f"        {v} = self.{attr}({state.ensure_edge_expr(idx_name)}.long())")
                return True
            data_e = state.ensure_edge_expr(data_name)
            idx_e = state.ensure_edge_expr(idx_name)
            v = state.alloc_var("gath")
            state.env[node.output[0]] = v
            if axis == 0:
                state.forward_lines.append(f"        {v} = {data_e}[{idx_e}.long()]")
            else:
                slices = ", ".join([":"] * axis) + f", {idx_e}.long()"
                state.forward_lines.append(f"        {v} = {data_e}[{slices}]")
            return True

        @self.register("ReduceMean", "ReduceSum")
        def _reduce(node: onnx.NodeProto, state: EmitterState) -> bool:
            if not node.input or not node.output:
                return False
            attrs = _norm_attrs(node)
            keepdims = bool(attrs.get("keepdims", 1))
            axes = attrs.get("axes")
            if axes is None and len(node.input) >= 2 and node.input[1] in state.small_consts:
                axes = [int(a) for a in state.small_consts[node.input[1]].ravel().tolist()]
            x_e = state.ensure_edge_expr(node.input[0])
            fn_r = "mean" if node.op_type == "ReduceMean" else "sum"
            v = state.alloc_var("red")
            state.env[node.output[0]] = v
            if axes is not None:
                state.forward_lines.append(f"        {v} = {x_e}.{fn_r}(dim={tuple(axes)!r}, keepdim={keepdims!r})")
            else:
                state.forward_lines.append(f"        {v} = {x_e}.{fn_r}(keepdim={keepdims!r})")
            return True

        @self.register("DequantizeLinear")
        def _dequant_lin(node: onnx.NodeProto, state: EmitterState) -> bool:
            if len(node.input) < 2 or not node.output:
                return False
            w_e = state.ensure_edge_expr(node.input[0])
            sc_e = state.ensure_edge_expr(node.input[1])
            zp_e = state.ensure_edge_expr(node.input[2]) if len(node.input) >= 3 and node.input[2] else "0"
            v = state.alloc_var("deq")
            state.env[node.output[0]] = v
            axis = _norm_attrs(node).get("axis")
            if axis is not None and node.input[0] in state.init_shapes:
                rank = len(state.init_shapes[node.input[0]])
                ax = int(axis) if int(axis) >= 0 else int(axis) + rank
                bsh = [1 if i != ax else -1 for i in range(rank)]
                if node.input[1] in state.init_shapes and len(state.init_shapes[node.input[1]]) == 1:
                    sc_e = f"{sc_e}.reshape({bsh!r})"
                if len(node.input) >= 3 and node.input[2] in state.init_shapes and len(state.init_shapes[node.input[2]]) == 1:
                    zp_e = f"{zp_e}.reshape({bsh!r})"
            def _as_float_expr(expr: str) -> str:
                try:
                    float(expr)
                    return expr
                except ValueError:
                    return f"{expr}.float()"

            zp_float = _as_float_expr(zp_e)
            sc_float = _as_float_expr(sc_e)
            state.forward_lines.append(f"        {v} = ({w_e}.float() - {zp_float}) * {sc_float}")
            return True


_DYNAMIC_QUANT_STANDALONE_SRC = '''class DynamicQuantizedLinear(nn.Module):
    """Standalone PyTorch implementation of ``DynamicQuantizeMatMul`` (+ optional bias)."""

    def __init__(self, in_features: int, out_features: int, *, has_bias: bool = False, simulate_dynamic_quant: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.simulate_dynamic_quant = simulate_dynamic_quant
        self.register_buffer("weight_q", torch.zeros((in_features, out_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("weight_zero_point", torch.zeros((), dtype=torch.int8))
        if has_bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        for buf_name in ("weight_q", "weight_scale", "weight_zero_point"):
            key = prefix + buf_name
            if key in state_dict:
                val = state_dict[key]
                cur = getattr(self, buf_name, None)
                if cur is None or tuple(cur.shape) != tuple(val.shape) or cur.dtype != val.dtype:
                    self.register_buffer(buf_name, torch.empty_like(val, device=self.weight_q.device))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def to_float_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        eff_dtype = dtype or (self.bias.dtype if self.bias is not None else torch.float32)
        lin = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, dtype=eff_dtype)
        w_deq = ((self.weight_q.to(eff_dtype) - self.weight_zero_point.to(eff_dtype)) * self.weight_scale.to(eff_dtype)).t().contiguous()
        with torch.no_grad():
            lin.weight.copy_(w_deq.to(device=lin.weight.device))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.detach().to(dtype=eff_dtype, device=lin.bias.device))
        return lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_deq = (self.weight_q.to(torch.float32) - self.weight_zero_point.to(torch.float32)) * self.weight_scale.to(torch.float32)
        if self.simulate_dynamic_quant:
            x_f = x.to(torch.float32)
            x_min = torch.clamp(x_f.min(), max=0.0)
            x_max = torch.clamp(x_f.max(), min=0.0)
            x_scale = torch.clamp((x_max - x_min) / 255.0, min=1e-8)
            x_zp = torch.round(-x_min / x_scale).clamp(0.0, 255.0)
            x_deq = (torch.round(x_f / x_scale + x_zp).clamp(0.0, 255.0) - x_zp) * x_scale
            out = torch.matmul(x_deq, w_deq)
        else:
            out = torch.matmul(x.to(torch.float32), w_deq)
        if self.bias is not None:
            out = out + self.bias.to(torch.float32)
        return out.to(out_dtype)
'''


@dataclass
class GeneratedProjectCode:
    """Container holding the 3 decoupled generated artifacts and build telemetry."""

    model_name: str
    model_class_name: str
    model_py: str
    loader_py: str
    test_py: str
    config_dict: dict[str, Any]
    weight_specs: list[dict[str, Any]]
    auto_scaffolded_nodes: int
    total_nodes: int

    @property
    def auto_coverage_ratio(self) -> float:
        return self.auto_scaffolded_nodes / max(1, self.total_nodes)


def synthesize_pytorch_code(
    model: onnx.ModelProto,
    *,
    model_name: str = "reconstructed_model",
    onnx_path_hint: str | Path | None = None,
) -> GeneratedProjectCode:
    """Deterministically compile an ONNX ``ModelProto`` into 3 decoupled PyTorch files."""
    graph = model.graph
    init_names = {i.name for i in graph.initializer}
    init_shapes = {i.name: tuple(int(d) for d in i.dims) for i in graph.initializer}
    small_consts: dict[str, np.ndarray] = {}
    for i in graph.initializer:
        prod = 1
        for d in i.dims:
            prod *= max(1, int(d))
        if prod <= 256:
            with contextlib.suppress(Exception):
                small_consts[i.name] = numpy_helper.to_array(i)
    for n in graph.node:
        if n.op_type == "Constant" and n.output:
            arr = _extract_const_arr(n)
            if arr is not None:
                init_shapes[n.output[0]] = tuple(int(d) for d in arr.shape)
                if arr.size <= 256:
                    small_consts[n.output[0]] = arr

    graph_inputs = [i for i in graph.input if i.name not in init_names]
    edge_shapes: dict[str, list[Any]] = {}
    inferred_model = model
    try:
        from neuron_toolkit.eval.onnx_test import strip_undefined_value_info

        inferred_model = onnx.shape_inference.infer_shapes(strip_undefined_value_info(model))
    except Exception:
        inferred_model = model
    for vi in list(inferred_model.graph.input) + list(inferred_model.graph.value_info) + list(inferred_model.graph.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            edge_shapes[vi.name] = [
                (d.dim_value if d.dim_value > 0 else (d.dim_param or -1))
                for d in vi.type.tensor_type.shape.dim
            ]

    state = EmitterState(
        model=model,
        init_shapes=init_shapes,
        small_consts=small_consts,
        edge_shapes=edge_shapes,
        fn_map={f.name: f for f in model.functions},
    )

    fwd_params: list[str] = []
    for inp in graph_inputs:
        pname = state.alloc_var(_py_ident(inp.name, "x"))
        state.env[inp.name] = pname
        fwd_params.append(f"{pname}: torch.Tensor")

    registry = PyTorchOpEmitterRegistry()
    # Filter Constant nodes cleanly (handled lazily by ensure_edge_expr)
    compute_nodes = [n for n in graph.node if n.op_type != "Constant"]
    state.total_nodes = len(compute_nodes)
    for n in compute_nodes:
        if registry.emit(n, state):
            state.auto_scaffolded_nodes += 1

    out_exprs = [state.ensure_edge_expr(o.name) for o in graph.output]
    if len(out_exprs) == 1:
        ret_stmt = f"        return {out_exprs[0]}"
        ret_type = "torch.Tensor"
    else:
        ret_stmt = f"        return ({', '.join(out_exprs)})"
        ret_type = "tuple[torch.Tensor, ...]"

    # Build config_dict & ModelConfig fields
    config_dict: dict[str, Any] = {
        "model_name": model_name,
        "num_inputs": len(graph_inputs),
        "num_outputs": len(graph.output),
    }
    first_conv = next((s for s in state.weight_specs if s["kind"] == "conv"), None)
    if first_conv and first_conv["weight"] in init_shapes:
        config_dict["stem_out_channels"] = int(init_shapes[first_conv["weight"]][0])
    first_emb = next((s for s in state.weight_specs if s["kind"] == "embedding"), None)
    if first_emb and first_emb["weight"] in init_shapes:
        config_dict["vocab_size"] = int(init_shapes[first_emb["weight"]][0])
        config_dict["embed_dim"] = int(init_shapes[first_emb["weight"]][1])

    cls_camel = "".join(p.capitalize() for p in re.split(r"[^a-zA-Z0-9]+", model_name) if p) or "ReconstructedModel"
    if cls_camel[0].isdigit():
        cls_camel = f"Model{cls_camel}"

    blocks_src = export_standalone_blocks(sorted(state.used_blocks)) if state.used_blocks else ""
    dq_src = _DYNAMIC_QUANT_STANDALONE_SRC if state.needs_dynamic_quant else ""
    custom_cls_src = "\n\n".join(state.custom_classes.values())
    helper_blocks = "\n\n".join(p for p in (dq_src, blocks_src, custom_cls_src) if p.strip())

    cfg_fields = "\n".join(f"    {k}: {type(v).__name__} = {v!r}" for k, v in config_dict.items())
    init_body = "\n".join(state.init_lines) if state.init_lines else "        pass"
    fwd_body = "\n".join(state.forward_lines) if state.forward_lines else ""

    to_float_body = (
        "        import copy\n"
        "        m = copy.deepcopy(self)\n"
        "        for name, child in list(m.named_children()):\n"
        "            if hasattr(child, 'to_float_linear'):\n"
        "                setattr(m, name, child.to_float_linear())\n"
        "            elif hasattr(child, 'to_float'):\n"
        "                setattr(m, name, child.to_float())\n"
        "        return m\n"
    )

    model_py = f'''"""Standalone pure-PyTorch module for {model_name} (zero ONNX/neuron_toolkit dependencies)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


@dataclass
class ModelConfig:
    """Serializable configuration for {cls_camel}."""

{cfg_fields}

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{{k: v for k, v in data.items() if k in cls.__dataclass_fields__}})

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


{helper_blocks}


class {cls_camel}(nn.Module):
    """Pure standalone PyTorch architecture reconstructed from ONNX."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
{init_body}

    def to_float(self) -> {cls_camel}:
        """Convert quantized submodules into float nn.Linear/nn.Conv2d equivalents."""
{to_float_body}
    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir_or_weights: str | Path,
        *,
        config_path: str | Path | None = None,
        dequantize: bool = False,
        strict: bool = True,
        map_location: str = "cpu",
    ) -> {cls_camel}:
        """Load standalone checkpoint weights via ``load_state_dict(strict=True)``."""
        p = Path(checkpoint_dir_or_weights)
        if p.is_dir():
            cfg_p = Path(config_path) if config_path else (p / "{model_name}_config.json")
            w_p = p / "{model_name}.safetensors"
            if not w_p.exists():
                w_p = p / "{model_name}.pt"
        else:
            w_p = p
            cfg_p = Path(config_path) if config_path else p.with_name(f"{{p.stem}}_config.json")

        cfg = ModelConfig.from_json(cfg_p) if cfg_p.exists() else ModelConfig()
        mod = cls(cfg)
        if w_p.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(w_p), device=map_location)
        else:
            state = torch.load(str(w_p), map_location=map_location, weights_only=True)
        mod.load_state_dict(state, strict=strict)
        if dequantize:
            mod = mod.to_float()
        mod.eval()
        return mod

    def forward(self, {", ".join(fwd_params) if fwd_params else "x: torch.Tensor"}) -> {ret_type}:
{fwd_body}
{ret_stmt}
'''

    spec_py = repr(state.weight_specs)
    loader_py = f'''"""ONNX -> PyTorch checkpoint loader & safetensors exporter for {model_name}."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from {model_name} import ModelConfig, {cls_camel}

from neuron_toolkit import NeuronGraph
from neuron_toolkit.eval import export_pytorch_weights

WEIGHT_SPECS: list[dict[str, Any]] = {spec_py}


def _t(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(arr, copy=True))


def build_and_load_from_onnx(onnx_path: str | Path) -> {cls_camel}:
    """Extract initializers cleanly from ONNX and populate {cls_camel} via strict state_dict."""
    import onnx as _onnx
    from onnx import numpy_helper as _np_helper

    graph = NeuronGraph.load(str(onnx_path))
    tmap = graph.tensor_map
    const_map: dict[str, np.ndarray] = {{}}
    for node in graph._backend.model.graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    const_map[node.output[0]] = _np_helper.to_array(attr.t)
    model = {cls_camel}(ModelConfig())

    _get = lambda k: tmap[k] if k in tmap else const_map[k]
    with torch.no_grad():
        for spec in WEIGHT_SPECS:
            kind = spec["kind"]
            mod = getattr(model, spec["attr"], None)
            if mod is None and kind != "buffer":
                continue
            if kind == "conv":
                mod.weight.copy_(_t(_get(spec["weight"])))
                if spec.get("bias") and mod.bias is not None:
                    mod.bias.copy_(_t(_get(spec["bias"])))
            elif kind == "linear":
                w = np.array(_get(spec["weight"]), copy=True)
                w_pt = w if spec.get("trans_b") else np.ascontiguousarray(w.T)
                mod.weight.copy_(torch.from_numpy(w_pt))
                if spec.get("bias") and mod.bias is not None:
                    mod.bias.copy_(_t(_get(spec["bias"])))
            elif kind == "dq_linear":
                mod.register_buffer("weight_q", _t(_get(spec["weight_q"])))
                mod.register_buffer("weight_scale", _t(_get(spec["weight_scale"])).to(torch.float32))
                zp = _t(_get(spec["weight_zero_point"])) if spec.get("weight_zero_point") else torch.zeros((), dtype=torch.int8)
                mod.register_buffer("weight_zero_point", zp)
                if spec.get("bias") and mod.bias is not None:
                    mod.bias.copy_(_t(_get(spec["bias"])).to(torch.float32))
            elif kind == "batchnorm":
                mod.weight.copy_(_t(_get(spec["weight"])))
                mod.bias.copy_(_t(_get(spec["bias"])))
                mod.running_mean.copy_(_t(_get(spec["running_mean"])))
                mod.running_var.copy_(_t(_get(spec["running_var"])))
            elif kind == "norm":
                mod.weight.copy_(_t(_get(spec["weight"])))
                if spec.get("bias") and getattr(mod, "bias", None) is not None:
                    mod.bias.copy_(_t(_get(spec["bias"])))
            elif kind == "skip_norm":
                mod.norm.weight.copy_(_t(_get(spec["weight"])))
                if spec.get("bias") and getattr(mod.norm, "bias", None) is not None:
                    mod.norm.bias.copy_(_t(_get(spec["bias"])))
            elif kind == "embedding":
                mod.weight.copy_(_t(_get(spec["weight"])))
            elif kind == "buffer":
                model.register_buffer(spec["attr"], _t(_get(spec["onnx_tensor"])))

    model.eval()
    return model


def export_checkpoint(onnx_path: str | Path, out_dir: str | Path, *, dequantize: bool = False) -> dict[str, Path]:
    """Export standalone ``.safetensors`` checkpoint and ``_config.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mod = build_and_load_from_onnx(onnx_path)
    cfg_path = out / "{model_name}_config.json"
    weights_path = out / "{model_name}.safetensors"
    mod.config.to_json(cfg_path)
    export_pytorch_weights(mod, weights_path, dequantize=dequantize)
    return {{"config_path": cfg_path, "weights_path": weights_path}}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export {model_name} checkpoint from ONNX.")
    parser.add_argument("onnx_path")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--dequantize", action="store_true")
    args = parser.parse_args()
    res = export_checkpoint(args.onnx_path, args.out_dir, dequantize=args.dequantize)
    print(json.dumps({{k: str(v) for k, v in res.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    default_onnx = str(onnx_path_hint) if onnx_path_hint else f"{model_name}.onnx"
    in_names = [i.name for i in graph_inputs]
    out_names = [o.name for o in graph.output]
    from neuron_toolkit.eval.auditor import classify_onnx_tier

    tier_policy = classify_onnx_tier(model)
    tier_cos = tier_policy.min_cosine
    tier_atol = tier_policy.atol
    tier_rtol = tier_policy.rtol

    env_var = f"NEURON_ONNX_MODEL_{_py_ident(model_name, 'MODEL').upper()}"
    test_py = f'''"""Parity & verification suite for {model_name}."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from {model_name}_onnx_loader import build_and_load_from_onnx, export_checkpoint
from {model_name} import {cls_camel}

from neuron_toolkit.eval import OnnxVerificationSuite, test_from_onnx

ONNX_PATH = os.environ.get({env_var!r}, {default_onnx!r})
SUITE = OnnxVerificationSuite({model_name!r})


@SUITE.register
@test_from_onnx(
    ONNX_PATH,
    start_edges={in_names!r},
    end_edges={out_names!r},
    input_ports={in_names!r},
    min_cosine={tier_cos},
    atol={tier_atol},
    rtol={tier_rtol},
)
def verify_full_model():
    return build_and_load_from_onnx(ONNX_PATH)


def test_cold_start_strict_reload(tmp_path: Path) -> None:
    paths = export_checkpoint(ONNX_PATH, tmp_path)
    loaded = {cls_camel}.from_pretrained(tmp_path, config_path=paths["config_path"], strict=True)
    assert loaded is not None


@pytest.mark.parametrize(("name", "verifier"), SUITE.targets, ids=[t[0] for t in SUITE.targets])
def test_onnx_parity(name: str, verifier: object) -> None:
    report = verifier.verify()  # type: ignore[attr-defined]
    if not report.all_passed:
        raise AssertionError(report.summary())


if __name__ == "__main__":
    sys.exit(SUITE.main())
'''

    return GeneratedProjectCode(
        model_name=model_name,
        model_class_name=cls_camel,
        model_py=model_py,
        loader_py=loader_py,
        test_py=test_py,
        config_dict=config_dict,
        weight_specs=state.weight_specs,
        auto_scaffolded_nodes=state.auto_scaffolded_nodes,
        total_nodes=state.total_nodes,
    )


def generate_decoupled_pytorch_project(
    model: onnx.ModelProto,
    output_dir: str | Path,
    *,
    model_name: str = "reconstructed_model",
    onnx_path_hint: str | Path | None = None,
) -> tuple[dict[str, Path], GeneratedProjectCode]:
    """Synthesize and write ``<model>.py``, ``<model>_onnx_loader.py``, and ``test_<model>_parity.py``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle = synthesize_pytorch_code(model, model_name=model_name, onnx_path_hint=onnx_path_hint)
    model_path = out / f"{model_name}.py"
    loader_path = out / f"{model_name}_onnx_loader.py"
    test_path = out / f"test_{model_name}_parity.py"
    model_path.write_text(bundle.model_py, encoding="utf-8")
    loader_path.write_text(bundle.loader_py, encoding="utf-8")
    test_path.write_text(bundle.test_py, encoding="utf-8")
    return {"model_py": model_path, "loader_py": loader_path, "test_py": test_path}, bundle


__all__ = [
    "EmitterState",
    "GeneratedProjectCode",
    "PyTorchOpEmitterRegistry",
    "generate_decoupled_pytorch_project",
    "synthesize_pytorch_code",
]
