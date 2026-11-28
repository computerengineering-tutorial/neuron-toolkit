"""OpRegistry for Hybrid ONNX-PyTorch Runtime Execution Engine.

Contains handlers strictly for ``custom.pytorch`` primitive operators that are
executed by PyTorch inside the HybridRunner. Standard ONNX operators (domain
``""`` / ``"ai.onnx"`` / ``"com.microsoft"``) and expandable architecture
``FunctionProto`` modules (domain ``"neuron.functions"``) are intentionally NOT
registered here so they execute via ONNX Runtime or FunctionProto expansion.
"""

from __future__ import annotations

import ast
import logging
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger("neuron_toolkit.runtime.registry")

CUSTOM_PYTORCH_DOMAIN = "custom.pytorch"

_SAFE_MATH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_math(expr_str: str, env: dict[str, Any]) -> Any:
    """Safely evaluate mathematical expressions using AST parsing without arbitrary code execution."""
    tree = ast.parse(expr_str, mode="eval")

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown variable in Math expr: {node.id}")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type in _SAFE_MATH_OPS:
                left = _eval_node(node.left)
                right = _eval_node(node.right)
                return _SAFE_MATH_OPS[op_type](left, right)
            raise ValueError(f"Unsupported binary op: {op_type}")
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type in _SAFE_MATH_OPS:
                operand = _eval_node(node.operand)
                return _SAFE_MATH_OPS[op_type](operand)
            raise ValueError(f"Unsupported unary op: {op_type}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in env:
                fn = env[node.func.id]
                args = [_eval_node(a) for a in node.args]
                return fn(*args)
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in env
            ):
                mod = env[node.func.value.id]
                fn = getattr(mod, node.func.attr)
                args = [_eval_node(a) for a in node.args]
                return fn(*args)
            raise ValueError(f"Unsupported call: {node.func}")
        raise ValueError(f"Unsupported AST node: {type(node)}")

    return _eval_node(tree)


def _compute_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """Numerically exact RMSNorm accumulated in float32 to match ONNX/PyTorch specs."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32) if orig_dtype != torch.float32 else x
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    res = x_f32 * inv_rms
    if orig_dtype != torch.float32:
        res = res.to(orig_dtype)
    if gamma is not None:
        if gamma.dtype != res.dtype:
            gamma = gamma.to(res.dtype)
        res = res * gamma
    return res


def _optional_tensor(inputs: list[torch.Tensor | None], idx: int) -> torch.Tensor | None:
    """Return inputs[idx] if present, non-None, and non-empty."""
    if len(inputs) > idx and inputs[idx] is not None and inputs[idx].numel() > 0:
        return inputs[idx]
    return None


# Op handler signature: (inputs: list[torch.Tensor | None], attrs: dict[str, Any]) -> torch.Tensor | list[torch.Tensor]
OpHandler = Callable[..., Any]


class OpRegistry:
    """Registry of PyTorch implementations strictly for ``custom.pytorch`` operators."""

    def __init__(self) -> None:
        self._registry: dict[tuple[str, str], OpHandler] = {}
        self._register_builtins()

    def register(
        self,
        domain: str,
        op_type: str,
        handler: OpHandler | None = None,
    ) -> Callable[[OpHandler], OpHandler] | None:
        """Register a PyTorch handler for ``(domain, op_type)``."""

        def decorator(fn: OpHandler) -> OpHandler:
            self._registry[(domain, op_type)] = fn
            return fn

        if handler is not None:
            self._registry[(domain, op_type)] = handler
            return None
        return decorator

    def get(self, domain: str, op_type: str) -> OpHandler | None:
        """Retrieve handler strictly for an explicitly registered ``(domain, op_type)``.

        Standard ONNX domains (``""``, ``"ai.onnx"``) and unregistered domains
        (such as ``"neuron.functions"``) return ``None`` so the HybridRunner
        executes them via ONNX Runtime or FunctionProto expansion.
        """
        if domain in ("", "ai.onnx"):
            return None
        return self._registry.get((domain, op_type))

    def is_supported(self, domain: str, op_type: str) -> bool:
        """Return True if an explicit custom PyTorch handler exists for ``(domain, op_type)``."""
        return self.get(domain, op_type) is not None

    def list_ops(self) -> list[tuple[str, str]]:
        """Return sorted list of registered ``(domain, op_type)`` pairs."""
        return sorted(self._registry.keys())

    def _register_builtins(self) -> None:
        """Register built-in ``custom.pytorch`` primitive operator handlers."""

        # -------------------------------------------------------------
        # Custom Activations & Safe Math
        # -------------------------------------------------------------
        @self.register(CUSTOM_PYTORCH_DOMAIN, "LeakyRelu")
        def _leaky_relu(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            alpha = float(attrs.get("alpha", 0.01))
            return F.leaky_relu(inputs[0], negative_slope=alpha)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "Gelu")
        def _gelu(inputs: list[torch.Tensor], attrs: dict[str, Any]) -> torch.Tensor:
            approximate = "tanh" if attrs.get("approximate") == "tanh" else "none"
            return F.gelu(inputs[0], approximate=approximate)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "SiLU")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "Swish")
        def _silu(inputs: list[torch.Tensor], attrs: dict[str, Any]) -> torch.Tensor:
            return F.silu(inputs[0])

        @self.register(CUSTOM_PYTORCH_DOMAIN, "HardSwish")
        def _hardswish(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            return F.hardswish(inputs[0])

        @self.register(CUSTOM_PYTORCH_DOMAIN, "HardSigmoid")
        def _hardsigmoid(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            alpha = float(attrs.get("alpha", 0.2))
            beta = float(attrs.get("beta", 0.5))
            return torch.clamp(inputs[0] * alpha + beta, min=0.0, max=1.0)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "Mish")
        def _mish(inputs: list[torch.Tensor], attrs: dict[str, Any]) -> torch.Tensor:
            return F.mish(inputs[0])

        @self.register(CUSTOM_PYTORCH_DOMAIN, "Relu6")
        def _relu6(inputs: list[torch.Tensor], attrs: dict[str, Any]) -> torch.Tensor:
            return F.relu6(inputs[0])

        @self.register(CUSTOM_PYTORCH_DOMAIN, "Math")
        def _math_op(inputs: list[torch.Tensor], attrs: dict[str, Any]) -> torch.Tensor:
            expr = attrs.get("expr") or attrs.get("folded_expr")
            device = inputs[0].device if inputs else None
            if expr and not inputs:
                val = _safe_eval_math(expr, {"torch": torch, "np": np})
                return torch.tensor(val, dtype=torch.float32, device=device)
            if expr and len(inputs) == 1:
                x = inputs[0]
                val = _safe_eval_math(expr, {"x": x, "torch": torch, "np": np})
                return (
                    val
                    if isinstance(val, torch.Tensor)
                    else torch.tensor(val, dtype=x.dtype, device=x.device)
                )
            if inputs:
                return inputs[0]
            msg = f"Unable to evaluate Math op with attrs={attrs}"
            raise ValueError(msg)

        # -------------------------------------------------------------
        # Linear & Quantized Linear Primitives
        # -------------------------------------------------------------
        @self.register(CUSTOM_PYTORCH_DOMAIN, "Linear")
        def _linear(inputs: list[torch.Tensor], attrs: dict[str, Any]) -> torch.Tensor:
            x, w = inputs[0], inputs[1]
            bias = _optional_tensor(inputs, 2)
            out = torch.matmul(x, w)
            if bias is not None:
                out = out + bias
            return out

        @self.register(CUSTOM_PYTORCH_DOMAIN, "DynamicQuantLinear")
        def _dynamic_quant_linear(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x, w = inputs[0], inputs[1]
            b = _optional_tensor(inputs, 2)

            if x.numel() == 0:
                dq_x = x.to(torch.float32)
            else:
                zero = torch.tensor(0.0, device=x.device, dtype=x.dtype)
                x_min = torch.minimum(zero, torch.min(x))
                x_max = torch.maximum(zero, torch.max(x))
                scale = (x_max - x_min) / 255.0
                if scale == 0:
                    scale = torch.tensor(1.0, device=x.device, dtype=torch.float32)
                else:
                    scale = scale.to(torch.float32)
                zp = torch.clamp(torch.round(-x_min / scale), 0, 255).to(torch.uint8)
                q_x = torch.clamp(
                    torch.round(x / scale) + zp.to(x.dtype), 0, 255
                ).to(torch.uint8)
                dq_x = (q_x.to(torch.float32) - zp.to(torch.float32)) * scale

            if w.dtype != dq_x.dtype:
                w = w.to(dq_x.dtype)
            out = torch.matmul(dq_x, w)
            if b is not None:
                if b.dtype != out.dtype:
                    b = b.to(out.dtype)
                out = out + b
            return out

        # -------------------------------------------------------------
        # Normalization Primitives
        # -------------------------------------------------------------
        @self.register(CUSTOM_PYTORCH_DOMAIN, "GroupNorm")
        def _group_norm(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x, scale, b = inputs[0], inputs[1], inputs[2]
            num_groups = int(attrs.get("num_groups", 1))
            eps = float(attrs.get("epsilon", 1e-5))
            w = scale.view(-1) if scale is not None and scale.numel() > 0 else None
            bias = b.view(-1) if b is not None and b.numel() > 0 else None
            return F.group_norm(x, num_groups=num_groups, weight=w, bias=bias, eps=eps)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "InstanceNorm1d")
        def _instance_norm(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x, scale, b = inputs[0], inputs[1], inputs[2]
            eps = float(attrs.get("epsilon", 1e-5))
            w = scale.view(-1) if scale is not None and scale.numel() > 0 else None
            bias = b.view(-1) if b is not None and b.numel() > 0 else None
            return F.instance_norm(x, weight=w, bias=bias, eps=eps)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "RMSNorm")
        def _rms_norm(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            gamma = _optional_tensor(inputs, 1)
            eps = float(attrs.get("epsilon", 1e-12))
            return _compute_rms_norm(x, gamma, eps)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "SkipRMSNorm")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "SkipSimplifiedLayerNormalization")
        def _skip_rms_norm(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0] + inputs[1]
            gamma = _optional_tensor(inputs, 2)
            bias = _optional_tensor(inputs, 3)
            eps = float(attrs.get("epsilon", 1e-12))
            res = _compute_rms_norm(x, gamma, eps)
            if bias is not None:
                res = res + bias
            return res

        @self.register(CUSTOM_PYTORCH_DOMAIN, "LayerNormalization")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "LayerNorm")
        def _layer_norm(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            scale = _optional_tensor(inputs, 1)
            bias = _optional_tensor(inputs, 2)
            axis = int(attrs.get("axis", -1))
            eps = float(attrs.get("epsilon", 1e-5))
            normalized_shape = (
                list(x.shape[axis:])
                if axis >= 0
                else list(x.shape[len(x.shape) + axis :])
            )
            if scale is not None and scale.dtype != x.dtype:
                scale = scale.to(dtype=x.dtype)
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(dtype=x.dtype)
            return F.layer_norm(x, normalized_shape, weight=scale, bias=bias, eps=eps)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "SkipLayerNormalization")
        def _skip_layer_norm(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0] + inputs[1]
            scale = _optional_tensor(inputs, 2)
            bias = _optional_tensor(inputs, 3)
            axis = int(attrs.get("axis", -1))
            eps = float(attrs.get("epsilon", 1e-5))
            normalized_shape = (
                list(x.shape[axis:])
                if axis >= 0
                else list(x.shape[len(x.shape) + axis :])
            )
            if scale is not None and scale.dtype != x.dtype:
                scale = scale.to(dtype=x.dtype)
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(dtype=x.dtype)
            return F.layer_norm(x, normalized_shape, weight=scale, bias=bias, eps=eps)

        # -------------------------------------------------------------
        # Attention, Positional & Routing Primitives
        # -------------------------------------------------------------
        @self.register(CUSTOM_PYTORCH_DOMAIN, "RotaryEmbedding")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "PartialRotaryEmbedding")
        def _rotary_embedding(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            seq_len = x.shape[-2]
            if len(inputs) >= 3 and inputs[2] is not None:
                cos, sin = inputs[1], inputs[2]
                if cos.shape[-2] > seq_len:
                    cos = cos[..., :seq_len, :]
                    sin = sin[..., :seq_len, :]
            else:
                theta = inputs[1]
                if theta.shape[-2] > seq_len:
                    theta = theta[..., :seq_len, :]
                cos = torch.cos(theta)
                sin = torch.sin(theta)

            if x.dim() == 4 and cos.dim() == 3:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)

            rotary_dim = cos.shape[-1]
            head_dim = x.shape[-1]
            if rotary_dim < head_dim:
                x_rot = x[..., :rotary_dim]
                x_pass = x[..., rotary_dim:]
            else:
                x_rot = x
                x_pass = None

            interleaved = int(
                attrs.get(
                    "interleaved",
                    1
                    if "pairwise" in str(attrs.get("mode", "")).lower()
                    or attrs.get("interleaved") == 1
                    else 0,
                )
            )
            if interleaved == 0:
                d = x_rot.shape[-1]
                x1 = x_rot[..., : d // 2]
                x2 = x_rot[..., d // 2 :]
                rot = torch.cat((-x2, x1), dim=-1)
            else:
                orig_rot_shape = x_rot.shape
                x_reshaped = x_rot.reshape(*orig_rot_shape[:-1], -1, 2)
                rot = torch.stack(
                    (-x_reshaped[..., 1], x_reshaped[..., 0]), dim=-1
                ).reshape(orig_rot_shape)

            out_rot = (x_rot * cos) + (rot * sin)
            if x_pass is not None:
                return torch.cat((out_rot, x_pass), dim=-1)
            return out_rot

        @self.register(CUSTOM_PYTORCH_DOMAIN, "Unbind")
        def _unbind(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> list[torch.Tensor]:
            dim = int(attrs.get("axis", attrs.get("dim", 0)))
            return list(torch.unbind(inputs[0], dim=dim))

        @self.register(CUSTOM_PYTORCH_DOMAIN, "GatedUnit")
        def _gated_unit(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x, gate = inputs[0], inputs[1]
            act_name = str(attrs.get("activation", "sigmoid")).lower()
            if gate.dim() == 3 and x.dim() == 4:
                if gate.shape[1] == x.shape[1]:
                    gate = gate.unsqueeze(-1)
                elif gate.shape[2] == x.shape[1]:
                    gate = gate.transpose(1, 2).unsqueeze(-1)
                else:
                    gate = gate.unsqueeze(-1)
            if act_name in ("silu", "swish"):
                g_act = F.silu(gate)
            elif act_name == "gelu":
                g_act = F.gelu(gate)
            elif act_name == "relu":
                g_act = F.relu(gate)
            elif act_name == "tanh":
                g_act = torch.tanh(gate)
            else:
                g_act = torch.sigmoid(gate)
            return x * g_act

        @self.register(CUSTOM_PYTORCH_DOMAIN, "SoftmaxMatMul")
        def _softmax_matmul(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            scores, v = inputs[0], inputs[1]
            axis = int(attrs.get("axis", -1))
            return torch.matmul(torch.softmax(scores, dim=axis), v)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "LogitsSoftCap")
        def _logits_softcap(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            softcap = float(attrs.get("softcap", 50.0))
            return softcap * torch.tanh(x / softcap)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "MultiHeadLatentAttention_KVProjection")
        def _mla_kv_proj(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> list[torch.Tensor]:
            x, w_down, w_up_k, w_up_v = inputs[0], inputs[1], inputs[2], inputs[3]
            c_kv = torch.matmul(x, w_down)
            k = torch.matmul(c_kv, w_up_k)
            v = torch.matmul(c_kv, w_up_v)
            return [k, v]

        @self.register(CUSTOM_PYTORCH_DOMAIN, "ScaledDotProductAttention")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "ScaledDotProductAttentionWithMask")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "Attention")
        def _attention(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            q, k, v = inputs[0], inputs[1], inputs[2]
            if (
                k.dim() >= 3
                and q.dim() >= 3
                and k.shape[1] < q.shape[1]
                and q.shape[1] % k.shape[1] == 0
            ):
                repeat_factor = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(repeat_factor, dim=1)
                v = v.repeat_interleave(repeat_factor, dim=1)
            scale = attrs.get("scale")
            s = float(scale) ** 0.5 if scale is not None else q.shape[-1] ** -0.25
            scores = torch.matmul(q * s, (k * s).transpose(-1, -2))
            if "softcap" in attrs:
                sc = float(attrs["softcap"])
                scores = sc * torch.tanh(scores / sc)
            if int(attrs.get("is_causal", attrs.get("causal", 0))):
                q_len, k_len = scores.shape[-2], scores.shape[-1]
                causal_mask = torch.triu(
                    torch.ones(q_len, k_len, dtype=torch.bool, device=scores.device),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)
            mask = _optional_tensor(inputs, 3)
            if mask is not None:
                if mask.device != scores.device:
                    mask = mask.to(scores.device)
                if mask.dtype == torch.bool:
                    scores = torch.where(
                        mask,
                        scores,
                        torch.tensor(
                            torch.finfo(scores.dtype).min,
                            dtype=scores.dtype,
                            device=scores.device,
                        ),
                    )
                else:
                    if mask.dtype != scores.dtype:
                        mask = mask.to(scores.dtype)
                    scores = scores + mask
            probs = torch.softmax(scores, dim=-1)
            return torch.matmul(probs, v)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "DifferentialAttention")
        def _differential_attention(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            scores1, scores2, v = inputs[0], inputs[1], inputs[2]
            lam = (
                inputs[3]
                if len(inputs) > 3 and inputs[3] is not None
                else float(attrs.get("lambda", 0.8))
            )
            sm1 = torch.softmax(scores1, dim=-1)
            sm2 = torch.softmax(scores2, dim=-1)
            diff = sm1 - lam * sm2
            return torch.matmul(diff, v)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "SplitQKV")
        def _split_qkv(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> list[torch.Tensor]:
            x = inputs[0]
            num_heads = int(attrs.get("num_heads", 4))
            orig_shape = x.shape
            if len(orig_shape) == 2:
                B, total_d = orig_shape[0], orig_shape[1]
                D = total_d // (3 * num_heads)
                reshaped = x.view(B, 3, num_heads, D).permute(1, 0, 2, 3)
                return [reshaped[0], reshaped[1], reshaped[2]]
            B, S, total_d = orig_shape[0], orig_shape[1], orig_shape[2]
            D = total_d // (3 * num_heads)
            reshaped = x.view(B, S, 3, num_heads, D).permute(2, 0, 3, 1, 4)
            return [reshaped[0], reshaped[1], reshaped[2]]

        @self.register(CUSTOM_PYTORCH_DOMAIN, "MergeHeads")
        def _merge_heads(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            output_rank = int(attrs.get("output_rank", 3))
            if len(x.shape) == 3:
                if output_rank == 2:
                    return x.reshape(-1, x.shape[-1])
                return x
            B, H, S, D = x.shape
            if output_rank == 2:
                return x.transpose(1, 2).reshape(B * S, H * D)
            return x.transpose(1, 2).reshape(B, S, H * D)

        @self.register(CUSTOM_PYTORCH_DOMAIN, "AxialRearrange")
        def _axial_rearrange(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            mode = attrs.get("mode", "freq_to_time")
            b = int(attrs.get("batch_size", 1))
            perm = attrs.get("perm")
            if mode == "add_channel":
                return x.unsqueeze(1)
            if mode == "freq_in":
                B, C, Freq, T = x.shape
                p = perm if perm is not None else [0, 3, 2, 1]
                return x.permute(*p).reshape(B * T, Freq, C)
            if mode == "freq_to_time":
                BT, Freq, C = x.shape
                T = BT // b
                p = perm if perm is not None else [0, 2, 1, 3]
                return x.view(b, T, Freq, C).permute(*p).reshape(b * Freq, T, C)
            if mode == "time_to_conv":
                target_shape = attrs.get("target_shape")
                p = perm if perm is not None else [0, 3, 1, 2]
                if target_shape:
                    target = list(target_shape)
                    if (
                        x.dim() >= 1
                        and x.shape[0] != target[0]
                        and target[0] in (1, -1)
                    ):
                        target[0] = x.shape[0]
                    return x.reshape(*target).permute(*p)
                BF, T, C = x.shape
                Freq = BF // b
                return x.view(b, Freq, T, C).permute(*p)
            if mode == "flatten_fc":
                B, C, Freq, T = x.shape
                p = perm if perm is not None else [0, 3, 1, 2]
                return x.permute(*p).reshape(B, T, C * Freq)
            raise ValueError(f"Unknown AxialRearrange mode: {mode}")

        @self.register(CUSTOM_PYTORCH_DOMAIN, "TensorRoute")
        @self.register(CUSTOM_PYTORCH_DOMAIN, "IndexSelect")
        def _tensor_route(
            inputs: list[torch.Tensor], attrs: dict[str, Any]
        ) -> torch.Tensor:
            x = inputs[0]
            axis = int(attrs.get("axis", 1))
            index = attrs.get("index")
            keepdims = int(attrs.get("keepdims", 0))
            if index is not None:
                norm_ax = axis if axis >= 0 else x.dim() + axis
                x = torch.select(x, dim=norm_ax, index=int(index))
                if keepdims:
                    x = x.unsqueeze(norm_ax)
            slice_axis = attrs.get("slice_axis")
            slice_start = attrs.get("slice_start")
            slice_end = attrs.get("slice_end")
            if slice_axis is not None and (
                slice_start is not None or slice_end is not None
            ):
                slices = [slice(None)] * x.dim()
                start = int(slice_start) if slice_start is not None else 0
                end = int(slice_end) if slice_end is not None else None
                if end is not None and end < 0:
                    end = x.shape[int(slice_axis)] + end
                slices[int(slice_axis)] = slice(start, end)
                x = x[tuple(slices)]
            return x


# Global default registry instance
global_registry = OpRegistry()
