"""Reusable PyTorch building blocks matching canonical ONNX / ``neuron.functions`` / ORT ops."""

from __future__ import annotations

import ast
import inspect
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

if TYPE_CHECKING:
    from neuron_toolkit.functions.core import FunctionCallSite


def _apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    fns: dict[str, Any] = {
        "relu": F.relu,
        "relu6": F.relu6,
        "gelu": F.gelu,
        "fastgelu": F.gelu,
        "biasgelu": F.gelu,
        "silu": F.silu,
        "swish": F.silu,
        "scaledsilu": F.silu,
        "sigmoid": torch.sigmoid,
        "tanh": torch.tanh,
        "hardswish": F.hardswish,
        "mish": F.mish,
    }
    fn = fns.get(activation.lower())
    return fn(x) if fn is not None else x


def _make_norm(norm_type: str, dim: int, eps: float = 1e-6) -> nn.Module:
    nt = norm_type.lower()
    if "rms" in nt or "simplified" in nt:
        return RMSNorm(dim, eps=eps)
    return nn.LayerNorm(dim, eps=eps)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization matching ONNX ``RMSNormalization``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((dim,), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.to(torch.float32)).to(x.dtype)


class SkipLayerNorm(nn.Module):
    """Matches ``com.microsoft::SkipLayerNormalization`` (optional residual return for output[3])."""

    def __init__(self, dim: int, eps: float = 1e-6, *, return_residual: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.return_residual = return_residual

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        residual = x + skip
        if bias is not None:
            residual = residual + bias
        normed = self.norm(residual)
        if self.return_residual:
            return normed, residual
        return normed


class SkipRMSNorm(nn.Module):
    """Matches ``com.microsoft::SkipSimplifiedLayerNormalization`` (optional residual return)."""

    def __init__(self, dim: int, eps: float = 1e-6, *, return_residual: bool = False) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)
        self.return_residual = return_residual

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        residual = x + skip
        if bias is not None:
            residual = residual + bias
        normed = self.norm(residual)
        if self.return_residual:
            return normed, residual
        return normed


class Linear(nn.Module):
    """Canonical Linear block matching ``neuron.functions::Linear`` (optional BiasGelu / activation)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        activation: str = "none",
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation.lower()

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> Linear:
        lins = call_site.extract_linears(recursive=False)
        if not lins:
            msg = f"No Linear/MatMul/Gemm found in {call_site.name}"
            raise ValueError(msg)
        lw = lins[0]
        in_f = lw.weight.shape[1] if lw.trans_b else lw.weight.shape[0]
        out_f = lw.weight.shape[0] if lw.trans_b else lw.weight.shape[1]
        ops = set(call_site.function.query().op_types())
        act = "gelu" if ("Gelu" in ops or "BiasGelu" in ops or "FastGelu" in ops) else "none"
        mod = cls(int(in_f), int(out_f), bias=lw.bias is not None, activation=act)
        lw.into_module(mod.proj)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _apply_activation(self.proj(x), self.activation)


class GatedUnit(nn.Module):
    """Matches ``neuron.functions::GatedUnit_{Relu,Sigmoid,Silu,Gelu}_*``."""

    def __init__(self, activation: str = "relu") -> None:
        super().__init__()
        self.activation = activation.lower()

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> GatedUnit:
        """Infer gating activation from the FunctionProto's inner ops."""
        ops = set(call_site.function.query().op_types())
        if "Sigmoid" in ops:
            return cls("sigmoid")
        if "ScaledSiLU" in ops or "Silu" in ops or "SiLU" in ops:
            return cls("silu")
        if "Gelu" in ops:
            return cls("gelu")
        return cls("relu")

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return x * _apply_activation(gate, self.activation)


class FeedForward(nn.Module):
    """Matches ``neuron.functions::FeedForward*`` (optional Norm -> Linear1 -> Act -> Linear2)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        activation: str = "gelu",
        norm_type: str | None = None,
        eps: float = 1e-6,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm: nn.Module | None = _make_norm(norm_type, d_model, eps=eps) if norm_type else None
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.activation = activation.lower()

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> FeedForward:
        lins = call_site.extract_linears(recursive=True)
        norms = call_site.extract_norms(recursive=True)
        if len(lins) < 2:
            msg = f"FeedForward requires >=2 linears, got {len(lins)}"
            raise ValueError(msg)
        w1 = lins[0].weight
        in_d = int(w1.shape[1] if lins[0].trans_b else w1.shape[0])
        ff_d = int(w1.shape[0] if lins[0].trans_b else w1.shape[1])
        ops = set(call_site.function.query().op_types())
        act = "silu" if ("SiLU" in ops or "ScaledSiLU" in ops or "Swish" in ops) else ("relu" if "Relu" in ops else "gelu")
        norm_t = norms[0].op_type if norms else None
        mod = cls(
            in_d,
            ff_d,
            activation=act,
            norm_type=norm_t,
            eps=norms[0].epsilon if norms else 1e-6,
            bias=(lins[0].bias is not None or lins[1].bias is not None),
        )
        if mod.norm is not None and norms:
            norms[0].into_module(mod.norm)
        lins[0].into_module(mod.fc1)
        lins[1].into_module(mod.fc2)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) if self.norm is not None else x
        h = _apply_activation(self.fc1(h), self.activation)
        return self.fc2(h)


class FeedForwardSwiGLU(nn.Module):
    """Matches ``neuron.functions::FeedForwardSwiGLU`` / GeGLU / ReGLU gated FFN blocks."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        activation: str = "silu",
        norm_type: str | None = None,
        eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm: nn.Module | None = _make_norm(norm_type, d_model, eps=eps) if norm_type else None
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.activation = activation.lower()

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> FeedForwardSwiGLU:
        lins = call_site.extract_linears(recursive=True)
        norms = call_site.extract_norms(recursive=True)
        if len(lins) < 3:
            msg = f"FeedForwardSwiGLU requires >=3 linears, got {len(lins)}"
            raise ValueError(msg)
        w0 = lins[0].weight
        in_d = int(w0.shape[1] if lins[0].trans_b else w0.shape[0])
        ff_d = int(w0.shape[0] if lins[0].trans_b else w0.shape[1])
        ops = set(call_site.function.query().op_types())
        act = "gelu" if ("Gelu" in ops or "FastGelu" in ops) else ("relu" if "Relu" in ops else "silu")
        mod = cls(
            in_d,
            ff_d,
            activation=act,
            norm_type=norms[0].op_type if norms else None,
            eps=norms[0].epsilon if norms else 1e-6,
            bias=any(lw.bias is not None for lw in lins[:3]),
        )
        if mod.norm is not None and norms:
            norms[0].into_module(mod.norm)
        lins[0].into_module(mod.gate_proj)
        lins[1].into_module(mod.up_proj)
        lins[2].into_module(mod.down_proj)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) if self.norm is not None else x
        gated = _apply_activation(self.gate_proj(h), self.activation) * self.up_proj(h)
        return self.down_proj(gated)


class SplitQKV(nn.Module):
    """Matches ``neuron.functions::SplitQKV*`` reshaping ``[B, T, 3*H*D] -> (Q, K, V)``."""

    def __init__(self, num_heads: int, head_dim: int = -1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> SplitQKV:
        """Infer ``(num_heads, head_dim)`` from Reshape constant or SplitQKV attributes."""
        for attr in getattr(call_site.node, "attribute", []):
            if attr.name == "num_heads":
                num_heads = int(attr.i)
                for _, c_arr in call_site.extract_constants(min_numel=3, include_inline=True):
                    vals = [int(v) for v in c_arr.ravel().tolist()]
                    if len(vals) == 5 and vals[3] == num_heads:
                        return cls(num_heads=num_heads, head_dim=vals[4] if vals[4] > 0 else -1)
                return cls(num_heads=num_heads, head_dim=-1)
        for _, arr in call_site.extract_constants(min_numel=4, include_inline=True):
            vals = [int(v) for v in arr.ravel().tolist()]
            if len(vals) == 5 and vals[2] == 3 and vals[3] > 0:
                return cls(num_heads=vals[3], head_dim=vals[4] if vals[4] > 0 else -1)
        return cls(num_heads=4, head_dim=-1)

    def forward(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_size, t_len, last_d = qkv.shape
        h_dim = self.head_dim if self.head_dim > 0 else (last_d // (3 * self.num_heads))
        r5d = qkv.reshape(b_size, t_len, 3, self.num_heads, h_dim)
        q, k, v = r5d.permute(2, 0, 3, 1, 4).unbind(dim=0)
        return q, k, v


class MergeHeads(nn.Module):
    """Matches ``neuron.functions::MergeHeads`` ``[B, H, T, D] -> [B, T, H*D]``."""

    @classmethod
    def from_call_site(cls, _call_site: FunctionCallSite) -> MergeHeads:
        return cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_size, num_heads, t_len, head_dim = x.shape
        return x.transpose(1, 2).reshape(b_size, t_len, num_heads * head_dim)


class AxialRearrange(nn.Module):
    """Matches ``neuron.functions::AxialRearrange*`` supporting dynamic batch dimensions."""

    def __init__(
        self,
        mode: str = "freq_in",
        perm: tuple[int, ...] | None = None,
        batch_size: int = 0,
        freq_bins: int = 0,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.perm = perm
        self.batch_size = batch_size
        self.freq_bins = freq_bins

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> AxialRearrange:
        """Read ``mode``, ``perm``, and optional ``batch_size`` attributes from the call site."""
        attrs: dict[str, Any] = {}
        for a in getattr(call_site.node, "attribute", []):
            if a.name == "mode":
                attrs["mode"] = a.s.decode("utf-8", errors="replace")
            elif a.name == "perm":
                attrs["perm"] = tuple(int(v) for v in a.ints)
            elif a.name == "batch_size":
                attrs["batch_size"] = int(a.i)
        if "perm" not in attrs:
            for n in call_site.function.nodes:
                if n.op_type == "Transpose":
                    t_attrs = call_site._resolve_node_attrs(n)
                    if "perm" in t_attrs:
                        attrs["perm"] = tuple(int(v) for v in t_attrs["perm"])
                        break
        return cls(
            mode=str(attrs.get("mode", "freq_in")),
            perm=attrs.get("perm"),
            batch_size=int(attrs.get("batch_size", 0)),
        )

    def forward(self, x: torch.Tensor, batch_size: int | None = None) -> torch.Tensor:
        if self.mode == "add_channel":
            return x.unsqueeze(1)
        if self.mode == "freq_in" and x.ndim == 4:
            b, c, f, t = x.shape
            return x.permute(0, 3, 2, 1).reshape(b * t, f, c)
        if self.mode == "freq_to_time":
            if x.ndim == 4:
                # Native rank-4 [B, T, F, C] -> [B, F, T, C] (fully dynamic batch safe)
                return x.permute(0, 2, 1, 3)
            if x.ndim == 3:
                bt, f, c = x.shape
                b = int(batch_size) if batch_size is not None else (self.batch_size if self.batch_size > 0 else 1)
                t = bt // b
                return x.reshape(b, t, f, c).permute(0, 2, 1, 3).reshape(b * f, t, c)
        if self.perm is not None and x.ndim == len(self.perm):
            return x.permute(*self.perm)
        return x


class RotaryEmbedding(nn.Module):
    """Matches ``neuron.functions::RotaryEmbedding*`` (interleaved or half-split RoPE)."""

    def __init__(
        self,
        freqs: torch.Tensor | None = None,
        half_rot_dim: int = 16,
        *,
        interleaved: bool = True,
    ) -> None:
        super().__init__()
        self.interleaved = interleaved
        buf = freqs.to(torch.float32) if freqs is not None else torch.zeros((half_rot_dim,), dtype=torch.float32)
        self.register_buffer("freqs", buf)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> RotaryEmbedding:
        """Detect interleaved vs split-half RoPE layout from the FunctionProto body."""
        ops = call_site.function.query().op_types()
        interleaved = "Split" in ops and "Neg" in ops
        ropes = call_site.extract_rotary_embeddings(recursive=False)
        freqs = torch.from_numpy(ropes[0].freqs) if ropes and ropes[0].freqs is not None else None
        return cls(freqs=freqs, interleaved=interleaved)

    def cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, self.freqs)
        angles = angles.repeat_interleave(2, dim=-1) if self.interleaved else torch.cat([angles, angles], dim=-1)
        return angles.cos().to(dtype), angles.sin().to(dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rot_dim = cos.shape[-1]
        x_rot = x[..., :rot_dim]
        x_pass = x[..., rot_dim:]
        if self.interleaved:
            x_pairs = x_rot.reshape(*x_rot.shape[:-1], rot_dim // 2, 2)
            x0, x1 = x_pairs.split(1, dim=-1)
            x_rot_rot = torch.cat([-x1, x0], dim=-1).reshape_as(x_rot)
        else:
            half = rot_dim // 2
            x_rot_rot = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)
        out_rot = x_rot * cos + x_rot_rot * sin
        return torch.cat([out_rot, x_pass], dim=-1) if x_pass.shape[-1] > 0 else out_rot


class AttentionKeyPaddingMask(nn.Module):
    """Matches ``neuron.functions::AttentionKeyPaddingMask_*`` without per-call CPU tensor allocations."""

    def __init__(self, fill_value: float = -1e9, *, mask_on_nonzero: bool = True) -> None:
        super().__init__()
        self.fill_value = float(fill_value)
        self.mask_on_nonzero = mask_on_nonzero
        self.register_buffer("_fill_scalar", torch.tensor(float(fill_value), dtype=torch.float32), persistent=False)
        self.register_buffer("_zero_scalar", torch.tensor(0.0, dtype=torch.float32), persistent=False)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> AttentionKeyPaddingMask:
        consts = call_site.extract_constants(min_numel=1, include_inline=True)
        neg_vals = [float(arr.ravel()[0]) for _, arr in consts if arr.size == 1 and float(arr.ravel()[0]) < -1.0]
        fill_v = min(neg_vals) if neg_vals else -1e9
        return cls(fill_value=fill_v)

    def forward(self, pad_mask: torch.Tensor) -> torch.Tensor:
        cond = pad_mask.bool() if pad_mask.dtype == torch.bool else (pad_mask != 0)
        if not self.mask_on_nonzero:
            cond = ~cond
        return torch.where(cond, self._fill_scalar, self._zero_scalar)


class MultiFieldEmbedding(nn.Module):
    """Matches ``neuron.functions::MultiFieldEmbedding_*`` (stacked field Gather + optional pos bias)."""

    def __init__(self, tables: list[Any], pos_bias: Any | None = None, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()

        def _as_t(arr: Any) -> torch.Tensor:
            if isinstance(arr, torch.Tensor):
                return arr.detach().clone().to(dtype)
            return torch.as_tensor(arr).clone().to(dtype)

        self.embeddings = nn.ModuleList([
            nn.Embedding.from_pretrained(_as_t(t), freeze=False)
            for t in tables
        ])
        if pos_bias is not None:
            self.register_buffer("pos_bias", _as_t(pos_bias))
        else:
            self.register_buffer("pos_bias", None)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> MultiFieldEmbedding:
        """Extract ordered field embedding tables and optional positional bias from ``Gather`` nodes."""
        tables: list[np.ndarray] = []
        pos_bias: np.ndarray | None = None
        bound_2d = {
            b.formal_name: b.value
            for b in call_site.bindings
            if b.value is not None and b.value.ndim >= 2
        }
        used: set[str] = set()
        for n in call_site.function.nodes:
            if n.op_type == "Gather" and n.input and n.input[0] in bound_2d:
                fname = n.input[0]
                tables.append(bound_2d[fname])
                used.add(fname)
        for fname, arr in bound_2d.items():
            if fname not in used and arr.ndim == 3 and arr.shape[0] == 1:
                pos_bias = arr
                break
        return cls(tables, pos_bias=pos_bias)

    def to_float(self) -> MultiFieldEmbedding:
        """Cast embedding parameters and positional bias to float32."""
        for emb in self.embeddings:
            emb.weight.data = emb.weight.data.float()
        if self.pos_bias is not None:
            self.pos_bias = self.pos_bias.float()
        return self

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        out = self.embeddings[0](features[..., 0].long())
        for idx in range(1, len(self.embeddings)):
            out = out + self.embeddings[idx](features[..., idx].long())
        if self.pos_bias is not None:
            out = out + self.pos_bias.to(out.dtype)
        return out


class ResidualBlock(nn.Module):
    """Pre-activation ResNet block matching ``neuron.functions::ResidualBlock*``."""

    def __init__(self, bn1: nn.Module, conv1: nn.Module, bn2: nn.Module, conv2: nn.Module) -> None:
        super().__init__()
        self.bn1 = bn1
        self.conv1 = conv1
        self.bn2 = bn2
        self.conv2 = conv2

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> ResidualBlock:
        """Populate BN + Conv layers from ``FunctionCallSite`` (preserving parametric strides/pads)."""
        bns = call_site.extract_batchnorms(recursive=False)
        convs = call_site.extract_convs(recursive=False)
        if len(bns) < 2 or len(convs) < 2:
            msg = f"ResidualBlock requires >=2 BatchNorms and >=2 Convs, got {len(bns)} BNs and {len(convs)} Convs."
            raise ValueError(msg)

        def _make_bn(bw: Any) -> nn.BatchNorm2d:
            m = nn.BatchNorm2d(int(bw.weight.shape[0]), eps=bw.epsilon)
            bw.into_module(m)
            return m

        return cls(
            bn1=_make_bn(bns[0]),
            conv1=convs[0].to_module(),
            bn2=_make_bn(bns[1]),
            conv2=convs[1].to_module(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.bn1(x))
        h = F.relu(h)
        h = self.conv2(self.bn2(h))
        return F.relu(h + x)


class LogitsSoftCap(nn.Module):
    """Matches ``neuron.functions::LogitsSoftCap``: ``tanh(x / cap) * cap``."""

    def __init__(self, cap: float = 50.0) -> None:
        super().__init__()
        self.cap = float(cap)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> LogitsSoftCap:
        for _, arr in call_site.extract_constants(min_numel=1, include_inline=True):
            if arr.size == 1 and float(arr.ravel()[0]) > 1.0:
                return cls(cap=float(arr.ravel()[0]))
        return cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / self.cap) * self.cap


class SoftmaxMatMul(nn.Module):
    """Matches ``neuron.functions::SoftmaxMatMul``: ``softmax(logits, dim) @ value``."""

    def __init__(self, dim: int = -1, scale: float | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.scale = scale

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> SoftmaxMatMul:
        axis = -1
        for n in call_site.function.nodes:
            if n.op_type == "Softmax":
                attrs = call_site._resolve_node_attrs(n)
                axis = int(attrs.get("axis", -1))
                break
        return cls(dim=axis)

    def forward(self, logits: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        s = logits * self.scale if self.scale is not None else logits
        attn = F.softmax(s.float(), dim=self.dim).to(value.dtype)
        return torch.matmul(attn, value)


class ScaledDotProductAttention(nn.Module):
    """Matches ``neuron.functions::ScaledDotProductAttention`` (supports GQA, softcap & causal/additive masks)."""

    def __init__(
        self,
        scale: float | None = None,
        *,
        is_causal: bool = False,
        softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.is_causal = is_causal
        self.softcap = softcap

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> ScaledDotProductAttention:
        scale: float | None = None
        for _, arr in call_site.extract_constants(min_numel=1, include_inline=True):
            if arr.size == 1 and 0.0 < float(arr.ravel()[0]) < 1.0:
                scale = float(arr.ravel()[0])
                break
        return cls(scale=scale)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if q.shape[-3] != k.shape[-3] and q.shape[-3] % k.shape[-3] == 0:
            rep = q.shape[-3] // k.shape[-3]
            k = k.repeat_interleave(rep, dim=-3)
            v = v.repeat_interleave(rep, dim=-3)
        head_dim = q.shape[-1]
        sc = self.scale if self.scale is not None else (1.0 / math.sqrt(head_dim))
        scores = torch.matmul(q, k.transpose(-2, -1)) * sc
        if self.softcap is not None:
            scores = torch.tanh(scores / self.softcap) * self.softcap
        if self.is_causal:
            t_q, t_k = scores.shape[-2], scores.shape[-1]
            causal = torch.triu(
                torch.ones((t_q, t_k), device=scores.device, dtype=torch.bool),
                diagonal=1 + (t_k - t_q),
            )
            scores = scores.masked_fill(causal, -1e9)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, -1e9)
            else:
                scores = scores + attn_mask.to(scores.dtype)
        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
        return torch.matmul(probs, v)


class MultiHeadAttention(nn.Module):
    """Modular Multi-Head / Grouped-Query Attention with optional KV-cache tuple output."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        num_kv_heads: int | None = None,
        bias: bool = False,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=bias)
        self.sdpa = ScaledDotProductAttention(is_causal=is_causal)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> MultiHeadAttention:
        lins = call_site.extract_linears(recursive=True)
        if len(lins) < 4:
            msg = f"MultiHeadAttention requires >=4 Linear projections, got {len(lins)}"
            raise ValueError(msg)
        w0 = lins[0].weight
        d_model = int(w0.shape[1] if lins[0].trans_b else w0.shape[0])
        num_heads = max(1, d_model // 64) if d_model % 64 == 0 else 1
        for a in getattr(call_site.node, "attribute", []):
            if a.name == "num_heads":
                num_heads = int(a.i)
        wk = lins[1].weight
        k_out = int(wk.shape[0] if lins[1].trans_b else wk.shape[1])
        head_dim = d_model // num_heads
        num_kv_heads = max(1, k_out // max(1, head_dim))
        mod = cls(
            d_model,
            num_heads,
            num_kv_heads=num_kv_heads,
            bias=any(lw.bias is not None for lw in lins[:4]),
        )
        lins[0].into_module(mod.q_proj)
        lins[1].into_module(mod.k_proj)
        lins[2].into_module(mod.v_proj)
        lins[3].into_module(mod.o_proj)
        return mod

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b_sz, t_len, _ = x.shape
        q = self.q_proj(x).view(b_sz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b_sz, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b_sz, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
        ctx = self.sdpa(q, k, v, attn_mask=attn_mask)
        out = self.o_proj(ctx.transpose(1, 2).reshape(b_sz, t_len, self.num_heads * self.head_dim))
        if use_cache:
            return out, (k, v)
        return out


GroupedQueryAttention = MultiHeadAttention


class MultiHeadLatentAttention(nn.Module):
    """Matches ``neuron.functions::MultiHeadLatentAttention_KVProjection`` (DeepSeek MLA latent KV)."""

    def __init__(self, d_model: int, latent_dim: int, k_dim: int, v_dim: int, *, bias: bool = False) -> None:
        super().__init__()
        self.kv_down = nn.Linear(d_model, latent_dim, bias=bias)
        self.k_up = nn.Linear(latent_dim, k_dim, bias=bias)
        self.v_up = nn.Linear(latent_dim, v_dim, bias=bias)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> MultiHeadLatentAttention:
        lins = call_site.extract_linears(recursive=False)
        if len(lins) < 3:
            msg = f"MultiHeadLatentAttention requires >=3 MatMul/Linear ops, got {len(lins)}"
            raise ValueError(msg)
        d_in = int(lins[0].weight.shape[1] if lins[0].trans_b else lins[0].weight.shape[0])
        lat = int(lins[0].weight.shape[0] if lins[0].trans_b else lins[0].weight.shape[1])
        kd = int(lins[1].weight.shape[0] if lins[1].trans_b else lins[1].weight.shape[1])
        vd = int(lins[2].weight.shape[0] if lins[2].trans_b else lins[2].weight.shape[1])
        mod = cls(d_in, lat, kd, vd, bias=any(lw.bias is not None for lw in lins[:3]))
        lins[0].into_module(mod.kv_down)
        lins[1].into_module(mod.k_up)
        lins[2].into_module(mod.v_up)
        return mod

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_kv = self.kv_down(x)
        return self.k_up(c_kv), self.v_up(c_kv)


class DifferentialAttention(nn.Module):
    """Differential dual-softmax attention block ``(A1 - lambda * A2) @ V``."""

    def __init__(self, lambda_init: float = 0.8) -> None:
        super().__init__()
        self.lambda_param = nn.Parameter(torch.tensor(float(lambda_init), dtype=torch.float32))

    def forward(
        self,
        q1: torch.Tensor,
        k1: torch.Tensor,
        q2: torch.Tensor,
        k2: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(q1.shape[-1])
        s1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale
        s2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale
        if attn_mask is not None:
            m = attn_mask.to(s1.dtype) if attn_mask.dtype != torch.bool else attn_mask.to(s1.dtype) * -1e9
            s1 = s1 + m
            s2 = s2 + m
        a1 = F.softmax(s1.float(), dim=-1)
        a2 = F.softmax(s2.float(), dim=-1)
        return torch.matmul((a1 - self.lambda_param.to(a1.dtype) * a2).to(v.dtype), v)


class HighwayBlock(nn.Module):
    """Matches ``neuron.functions::HighwayBlock`` carry/transform residual gate."""

    def __init__(self, dim: int, *, activation: str = "relu", bias: bool = True) -> None:
        super().__init__()
        self.trans_proj = nn.Linear(dim, dim, bias=bias)
        self.gate_proj = nn.Linear(dim, dim, bias=bias)
        self.activation = activation.lower()

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> HighwayBlock:
        lins = call_site.extract_linears(recursive=False)
        if len(lins) < 2:
            msg = f"HighwayBlock requires >=2 Linear layers, got {len(lins)}"
            raise ValueError(msg)
        w0 = lins[0].weight
        dim = int(w0.shape[0])
        ops = set(call_site.function.query().op_types())
        act = "gelu" if "Gelu" in ops else ("tanh" if "Tanh" in ops else "relu")
        mod = cls(dim, activation=act, bias=(lins[0].bias is not None or lins[1].bias is not None))
        lins[0].into_module(mod.trans_proj)
        lins[1].into_module(mod.gate_proj)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _apply_activation(self.trans_proj(x), self.activation)
        t = torch.sigmoid(self.gate_proj(x))
        return h * t + x * (1.0 - t)


class SqueezeExcitation(nn.Module):
    """Matches ``neuron.functions::SqueezeExcitation`` channel attention block."""

    def __init__(self, channels: int, squeezed_channels: int, *, use_conv: bool = True) -> None:
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.fc1: nn.Module = nn.Conv2d(channels, squeezed_channels, 1)
            self.fc2: nn.Module = nn.Conv2d(squeezed_channels, channels, 1)
        else:
            self.fc1 = nn.Linear(channels, squeezed_channels)
            self.fc2 = nn.Linear(squeezed_channels, channels)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> SqueezeExcitation:
        convs = call_site.extract_convs(recursive=False)
        if len(convs) >= 2:
            c_in, c_mid = int(convs[0].weight.shape[1]), int(convs[0].weight.shape[0])
            mod = cls(c_in, c_mid, use_conv=True)
            mod.fc1 = convs[0].to_module()
            mod.fc2 = convs[1].to_module()
            return mod
        lins = call_site.extract_linears(recursive=False)
        if len(lins) >= 2:
            w0 = lins[0].weight
            c_in = int(w0.shape[1] if lins[0].trans_b else w0.shape[0])
            c_mid = int(w0.shape[0] if lins[0].trans_b else w0.shape[1])
            mod = cls(c_in, c_mid, use_conv=False)
            lins[0].into_module(mod.fc1)  # type: ignore[arg-type]
            lins[1].into_module(mod.fc2)  # type: ignore[arg-type]
            return mod
        msg = f"SqueezeExcitation could not extract 2 Conv/Linear layers from {call_site.name}"
        raise ValueError(msg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            scale = x.mean(dim=(2, 3), keepdim=True)
            if not self.use_conv:
                scale = scale.squeeze(-1).squeeze(-1)
                scale = torch.sigmoid(self.fc2(F.relu(self.fc1(scale)))).unsqueeze(-1).unsqueeze(-1)
            else:
                scale = torch.sigmoid(self.fc2(F.relu(self.fc1(scale))))
            return x * scale
        scale = x.mean(dim=-2, keepdim=True)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(scale))))


class SpatialGatingUnit(nn.Module):
    """Matches ``neuron.functions::SpatialGatingUnit``."""

    def __init__(self, dim: int, seq_or_feat_in: int | None = None, seq_or_feat_out: int | None = None, *, norm_type: str = "layernorm") -> None:
        super().__init__()
        self.norm = _make_norm(norm_type, dim)
        in_f = seq_or_feat_in or dim
        out_f = seq_or_feat_out or in_f
        self.proj = nn.Linear(in_f, out_f)

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> SpatialGatingUnit:
        norms = call_site.extract_norms(recursive=False)
        lins = call_site.extract_linears(recursive=False)
        n_dim = int(norms[0].weight.shape[0]) if norms else 64
        in_f = int(lins[0].weight.shape[1] if lins and lins[0].trans_b else (lins[0].weight.shape[0] if lins else n_dim))
        out_f = int(lins[0].weight.shape[0] if lins and lins[0].trans_b else (lins[0].weight.shape[1] if lins else n_dim))
        mod = cls(n_dim, in_f, out_f, norm_type=norms[0].op_type if norms else "layernorm")
        if norms:
            norms[0].into_module(mod.norm)
        if lins:
            lins[0].into_module(mod.proj)
        return mod

    def forward(self, branch_a: torch.Tensor, branch_b: torch.Tensor | None = None) -> torch.Tensor:
        if branch_b is None:
            branch_a, branch_b = branch_a.chunk(2, dim=-1)
        return branch_a * self.proj(self.norm(branch_b))


class ViTPatchEmbedding(nn.Module):
    """Vision Transformer patchify ``Conv2d`` + flatten + optional ``cls_token`` / ``pos_embed``."""

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 768,
        patch_size: int | tuple[int, int] = 16,
        num_patches: int | None = None,
        *,
        use_cls_token: bool = False,
        flatten: bool = True,
    ) -> None:
        super().__init__()
        ps = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=ps, stride=ps)
        self.flatten = flatten
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if use_cls_token else None
        extra = 1 if use_cls_token else 0
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + extra, embed_dim)) if num_patches is not None else None

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> ViTPatchEmbedding:
        convs = call_site.extract_convs(recursive=False)
        if not convs:
            msg = f"ViTPatchEmbedding requires Conv2d in {call_site.name}"
            raise ValueError(msg)
        cw = convs[0]
        mod = cls(
            in_channels=int(cw.weight.shape[1]),
            embed_dim=int(cw.weight.shape[0]),
            patch_size=(int(cw.weight.shape[2]), int(cw.weight.shape[3])),
        )
        mod.proj = cw.to_module()
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(x)
        if self.flatten:
            tokens = tokens.flatten(2).transpose(1, 2)
        if self.cls_token is not None:
            cls_tok = self.cls_token.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls_tok, tokens], dim=1)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed[:, : tokens.shape[1], :].to(tokens.dtype)
        return tokens


class ShiftedWindowAttention(nn.Module):
    """Swin-style 2D window partition -> MultiHeadAttention -> optional cyclic shift."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 7, shift_size: int = 0) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.attn = MultiHeadAttention(dim, num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, C]
        b, h, w, c = x.shape
        ws = self.window_size
        pad_b = (ws - h % ws) % ws
        pad_r = (ws - w % ws) % ws
        x_p = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = x_p.shape[1], x_p.shape[2]
        if self.shift_size > 0:
            x_p = torch.roll(x_p, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        wins = x_p.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, c)
        attn_out = self.attn(wins)
        out = attn_out.view(b, hp // ws, wp // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, c)
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return out[:, :h, :w, :]


class MambaSSM(nn.Module):
    """Selective State Space Model (Mamba) block: in_proj -> conv1d -> SiLU -> SSM scan -> gate -> out_proj."""

    def __init__(self, d_model: int, d_inner: int | None = None, d_conv: int = 4, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner or (2 * d_model)
        self.d_conv = d_conv
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, padding=d_conv - 1, groups=self.d_inner)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.a_log = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.d_param = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_part, z = xz.chunk(2, dim=-1)
        conv_out = F.silu(self.conv1d(x_part.transpose(1, 2))[..., :seq_len].transpose(1, 2))
        dt = F.softplus(self.dt_proj(conv_out))
        decay = torch.exp(-torch.exp(self.a_log).mean(dim=-1) * dt)
        state = torch.zeros((b, self.d_inner), device=x.device, dtype=x.dtype)
        ys: list[torch.Tensor] = []
        for t in range(seq_len):
            state = state * decay[:, t, :] + conv_out[:, t, :]
            ys.append(state)
        y = torch.stack(ys, dim=1) + conv_out * self.d_param
        return self.out_proj(y * F.silu(z))


class AudioLogMelCompressor(nn.Module):
    """Matches ``neuron.functions::AudioLogMelCompressor`` dynamic range log compression."""

    def __init__(
        self,
        clip_min: float = 1e-5,
        div1: float = 1.0,
        div2: float = 1.0,
        scale: float = 1.0,
        offset: float = 0.0,
        out_min: float = -20.0,
        out_max: float = 20.0,
    ) -> None:
        super().__init__()
        self.clip_min = clip_min
        self.div1 = div1
        self.div2 = div2
        self.scale = scale
        self.offset = offset
        self.out_min = out_min
        self.out_max = out_max

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> AudioLogMelCompressor:
        consts = [float(arr.ravel()[0]) for _, arr in call_site.extract_constants(min_numel=1, include_inline=True) if arr.size == 1]
        clip_min = next((v for v in consts if 0.0 < v < 1e-2), 1e-5)
        return cls(clip_min=clip_min)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.log(torch.clamp(x, min=self.clip_min) / self.div1) / self.div2
        h = h * self.scale + self.offset
        return torch.clamp(h, min=self.out_min, max=self.out_max)


class SequenceClassifierHead(nn.Module):
    """Matches ``neuron.functions::SequenceClassifierHead``: Norm -> Linear (-> optional squeeze/pool)."""

    def __init__(self, d_model: int, num_classes: int, *, norm_type: str = "layernorm", pool: str = "first", eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = _make_norm(norm_type, d_model, eps=eps)
        self.classifier = nn.Linear(d_model, num_classes)
        self.pool = pool

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> SequenceClassifierHead:
        norms = call_site.extract_norms(recursive=True)
        lins = call_site.extract_linears(recursive=True)
        if not lins:
            msg = f"SequenceClassifierHead requires >=1 Linear, found none in {call_site.name}"
            raise ValueError(msg)
        lw = lins[-1]
        in_d = int(lw.weight.shape[1] if lw.trans_b else lw.weight.shape[0])
        out_c = int(lw.weight.shape[0] if lw.trans_b else lw.weight.shape[1])
        mod = cls(in_d, out_c, norm_type=norms[0].op_type if norms else "layernorm", eps=norms[0].epsilon if norms else 1e-6)
        if norms:
            norms[0].into_module(mod.norm)
        lw.into_module(mod.classifier)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if h.ndim == 3:
            h = h.mean(dim=1) if self.pool == "mean" else h[:, 0, :]
        return self.classifier(h)


class MultiTaskDecoderHead(nn.Module):
    """Multi-head output projection returning a tuple of task logits."""

    def __init__(self, in_features: int, head_dims: Sequence[int], *, bias: bool = True) -> None:
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(in_features, d, bias=bias) for d in head_dims])

    @classmethod
    def from_call_site(cls, call_site: FunctionCallSite) -> MultiTaskDecoderHead:
        lins = call_site.extract_linears(recursive=True)
        if not lins:
            msg = f"MultiTaskDecoderHead requires >=1 Linear head in {call_site.name}"
            raise ValueError(msg)
        w0 = lins[0].weight
        in_f = int(w0.shape[1] if lins[0].trans_b else w0.shape[0])
        dims = [int(lw.weight.shape[0] if lw.trans_b else lw.weight.shape[1]) for lw in lins]
        mod = cls(in_f, dims, bias=any(lw.bias is not None for lw in lins))
        for lw, h in zip(lins, mod.heads, strict=False):
            lw.into_module(h)  # type: ignore[arg-type]
        return mod

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(h(x) for h in self.heads)


class DeepMLPNormAct(nn.Module):
    """Stacked ``[Linear -> Norm -> Activation]`` MLP block."""

    def __init__(
        self,
        dims: Sequence[int],
        *,
        norm_type: str = "layernorm",
        activation: str = "gelu",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dims[i], dims[i + 1]),
                _make_norm(norm_type, dims[i + 1], eps=eps),
            )
            for i in range(len(dims) - 1)
        ])
        self.activation = activation.lower()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = _apply_activation(layer(h), self.activation)
        return h


_STANDALONE_BLOCK_CLASSES: dict[str, type[nn.Module]] = {
    "RMSNorm": RMSNorm,
    "SkipLayerNorm": SkipLayerNorm,
    "SkipRMSNorm": SkipRMSNorm,
    "Linear": Linear,
    "GatedUnit": GatedUnit,
    "FeedForward": FeedForward,
    "FeedForwardSwiGLU": FeedForwardSwiGLU,
    "SplitQKV": SplitQKV,
    "MergeHeads": MergeHeads,
    "AxialRearrange": AxialRearrange,
    "RotaryEmbedding": RotaryEmbedding,
    "AttentionKeyPaddingMask": AttentionKeyPaddingMask,
    "MultiFieldEmbedding": MultiFieldEmbedding,
    "ResidualBlock": ResidualBlock,
    "LogitsSoftCap": LogitsSoftCap,
    "SoftmaxMatMul": SoftmaxMatMul,
    "ScaledDotProductAttention": ScaledDotProductAttention,
    "MultiHeadAttention": MultiHeadAttention,
    "GroupedQueryAttention": MultiHeadAttention,
    "MultiHeadLatentAttention": MultiHeadLatentAttention,
    "DifferentialAttention": DifferentialAttention,
    "HighwayBlock": HighwayBlock,
    "SqueezeExcitation": SqueezeExcitation,
    "SpatialGatingUnit": SpatialGatingUnit,
    "ViTPatchEmbedding": ViTPatchEmbedding,
    "ShiftedWindowAttention": ShiftedWindowAttention,
    "MambaSSM": MambaSSM,
    "AudioLogMelCompressor": AudioLogMelCompressor,
    "SequenceClassifierHead": SequenceClassifierHead,
    "MultiTaskDecoderHead": MultiTaskDecoderHead,
    "DeepMLPNormAct": DeepMLPNormAct,
}


def _strip_call_site_methods(class_src: str) -> str:
    """Remove ``@classmethod def from_call_site`` & ``FunctionCallSite`` type annotations for standalone emission."""
    tree = ast.parse(class_src)
    lines = class_src.splitlines(keepends=True)
    cls_node = tree.body[0]
    if not isinstance(cls_node, ast.ClassDef):
        return class_src
    drop_ranges: list[tuple[int, int]] = []
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "from_call_site":
            start = item.decorator_list[0].lineno if item.decorator_list else item.lineno
            drop_ranges.append((start, item.end_lineno or item.lineno))
    kept: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if any(s <= idx <= e for s, e in drop_ranges):
            continue
        kept.append(line.replace("np.ndarray | ", "").replace("np.ndarray", "torch.Tensor"))
    return "".join(kept).rstrip() + "\n"


def export_standalone_blocks(block_names: Sequence[str]) -> str:
    """Return self-contained pure-PyTorch source code for requested ``pytorch_blocks`` classes.

    Strips ONNX / ``neuron_toolkit`` extractor methods (``from_call_site``) so emitted
    standalone model files have zero dependency on ``neuron_toolkit``, ``onnx``, or ``numpy``.
    """
    needed: list[str] = []
    seen: set[str] = set()
    # Expand transitive dependencies inside pytorch_blocks
    deps_map: dict[str, tuple[str, ...]] = {
        "SkipRMSNorm": ("RMSNorm",),
        "FeedForward": ("RMSNorm",),
        "FeedForwardSwiGLU": ("RMSNorm",),
        "MultiHeadAttention": ("ScaledDotProductAttention",),
        "GroupedQueryAttention": ("MultiHeadAttention", "ScaledDotProductAttention"),
        "ShiftedWindowAttention": ("MultiHeadAttention", "ScaledDotProductAttention"),
        "SpatialGatingUnit": ("RMSNorm",),
        "SequenceClassifierHead": ("RMSNorm",),
        "DeepMLPNormAct": ("RMSNorm",),
    }

    def _visit(name: str) -> None:
        if name in seen or name not in _STANDALONE_BLOCK_CLASSES:
            return
        seen.add(name)
        for dep in deps_map.get(name, ()):
            _visit(dep)
        needed.append(name)

    for b in block_names:
        _visit(b)

    helpers_src = (
        inspect.getsource(_apply_activation)
        + "\n\n"
        + inspect.getsource(_make_norm)
    )
    parts = [helpers_src]
    emitted_cls: set[type[nn.Module]] = set()
    for name in needed:
        cls_obj = _STANDALONE_BLOCK_CLASSES[name]
        if cls_obj in emitted_cls:
            continue
        emitted_cls.add(cls_obj)
        parts.append(_strip_call_site_methods(inspect.getsource(cls_obj)))
    return "\n\n".join(parts)


__all__ = [
    "AttentionKeyPaddingMask",
    "AudioLogMelCompressor",
    "AxialRearrange",
    "DeepMLPNormAct",
    "DifferentialAttention",
    "FeedForward",
    "FeedForwardSwiGLU",
    "GatedUnit",
    "GroupedQueryAttention",
    "HighwayBlock",
    "Linear",
    "LogitsSoftCap",
    "MambaSSM",
    "MergeHeads",
    "MultiFieldEmbedding",
    "MultiHeadAttention",
    "MultiHeadLatentAttention",
    "MultiTaskDecoderHead",
    "RMSNorm",
    "ResidualBlock",
    "RotaryEmbedding",
    "ScaledDotProductAttention",
    "SequenceClassifierHead",
    "ShiftedWindowAttention",
    "SkipLayerNorm",
    "SkipRMSNorm",
    "SoftmaxMatMul",
    "SpatialGatingUnit",
    "SplitQKV",
    "SqueezeExcitation",
    "ViTPatchEmbedding",
    "export_standalone_blocks",
]
