"""PyTorch helpers for TFLite/ORT DynamicQuantizeMatMul and reconstructed weight export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def dequantize_onnx_tensor(
    weight_q: np.ndarray | torch.Tensor,
    scale: float | np.ndarray | torch.Tensor,
    zero_point: int | float | np.ndarray | torch.Tensor = 0,
    *,
    transpose: bool = False,
    axis: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize an ONNX int8/uint8 tensor via ``(q - zero_point) * scale`` (scalar or per-axis)."""
    w = (
        torch.from_numpy(np.array(weight_q, copy=True))
        if not isinstance(weight_q, torch.Tensor)
        else weight_q.detach().clone()
    )
    w = w.to(dtype=dtype)
    if isinstance(zero_point, torch.Tensor):
        zp = zero_point.detach().to(dtype=dtype, device=w.device)
    else:
        zp = torch.as_tensor(np.array(zero_point, copy=True), dtype=dtype, device=w.device)
    if isinstance(scale, torch.Tensor):
        sc = scale.detach().to(dtype=dtype, device=w.device)
    else:
        sc = torch.as_tensor(np.array(scale, copy=True), dtype=dtype, device=w.device)

    if axis is not None and w.ndim >= 2:
        norm_ax = axis if axis >= 0 else axis + w.ndim
        bshape = [w.shape[norm_ax] if i == norm_ax else 1 for i in range(w.ndim)]
        if sc.ndim == 1 and sc.numel() == w.shape[norm_ax]:
            sc = sc.reshape(bshape)
        if zp.ndim == 1 and zp.numel() == w.shape[norm_ax]:
            zp = zp.reshape(bshape)

    deq = (w - zp) * sc
    if transpose and deq.ndim == 2:
        deq = deq.t().contiguous()
    return deq


class DynamicQuantizedLinear(nn.Module):
    """PyTorch equivalent of ORT ``com.microsoft::DynamicQuantizeMatMul`` (+ optional bias).

    Stores quantized ``weight_q`` (shape ``[K, N]`` matching ONNX MatMul layout),
    ``scale``, and ``zero_point`` as buffers. Supports two execution modes:
      - ``simulate_dynamic_quant=True`` (default): dynamically quantizes activation
        ``x`` to uint8 before matmul, matching ORT ``DynamicQuantizeMatMul`` to ~1e-6.
      - ``simulate_dynamic_quant=False``: runs dequantized float32 ``x @ W_deq + bias``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = False,
        simulate_dynamic_quant: bool = True,
    ) -> None:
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

    @classmethod
    def from_onnx_weights(
        cls,
        weight_q: np.ndarray | torch.Tensor,
        scale: float | np.ndarray | torch.Tensor,
        zero_point: int | float | np.ndarray | torch.Tensor = 0,
        bias: np.ndarray | torch.Tensor | None = None,
        *,
        simulate_dynamic_quant: bool = True,
    ) -> DynamicQuantizedLinear:
        """Construct and populate a ``DynamicQuantizedLinear`` from ONNX tensors."""
        w_np = weight_q.detach().cpu().numpy() if isinstance(weight_q, torch.Tensor) else np.array(weight_q, copy=True)
        if w_np.ndim != 2:
            msg = f"Expected 2D weight_q [in_features, out_features], got shape {w_np.shape}"
            raise ValueError(msg)
        in_f, out_f = int(w_np.shape[0]), int(w_np.shape[1])
        mod = cls(
            in_f,
            out_f,
            has_bias=bias is not None,
            simulate_dynamic_quant=simulate_dynamic_quant,
        )
        mod.load_onnx_tensors(w_np, scale, zero_point, bias=bias)
        return mod

    def load_onnx_tensors(
        self,
        weight_q: np.ndarray | torch.Tensor,
        scale: float | np.ndarray | torch.Tensor,
        zero_point: int | float | np.ndarray | torch.Tensor = 0,
        bias: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Load quantized weight, scale, zero_point, and optional bias in-place."""
        w_t = torch.from_numpy(np.array(weight_q, copy=True)) if not isinstance(weight_q, torch.Tensor) else weight_q.detach().clone()
        sc_t = torch.as_tensor(np.array(scale, copy=True), dtype=torch.float32) if not isinstance(scale, torch.Tensor) else scale.detach().to(torch.float32)
        zp_t = torch.as_tensor(np.array(zero_point, copy=True)) if not isinstance(zero_point, torch.Tensor) else zero_point.detach().clone()

        # Resize buffers if scale/zero_point are per-column vectors
        self.register_buffer("weight_q", w_t.to(device=self.weight_q.device))
        self.register_buffer("weight_scale", sc_t.to(device=self.weight_scale.device))
        self.register_buffer("weight_zero_point", zp_t.to(device=self.weight_q.device))
        if bias is not None:
            b_t = torch.from_numpy(np.array(bias, copy=True)) if not isinstance(bias, torch.Tensor) else bias.detach().clone()
            if self.bias is None:
                self.bias = nn.Parameter(b_t.to(dtype=torch.float32, device=self.weight_q.device))
            else:
                with torch.no_grad():
                    self.bias.copy_(b_t.to(dtype=self.bias.dtype, device=self.bias.device))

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
        # Resize scalar () buffers cleanly when loading per-channel quantized checkpoints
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
        """Materialize a standard float ``torch.nn.Linear`` with dequantized weights."""
        eff_dtype = dtype or (self.bias.dtype if self.bias is not None else torch.float32)
        linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, dtype=eff_dtype)
        w_deq = dequantize_onnx_tensor(
            self.weight_q,
            self.weight_scale,
            self.weight_zero_point,
            transpose=True,
            dtype=eff_dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(w_deq.to(device=linear.weight.device))
            if self.bias is not None and linear.bias is not None:
                linear.bias.copy_(self.bias.detach().to(dtype=eff_dtype, device=linear.bias.device))
        return linear

    def to_float(self) -> nn.Linear:
        """Alias for ``to_float_linear()`` supporting uniform ``.to_float()`` interfaces."""
        return self.to_float_linear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_deq = (self.weight_q.to(torch.float32) - self.weight_zero_point.to(torch.float32)) * self.weight_scale.to(
            torch.float32
        )
        if self.simulate_dynamic_quant:
            x_f = x.to(torch.float32)
            x_min = torch.clamp(x_f.min(), max=0.0)
            x_max = torch.clamp(x_f.max(), min=0.0)
            x_scale = torch.clamp((x_max - x_min) / 255.0, min=1e-8)
            x_zp = torch.round(-x_min / x_scale).clamp(0.0, 255.0)
            x_q = torch.round(x_f / x_scale + x_zp).clamp(0.0, 255.0)
            x_deq = (x_q - x_zp) * x_scale
            out = torch.matmul(x_deq, w_deq)
        else:
            out = torch.matmul(x.to(torch.float32), w_deq)

        if self.bias is not None:
            out = out + self.bias.to(torch.float32)
        return out.to(out_dtype)


class QDQAct(nn.Module):
    """Static ``QuantizeLinear -> DequantizeLinear`` fake-quantization activation module."""

    def __init__(
        self,
        scale: float | np.ndarray | torch.Tensor = 1.0,
        zero_point: int | float | np.ndarray | torch.Tensor = 0,
        *,
        signed: bool = False,
        axis: int | None = None,
    ) -> None:
        super().__init__()
        self.signed = signed
        self.axis = axis
        sc_t = (
            scale.detach().to(torch.float32)
            if isinstance(scale, torch.Tensor)
            else torch.as_tensor(np.array(scale, copy=True), dtype=torch.float32)
        )
        zp_t = (
            zero_point.detach().to(torch.float32)
            if isinstance(zero_point, torch.Tensor)
            else torch.as_tensor(np.array(zero_point, copy=True), dtype=torch.float32)
        )
        self.register_buffer("scale", sc_t)
        self.register_buffer("zero_point", zp_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qmin, qmax = (-128.0, 127.0) if self.signed else (0.0, 255.0)
        sc = self.scale
        zp = self.zero_point
        if self.axis is not None and x.ndim >= 2:
            ax = self.axis if self.axis >= 0 else self.axis + x.ndim
            bsh = [x.shape[ax] if i == ax else 1 for i in range(x.ndim)]
            if sc.ndim == 1 and sc.numel() == x.shape[ax]:
                sc = sc.reshape(bsh)
            if zp.ndim == 1 and zp.numel() == x.shape[ax]:
                zp = zp.reshape(bsh)
        x_q = torch.round(x.float() / sc + zp).clamp(qmin, qmax)
        return ((x_q - zp) * sc).to(x.dtype)


class StaticQuantizedLinear(nn.Module):
    """Matches ONNX static QDQ / ``QLinearMatMul`` linear layers with optional per-axis scale."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = False,
        transpose_weight: bool = True,
        weight_axis: int | None = None,
        signed_act: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.transpose_weight = transpose_weight
        self.weight_axis = weight_axis
        self.signed_act = signed_act

        w_shape = (out_features, in_features) if transpose_weight else (in_features, out_features)
        self.register_buffer("weight_q", torch.zeros(w_shape, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("weight_zero_point", torch.zeros((), dtype=torch.int8))
        self.register_buffer("input_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("input_zero_point", torch.zeros((), dtype=torch.float32))
        if has_bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_onnx_weights(
        cls,
        weight_q: np.ndarray | torch.Tensor,
        weight_scale: float | np.ndarray | torch.Tensor,
        weight_zero_point: int | float | np.ndarray | torch.Tensor = 0,
        bias: np.ndarray | torch.Tensor | None = None,
        *,
        input_scale: float | np.ndarray | torch.Tensor = 1.0,
        input_zero_point: int | float | np.ndarray | torch.Tensor = 0,
        transpose_weight: bool = True,
        weight_axis: int | None = None,
        signed_act: bool = False,
    ) -> StaticQuantizedLinear:
        w_np = weight_q.detach().cpu().numpy() if isinstance(weight_q, torch.Tensor) else np.array(weight_q, copy=True)
        out_f, in_f = (int(w_np.shape[0]), int(w_np.shape[1])) if transpose_weight else (int(w_np.shape[1]), int(w_np.shape[0]))
        mod = cls(
            in_f,
            out_f,
            has_bias=bias is not None,
            transpose_weight=transpose_weight,
            weight_axis=weight_axis,
            signed_act=signed_act,
        )
        mod.register_buffer("weight_q", torch.from_numpy(w_np))
        mod.register_buffer("weight_scale", torch.as_tensor(np.array(weight_scale, copy=True), dtype=torch.float32))
        mod.register_buffer("weight_zero_point", torch.as_tensor(np.array(weight_zero_point, copy=True)))
        mod.register_buffer("input_scale", torch.as_tensor(np.array(input_scale, copy=True), dtype=torch.float32))
        mod.register_buffer("input_zero_point", torch.as_tensor(np.array(input_zero_point, copy=True), dtype=torch.float32))
        if bias is not None and mod.bias is not None:
            with torch.no_grad():
                mod.bias.copy_(torch.as_tensor(np.array(bias, copy=True), dtype=torch.float32))
        return mod

    def to_float_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        """Convert to a standard dequantized ``nn.Linear`` module."""
        eff_dtype = dtype or torch.float32
        w_deq = dequantize_onnx_tensor(
            self.weight_q,
            self.weight_scale,
            self.weight_zero_point,
            transpose=not self.transpose_weight,
            axis=self.weight_axis,
            dtype=eff_dtype,
        )
        linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, dtype=eff_dtype)
        with torch.no_grad():
            linear.weight.copy_(w_deq.to(device=linear.weight.device))
            if self.bias is not None and linear.bias is not None:
                linear.bias.copy_(self.bias.detach().to(dtype=eff_dtype, device=linear.bias.device))
        return linear

    def to_float(self) -> nn.Linear:
        """Alias for ``to_float_linear()``."""
        return self.to_float_linear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = dequantize_onnx_tensor(
            self.weight_q,
            self.weight_scale,
            self.weight_zero_point,
            transpose=False,
            axis=self.weight_axis,
            dtype=torch.float32,
        ).to(x.device)
        x_f = x.to(torch.float32)
        if self.transpose_weight:
            out = torch.nn.functional.linear(x_f, w_deq, self.bias.to(torch.float32) if self.bias is not None else None)
        else:
            out = torch.matmul(x_f, w_deq)
            if self.bias is not None:
                out = out + self.bias.to(torch.float32)
        return out.to(x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32)


class StaticQuantizedConv2d(nn.Module):
    """Matches ONNX static QDQ / ``QLinearConv`` Conv2d with optional per-channel output scale."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        *,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        dilation: tuple[int, int] = (1, 1),
        groups: int = 1,
        has_bias: bool = False,
        weight_axis: int | None = 0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight_axis = weight_axis
        self.register_buffer(
            "weight_q",
            torch.zeros((out_channels, in_channels // max(1, groups), *kernel_size), dtype=torch.int8),
        )
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("weight_zero_point", torch.zeros((), dtype=torch.int8))
        if has_bias:
            self.bias = nn.Parameter(torch.zeros((out_channels,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_onnx_weights(
        cls,
        weight_q: np.ndarray | torch.Tensor,
        weight_scale: float | np.ndarray | torch.Tensor,
        weight_zero_point: int | float | np.ndarray | torch.Tensor = 0,
        bias: np.ndarray | torch.Tensor | None = None,
        *,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        dilation: tuple[int, int] = (1, 1),
        groups: int = 1,
        weight_axis: int | None = 0,
    ) -> StaticQuantizedConv2d:
        w_np = weight_q.detach().cpu().numpy() if isinstance(weight_q, torch.Tensor) else np.array(weight_q, copy=True)
        out_c, in_per_g, kh, kw = [int(v) for v in w_np.shape]
        mod = cls(
            in_per_g * groups,
            out_c,
            (kh, kw),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            has_bias=bias is not None,
            weight_axis=weight_axis,
        )
        mod.register_buffer("weight_q", torch.from_numpy(w_np))
        mod.register_buffer("weight_scale", torch.as_tensor(np.array(weight_scale, copy=True), dtype=torch.float32))
        mod.register_buffer("weight_zero_point", torch.as_tensor(np.array(weight_zero_point, copy=True)))
        if bias is not None and mod.bias is not None:
            with torch.no_grad():
                mod.bias.copy_(torch.as_tensor(np.array(bias, copy=True), dtype=torch.float32))
        return mod

    def to_float_conv2d(self, dtype: torch.dtype | None = None) -> nn.Conv2d:
        """Materialize a standard float ``nn.Conv2d`` with dequantized weights."""
        eff_dtype = dtype or torch.float32
        w_deq = dequantize_onnx_tensor(
            self.weight_q,
            self.weight_scale,
            self.weight_zero_point,
            axis=self.weight_axis,
            dtype=eff_dtype,
        )
        conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=self.bias is not None,
            dtype=eff_dtype,
        )
        with torch.no_grad():
            conv.weight.copy_(w_deq.to(device=conv.weight.device))
            if self.bias is not None and conv.bias is not None:
                conv.bias.copy_(self.bias.detach().to(dtype=eff_dtype, device=conv.bias.device))
        return conv

    def to_float(self) -> nn.Conv2d:
        """Alias for ``to_float_conv2d()``."""
        return self.to_float_conv2d()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = dequantize_onnx_tensor(
            self.weight_q,
            self.weight_scale,
            self.weight_zero_point,
            axis=self.weight_axis,
            dtype=torch.float32,
        ).to(x.device)
        out = torch.nn.functional.conv2d(
            x.to(torch.float32),
            w_deq,
            bias=self.bias.to(torch.float32) if self.bias is not None else None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return out.to(x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32)


def convert_to_float_linears(module: nn.Module, *, inplace: bool = False) -> nn.Module:
    """Replace all ``DynamicQuantizedLinear``, ``StaticQuantizedLinear``, and ``StaticQuantizedConv2d`` submodules with float equivalents."""
    import copy

    target = module if inplace else copy.deepcopy(module)
    for name, child in list(target.named_children()):
        if isinstance(child, (DynamicQuantizedLinear, StaticQuantizedLinear)):
            setattr(target, name, child.to_float_linear())
        elif isinstance(child, StaticQuantizedConv2d):
            setattr(target, name, child.to_float_conv2d())
        elif hasattr(child, "to_float") and callable(child.to_float) and type(child).__name__.endswith("Quantized"):
            setattr(target, name, child.to_float())
        else:
            convert_to_float_linears(child, inplace=True)
    return target


convert_to_float_modules = convert_to_float_linears


def export_pytorch_weights(
    module: nn.Module,
    output_path: str | Path,
    *,
    dequantize: bool = False,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Export a reconstructed PyTorch module's weights to ``.safetensors`` or ``.pt``.

    Args:
        module: Reconstructed PyTorch ``nn.Module``.
        output_path: Destination ``.safetensors`` or ``.pt`` / ``.pth`` file.
        dequantize: If True, materialize ``DynamicQuantizedLinear`` submodules as
            dequantized float32 ``weight`` (transposed to ``[out, in]``) + ``bias``.
        write_manifest: Write a sibling ``<stem>_manifest.json`` summary alongside weights.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    state: dict[str, torch.Tensor] = {}
    quantized_modules: list[str] = []

    if dequantize:
        skip_prefixes: tuple[str, ...] = ()
        dq_names: list[str] = []
        for mod_name, submod in module.named_modules():
            if isinstance(submod, DynamicQuantizedLinear):
                quantized_modules.append(mod_name or "<root>")
                dq_names.append(mod_name)
                prefix = f"{mod_name}." if mod_name else ""
                w_deq = dequantize_onnx_tensor(
                    submod.weight_q,
                    submod.weight_scale,
                    submod.weight_zero_point,
                    transpose=True,
                    dtype=torch.float32,
                )
                state[f"{prefix}weight"] = w_deq.cpu().contiguous()
                if submod.bias is not None:
                    state[f"{prefix}bias"] = submod.bias.detach().cpu().contiguous()
        skip_prefixes = tuple(f"{n}." if n else "" for n in dq_names)
        for key, tensor in module.state_dict().items():
            if any(key.startswith(pfx) for pfx in skip_prefixes if pfx):
                continue
            if "" in skip_prefixes and key in ("weight_q", "weight_scale", "weight_zero_point", "bias"):
                continue
            state[key] = tensor.detach().cpu().contiguous()
    else:
        for mod_name, submod in module.named_modules():
            if isinstance(submod, DynamicQuantizedLinear):
                quantized_modules.append(mod_name or "<root>")
        state = {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}

    ext = out_p.suffix.lower()
    format_used = "pt"
    if ext == ".safetensors":
        try:
            from safetensors.torch import save_file

            save_file(state, str(out_p))
            format_used = "safetensors"
        except ImportError:
            # Fallback to pure-numpy safetensors header+payload writer
            _save_state_safetensors_numpy(state, out_p)
            format_used = "safetensors"
    else:
        torch.save(state, str(out_p))
        format_used = "pt"

    total_params = int(sum(t.numel() for t in state.values()))
    manifest = {
        "weights_path": str(out_p),
        "format": format_used,
        "dequantized": dequantize,
        "tensor_count": len(state),
        "total_elements": total_params,
        "quantized_modules": quantized_modules,
        "tensors": {
            k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
            for k, v in state.items()
        },
    }
    if write_manifest:
        manifest_path = out_p.with_name(f"{out_p.stem}_manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest["manifest_path"] = str(manifest_path)

    return manifest


def _save_state_safetensors_numpy(state: dict[str, torch.Tensor], out_p: Path) -> None:
    """Write a valid safetensors file using only NumPy + stdlib if safetensors package is absent."""
    import struct

    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
        np.dtype("int64"): "I64",
        np.dtype("int32"): "I32",
        np.dtype("int16"): "I16",
        np.dtype("int8"): "I8",
        np.dtype("uint8"): "U8",
        np.dtype("bool"): "BOOL",
    }
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(state):
        arr = np.ascontiguousarray(state[key].numpy())
        st_dtype = dtype_map.get(arr.dtype)
        if st_dtype is None:
            arr = arr.astype(np.float32)
            st_dtype = "F32"
        raw = arr.tobytes()
        header[key] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with out_p.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
