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
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize an ONNX int8/uint8 weight tensor via ``(q - zero_point) * scale``."""
    w = torch.from_numpy(np.array(weight_q, copy=True)) if not isinstance(weight_q, torch.Tensor) else weight_q.detach().clone()
    w = w.to(dtype=dtype)
    if isinstance(zero_point, torch.Tensor):
        zp = zero_point.detach().to(dtype=dtype)
    else:
        zp = torch.as_tensor(np.array(zero_point, copy=True), dtype=dtype)
    if isinstance(scale, torch.Tensor):
        sc = scale.detach().to(dtype=dtype)
    else:
        sc = torch.as_tensor(np.array(scale, copy=True), dtype=dtype)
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

    def to_float_linear(self) -> nn.Linear:
        """Materialize a standard float32 ``torch.nn.Linear`` with dequantized weights."""
        linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        w_deq = dequantize_onnx_tensor(
            self.weight_q,
            self.weight_scale,
            self.weight_zero_point,
            transpose=True,
            dtype=torch.float32,
        )
        with torch.no_grad():
            linear.weight.copy_(w_deq.to(device=linear.weight.device))
            if self.bias is not None and linear.bias is not None:
                linear.bias.copy_(self.bias.detach().to(device=linear.bias.device))
        return linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = (self.weight_q.to(torch.float32) - self.weight_zero_point.to(torch.float32)) * self.weight_scale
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
            out = out + self.bias
        return out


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
