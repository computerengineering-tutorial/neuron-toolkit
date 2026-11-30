"""Structured PyTorch reconstruction sample (Conformer-style Transformer Encoder).

Demonstrates the decoupled reconstruction architecture & strict Code Taste:
1. Pure PyTorch Model Section (``EncoderConfig``, ``PositionalSinCosEmbedding``,
   ``TransformerBlock``, ``ConformerEncoder``) with ``from_pretrained()``,
   ``.to_float()``, dynamic batch support, zero ``.tolist()``/``.item()``/``.numpy()``
   in ``forward()``, and TFLite lowering artifacts (e.g. ``ff_mask_zero``) stripped.
2. Decoupled ONNX Loader Section (``load_conformer_from_onnx``, ``save_conformer_checkpoint``)
   using ``NeuronGraph`` & ``FunctionCallSite`` with zero hardcoded weight keys.
3. Declarative Verification Suite (``@test_from_onnx`` + ``OnnxVerificationSuite`` +
   ``strict=True`` checkpoint reload test).

Run standalone or via pytest:
    NEURON_ONNX_MODEL=<model.onnx> PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/examples/sample_conformer_encoder.py
    NEURON_ONNX_MODEL=<model.onnx> pytest --no-cov .agents/plugins/onnx-to-pytorch/examples/sample_conformer_encoder.py
"""

# ruff: noqa: N812, S101

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from neuron_toolkit import FunctionCallSite, NeuronGraph
from neuron_toolkit.eval import (
    DynamicQuantizedLinear,
    OnnxVerificationSuite,
    convert_to_float_modules,
    dequantize_onnx_tensor,
    export_pytorch_weights,
    test_from_onnx,
)

ONNX_PATH = os.environ.get("NEURON_ONNX_MODEL", "<model.onnx>")
_MASK_NEG_INF = -0.7 * float(np.finfo(np.float32).max)


# ---------------------------------------------------------------------------
# 1. Pure PyTorch Model Section (in real projects, lives in <model>.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncoderConfig:
    """Architecture hyperparameters persisted in ``<model>_config.json``."""

    vocab_size: int = 8000
    d_model: int = 512
    d_ff: int = 2048
    num_heads: int = 4
    num_layers: int = 6
    norm_eps: float = 1e-6


class PositionalSinCosEmbedding(nn.Module):
    """Sinusoidal positional encoding matching ``neuron.functions::PositionalSinCosEmbedding``."""

    def __init__(self, inv_timescales: torch.Tensor | None = None, half_dim: int = 256) -> None:
        super().__init__()
        buf = inv_timescales.to(torch.float32) if inv_timescales is not None else torch.zeros((1, 1, half_dim))
        self.register_buffer("inv_timescales", buf)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        scaled = pos.unsqueeze(2) * self.inv_timescales
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=2)


class GatedUnitRelu(nn.Module):
    """Matches ``neuron.functions::GatedUnit_Relu_*``."""

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return x * F.relu(gate)


class RelativeMultiHeadAttention(nn.Module):
    """Unified module for ``neuron.functions::RelativeMultiHeadAttention_*`` variants."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 4,
        *,
        simulate_dynamic_quant: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.v_proj = DynamicQuantizedLinear(d_model, d_model, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.k_proj = DynamicQuantizedLinear(d_model, d_model, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.q_proj = DynamicQuantizedLinear(d_model, d_model, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.out_proj = DynamicQuantizedLinear(d_model, d_model, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.q_scale = nn.Parameter(torch.ones((self.head_dim,), dtype=torch.float32))
        self.inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)

    def to_float(self) -> RelativeMultiHeadAttention:
        """Convert quantized linears to pure float32 ``nn.Linear`` modules."""
        return convert_to_float_modules(self)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        t_len, b_size, _ = x.shape
        x_flat = x.reshape(-1, self.d_model)
        bh = b_size * self.num_heads

        v = self.v_proj(x_flat).reshape(t_len, bh, self.head_dim).transpose(0, 1)
        k = self.k_proj(x_flat).reshape(t_len, bh, self.head_dim).transpose(0, 1)
        q = (self.q_proj(x_flat).reshape(-1, self.head_dim) * self.q_scale).reshape(t_len, bh, self.head_dim).permute(1, 2, 0)

        logits = (torch.bmm(k, q) * self.inv_sqrt_d).permute(2, 0, 1).reshape(-1, t_len)
        is_masked = attn_mask.expand(t_len, bh, t_len).reshape(-1, t_len) > 0.0
        probs = F.softmax(logits * (~is_masked).float() + is_masked.float() * _MASK_NEG_INF, dim=-1)

        ctx = torch.bmm(probs.reshape(t_len, bh, t_len).transpose(0, 1), v).transpose(0, 1).reshape(t_len * b_size, self.d_model)
        return self.out_proj(ctx).reshape(t_len, b_size, self.d_model)


class TransformerBlock(nn.Module):
    """Unified module for ``TransformerBlock_*`` variants (with or without final LayerNorm)."""

    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 2048,
        num_heads: int = 4,
        *,
        with_final_norm: bool = True,
        norm_eps: float = 1e-6,
        simulate_dynamic_quant: bool = True,
    ) -> None:
        super().__init__()
        self.attn = RelativeMultiHeadAttention(d_model=d_model, num_heads=num_heads, simulate_dynamic_quant=simulate_dynamic_quant)
        self.norm1 = nn.LayerNorm(d_model, eps=norm_eps)
        self.ff0 = DynamicQuantizedLinear(d_model, d_ff, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.gated_relu = GatedUnitRelu()
        self.ff1 = DynamicQuantizedLinear(d_ff, d_model, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.norm2 = nn.LayerNorm(d_model, eps=norm_eps) if with_final_norm else None

    def to_float(self) -> TransformerBlock:
        """Convert quantized linears to pure float32 ``nn.Linear`` modules."""
        return convert_to_float_modules(self)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        ff_mask_keep: torch.Tensor,
    ) -> torch.Tensor:
        residual = x + self.attn(x, attn_mask)
        h = self.norm1(residual)

        t_len, b_size, _ = h.shape
        ff_h = self.gated_relu(ff_mask_keep, self.ff0(h.reshape(-1, h.shape[-1])).reshape(t_len, b_size, -1))
        ff_out = self.ff1(ff_h.reshape(-1, ff_h.shape[-1])).reshape(t_len, b_size, -1) * ff_mask_keep

        out = residual + ff_out
        return self.norm2(out) if self.norm2 is not None else out


class ConformerEncoder(nn.Module):
    """Standalone Conformer encoder supporting ``from_pretrained()`` and ``.to_float()``."""

    def __init__(self, config: EncoderConfig, *, simulate_dynamic_quant: bool = True) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("emb_q", torch.zeros((config.vocab_size, config.d_model), dtype=torch.int8))
        self.register_buffer("emb_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("emb_zp", torch.zeros((), dtype=torch.int8))
        self.pos_emb = PositionalSinCosEmbedding(half_dim=config.d_model // 2)
        self.in_norm = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                d_ff=config.d_ff,
                num_heads=config.num_heads,
                with_final_norm=(i < config.num_layers - 1),
                norm_eps=config.norm_eps,
                simulate_dynamic_quant=simulate_dynamic_quant,
            )
            for i in range(config.num_layers)
        ])

    def to_float(self) -> ConformerEncoder:
        """De-quantize all ``DynamicQuantizedLinear`` layers to float32 ``nn.Linear``."""
        return convert_to_float_modules(self)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        map_location: str = "cpu",
        simulate_dynamic_quant: bool = True,
    ) -> ConformerEncoder:
        """Cold-start load from ``conformer_config.json`` + ``conformer.safetensors`` (``strict=True``)."""
        root = Path(model_dir)
        cfg_file = next(root.glob("*_config.json"))
        weights_file = next(root.glob("*.safetensors"))
        cfg = EncoderConfig(**json.loads(cfg_file.read_text(encoding="utf-8")))
        model = cls(cfg, simulate_dynamic_quant=simulate_dynamic_quant)
        model.load_state_dict(load_file(str(weights_file), device=map_location), strict=True)
        model.eval()
        return model

    def forward(self, src_paddings: torch.Tensor, src_ids: torch.Tensor) -> torch.Tensor:
        b_size, t_len = src_ids.shape
        tok_deq = dequantize_onnx_tensor(F.embedding(src_ids.to(torch.long), self.emb_q), self.emb_scale, self.emb_zp)
        pos = torch.arange(0, t_len, device=src_ids.device, dtype=torch.float32).unsqueeze(0)
        x = self.in_norm((tok_deq + self.pos_emb(pos)).transpose(0, 1))

        paddings_t = src_paddings.transpose(0, 1)
        attn_mask = (
            paddings_t.reshape(t_len, b_size, 1)
            .tile(1, 1, self.config.num_heads)
            .reshape(t_len, b_size * self.config.num_heads)
            .unsqueeze(2)
            .unsqueeze(1)
            .permute(1, 2, 0, 3)
            .reshape(1, b_size * self.config.num_heads, t_len)
        )
        ff_mask_keep = (~(paddings_t.unsqueeze(-1) > 0.0)).to(torch.float32)

        for layer in self.layers:
            x = layer(x, attn_mask, ff_mask_keep)
        return x.transpose(0, 1)


# ---------------------------------------------------------------------------
# 2. Decoupled ONNX Loader Section (in real projects, lives in <model>_onnx_loader.py)
# ---------------------------------------------------------------------------


def load_encoder_config_from_graph(graph: NeuronGraph) -> EncoderConfig:
    """Infer ``EncoderConfig`` from ONNX embedding table and ``TransformerBlock`` call sites."""
    emb = graph.extract_embeddings()[0]["weight"]
    calls = graph.call_sites("TransformerBlock_*")
    qlinears = calls[0].extract_quantized_linears(recursive=True)
    norms = graph.extract_norms()
    d_model = int(emb.shape[1])
    d_ff = int(qlinears[4].weight_q.shape[1]) if len(qlinears) > 4 else d_model * 4
    q_scale = calls[0].extract_constants(ndim=1, consumer_op="Mul")[0][1]
    head_dim = int(q_scale.shape[0])
    return EncoderConfig(
        vocab_size=int(emb.shape[0]),
        d_model=d_model,
        d_ff=d_ff,
        num_heads=d_model // head_dim,
        num_layers=len(calls),
        norm_eps=norms[0].epsilon if norms else 1e-6,
    )


def load_pos_emb_from_call_site(call_site: FunctionCallSite) -> PositionalSinCosEmbedding:
    """Extract ``inv_timescales`` via consumer op ``Mul`` inside the FunctionProto."""
    consts = call_site.extract_constants(min_numel=2, consumer_op="Mul")
    inv_t = torch.from_numpy(consts[0][1]) if consts else None
    return PositionalSinCosEmbedding(inv_t)


def load_transformer_block_from_call_site(
    call_site: FunctionCallSite,
    *,
    simulate_dynamic_quant: bool = True,
) -> TransformerBlock:
    """Construct and populate a ``TransformerBlock`` from an ONNX ``FunctionCallSite``."""
    qlinears = call_site.extract_quantized_linears(recursive=True)
    norms = call_site.extract_layernorms()
    q_scale = call_site.extract_constants(ndim=1, consumer_op="Mul")[0][1]

    d_model = int(qlinears[0].weight_q.shape[0])
    d_ff = int(qlinears[4].weight_q.shape[1])
    head_dim = int(q_scale.shape[0])

    block = TransformerBlock(
        d_model=d_model,
        d_ff=d_ff,
        num_heads=d_model // head_dim,
        with_final_norm=(len(norms) > 1),
        norm_eps=norms[0].epsilon if norms else 1e-6,
        simulate_dynamic_quant=simulate_dynamic_quant,
    )
    for mod, qw in zip(
        [block.attn.v_proj, block.attn.k_proj, block.attn.q_proj, block.attn.out_proj, block.ff0, block.ff1],
        qlinears,
        strict=True,
    ):
        qw.load_into(mod)

    with torch.no_grad():
        block.attn.q_scale.copy_(torch.from_numpy(q_scale))
    norms[0].into_module(block.norm1)
    if block.norm2 is not None and len(norms) > 1:
        norms[1].into_module(block.norm2)
    return block


def load_conformer_from_onnx(
    model_path: str | Path,
    *,
    simulate_dynamic_quant: bool = True,
) -> ConformerEncoder:
    """Load architecture and all weights cleanly via ``NeuronGraph`` utilities."""
    graph = NeuronGraph.load(str(model_path))
    cfg = load_encoder_config_from_graph(graph)
    enc = ConformerEncoder(cfg, simulate_dynamic_quant=simulate_dynamic_quant)

    emb = graph.extract_embeddings()[0]
    with torch.no_grad():
        enc.emb_q.copy_(torch.from_numpy(emb["weight"]))
        if emb["scale"] is not None:
            enc.emb_scale.copy_(torch.as_tensor(emb["scale"], dtype=torch.float32))
        if emb["zero_point"] is not None:
            enc.emb_zp.copy_(torch.as_tensor(emb["zero_point"], dtype=torch.int8))

    enc.pos_emb = load_pos_emb_from_call_site(graph.call_sites("PositionalSinCosEmbedding")[0])
    graph.extract_norms()[0].into_module(enc.in_norm)

    enc.layers = nn.ModuleList([
        load_transformer_block_from_call_site(call_site, simulate_dynamic_quant=simulate_dynamic_quant)
        for call_site in graph.call_sites("TransformerBlock_*")
    ])
    enc.eval()
    return enc


def save_conformer_checkpoint(enc: ConformerEncoder, out_dir: str | Path, stem: str = "conformer") -> Path:
    """Save ``<stem>_config.json`` + ``<stem>.safetensors`` for cold-start ``from_pretrained()``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{stem}_config.json").write_text(json.dumps(asdict(enc.config), indent=2), encoding="utf-8")
    export_pytorch_weights(enc, str(root / f"{stem}.safetensors"), dequantize=False)
    return root


# ---------------------------------------------------------------------------
# 3. Declarative Verification Suite Factory (CLI + pytest)
# ---------------------------------------------------------------------------


def build_verification_suite(model_path: str | Path) -> OnnxVerificationSuite:
    """Build a declarative ``OnnxVerificationSuite`` for any compatible ONNX model."""
    path_str = str(model_path)
    graph = NeuronGraph.load(path_str)
    ids_key = next(
        k for k in graph.inputs if "int" in str(graph.shape_info.get(k, (None, ""))[1] or "")
    )
    pads_key = next(k for k in graph.inputs if k != ids_key)
    vocab_size = int(graph.extract_embeddings()[0]["weight"].shape[0])

    suite = OnnxVerificationSuite("conformer_encoder")

    @suite.register
    @test_from_onnx(
        path_str,
        function_name="PositionalSinCosEmbedding",
        input_ports=[0],
        min_cosine=0.999,
        atol=1e-5,
        rtol=1e-5,
    )
    def verify_pos_emb(call_site: FunctionCallSite) -> nn.Module:
        return load_pos_emb_from_call_site(call_site)

    @suite.register
    @test_from_onnx(path_str, function_name="GatedUnit_Relu_Op_3c3a6d0e", min_cosine=0.999, atol=1e-5, rtol=1e-5)
    def verify_gated_unit() -> nn.Module:
        return GatedUnitRelu()

    @suite.register
    @test_from_onnx(
        path_str,
        call_nodes="transformer_encoder_layer_*",
        input_ports=[0, 3, 4],  # Strips TFLite ff_mask_zero artifact from PyTorch forward()
        min_cosine=0.999,
        atol=0.05,
        rtol=0.05,
    )
    def verify_all_transformer_blocks(call_site: FunctionCallSite) -> nn.Module:
        return load_transformer_block_from_call_site(call_site)

    @suite.register
    @test_from_onnx(
        path_str,
        start_edges=[pads_key, ids_key],
        end_edges=graph.outputs,
        input_ports=[pads_key, ids_key],
        min_cosine=0.998,
        atol=0.5,
        rtol=0.05,
        test_cases=[
            {
                "name": "batch1_len12_no_pad",
                "inputs": {
                    pads_key: np.zeros((1, 12), dtype=np.float32),
                    ids_key: np.arange(12, dtype=np.int32).reshape(1, 12),
                },
            },
            {
                "name": "batch2_len16_with_pad",
                "inputs": {
                    pads_key: np.array([[0.0] * 10 + [1.0] * 6, [0.0] * 14 + [1.0] * 2], dtype=np.float32),
                    ids_key: (np.arange(32, dtype=np.int32).reshape(2, 16) * 17 + 3) % vocab_size,
                },
            },
        ],
    )
    def verify_full_encoder() -> nn.Module:
        return load_conformer_from_onnx(path_str)

    return suite


def test_conformer_encoder_parity() -> None:
    """Run full block + end-to-end verification + cold-start reload when NEURON_ONNX_MODEL is set."""
    if not Path(ONNX_PATH).exists():
        pytest.skip("Set NEURON_ONNX_MODEL=<model.onnx> to run ONNX parity verification.")
    suite = build_verification_suite(ONNX_PATH)
    suite.run(raise_on_fail=True, print_summary=True)

    # Also verify cold-start from_pretrained() & .to_float() conversion
    enc = load_conformer_from_onnx(ONNX_PATH)
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = save_conformer_checkpoint(enc, tmpdir)
        reloaded = ConformerEncoder.from_pretrained(ckpt_dir)
        pads = torch.zeros((2, 8), dtype=torch.float32)
        ids = torch.arange(16, dtype=torch.int32).reshape(2, 8)
        with torch.no_grad():
            assert torch.allclose(enc(pads, ids), reloaded(pads, ids), atol=1e-6)
        floated = reloaded.to_float()
        assert not any(isinstance(m, DynamicQuantizedLinear) for m in floated.modules())


if __name__ == "__main__":
    if not Path(ONNX_PATH).exists():
        print("Usage: NEURON_ONNX_MODEL=<model.onnx> PYTHONPATH=src python3 sample_conformer_encoder.py")
        raise SystemExit(2)
    sys.exit(build_verification_suite(ONNX_PATH).main())
