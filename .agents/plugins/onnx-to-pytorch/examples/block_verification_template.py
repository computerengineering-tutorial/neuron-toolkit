"""Demo template for decoupled block reconstruction & automated ONNX parity verification."""

# ruff: noqa: S101

from __future__ import annotations

import sys

import pytest
import torch
from torch import nn

from neuron_toolkit import FunctionCallSite, NeuronGraph
from neuron_toolkit.eval import (
    DynamicQuantizedLinear,
    OnnxVerificationSuite,
    convert_to_float_modules,
    test_from_onnx,
)

MODEL_PATH = "<model.onnx>"
BLOCK_PATTERN = "transformer_encoder_layer_*"


# ---------------------------------------------------------------------------
# 1. Pure PyTorch Block (zero onnx / neuron_toolkit dependencies inside class)
# ---------------------------------------------------------------------------


class ReconstructedBlock(nn.Module):
    """Standalone PyTorch block; weight extraction lives in ``load_block_from_call_site``."""

    def __init__(self, d_model: int, d_ff: int, norm_eps: float = 1e-6, *, simulate_dynamic_quant: bool = True) -> None:
        super().__init__()
        self.ff0 = DynamicQuantizedLinear(d_model, d_ff, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.ff1 = DynamicQuantizedLinear(d_ff, d_model, has_bias=True, simulate_dynamic_quant=simulate_dynamic_quant)
        self.norm1 = nn.LayerNorm(d_model, eps=norm_eps)

    def to_float(self) -> ReconstructedBlock:
        """Convert quantized linear layers to pure float32 ``nn.Linear`` for training/export."""
        return convert_to_float_modules(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pure tensor ops only: no .tolist(), .item(), .numpy(), or unbuffered torch.tensor(...)
        h = self.norm1(x)
        return x + self.ff1(torch.relu(self.ff0(h)))


# ---------------------------------------------------------------------------
# 2. Decoupled ONNX Weight Loader (lives in <model>_onnx_loader.py in real projects)
# ---------------------------------------------------------------------------


def load_block_from_call_site(call_site: FunctionCallSite, *, simulate_dynamic_quant: bool = True) -> ReconstructedBlock:
    """Populate ``ReconstructedBlock`` dynamically via ``FunctionCallSite`` (no hardcoded keys)."""
    qlinears = call_site.extract_quantized_linears(recursive=True)
    norms = call_site.extract_layernorms()
    d_model = int(qlinears[0].weight_q.shape[0])
    d_ff = int(qlinears[0].weight_q.shape[1])
    block = ReconstructedBlock(
        d_model=d_model,
        d_ff=d_ff,
        norm_eps=norms[0].epsilon if norms else 1e-6,
        simulate_dynamic_quant=simulate_dynamic_quant,
    )
    qlinears[0].load_into(block.ff0)
    qlinears[1].load_into(block.ff1)
    norms[0].into_module(block.norm1)
    return block


# ---------------------------------------------------------------------------
# 3. Declarative Verification Suite (lives in test_<model>_parity.py)
# ---------------------------------------------------------------------------

SUITE = OnnxVerificationSuite("block_demo")


@SUITE.register
@test_from_onnx(
    MODEL_PATH,
    call_nodes=BLOCK_PATTERN,
    input_ports=[0],  # Select dynamic tensor ports passed to PyTorch forward(...)
    trials=2,
    rtol=1e-3,
    atol=1e-3,
    min_cosine=0.999,
)
def verify_block(call_site: FunctionCallSite) -> nn.Module:
    return load_block_from_call_site(call_site)


@pytest.mark.parametrize(("name", "verifier"), SUITE.targets, ids=[t[0] for t in SUITE.targets])
def test_blocks(name: str, verifier: object) -> None:
    report = verifier.verify()  # type: ignore[attr-defined]
    assert report.all_passed, f"{name} failed:\n{report.summary()}"


if __name__ == "__main__":
    _ = NeuronGraph.load(MODEL_PATH)
    sys.exit(SUITE.main())
