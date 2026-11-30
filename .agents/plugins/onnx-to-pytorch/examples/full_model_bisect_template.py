"""Demo template for full-model verification, bisection/edge-diff debugging, checkpoint export, and Zero-Trust audit."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from neuron_toolkit.eval import (
    bisect_with_hooks,
    convert_to_float_modules,
    diff_onnx_vs_pytorch_edge,
    eval_onnx_edge,
    export_pytorch_weights,
    run_independent_audit,
    test_from_onnx,
)

MODEL_PATH = ".temp/tflite_demo/encoder_0_simplified.onnx"


@dataclass(frozen=True)
class ModelConfig:
    """Serializable architecture configuration saved alongside ``.safetensors``."""

    d_model: int = 512
    num_layers: int = 6


class ReconstructedModel(nn.Module):
    """Standalone PyTorch model supporting ``from_pretrained()`` and ``.to_float()``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([])

    def to_float(self) -> ReconstructedModel:
        """Convert quantized modules to pure float32 ``nn.Linear``/``nn.Conv2d``."""
        return convert_to_float_modules(self)

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, *, map_location: str = "cpu") -> ReconstructedModel:
        """Cold-start load from ``<dir>/<model>_config.json`` and ``.safetensors`` with ``strict=True``."""
        root = Path(model_dir)
        cfg_file = next(root.glob("*_config.json"))
        weights_file = next(root.glob("*.safetensors"))
        cfg = ModelConfig(**json.loads(cfg_file.read_text(encoding="utf-8")))
        model = cls(cfg)
        model.load_state_dict(load_file(str(weights_file), device=map_location), strict=True)
        model.eval()
        return model

    def forward(self, src_ids: torch.Tensor, src_paddings: torch.Tensor) -> torch.Tensor:
        msg = "Assemble verified blocks here."
        raise NotImplementedError(msg)


def save_checkpoint(model: ReconstructedModel, out_dir: str | Path, stem: str = "reconstructed") -> dict[str, str]:
    """Export ``.safetensors`` + ``_config.json`` for cold-start ``from_pretrained()`` reload."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / f"{stem}_config.json"
    weights_path = root / f"{stem}.safetensors"
    cfg_path.write_text(json.dumps(asdict(model.config), indent=2), encoding="utf-8")
    manifest = export_pytorch_weights(model, str(weights_path), dequantize=False)
    return {"config_path": str(cfg_path), "weights_path": str(manifest["weights_path"])}


def run_full_check_export_and_audit(
    model: ReconstructedModel,
    model_py_path: str | Path,
    checkpoint_dir: str | Path,
    sample_inputs: dict[str, np.ndarray],
    edge_to_submodule: dict[str, str],
    pt_tensors: dict[str, torch.Tensor] | None = None,
) -> None:
    """Verify full model; bisect & diff edges on failure; export & emit signed audit receipt on success."""
    try:
        @test_from_onnx(
            MODEL_PATH,
            start_edges=list(sample_inputs.keys()),
            end_edges=["<final_output_edge>"],
            test_cases=[{"name": "full_smoke", "inputs": sample_inputs}],
            min_cosine=0.998,
            rtol=0.05,
            atol=0.5,
        )
        def _full_verify() -> nn.Module:
            return model

        rep = _full_verify()
        print(rep.summary())
        ckpt = save_checkpoint(model, checkpoint_dir)
        print("Saved checkpoint:", ckpt)

        # Zero-Trust Independent Audit (AST purity + cold-start reload + adversarial fuzzing + torch.export)
        audit = run_independent_audit(
            py_path=str(model_py_path),
            weights_path=ckpt["weights_path"],
            simplified_onnx_path=MODEL_PATH,
            config_path=ckpt["config_path"],
            model_class=type(model).__name__,
            check_export=True,
            receipt_out=str(Path(checkpoint_dir) / "audit_receipt.json"),
        )
        print("Audit passed:", audit["passed"], "receipt_sha256:", audit.get("receipt_sha256"))
    except AssertionError as exc:
        print("Full verification failed, running O(log N) bisection...")
        print(exc)
        bisect_rep = bisect_with_hooks(
            MODEL_PATH,
            model,
            sample_inputs,
            edge_to_submodule,
            rtol=1e-3,
            atol=1e-3,
            min_cosine=0.999,
        )
        print(bisect_rep.summary())
        # Probe and compare a specific suspect edge between ORT and PyTorch:
        if bisect_rep.first_failing_edge:
            edge = bisect_rep.first_failing_edge
            ort_edge = eval_onnx_edge(MODEL_PATH, edge, sample_inputs)
            print(f"ORT edge {edge}: shape={ort_edge.shape}, dtype={ort_edge.dtype}")
            if pt_tensors and edge in pt_tensors:
                diff = diff_onnx_vs_pytorch_edge(MODEL_PATH, edge, sample_inputs, pt_tensors[edge])
                print("Edge diff:", diff)
