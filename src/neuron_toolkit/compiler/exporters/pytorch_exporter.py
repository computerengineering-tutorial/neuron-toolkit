"""PyTorch Execution Target Exporter for the 3-Stage Compiler."""

from __future__ import annotations

import logging
from pathlib import Path

import onnx

from neuron_toolkit.compiler.base import CompilerContext
from neuron_toolkit.compiler.exporters.onnx_exporter import OnnxExporter
from neuron_toolkit.compiler.exporters.pytorch_codegen import (
    GeneratedProjectCode,
    generate_decoupled_pytorch_project,
    synthesize_pytorch_code,
)
from neuron_toolkit.runtime.registry import OpRegistry
from neuron_toolkit.runtime.runner import PyTorchRunner

log = logging.getLogger("neuron_toolkit.compiler.pytorch_exporter")


class PyTorchExporter:
    """Exports an optimized ONNX model into a PyTorch runner and/or 3-file standalone PyTorch project."""

    def __init__(self, registry: OpRegistry | None = None) -> None:
        self.registry = registry or OpRegistry()

    def export(
        self,
        model: onnx.ModelProto,
        context: CompilerContext | None = None,
        *,
        emit_source: bool = False,
        model_name: str = "reconstructed_model",
    ) -> PyTorchRunner | GeneratedProjectCode:
        """Finalize model for PyTorch runtime or return synthesized standalone 3-file source bundle."""
        if context is None:
            context = CompilerContext()

        # Prepare clean model with FunctionProto attachments preserved
        onnx_exporter = OnnxExporter()
        clean_model = onnx_exporter.export(model, context)

        if emit_source:
            bundle = synthesize_pytorch_code(clean_model, model_name=model_name)
            log.info(
                "Synthesized standalone PyTorch code (%s): %d/%d ops auto-emitted",
                model_name,
                bundle.auto_scaffolded_nodes,
                bundle.total_nodes,
            )
            return bundle

        runner = PyTorchRunner(clean_model, registry=self.registry)
        log.info(
            "Initialized PyTorchRunner for model with %d nodes",
            len(clean_model.graph.node),
        )
        return runner

    def export_source(
        self,
        model: onnx.ModelProto,
        output_dir: str | Path,
        *,
        model_name: str = "reconstructed_model",
        onnx_path_hint: str | Path | None = None,
        context: CompilerContext | None = None,
    ) -> tuple[dict[str, Path], GeneratedProjectCode]:
        """Optimize/finalize and emit ``<model>.py``, ``<model>_onnx_loader.py``, and ``test_<model>_parity.py``."""
        if context is None:
            context = CompilerContext()
        clean_model = OnnxExporter().export(model, context)
        return generate_decoupled_pytorch_project(
            clean_model,
            output_dir,
            model_name=model_name,
            onnx_path_hint=onnx_path_hint,
        )
