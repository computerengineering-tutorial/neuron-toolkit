"""Hybrid ONNX + PyTorch Runtime Execution Engine and Cross-Verification Suite."""

from .cross_verifier import CrossVerificationReport, CrossVerifier, OutputMetric
from .registry import CUSTOM_PYTORCH_DOMAIN, OpRegistry, global_registry
from .runner import (
    HybridConfig,
    HybridRunner,
    HybridStage,
    PartitionPolicy,
    PyTorchRunner,
    toposort_graph,
)

__all__ = [
    "CUSTOM_PYTORCH_DOMAIN",
    "CrossVerificationReport",
    "CrossVerifier",
    "HybridConfig",
    "HybridRunner",
    "HybridStage",
    "OpRegistry",
    "OutputMetric",
    "PartitionPolicy",
    "PyTorchRunner",
    "global_registry",
    "toposort_graph",
]
