"""Base classes and context definitions for the 3-Stage ONNX Compiler."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import onnx

def _resolve_latest_opset() -> int:
    """Resolve latest ONNX opset supported cleanly by both onnx and onnxruntime."""
    onnx_max = int(onnx.defs.onnx_opset_version())
    try:
        import onnxruntime as ort  # noqa: PLC0415

        # Probe highest opset supported by installed ORT (avoid onnx > ort skew like 28 vs 27)
        for ver in range(onnx_max, 17, -1):
            try:
                x = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.UINT8, [1])
                s = onnx.helper.make_tensor_value_info("s", onnx.TensorProto.FLOAT, [])
                z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.UINT8, [])
                y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1])
                probe = onnx.helper.make_model(
                    onnx.helper.make_graph(
                        [onnx.helper.make_node("DequantizeLinear", ["X", "s", "z"], ["Y"])],
                        "opset_probe",
                        [x, s, z],
                        [y],
                    ),
                    opset_imports=[onnx.helper.make_opsetid("", ver)],
                )
                ort.InferenceSession(
                    probe.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                return ver
            except Exception:
                continue
    except Exception:
        pass
    return min(onnx_max, 23)


LATEST_OPSET: int = _resolve_latest_opset()


def _align_ir_version_to_opset(model: onnx.ModelProto, opset_ver: int) -> None:
    """Align model.ir_version cleanly with ONNX opset requirements."""
    max_ir = int(getattr(onnx, "IR_VERSION", 11))
    if opset_ver >= 23:
        min_ir = min(max_ir, 11)
    elif opset_ver >= 21:
        min_ir = min(max_ir, 10)
    elif opset_ver >= 19:
        min_ir = min(max_ir, 9)
    else:
        min_ir = min(max_ir, 8)
    if int(getattr(model, "ir_version", 0) or 0) < min_ir:
        model.ir_version = min_ir


def is_external_tensor(tensor: onnx.TensorProto) -> bool:
    """Return True if tensor payload resides in external (>2GB) storage."""
    return int(getattr(tensor, "data_location", 0)) == int(
        getattr(onnx.TensorProto, "EXTERNAL", 1)
    )


def clone_model_preserving_external(model: onnx.ModelProto) -> onnx.ModelProto:
    """Clone an ONNX ModelProto safely without materializing >2GB external buffers."""
    has_external = any(is_external_tensor(init) for init in model.graph.initializer)
    if has_external or model.ByteSize() >= 512_000_000:
        cloned = onnx.ModelProto()
        cloned.CopyFrom(model)
        return cloned
    import copy  # noqa: PLC0415

    return copy.deepcopy(model)


def ensure_model_latest_opset(model: onnx.ModelProto) -> None:
    """Ensure model targets the modern latest ONNX opset for clean simplification."""
    has_std = False
    existing_domains = set()
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = LATEST_OPSET
            has_std = True
        existing_domains.add(op.domain)
    if not has_std:
        model.opset_import.append(onnx.helper.make_opsetid("", LATEST_OPSET))
        existing_domains.add("")
    _align_ir_version_to_opset(model, LATEST_OPSET)

    # Auto-register all custom domains used by nodes or functions
    used_domains = {n.domain for n in model.graph.node if n.domain and n.domain not in ("", "ai.onnx")}
    for f in model.functions:
        if f.domain and f.domain not in ("", "ai.onnx"):
            used_domains.add(f.domain)
        for fn in f.node:
            if fn.domain and fn.domain not in ("", "ai.onnx"):
                used_domains.add(fn.domain)

    for d in sorted(used_domains):
        if d not in existing_domains:
            model.opset_import.append(onnx.helper.make_opsetid(d, 1))
            existing_domains.add(d)


@dataclass
class CompilerContext:
    """Execution context and configuration for compiler optimization passes."""

    mode: str = "function_proto"
    custom_domain: str = "custom.pytorch"
    function_domain: str = "neuron.functions"
    max_fixed_point_iters: int = 5
    rule_ids: list[str] | None = None
    applied_passes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    analysis: Any = field(default=None, repr=False)

    def record_pass(self, pass_name: str, nodes_before: int, nodes_after: int) -> None:
        """Record pass execution history and node reduction statistics."""
        self.applied_passes.append(pass_name)
        self.stats[pass_name] = {
            "nodes_before": nodes_before,
            "nodes_after": nodes_after,
            "delta": nodes_before - nodes_after,
        }

    def should_run(self, rule_or_pass_id: str) -> bool:
        """Determine whether a specific pass or rule should be executed based on rule_ids filter."""
        if not self.rule_ids:
            return True

        def _base_id(s: str) -> str:
            s = s.lower().strip()
            for suffix in (
                "_canonicalization",
                "_fusion",
                "_folding",
                "_elimination",
                "_projection",
                "_cancellation",
                "_collapse",
            ):
                if s.endswith(suffix):
                    return s[: -len(suffix)]
            return s

        generic_tokens = frozenset(
            {"custom", "pytorch", "add", "mul", "sub", "div", "block", "layer", "unit"}
        )
        target = _base_id(rule_or_pass_id)
        for rid in self.rule_ids:
            r = _base_id(rid)
            if target == r:
                return True
            # Disallow non-skip target matching skip rules
            if r.startswith("skip_") and not target.startswith("skip"):
                continue
            if target in ("skip_norm", "skip") and r.startswith("skip_"):
                return True
            if (
                r.startswith(f"{target}_")
                or target.startswith(f"{r}_")
                or r.endswith(f"_{target}")
                or target.endswith(f"_{r}")
            ):
                return True
            if (target not in generic_tokens and target in r.split("_")) or (
                r not in generic_tokens and r in target.split("_")
            ):
                return True
        return False


class Pass(ABC):
    """Abstract base class for all compiler canonicalization and synthesis passes."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier name for this pass."""
        ...

    @property
    def category(self) -> str:
        """Category: 'canonicalization', 'synthesis', or 'optimization'."""
        return "general"

    @abstractmethod
    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        """Execute transformation pass on the given ONNX ModelProto."""
        ...

    def __call__(
        self, model: onnx.ModelProto, context: CompilerContext | None = None
    ) -> onnx.ModelProto:
        if context is None:
            context = CompilerContext()
        return self.run(model, context)


CompilerPass = Pass
