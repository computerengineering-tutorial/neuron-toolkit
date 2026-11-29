"""Numerical bisection debugger to pinpoint the first diverging ONNX->PyTorch layer/edge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from onnx import TensorProto, helper

from neuron_toolkit.eval.onnx_test import (
    _compare_tensor_dicts,
    _extract_function_as_model,
    _filter_pytorch_inputs,
    _load_model_proto,
    _run_cut_onnx,
)

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph


@dataclass
class BisectProbeResult:
    """Comparison telemetry at one bisection probe checkpoint."""

    step: int
    edge_name: str
    producer_op: str
    producer_name: str
    passed: bool
    cosine_similarity: float
    max_abs_diff: float
    mse: float
    shape_match: bool
    onnx_shape: tuple[int, ...]
    pytorch_shape: tuple[int, ...]
    error: str | None = None


@dataclass
class BisectionReport:
    """Result of binary-searching ONNX vs PyTorch intermediate checkpoints."""

    total_checkpoints: int
    probes_executed: int
    all_passed: bool
    first_diverging_edge: str | None
    first_diverging_op: str | None
    first_diverging_node_name: str | None
    last_passing_edge: str | None
    probes: list[BisectProbeResult] = field(default_factory=list)

    def summary(self) -> str:
        """Format a compact diagnostic summary of the bisection search."""
        lines = [
            "=== Numerical Bisection Report ===",
            f"Checkpoints: {self.total_checkpoints} | ORT probes run: {self.probes_executed}",
        ]
        if self.all_passed:
            lines.append("Status: ALL CHECKPOINTS PASSED")
        else:
            lines.append(
                f"First divergence at edge `{self.first_diverging_edge}` "
                f"(op={self.first_diverging_op}, node={self.first_diverging_node_name})"
            )
            if self.last_passing_edge:
                lines.append(f"Last passing checkpoint: `{self.last_passing_edge}`")
        for p in self.probes:
            tag = "PASS" if p.passed else "FAIL"
            err = f" err={p.error}" if p.error else ""
            lines.append(
                f"  step {p.step}: [{tag}] `{p.edge_name}` ({p.producer_op}:{p.producer_name}) "
                f"cos={p.cosine_similarity:.6f} max_diff={p.max_abs_diff:.3e} shape_match={p.shape_match}{err}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize bisection report to JSON-friendly dictionary."""
        return {
            "total_checkpoints": self.total_checkpoints,
            "probes_executed": self.probes_executed,
            "all_passed": self.all_passed,
            "first_diverging_edge": self.first_diverging_edge,
            "first_diverging_op": self.first_diverging_op,
            "first_diverging_node_name": self.first_diverging_node_name,
            "last_passing_edge": self.last_passing_edge,
            "probes": [
                {
                    "step": p.step,
                    "edge_name": p.edge_name,
                    "producer_op": p.producer_op,
                    "producer_name": p.producer_name,
                    "passed": p.passed,
                    "cosine_similarity": p.cosine_similarity,
                    "max_abs_diff": p.max_abs_diff,
                    "mse": p.mse,
                    "shape_match": p.shape_match,
                    "onnx_shape": list(p.onnx_shape),
                    "pytorch_shape": list(p.pytorch_shape),
                    "error": p.error,
                }
                for p in self.probes
            ],
        }


def _evaluate_onnx_edge(
    proto: onnx.ModelProto,
    inputs_dict: Mapping[str, np.ndarray],
    edge_name: str,
) -> np.ndarray:
    """Evaluate a single ONNX edge (graph output or internal tensor) via ORT."""
    existing_outs = {o.name for o in proto.graph.output}
    if edge_name in existing_outs:
        outs = _run_cut_onnx(proto, inputs_dict)
        return np.asarray(outs[edge_name])

    from neuron_toolkit.compiler.base import clone_model_preserving_external

    probe_model = clone_model_preserving_external(proto)
    kept_vi = [
        vi for vi in probe_model.graph.value_info if vi.type.tensor_type.elem_type != TensorProto.UNDEFINED
    ]
    del probe_model.graph.value_info[:]
    probe_model.graph.value_info.extend(kept_vi)
    vi_map = {vi.name: vi for vi in probe_model.graph.value_info}
    if edge_name not in vi_map:
        try:
            si_copy = clone_model_preserving_external(probe_model)
            kept_fns = [f for f in si_copy.functions if f.domain != "custom.pytorch"]
            del si_copy.functions[:]
            si_copy.functions.extend(kept_fns)
            inferred = onnx.shape_inference.infer_shapes(si_copy)
            for vi in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
                if vi.name == edge_name and vi.type.tensor_type.elem_type != TensorProto.UNDEFINED:
                    vi_map[edge_name] = vi
                    break
        except Exception:  # noqa: S110
            pass

    if edge_name in vi_map:
        out_vi = onnx.ValueInfoProto()
        out_vi.CopyFrom(vi_map[edge_name])
        if out_vi.type.tensor_type.elem_type == TensorProto.UNDEFINED:
            out_vi.type.tensor_type.elem_type = TensorProto.FLOAT
    else:
        out_vi = helper.make_tensor_value_info(edge_name, TensorProto.FLOAT, None)

    del probe_model.graph.output[:]
    probe_model.graph.output.append(out_vi)
    outs = _run_cut_onnx(probe_model, inputs_dict)
    return np.asarray(outs[edge_name])


def _ordered_checkpoints(
    proto: onnx.ModelProto,
    pytorch_checkpoints: Mapping[str, Any],
) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """Order candidate checkpoint edges by ONNX topological node sequence."""
    producer_info: dict[str, tuple[int, str, str]] = {}
    for idx, node in enumerate(proto.graph.node):
        op_tag = f"{node.domain}::{node.op_type}" if node.domain else node.op_type
        for out in node.output:
            if out:
                producer_info[out] = (idx, op_tag, node.name or f"node_{idx}")

    ordered = sorted(
        pytorch_checkpoints.keys(),
        key=lambda e: (producer_info[e][0] if e in producer_info else len(proto.graph.node), e),
    )
    meta = {
        e: (producer_info[e][1], producer_info[e][2]) if e in producer_info else ("<input_or_unknown>", "")
        for e in ordered
    }
    return ordered, meta


def _to_numpy(val: Any) -> np.ndarray:
    import torch

    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def bisect_onnx_divergence(
    model: str | Path | onnx.ModelProto | NeuronGraph,
    inputs_dict: Mapping[str, np.ndarray],
    pytorch_checkpoints: Mapping[str, Any],
    *,
    checkpoint_order: Sequence[str] | None = None,
    function_name: str | None = None,
    call_node: str | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    min_cosine: float = 0.999,
) -> BisectionReport:
    """Binary-search ordered ONNX vs PyTorch checkpoints to isolate the first diverging edge.

    Args:
        model: ONNX path, ``ModelProto``, or ``NeuronGraph``.
        inputs_dict: Input arrays passed to the ONNX model.
        pytorch_checkpoints: Mapping ``{onnx_edge_name: pytorch_tensor_or_ndarray}``.
        checkpoint_order: Optional explicit topological ordering of edge names; if omitted,
            edges are ordered automatically by ONNX node topology.
        function_name: Optional custom ``FunctionProto`` name to bisect internally.
        call_node: Optional call-node name when extracting ``function_name``.
        rtol: Relative tolerance for ``np.allclose`` comparison.
        atol: Absolute tolerance for ``np.allclose`` comparison.
        min_cosine: Minimum cosine similarity required to treat a checkpoint as passing.
    """
    proto = _load_model_proto(model)
    if function_name:
        proto, _ = _extract_function_as_model(proto, function_name, call_node=call_node)
    if not pytorch_checkpoints:
        msg = "pytorch_checkpoints must contain at least one edge mapping."
        raise ValueError(msg)

    auto_order, meta = _ordered_checkpoints(proto, pytorch_checkpoints)
    edges = [e for e in (checkpoint_order or auto_order) if e in pytorch_checkpoints]
    if not edges:
        msg = "No valid checkpoint edges resolved."
        raise ValueError(msg)

    probes: list[BisectProbeResult] = []
    probe_cache: dict[str, BisectProbeResult] = {}

    def _probe(idx: int) -> BisectProbeResult:
        edge = edges[idx]
        if edge in probe_cache:
            return probe_cache[edge]
        op_tag, node_name = meta.get(edge, ("unknown", ""))
        step_num = len(probes) + 1
        try:
            onnx_arr = _evaluate_onnx_edge(proto, inputs_dict, edge)
            pt_arr = _to_numpy(pytorch_checkpoints[edge])
            metrics, ok = _compare_tensor_dicts(
                {edge: onnx_arr},
                {edge: pt_arr},
                rtol=rtol,
                atol=atol,
                min_cosine=min_cosine,
            )
            m = metrics[edge]
            res = BisectProbeResult(
                step=step_num,
                edge_name=edge,
                producer_op=op_tag,
                producer_name=node_name,
                passed=ok,
                cosine_similarity=m.cosine_similarity,
                max_abs_diff=m.max_abs_diff,
                mse=m.mse,
                shape_match=m.shape_match,
                onnx_shape=m.onnx_shape,
                pytorch_shape=m.pytorch_shape,
            )
        except Exception as exc:
            res = BisectProbeResult(
                step=step_num,
                edge_name=edge,
                producer_op=op_tag,
                producer_name=node_name,
                passed=False,
                cosine_similarity=0.0,
                max_abs_diff=float("inf"),
                mse=float("inf"),
                shape_match=False,
                onnx_shape=(),
                pytorch_shape=(),
                error=str(exc),
            )
        probes.append(res)
        probe_cache[edge] = res
        return res

    # Fast check final checkpoint first: if final passes, no divergence
    last_idx = len(edges) - 1
    last_res = _probe(last_idx)
    if last_res.passed:
        return BisectionReport(
            total_checkpoints=len(edges),
            probes_executed=len(probes),
            all_passed=True,
            first_diverging_edge=None,
            first_diverging_op=None,
            first_diverging_node_name=None,
            last_passing_edge=edges[last_idx],
            probes=probes,
        )

    # Binary search for earliest failing index in [0, last_idx]
    lo, hi = 0, last_idx
    first_fail_idx = last_idx
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _probe(mid)
        if res.passed:
            lo = mid + 1
        else:
            first_fail_idx = mid
            hi = mid - 1

    fail_edge = edges[first_fail_idx]
    fail_op, fail_node = meta.get(fail_edge, ("unknown", ""))
    last_pass = edges[first_fail_idx - 1] if first_fail_idx > 0 else None

    return BisectionReport(
        total_checkpoints=len(edges),
        probes_executed=len(probes),
        all_passed=False,
        first_diverging_edge=fail_edge,
        first_diverging_op=fail_op,
        first_diverging_node_name=fail_node,
        last_passing_edge=last_pass,
        probes=probes,
    )


def bisect_with_hooks(
    model: str | Path | onnx.ModelProto | NeuronGraph,
    pytorch_module: Any,
    inputs_dict: Mapping[str, np.ndarray],
    edge_to_module_map: Mapping[str, str],
    *,
    input_ports: Sequence[int | str] | None = None,
    function_name: str | None = None,
    call_node: str | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    min_cosine: float = 0.999,
) -> BisectionReport:
    """Capture PyTorch submodule outputs via forward hooks and bisect against ONNX edges.

    Supports ``"submodule#idx"`` syntax in ``edge_to_module_map`` (or ordered multi-edge
    sharing of the same submodule) so shared/looped layers capture distinct invocations.
    """
    import inspect

    import torch

    named_mods = dict(pytorch_module.named_modules())
    invocations: dict[str, list[np.ndarray]] = {}
    parsed_targets: list[tuple[str, str, int | None]] = []
    auto_counts: dict[str, int] = {}

    for edge_name, mod_spec in edge_to_module_map.items():
        if "#" in mod_spec:
            mod_name, idx_str = mod_spec.rsplit("#", 1)
            call_idx: int | None = int(idx_str)
        else:
            mod_name = mod_spec
            call_idx = auto_counts.get(mod_name, 0)
            auto_counts[mod_name] = call_idx + 1
        if mod_name not in named_mods:
            msg = f"PyTorch submodule '{mod_name}' not found in module."
            raise KeyError(msg)
        parsed_targets.append((edge_name, mod_name, call_idx))

    def _make_hook(mod_name: str) -> Any:
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(tensor, torch.Tensor):
                invocations.setdefault(mod_name, []).append(tensor.detach().cpu().numpy())

        return _hook

    handles: list[Any] = [
        named_mods[mod_name].register_forward_hook(_make_hook(mod_name))
        for mod_name in sorted({m for _, m, _ in parsed_targets})
    ]

    try:
        pt_inputs = _filter_pytorch_inputs(inputs_dict, input_ports)
        callable_fn = getattr(pytorch_module, "forward", pytorch_module)
        sig_params = list(inspect.signature(callable_fn).parameters.keys())
        unused = dict(pt_inputs)
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        for p in sig_params:
            if p in unused:
                kwargs[p] = torch.from_numpy(np.array(unused.pop(p), copy=True))
        for k in list(unused):
            if len(args) + len(kwargs) < len(sig_params) or not sig_params:
                args.append(torch.from_numpy(np.array(unused.pop(k), copy=True)))
        with torch.no_grad():
            pytorch_module.eval()
            pytorch_module(*args, **kwargs)
    finally:
        for h in handles:
            h.remove()

    captured: dict[str, np.ndarray] = {}
    for edge_name, mod_name, call_idx in parsed_targets:
        calls = invocations.get(mod_name, [])
        if calls:
            idx = call_idx if (call_idx is not None and call_idx < len(calls)) else -1
            captured[edge_name] = calls[idx]

    return bisect_onnx_divergence(
        model=model,
        inputs_dict=inputs_dict,
        pytorch_checkpoints=captured,
        function_name=function_name,
        call_node=call_node,
        rtol=rtol,
        atol=atol,
        min_cosine=min_cosine,
    )
