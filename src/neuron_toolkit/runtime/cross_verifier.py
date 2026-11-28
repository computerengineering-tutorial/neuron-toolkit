"""Differential Cross-Verification Suite for ONNX Runtime vs PyTorch Runner."""

from __future__ import annotations

import collections
import copy
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import onnxruntime as ort

from neuron_toolkit.runtime.runner import PyTorchRunner

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph

log = logging.getLogger("neuron_toolkit.runtime.cross_verifier")


@dataclass
class OutputMetric:
    """Metrics for a single model output tensor."""

    name: str
    shape: tuple[int, ...]
    max_abs_diff: float
    mse: float
    cosine_similarity: float
    passed: bool


@dataclass
class CrossVerificationReport:
    """Consolidated numerical verification report comparing ORT and PyTorch Runner."""

    original_nodes: int
    simplified_nodes: int
    eliminated_nodes: int
    reduction_percentage: float
    metrics: dict[str, OutputMetric]
    all_passed: bool
    standard_nodes: int = 0
    custom_nodes: int = 0
    function_nodes: int = 0
    function_defs: int = 0
    function_inner_nodes_sum: int = 0
    expanded_nodes: int = 0
    custom_ratio: float = 0.0
    custom_op_breakdown: dict[str, int] = field(default_factory=dict)
    function_op_breakdown: dict[str, int] = field(default_factory=dict)
    standard_op_breakdown: dict[str, int] = field(default_factory=dict)
    function_def_details: list[tuple[str, int, int]] = field(default_factory=list)

    def summary(self) -> str:
        """Format an ASCII/Markdown summary table of the verification results."""
        std_pct = (
            (self.standard_nodes / max(1, self.simplified_nodes)) * 100.0
            if self.simplified_nodes > 0
            else 0.0
        )
        custom_ratio_str = (
            f"1 : {self.standard_nodes / self.custom_nodes:.2f}"
            if self.custom_nodes > 0
            else "N/A (0 custom ops)"
        )

        custom_ops_list = [
            f"{k} ({v})"
            for k, v in sorted(self.custom_op_breakdown.items(), key=lambda x: -x[1])
        ]
        custom_ops_summary = (
            ", ".join(custom_ops_list)
            if custom_ops_list
            else "None (all standard ONNX)"
        )
        std_ops_list = [
            f"{k} ({v})"
            for k, v in sorted(self.standard_op_breakdown.items(), key=lambda x: (-x[1], x[0]))
        ]
        std_ops_summary = ", ".join(std_ops_list) if std_ops_list else "None"

        lines = [
            "==================================================================",
            "                   CROSS-VERIFICATION REPORT                     ",
            "==================================================================",
            f"Original Nodes:          {self.original_nodes}",
            f"Simplified Nodes:        {self.simplified_nodes}",
            f"  - Standard ONNX Nodes: {self.standard_nodes} ({std_pct:.1f}%)",
            f"  - Function Modules:    {self.function_nodes} ({self.function_defs} unique defs)",
            f"  - neuron.functions Sum:{self.function_inner_nodes_sum} (inner nodes across all defs)",
            f"  - Actual Nodes (Exp.): {self.expanded_nodes} (with all function blocks expanded)",
            f"  - Custom Ops Nodes:    {self.custom_nodes} ({self.custom_ratio:.1f}%)",
            f"  - Custom / ONNX Ratio: {custom_ratio_str} ({self.custom_ratio:.1f}% custom)",
            f"Nodes Eliminated:        {self.eliminated_nodes} ({self.reduction_percentage:.1f}% reduction)",
            f"Active Standard Blocks:  {std_ops_summary}",
            f"Active Custom Ops:       {custom_ops_summary}",
        ]
        if self.function_def_details:
            lines.append(
                f"Neuron.Functions Blocks ({len(self.function_def_details)}, inner sum={self.function_inner_nodes_sum}):"
            )
            for fname, calls, inner_cnt in self.function_def_details:
                lines.append(f"  * {fname} (calls={calls}, inner_nodes={inner_cnt})")
        else:
            lines.append("Neuron.Functions Blocks: None")

        lines.extend([
            f"Overall Status:          {'PASSED' if self.all_passed else 'FAILED'}",
            "------------------------------------------------------------------",
            f"{'Output':<20} {'Shape':<16} {'Max Diff':<12} {'MSE':<12} {'Cosine':<10} {'Status'}",
            "------------------------------------------------------------------",
        ])
        for name, m in self.metrics.items():
            status_str = "PASS" if m.passed else "FAIL"
            shape_str = str(m.shape)
            lines.append(
                f"{name:<20} {shape_str:<16} {m.max_abs_diff:<12.3e} {m.mse:<12.3e} {m.cosine_similarity:<10.6f} {status_str}"
            )
        lines.append(
            "=================================================================="
        )
        return "\n".join(lines)


class CrossVerifier:
    """Runs differential verification comparing original model on ORT vs simplified on PyTorchRunner."""

    def __init__(
        self,
        original_model: onnx.ModelProto | NeuronGraph | str,
        simplified_model: onnx.ModelProto | NeuronGraph | str,
        rtol: float = 1e-4,
        atol: float = 1e-4,
        min_cosine_similarity: float = 0.9999,
    ) -> None:
        self.rtol = rtol
        self.atol = atol
        self.min_cosine_similarity = min_cosine_similarity

        self.orig_proto = self._to_proto(original_model)
        self.opt_proto = self._to_proto(simplified_model)

    def _to_proto(self, obj: Any) -> onnx.ModelProto:
        if isinstance(obj, str):
            return onnx.load(obj)
        if hasattr(obj, "_backend") and hasattr(obj._backend, "model"):
            from neuron_toolkit.compiler.base import clone_model_preserving_external

            return clone_model_preserving_external(obj._backend.model)
        if isinstance(obj, onnx.ModelProto):
            from neuron_toolkit.compiler.base import clone_model_preserving_external

            return clone_model_preserving_external(obj)
        msg = f"Cannot convert {type(obj)} to onnx.ModelProto"
        raise TypeError(msg)

    def _infer_input_bounds(self) -> tuple[dict[str, int], set[str]]:
        """Infer safe upper bounds for Gather/OneHot/Scatter index inputs and boolean masks."""
        g = self.orig_proto.graph
        shape_by_name: dict[str, list[int]] = {
            init.name: [int(d) for d in init.dims] for init in g.initializer
        }
        node_by_out = {out: n for n in g.node for out in n.output if out}
        index_bounds: dict[str, int] = {}
        mask_inputs: set[str] = set()

        def _trace_to_input(tname: str) -> str | None:
            curr = tname
            for _ in range(8):
                prod = node_by_out.get(curr)
                if prod is None:
                    return curr
                if prod.op_type in ("Identity", "Cast", "Reshape", "Squeeze", "Unsqueeze") and prod.input:
                    curr = prod.input[0]
                else:
                    return None
            return None

        for n in g.node:
            if n.op_type == "Gather" and len(n.input) >= 2:
                axis = next((int(a.i) for a in n.attribute if a.name == "axis"), 0)
                t_sh = shape_by_name.get(n.input[0], [])
                src_inp = _trace_to_input(n.input[1])
                if src_inp and t_sh and 0 <= axis < len(t_sh) and t_sh[axis] > 0:
                    bound = int(t_sh[axis])
                    index_bounds[src_inp] = min(index_bounds.get(src_inp, bound), bound)
            elif n.op_type == "Where" and len(n.input) >= 1:
                src_inp = _trace_to_input(n.input[0])
                if src_inp:
                    mask_inputs.add(src_inp)

        return index_bounds, mask_inputs

    def generate_dummy_inputs(
        self,
        batch_size: int = 1,
        default_dynamic_dim: int = 32,
        *,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Generate valid random float32/int64 inputs matching graph signatures."""
        rng = np.random.default_rng(seed)
        inputs: dict[str, np.ndarray] = {}
        initializers = {init.name for init in self.orig_proto.graph.initializer}
        index_bounds, inferred_masks = self._infer_input_bounds()

        for inp in self.orig_proto.graph.input:
            if inp.name in initializers:
                continue
            shape: list[int] = []
            for d in inp.type.tensor_type.shape.dim:
                if d.dim_value > 0:
                    shape.append(d.dim_value)
                else:
                    shape.append(batch_size if not shape else default_dynamic_dim)

            elem_type = inp.type.tensor_type.elem_type
            high_bound = max(1, min(index_bounds.get(inp.name, 2), 1024))
            is_mask = (
                inp.name in inferred_masks
                or "padding" in inp.name.lower()
                or "mask" in inp.name.lower()
                or "causal" in inp.name.lower()
            )
            if elem_type == onnx.TensorProto.INT64:
                inputs[inp.name] = rng.integers(0, high_bound, size=shape, dtype=np.int64)
            elif elem_type == onnx.TensorProto.INT32:
                inputs[inp.name] = rng.integers(0, high_bound, size=shape, dtype=np.int32)
            elif elem_type == onnx.TensorProto.BOOL:
                inputs[inp.name] = rng.choice([True, False], size=shape)
            elif elem_type == onnx.TensorProto.FLOAT16:
                inputs[inp.name] = rng.standard_normal(size=shape).astype(np.float16)
            elif elem_type == onnx.TensorProto.DOUBLE:
                inputs[inp.name] = rng.standard_normal(size=shape).astype(np.float64)
            else:
                if is_mask:
                    inputs[inp.name] = rng.choice([0.0, 1.0], size=shape).astype(np.float32)
                else:
                    inputs[inp.name] = rng.standard_normal(size=shape).astype(np.float32)

        return inputs

    def verify(
        self,
        inputs: dict[str, np.ndarray] | None = None,
        *,
        trials: int = 1,
        seed: int | None = None,
    ) -> CrossVerificationReport:
        """Execute verification across both runtimes and compute differential metrics."""
        if inputs is None and trials > 1:
            agg_report: CrossVerificationReport | None = None
            for t in range(trials):
                t_seed = (seed + t) if seed is not None else None
                trial_inps = self.generate_dummy_inputs(seed=t_seed)
                rep = self.verify(inputs=trial_inps, trials=1, seed=t_seed)
                if agg_report is None:
                    agg_report = rep
                else:
                    agg_report.all_passed = agg_report.all_passed and rep.all_passed
                    for name, m in rep.metrics.items():
                        prev = agg_report.metrics.get(name)
                        if prev is None:
                            agg_report.metrics[name] = m
                        else:
                            agg_report.metrics[name] = OutputMetric(
                                name=name,
                                shape=m.shape,
                                max_abs_diff=max(prev.max_abs_diff, m.max_abs_diff),
                                mse=max(prev.mse, m.mse),
                                cosine_similarity=min(prev.cosine_similarity, m.cosine_similarity),
                                passed=prev.passed and m.passed,
                            )
            assert agg_report is not None
            return agg_report

        if inputs is None:
            inputs = self.generate_dummy_inputs(seed=seed)

        # 1. Run reference model on ONNX Runtime (fallback to Hybrid/PyTorchRunner if ORT rejects model)
        ort_inputs = {
            k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
            for k, v in inputs.items()
        }
        try:
            if self.orig_proto.ByteSize() >= 1_800_000_000:
                import tempfile  # noqa: PLC0415
                from pathlib import Path  # noqa: PLC0415

                with tempfile.TemporaryDirectory() as td:
                    tmp_p = Path(td) / "ref.onnx"
                    onnx.save_model(
                        self.orig_proto,
                        str(tmp_p),
                        save_as_external_data=True,
                        all_tensors_to_one_file=True,
                        location="ref.onnx.data",
                    )
                    ort_session = ort.InferenceSession(str(tmp_p))
            else:
                orig_bytes = self.orig_proto.SerializeToString()
                ort_session = ort.InferenceSession(orig_bytes)
            ort_out_names = [o.name for o in ort_session.get_outputs()]
            ort_raw_outs = ort_session.run(None, ort_inputs)
            ref_outs = dict(zip(ort_out_names, ort_raw_outs, strict=False))
        except Exception as e:
            log.warning(
                "ORT failed to load reference model (%s). Falling back to HybridRunner.",
                e,
            )
            ref_runner = PyTorchRunner(self.orig_proto)
            ref_outs = ref_runner.run(inputs)

        # 2. Run simplified model on PyTorchRunner
        runner = PyTorchRunner(self.opt_proto)
        torch_outs = runner.run(inputs)

        # 3. Compute metrics
        orig_nodes = len(self.orig_proto.graph.node)
        opt_nodes = len(self.opt_proto.graph.node)
        eliminated = orig_nodes - opt_nodes
        reduction_pct = (eliminated / max(1, orig_nodes)) * 100.0

        all_passed = True
        metrics: dict[str, OutputMetric] = {}

        for name, ref_arr in ref_outs.items():
            if name not in torch_outs:
                log.error("Output tensor %r missing in PyTorchRunner outputs", name)
                all_passed = False
                continue

            test_arr = torch_outs[name]

            # Handle boolean or non-float types safely for subtraction
            if ref_arr.dtype == bool or test_arr.dtype == bool:
                bool_match = np.array_equal(ref_arr, test_arr)
                ref_num = ref_arr.astype(np.float64)
                test_num = test_arr.astype(np.float64)
                diff = np.abs(ref_num - test_num)
                max_diff = float(np.max(diff)) if diff.size > 0 else 0.0
                mse = float(np.mean(diff**2)) if diff.size > 0 else 0.0
                cosine_sim = 1.0 if bool_match else 0.0
                passed = bool_match
            else:
                ref_num = (
                    ref_arr.astype(np.float64)
                    if np.issubdtype(ref_arr.dtype, np.integer)
                    else ref_arr
                )
                test_num = (
                    test_arr.astype(np.float64)
                    if np.issubdtype(test_arr.dtype, np.integer)
                    else test_arr
                )
                diff = np.abs(ref_num - test_num)
                max_diff = float(np.max(diff)) if diff.size > 0 else 0.0
                mse = float(np.mean(diff**2)) if diff.size > 0 else 0.0

                # Cosine similarity
                ref_flat = ref_arr.flatten().astype(np.float64)
                test_flat = test_arr.flatten().astype(np.float64)
                norm_prod = np.linalg.norm(ref_flat) * np.linalg.norm(test_flat)
                if norm_prod > 0:
                    cosine_sim = float(np.dot(ref_flat, test_flat) / norm_prod)
                else:
                    cosine_sim = 1.0 if np.allclose(ref_flat, test_flat) else 0.0

                max_ref = float(np.max(np.abs(ref_num))) if ref_num.size > 0 else 0.0
                if not (np.all(np.isfinite(ref_num)) and np.all(np.isfinite(test_num))):
                    within_tolerance = False
                    passed = False
                else:
                    has_dyn_quant = any(
                        n.op_type in ("DynamicQuantizeLinear", "QuantizeLinear")
                        for n in self.orig_proto.graph.node
                    )
                    eff_atol = max(self.atol, 0.05) if has_dyn_quant else self.atol
                    eff_rtol = max(self.rtol, 0.05) if has_dyn_quant else self.rtol
                    eff_min_cos = min(self.min_cosine_similarity, 0.999) if has_dyn_quant else self.min_cosine_similarity
                    within_tolerance = max_diff <= (eff_atol + eff_rtol * max_ref)
                    # Ensure cosine similarity check doesn't falsely pass wildly scaled outputs
                    passed = within_tolerance or (
                        cosine_sim >= eff_min_cos
                        and max_diff <= max(eff_atol * 50, max_ref * 0.05)
                    )
            if not passed:
                all_passed = False

            metrics[name] = OutputMetric(
                name=name,
                shape=test_arr.shape,
                max_abs_diff=max_diff,
                mse=mse,
                cosine_similarity=cosine_sim,
                passed=passed,
            )

        # Classify nodes strictly by domain: Standard ONNX vs Function Modules vs Custom PyTorch Ops
        fn_keys = {(f.domain or "", f.name) for f in self.opt_proto.functions}
        custom_counts: dict[str, int] = collections.defaultdict(int)
        function_counts: dict[str, int] = collections.defaultdict(int)
        standard_counts: dict[str, int] = collections.defaultdict(int)

        for n in self.opt_proto.graph.node:
            domain = n.domain or ""
            if domain in ("", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training", "com.microsoft"):
                standard_counts[n.op_type] += 1
            elif domain == "custom.pytorch" or domain.startswith("custom.") or domain == "custom":
                custom_counts[n.op_type] += 1
            elif domain == "neuron.functions" or (domain, n.op_type) in fn_keys:
                function_counts[n.op_type] += 1
            else:
                custom_counts[n.op_type] += 1

        custom_nodes = sum(custom_counts.values())
        function_nodes = sum(function_counts.values())
        standard_nodes = sum(standard_counts.values())
        custom_ratio = (custom_nodes / max(1, opt_nodes)) * 100.0

        func_map = {(f.domain or "", f.name): f for f in self.opt_proto.functions}
        neuron_funcs = [f for f in self.opt_proto.functions if f.domain == "neuron.functions"]
        function_defs = len(neuron_funcs)
        function_inner_nodes_sum = sum(len(f.node) for f in neuron_funcs)

        # Count top-level + nested calls per FunctionProto and recursive expanded node cost
        expanded_memo: dict[tuple[str, str], int] = {}

        def _expanded_cost(key: tuple[str, str], visiting: set[tuple[str, str]]) -> int:
            if key in expanded_memo:
                return expanded_memo[key]
            fn = func_map.get(key)
            if fn is None or key in visiting:
                return 1
            visiting.add(key)
            total = 0
            for inner_n in fn.node:
                inner_key = (inner_n.domain or "", inner_n.op_type)
                if inner_key in func_map:
                    total += _expanded_cost(inner_key, visiting)
                else:
                    total += 1
            visiting.remove(key)
            expanded_memo[key] = total
            return total

        expanded_nodes = 0
        for n in self.opt_proto.graph.node:
            n_key = (n.domain or "", n.op_type)
            if n_key in func_map:
                expanded_nodes += _expanded_cost(n_key, set())
            else:
                expanded_nodes += 1

        all_call_counts: dict[str, int] = collections.defaultdict(int)
        for n in self.opt_proto.graph.node:
            if n.domain == "neuron.functions" or (n.domain or "", n.op_type) in func_map:
                all_call_counts[n.op_type] += 1
        for fn in self.opt_proto.functions:
            for inner_n in fn.node:
                if inner_n.domain == "neuron.functions" or (inner_n.domain or "", inner_n.op_type) in func_map:
                    all_call_counts[inner_n.op_type] += 1

        function_def_details = sorted(
            [(f.name, all_call_counts.get(f.name, 0), len(f.node)) for f in neuron_funcs],
            key=lambda item: (-item[1], -item[2], item[0]),
        )

        return CrossVerificationReport(
            original_nodes=orig_nodes,
            simplified_nodes=opt_nodes,
            eliminated_nodes=eliminated,
            reduction_percentage=reduction_pct,
            metrics=metrics,
            all_passed=all_passed,
            standard_nodes=standard_nodes,
            custom_nodes=custom_nodes,
            function_nodes=function_nodes,
            function_defs=function_defs,
            function_inner_nodes_sum=function_inner_nodes_sum,
            expanded_nodes=expanded_nodes,
            custom_ratio=custom_ratio,
            custom_op_breakdown=dict(custom_counts),
            function_op_breakdown=dict(function_counts),
            standard_op_breakdown=dict(standard_counts),
            function_def_details=function_def_details,
        )
