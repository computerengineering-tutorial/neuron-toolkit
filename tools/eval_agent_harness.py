"""Automated End-to-End Harness, Codegen & Independent Audit Benchmark Runner."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / ".agents" / "plugins" / "onnx-to-pytorch" / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import onnx_harness  # noqa: E402

from neuron_toolkit.compiler.exporters import (  # noqa: E402
    generate_decoupled_pytorch_project,
)
from neuron_toolkit.eval.auditor import run_independent_audit  # noqa: E402


def _build_synthetic_suite(base_dir: Path) -> list[tuple[str, Path]]:
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    models: list[tuple[str, Path]] = []

    # 1. Float32 CNN + BN + GAP + Linear classifier
    m_cnn = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["x", "cw", "cb"], ["c"], pads=[1, 1, 1, 1]),
                helper.make_node("BatchNormalization", ["c", "bs", "bb", "bm", "bv"], ["bn"]),
                helper.make_node("Relu", ["bn"], ["act"]),
                helper.make_node("GlobalAveragePool", ["act"], ["pool"]),
                helper.make_node("Flatten", ["pool"], ["flat"], axis=1),
                helper.make_node("MatMul", ["flat", "fw"], ["mm"]),
                helper.make_node("Add", ["mm", "fb"], ["logits"]),
            ],
            "synth_cnn",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 3, 8, 8])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", 4])],
            initializer=[
                numpy_helper.from_array((rng.standard_normal((6, 3, 3, 3)) * 0.2).astype(np.float32), "cw"),
                numpy_helper.from_array(np.zeros(6, dtype=np.float32), "cb"),
                numpy_helper.from_array(np.ones(6, dtype=np.float32), "bs"),
                numpy_helper.from_array(np.zeros(6, dtype=np.float32), "bb"),
                numpy_helper.from_array(np.zeros(6, dtype=np.float32), "bm"),
                numpy_helper.from_array(np.ones(6, dtype=np.float32), "bv"),
                numpy_helper.from_array((rng.standard_normal((6, 4)) * 0.2).astype(np.float32), "fw"),
                numpy_helper.from_array(np.zeros(4, dtype=np.float32), "fb"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    p1 = base_dir / "synth_cnn.onnx"
    onnx.save(m_cnn, str(p1))
    models.append(("synth_cnn", p1))

    # 2. Static QDQ Conv + Linear
    m_qdq = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("DequantizeLinear", ["wq", "wsc", "wzp"], ["wf"], axis=0),
                helper.make_node("Conv", ["x", "wf", "b"], ["c"], pads=[1, 1, 1, 1]),
                helper.make_node("GlobalAveragePool", ["c"], ["p"]),
                helper.make_node("Flatten", ["p"], ["f"], axis=1),
                helper.make_node("MatMul", ["f", "ow"], ["y"]),
            ],
            "synth_qdq",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 2, 6, 6])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 3])],
            initializer=[
                numpy_helper.from_array(rng.integers(-40, 40, size=(4, 2, 3, 3), dtype=np.int8), "wq"),
                numpy_helper.from_array(np.array([0.05, 0.04, 0.06, 0.03], dtype=np.float32), "wsc"),
                numpy_helper.from_array(np.zeros(4, dtype=np.int8), "wzp"),
                numpy_helper.from_array(np.zeros(4, dtype=np.float32), "b"),
                numpy_helper.from_array((rng.standard_normal((4, 3)) * 0.2).astype(np.float32), "ow"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p2 = base_dir / "synth_qdq.onnx"
    onnx.save(m_qdq, str(p2))
    models.append(("synth_qdq", p2))

    # 3. DynamicQuantizeMatMul MLP
    m_dq = helper.make_model(
        helper.make_graph(
            [helper.make_node("DynamicQuantizeMatMul", ["x", "wq", "wsc", "wzp", "b"], ["y"], domain="com.microsoft")],
            "synth_dq",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 4])],
            initializer=[
                numpy_helper.from_array(rng.integers(-50, 50, size=(8, 4), dtype=np.int8), "wq"),
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), "wsc"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "wzp"),
                numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), "b"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=9,
    )
    p3 = base_dir / "synth_dq.onnx"
    onnx.save(m_dq, str(p3))
    models.append(("synth_dq", p3))

    return models


def benchmark_model(name: str, onnx_path: Path, work_dir: Path, *, run_e2e_audit: bool) -> dict[str, Any]:
    """Run harness triage telemetry + codegen coverage + optional full independent audit."""
    t0 = time.perf_counter()
    ov = onnx_harness.build_overview_report(onnx_path)
    prof = onnx_harness.profile_summary_report(onnx_path)
    top_ir = onnx_harness.build_top_level_ir(onnx_path, stage=0, page_size=150)
    total_bytes = len(ov.encode("utf-8")) + len(prof.encode("utf-8")) + len(top_ir.encode("utf-8"))

    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    pkg_dir = work_dir / name
    paths, bundle = generate_decoupled_pytorch_project(
        model_proto,
        pkg_dir,
        model_name=name,
        onnx_path_hint=onnx_path,
    )

    audit_passed: bool | None = None
    worst_cos: float | None = None
    if run_e2e_audit:
        if str(pkg_dir) not in sys.path:
            sys.path.insert(0, str(pkg_dir))
        spec = importlib.util.spec_from_file_location(f"{name}_onnx_loader", str(paths["loader_py"]))
        if spec is None or spec.loader is None:
            msg = f"Cannot import generated loader {paths['loader_py']}"
            raise ImportError(msg)
        ldr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ldr)
        ckpt = ldr.export_checkpoint(onnx_path, pkg_dir / "ckpt")
        receipt = run_independent_audit(
            py_path=paths["model_py"],
            weights_path=ckpt["weights_path"],
            simplified_onnx_path=onnx_path,
            config_path=ckpt["config_path"],
        )
        audit_passed = bool(receipt["passed"])
        worst_cos = float(receipt["worst_min_cosine"])

    return {
        "model": name,
        "path": str(onnx_path),
        "top_level_nodes": bundle.total_nodes,
        "auto_scaffolded_nodes": bundle.auto_scaffolded_nodes,
        "auto_coverage_pct": round(bundle.auto_coverage_ratio * 100.0, 1),
        "triage_bytes": total_bytes,
        "triage_est_tokens": max(1, total_bytes // 4),
        "audit_passed": audit_passed,
        "worst_min_cosine": worst_cos,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark harness token budget, auto-codegen coverage, and audit pass rate.")
    parser.add_argument("--include-synthetic", action="store_true", help="Include synthetic CNN/QDQ/DQ benchmark models")
    parser.add_argument("--include-temp", action="store_true", help="Include local .temp simplified models when present")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON benchmark scorecard")
    args = parser.parse_args()

    if not args.include_synthetic and not args.include_temp:
        args.include_synthetic = True
        args.include_temp = True

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if args.include_synthetic:
            for name, p in _build_synthetic_suite(tmp / "synth_onnx"):
                results.append(benchmark_model(name, p, tmp / "pkgs", run_e2e_audit=True))

        if args.include_temp:
            candidates = [
                ("encoder_0_simplified", REPO_ROOT / ".temp/tflite_demo/encoder_0_simplified.onnx"),
                *[(f"model{i}_simplified", REPO_ROOT / f".temp/diffrent_models/model{i}_simplified.onnx") for i in range(1, 7)],
            ]
            for name, p in candidates:
                if p.exists():
                    results.append(benchmark_model(name, p, tmp / "pkgs", run_e2e_audit=False))

    synth_audited = [r for r in results if r["audit_passed"] is not None]
    audit_pass_rate = (
        round(100.0 * sum(1 for r in synth_audited if r["audit_passed"]) / len(synth_audited), 1)
        if synth_audited
        else 100.0
    )
    summary = {
        "models_evaluated": len(results),
        "audited_models": len(synth_audited),
        "audit_pass_rate_pct": audit_pass_rate,
        "avg_auto_coverage_pct": round(
            sum(r["auto_coverage_pct"] for r in results) / max(1, len(results)),
            1,
        ),
        "total_triage_est_tokens": sum(r["triage_est_tokens"] for r in results),
        "results": results,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| Model | Nodes | Auto Codegen % | Triage Tokens | Audit Passed | Worst Cos |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['model']} | {r['top_level_nodes']} | {r['auto_coverage_pct']}% | "
            f"{r['triage_est_tokens']} | {r['audit_passed']} | {r['worst_min_cosine']} |"
        )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0 if all(r["audit_passed"] is not False for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
