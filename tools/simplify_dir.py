"""CLI tool to simplify all ONNX models in a directory and cross-verify them."""

import argparse
import json
import sys
import time
from pathlib import Path

import onnx
from neuron_toolkit import NeuronGraph
from neuron_toolkit.compiler import NeuronCompiler


def main() -> int:
    parser = argparse.ArgumentParser(description="Simplify and cross-verify all ONNX models in a directory.")
    parser.add_argument("directory", type=Path, help="Directory containing .onnx files")
    parser.add_argument("--json", dest="json_out", action="store_true", help="Print machine-readable JSON telemetry")
    parser.add_argument("--trials", type=int, default=1, help="Number of random input verification trials")
    parser.add_argument("--seed", type=int, default=None, help="Reproducible RNG seed for verification inputs")
    parser.add_argument("--target", choices=["standard", "ort_quantized"], default="standard", help="Export lowering target")
    args = parser.parse_args()

    models = sorted(p for p in args.directory.rglob("*.onnx") if not p.stem.endswith("_simplified"))
    if not models:
        print(f"No .onnx files found in {args.directory}")
        return 0

    telemetry: list[dict] = []
    any_failed = False

    for path in models:
        out_path = path.with_stem(f"{path.stem}_simplified")
        try:
            orig_mb = round(path.stat().st_size / (1024 * 1024), 3)
            graph = NeuronGraph.load(str(path))
            t0 = time.perf_counter()
            compiled = NeuronCompiler.compile(graph, options={"target": args.target})
            compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            onnx.save(compiled, str(out_path))
            opt_mb = round(out_path.stat().st_size / (1024 * 1024), 3)
            report = graph.cross_verify(compiled, trials=args.trials, seed=args.seed)
            status = "PASS" if report.all_passed else "FAIL"
            if not report.all_passed:
                any_failed = True
            if args.json_out:
                telemetry.append({
                    "model": str(path),
                    "simplified": str(out_path),
                    "status": status,
                    "compile_ms": compile_ms,
                    "orig_mb": orig_mb,
                    "opt_mb": opt_mb,
                    "original_nodes": report.original_nodes,
                    "simplified_nodes": report.simplified_nodes,
                    "function_defs": report.function_defs,
                    "function_inner_nodes_sum": report.function_inner_nodes_sum,
                    "expanded_nodes": report.expanded_nodes,
                })
            else:
                print(
                    f"[{status}] {path} -> {out_path} ({compile_ms:.1f} ms | {orig_mb:.2f} MB -> {opt_mb:.2f} MB) | {report.summary()}"
                )
        except Exception as exc:
            any_failed = True
            if args.json_out:
                telemetry.append({"model": str(path), "status": "ERROR", "error": str(exc)})
            else:
                print(f"[ERROR] {path}: {exc}")

    if args.json_out:
        print(json.dumps(telemetry, indent=2))
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
