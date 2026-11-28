"""CLI tool to simplify all ONNX models in a directory and cross-verify them."""

import argparse
from pathlib import Path
import onnx
from neuron_toolkit import NeuronGraph
from neuron_toolkit.compiler import NeuronCompiler


def main() -> None:
    parser = argparse.ArgumentParser(description="Simplify and cross-verify all ONNX models in a directory.")
    parser.add_argument("directory", type=Path, help="Directory containing .onnx files")
    args = parser.parse_args()

    models = sorted(p for p in args.directory.rglob("*.onnx") if not p.stem.endswith("_simplified"))
    if not models:
        print(f"No .onnx files found in {args.directory}")
        return

    for path in models:
        out_path = path.with_stem(f"{path.stem}_simplified")
        try:
            graph = NeuronGraph.load(str(path))
            compiled = NeuronCompiler.compile(graph)
            onnx.save(compiled, str(out_path))
            report = graph.cross_verify(compiled)
            status = "PASS" if report.all_passed else "FAIL"
            print(f"[{status}] {path} -> {out_path} | {report.summary()}")
        except Exception as exc:
            print(f"[ERROR] {path}: {exc}")


if __name__ == "__main__":
    main()
