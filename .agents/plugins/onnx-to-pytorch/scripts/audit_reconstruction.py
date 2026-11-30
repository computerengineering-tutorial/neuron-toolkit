"""Zero-Trust Independent Cross-Checker CLI for standalone PyTorch reconstructions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_SRC = SCRIPT_DIR.parents[3] / "src"
if REPO_SRC.exists() and str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from neuron_toolkit.eval.auditor import run_independent_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Trust Independent Cross-Checker (AST purity + strict=True reload + 3-way adversarial fuzz)."
    )
    parser.add_argument("py_path", help="Standalone <model>.py file")
    parser.add_argument("--weights", required=True, help="Path to exported .safetensors or .pt checkpoint")
    parser.add_argument("--simplified-onnx", required=True, help="Simplified ONNX model path")
    parser.add_argument("--raw-onnx", default=None, help="Optional original raw ONNX model path for 3-way check")
    parser.add_argument("--config", default=None, help="Optional <model>_config.json path")
    parser.add_argument("--model-class", default=None, help="Explicit nn.Module class name inside py_path")
    parser.add_argument("--no-standalone", action="store_true", help="Skip strict standalone forbidden-import check")
    parser.add_argument("--check-export", action="store_true", help="Verify torch.export.export() graph exportability")
    parser.add_argument("--check-grad", action="store_true", help="Verify finite gradients on floating-point weights")
    parser.add_argument("--no-determinism", action="store_true", help="Disable bit-exact determinism double-run check")
    parser.add_argument("--fuzz-shapes", default=None, help="Optional JSON dict {input_name: [dims]} for fuzz overrides")
    parser.add_argument("--receipt-out", default=None, help="Path to write signed audit_receipt.json")
    args = parser.parse_args()

    shape_overrides = json.loads(args.fuzz_shapes) if args.fuzz_shapes else None
    receipt = run_independent_audit(
        py_path=args.py_path,
        weights_path=args.weights,
        simplified_onnx_path=args.simplified_onnx,
        raw_onnx_path=args.raw_onnx,
        config_path=args.config,
        model_class=args.model_class,
        standalone=not args.no_standalone,
        check_export=args.check_export,
        check_grad=args.check_grad,
        check_determinism=not args.no_determinism,
        shape_overrides=shape_overrides,
        receipt_out=args.receipt_out,
    )
    summary = {k: v for k, v in receipt.items() if k != "cases"}
    if not receipt["passed"]:
        failed = [
            {"case": c["case"], "error": c.get("error", "metric threshold failed")}
            for c in receipt.get("cases", [])
            if not c.get("passed", False)
        ]
        if failed:
            summary["failed_cases"] = failed[:5]
    print(json.dumps(summary, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
