#!/usr/bin/env python3
"""Inspect and list all Core ONNX and Microsoft ONNX Runtime (com.microsoft) operators.

Usage:
    python3 tools/list_onnx_ops.py
    python3 tools/list_onnx_ops.py --filter attention norm gelu silu swish
    python3 tools/list_onnx_ops.py --details Attention MultiHeadAttention RotaryEmbedding SkipLayerNormalization
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import onnx
from onnxruntime.capi import _pybind_state as ort_capi


def get_core_onnx_ops() -> dict[str, dict[str, Any]]:
    """Return all Core ONNX ('' / 'ai.onnx') operator schemas keyed by op name."""
    cpu_kernels = {
        k.op_name
        for k in ort_capi.get_registered_ep_kernel_defs("CPUExecutionProvider")
        if (k.domain or "ai.onnx") in ("", "ai.onnx")
    }
    ops: dict[str, dict[str, Any]] = {}
    for schema in onnx.defs.get_all_schemas():
        if schema.domain not in ("", "ai.onnx"):
            continue
        ops[schema.name] = {
            "domain": "ai.onnx",
            "since_version": int(schema.since_version),
            "inputs": [inp.name for inp in schema.inputs],
            "outputs": [out.name for out in schema.outputs],
            "attributes": sorted(schema.attributes.keys()),
            "ort_cpu_kernel": schema.name in cpu_kernels,
        }
    return dict(sorted(ops.items()))


def get_microsoft_ort_ops() -> dict[str, dict[str, Any]]:
    """Return all Microsoft ONNX Runtime ('com.microsoft') operator schemas keyed by op name."""
    cpu_kernels = {
        k.op_name
        for k in ort_capi.get_registered_ep_kernel_defs("CPUExecutionProvider")
        if k.domain == "com.microsoft"
    }
    ops: dict[str, dict[str, Any]] = {}
    for schema in ort_capi.get_all_operator_schema():
        if schema.domain != "com.microsoft":
            continue
        # Keep the latest version if multiple exist
        prev = ops.get(schema.name)
        if prev is not None and prev["since_version"] >= int(schema.since_version):
            continue
        ops[schema.name] = {
            "domain": "com.microsoft",
            "since_version": int(schema.since_version),
            "inputs": [inp.name for inp in schema.inputs],
            "outputs": [out.name for out in schema.outputs],
            "attributes": sorted(schema.attributes.keys()),
            "ort_cpu_kernel": schema.name in cpu_kernels,
        }
    return dict(sorted(ops.items()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List Core ONNX and Microsoft ONNX Runtime operators."
    )
    parser.add_argument(
        "--filter",
        nargs="*",
        default=[],
        help="Optional case-insensitive substrings to filter op names.",
    )
    parser.add_argument(
        "--details",
        nargs="*",
        default=[],
        help="Print full input/output/attribute schema for specific op names.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full catalog as JSON.",
    )
    args = parser.parse_args()

    core_ops = get_core_onnx_ops()
    ms_ops = get_microsoft_ort_ops()

    if args.json:
        print(json.dumps({"core_onnx": core_ops, "com.microsoft": ms_ops}, indent=2))
        return

    filters = [f.lower() for f in args.filter]

    def _matches(name: str) -> bool:
        return not filters or any(f in name.lower() for f in filters)

    core_names = [k for k in core_ops if _matches(k)]
    ms_names = [k for k in ms_ops if _matches(k)]

    print(f"=== Core ONNX Ops ({len(core_names)}/{len(core_ops)}) ===")
    for name in core_names:
        info = core_ops[name]
        cpu_tag = "CPU" if info["ort_cpu_kernel"] else "no-CPU"
        print(f"  {name} (opset {info['since_version']}, {cpu_tag})")

    print(f"\n=== Microsoft ONNX Runtime Ops [com.microsoft] ({len(ms_names)}/{len(ms_ops)}) ===")
    for name in ms_names:
        info = ms_ops[name]
        cpu_tag = "CPU" if info["ort_cpu_kernel"] else "no-CPU"
        print(f"  {name} (v{info['since_version']}, {cpu_tag})")

    if args.details:
        print("\n=== Detailed Schemas ===")
        for target in args.details:
            for label, catalog in (("ai.onnx", core_ops), ("com.microsoft", ms_ops)):
                if target in catalog:
                    info = catalog[target]
                    print(f"\n[{label}::{target}] (since_version={info['since_version']}, ort_cpu_kernel={info['ort_cpu_kernel']})")
                    print(f"  inputs:     {info['inputs']}")
                    print(f"  outputs:    {info['outputs']}")
                    print(f"  attributes: {info['attributes']}")


if __name__ == "__main__":
    main()
