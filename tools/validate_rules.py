"""Formal JSON Rule Validator & Synthetic Verification CLI for neuron-toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.rules.engine import JSONRuleEngine
from neuron_toolkit.rules.schema import JSONRule

_VALID_PHASES = frozenset({"canonicalization", "synthesis", "post_macro"})
_VALID_DOMAINS = frozenset({"", "ai.onnx", "ai.onnx.ml", "com.microsoft", "neuron.functions"})


def validate_rule_schema(data: dict[str, Any], path: Path) -> tuple[list[str], list[str]]:
    """Validate structural, variable-binding, and phase/domain constraints on a JSON rule."""
    errors: list[str] = []
    warnings: list[str] = []
    if not data.get("rule_id"):
        errors.append("Missing non-empty 'rule_id'")
    if not data.get("description"):
        errors.append("Missing 'description'")

    try:
        rule = JSONRule.from_dict(data)
    except Exception as exc:
        errors.append(f"Failed JSONRule.from_dict parse: {exc}")
        return errors, warnings

    if rule.executable and rule.phase not in _VALID_PHASES:
        errors.append(f"Invalid executable phase {rule.phase!r}; expected one of {sorted(_VALID_PHASES)}")

    if rule.action.domain not in _VALID_DOMAINS:
        errors.append(f"Unexpected action domain {rule.action.domain!r}")

    node_ids: set[str] = set()
    tensor_vars: set[str] = set()
    for np_def in rule.nodes:
        if not np_def.id:
            errors.append("NodePattern missing 'id'")
        elif np_def.id in node_ids:
            errors.append(f"Duplicate NodePattern id {np_def.id!r}")
        node_ids.add(np_def.id)
        for v in np_def.inputs + np_def.outputs:
            if v:
                tensor_vars.add(v)

    for cond in rule.conditions:
        if cond.node and cond.node not in node_ids:
            msg = f"Condition {cond.condition_type!r} references unknown node id {cond.node!r}"
            (errors if rule.executable else warnings).append(msg)
        if cond.tensor and cond.tensor.startswith("$") and cond.tensor not in tensor_vars:
            msg = f"Condition {cond.condition_type!r} references unknown tensor {cond.tensor!r}"
            (errors if rule.executable else warnings).append(msg)

    if rule.action.copy_attributes_from and rule.action.copy_attributes_from not in node_ids:
        (errors if rule.executable else warnings).append(
            f"copy_attributes_from references unknown node id {rule.action.copy_attributes_from!r}"
        )

    for v in rule.action.outputs:
        clean_v = v.rstrip("?")
        if clean_v.startswith("$") and clean_v not in tensor_vars:
            (errors if rule.executable else warnings).append(
                f"action.outputs references unknown tensor {v!r}"
            )

    return errors, warnings


def _build_synthetic_graph_for_rule(rule: JSONRule) -> onnx.ModelProto | None:
    """Synthesize a minimal valid ONNX graph matching *rule* when nodes are standard ONNX ops."""
    if not rule.nodes or rule.subgraph_span:
        return None
    if any("*" in n.op_type or "|" in n.op_type for n in rule.nodes):
        return None

    # Only synthesize pure standard-ONNX rules automatically
    known_std = {"DequantizeLinear", "QuantizeLinear", "Conv", "Add", "GlobalAveragePool", "Cast", "Where", "Identity", "Mul", "Sub", "Relu", "Sigmoid", "Clip"}
    if not all(n.op_type in known_std for n in rule.nodes):
        return None

    init_tensors: list[onnx.TensorProto] = []
    init_names: set[str] = set()
    const_vals: dict[str, np.ndarray] = {}

    # Seed condition constants first
    for cond in rule.conditions:
        t = cond.tensor
        if cond.condition_type == "scalar_approx":
            const_vals[t] = np.array(float(cond.value), dtype=np.float32)
        elif cond.condition_type == "array_eq":
            const_vals[t] = np.array(list(cond.value), dtype=np.int64)
        elif cond.condition_type == "init_len_eq":
            const_vals[t] = np.array([-1] + [4] * (int(cond.value) - 1), dtype=np.int64)
        elif cond.condition_type == "is_initializer":
            if "w" in t.lower():
                const_vals[t] = np.random.randint(-10, 10, size=(4, 4, 3, 3), dtype=np.int8)

    produced = {o for n in rule.nodes for o in n.outputs if o}
    nodes: list[onnx.NodeProto] = []
    graph_inputs: list[onnx.ValueInfoProto] = []
    graph_input_names: set[str] = set()

    for nd in rule.nodes:
        if nd.op_type == "DequantizeLinear":
            x_v = nd.inputs[0]
            s_v = nd.inputs[1] if len(nd.inputs) > 1 else f"{nd.id}_s"
            if x_v not in produced and x_v not in const_vals and x_v not in graph_input_names:
                if x_v == "$w_q":
                    const_vals[x_v] = np.random.randint(-8, 8, size=(4, 4, 3, 3), dtype=np.int8)
                else:
                    graph_inputs.append(helper.make_tensor_value_info(x_v, onnx.TensorProto.UINT8, [1, 4, 8, 8]))
                    graph_input_names.add(x_v)
            if s_v not in const_vals:
                const_vals[s_v] = np.array(0.05, dtype=np.float32)
        for iv in nd.inputs:
            if iv not in produced and iv not in const_vals and iv not in graph_input_names:
                dtype = onnx.TensorProto.BOOL if "mask" in iv else onnx.TensorProto.FLOAT
                graph_inputs.append(helper.make_tensor_value_info(iv, dtype, [1, 4, 8, 8]))
                graph_input_names.add(iv)
        nodes.append(helper.make_node(nd.op_type, nd.inputs, nd.outputs, name=f"synth_{nd.id}", **nd.attributes))

    for k, arr in const_vals.items():
        if k not in init_names:
            init_tensors.append(numpy_helper.from_array(arr, name=k))
            init_names.add(k)

    out_vars = rule.action.outputs or rule.nodes[-1].outputs
    graph_outputs = [helper.make_tensor_value_info(ov, onnx.TensorProto.FLOAT, None) for ov in out_vars]
    graph = helper.make_graph(nodes, f"synth_{rule.rule_id}", graph_inputs, graph_outputs, initializer=init_tensors)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate JSON rule definitions and test executable rules.")
    parser.add_argument(
        "definitions_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src" / "neuron_toolkit" / "rules" / "definitions",
    )
    parser.add_argument("--strict", action="store_true", help="Fail if any schema warnings/errors occur")
    parser.add_argument("--json", dest="json_out", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    json_files = sorted(args.definitions_dir.glob("*.json"))
    seen_ids: dict[str, Path] = {}
    results: list[dict[str, Any]] = []
    total_errors = 0

    engine = JSONRuleEngine()

    for jp in json_files:
        entry: dict[str, Any] = {
            "file": jp.name,
            "errors": [],
            "warnings": [],
            "executable": False,
            "synth_test": "skipped",
        }
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            entry["errors"].append(f"Invalid JSON: {exc}")
            total_errors += 1
            results.append(entry)
            continue

        rid = str(data.get("rule_id", ""))
        if rid in seen_ids:
            entry["errors"].append(f"Duplicate rule_id {rid!r} (already in {seen_ids[rid].name})")
        elif rid:
            seen_ids[rid] = jp

        schema_errs, schema_warns = validate_rule_schema(data, jp)
        entry["errors"].extend(schema_errs)
        entry["warnings"].extend(schema_warns)
        rule = JSONRule.from_dict(data)
        entry["rule_id"] = rule.rule_id
        entry["executable"] = rule.executable

        if rule.executable and not schema_errs:
            synth_model = _build_synthetic_graph_for_rule(rule)
            if synth_model is not None:
                before_n = len(synth_model.graph.node)
                rewritten = engine.execute_declarative_rule(synth_model, rule)
                after_n = len(rewritten.graph.node)
                if after_n < before_n:
                    entry["synth_test"] = f"pass ({before_n}->{after_n})"
                else:
                    entry["synth_test"] = f"did_not_fire ({before_n}->{after_n})"
                    entry["errors"].append("Executable synthetic test did not fire")

        if entry["errors"]:
            total_errors += len(entry["errors"])
        results.append(entry)

    if args.json_out:
        print(json.dumps({"total_files": len(results), "errors": total_errors, "rules": results}, indent=2))
    else:
        for r in results:
            tag = "ERR" if r["errors"] else ("WARN" if r["warnings"] else "OK")
            exec_tag = " [exec]" if r["executable"] else ""
            print(f"[{tag}]{exec_tag} {r['file']}: synth={r['synth_test']}")
            for e in r["errors"]:
                print(f"    - ERROR: {e}")
            for w in r["warnings"]:
                print(f"    - warn: {w}")
        print(f"\nValidated {len(results)} rule files; total errors: {total_errors}")

    return 1 if (total_errors > 0 and args.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
