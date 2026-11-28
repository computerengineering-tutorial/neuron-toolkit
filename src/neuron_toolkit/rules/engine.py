"""Declarative JSON Pattern Rules Engine for ONNX Graph Transformation.

Refactored facade delegating to the modular 3-Stage Optimization Pipeline:
Stage 1: Micro-Canonicalization (Shape, Act, Norm, Math)
Stage 2: Macro-Block Synthesis (Attention, FFN, RoPE, Axial)
Stage 3: Target Exporters (ONNX / Netron FunctionProto / PyTorch)
"""

from __future__ import annotations

import collections
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from onnx import helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext
from neuron_toolkit.compiler.pipeline import OptimizationPipeline
from neuron_toolkit.compiler.rewriter import (
    SubgraphRewriter,
    canonicalize_subgraph_nodes,
    get_analysis_context,
)
from neuron_toolkit.pattern.detector import PatternDetector
from neuron_toolkit.pattern.dsl import Pattern
from neuron_toolkit.rules.schema import JSONRule, NodePattern

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph

log = logging.getLogger("neuron_toolkit.rules.engine")


def _builtin_rule_ids() -> frozenset[str]:
    defs_dir = Path(__file__).parent / "definitions"
    ids: set[str] = set()
    if defs_dir.exists():
        for jp in defs_dir.glob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if data.get("rule_id"):
                    ids.add(str(data["rule_id"]))
            except Exception:
                ids.add(jp.stem)
    return frozenset(ids)


_BUILTIN_IDS: frozenset[str] = _builtin_rule_ids()


_EXECUTABLE_RULES_CACHE: list[JSONRule] | None = None


def clear_executable_rules_cache() -> None:
    """Clear the cached list of executable JSON rules."""
    global _EXECUTABLE_RULES_CACHE
    _EXECUTABLE_RULES_CACHE = None


def load_executable_rules(directory: str | Path | None = None) -> list[JSONRule]:
    """Load and cache all declarative ``executable: true`` JSON rules sorted by priority."""
    global _EXECUTABLE_RULES_CACHE
    if directory is None and _EXECUTABLE_RULES_CACHE is not None:
        return _EXECUTABLE_RULES_CACHE

    defs_dir = Path(directory) if directory is not None else (Path(__file__).parent / "definitions")
    rules: list[JSONRule] = []
    if defs_dir.exists():
        for json_path in sorted(defs_dir.glob("*.json")):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                if data.get("executable"):
                    rules.append(JSONRule.from_dict(data))
            except Exception as exc:
                log.warning("Skipping invalid JSON rule %s: %s", json_path, exc)
    rules.sort(key=lambda r: (r.priority, r.rule_id))
    if directory is None:
        _EXECUTABLE_RULES_CACHE = rules
    return rules


def run_declarative_json_rules(
    model: onnx.ModelProto,
    phase: str,
    mode: str = "function_proto",
    context: CompilerContext | None = None,
) -> onnx.ModelProto:
    """Execute all built-in declarative JSON rules registered for *phase*."""
    engine = JSONRuleEngine.__new__(JSONRuleEngine)
    engine.mode = mode
    engine.rules = []
    phase_rules = [
        r
        for r in load_executable_rules()
        if r.phase == phase and r.nodes and (context is None or context.should_run(r.rule_id))
    ]
    if not phase_rules:
        return model

    max_rounds = 4 if (any(r.fixed_point for r in phase_rules) or (context and context.options.get("json_phase_fixed_point", False))) else 1
    for _ in range(max_rounds):
        round_modified = False
        fired_groups: set[str] = set()
        for rule in phase_rules:
            if rule.mutually_exclusive_group and rule.mutually_exclusive_group in fired_groups:
                continue
            before_sig = (len(model.graph.node), tuple(n.op_type for n in model.graph.node))
            model = engine.execute_declarative_rule(model, rule)
            after_sig = (len(model.graph.node), tuple(n.op_type for n in model.graph.node))
            if after_sig != before_sig:
                round_modified = True
                if rule.mutually_exclusive_group:
                    fired_groups.add(rule.mutually_exclusive_group)
        if not round_modified:
            break
    return model


class JSONRuleEngine:
    """Facade engine that loads declarative JSON rewrite rules and transforms ONNX models.

    Delegates execution directly to the modular 3-Stage Optimization Pipeline.
    """

    def __init__(self) -> None:
        """Initialize engine."""
        self.mode = "function_proto"
        self.rules: list[JSONRule] = []
        self.pipeline = OptimizationPipeline()

    def load_rule_from_file(self, path: str | Path) -> JSONRule:
        """Load and register a single JSON rule file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        rule = JSONRule.from_dict(data)
        self.rules.append(rule)
        return rule

    def load_rules_from_dir(
        self, directory: str | Path | None = None
    ) -> list[JSONRule]:
        """Load all JSON rules from a directory (defaults to built-in definitions)."""
        if directory is None:
            directory = Path(__file__).parent / "definitions"
        else:
            directory = Path(directory)

        loaded: list[JSONRule] = []
        for json_path in sorted(directory.glob("*.json")):
            loaded.append(self.load_rule_from_file(json_path))
        return loaded

    def apply(
        self,
        target: onnx.ModelProto | NeuronGraph,
        rule_ids: list[str] | None = None,
        options: dict[str, Any] | None = None,
    ) -> onnx.ModelProto:
        """Apply loaded rules (built-in pipeline + custom declarative rules) to *target*."""
        active_ids = (
            rule_ids
            if rule_ids is not None
            else ([r.rule_id for r in self.rules] if self.rules else None)
        )
        context = CompilerContext(
            mode=self.mode,
            rule_ids=active_ids,
            options=options or {},
        )
        model = self.pipeline.run(target, context)

        # Execute any custom (non-built-in) declarative JSON rules loaded on this engine
        for rule in self.rules:
            if rule.rule_id in _BUILTIN_IDS and rule.executable:
                continue
            if rule.rule_id in _BUILTIN_IDS and not rule.executable:
                continue
            if active_ids is not None and rule.rule_id not in active_ids:
                continue
            if rule.nodes:
                model = self.execute_declarative_rule(model, rule)

        return model

    def execute_declarative_rule(
        self, model: onnx.ModelProto, rule: JSONRule
    ) -> onnx.ModelProto:
        """Compile and execute a declarative ``JSONRule`` via pure-ONNX DAG matching and SubgraphRewriter."""
        if not rule.nodes:
            return model

        from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
            ShapeCanonicalizer,
        )

        # Map output variable -> producing NodePattern
        pat_by_out: dict[str, NodePattern] = {}
        for np_def in rule.nodes:
            for out_var in np_def.outputs:
                if out_var:
                    pat_by_out[out_var] = np_def

        consumed_internal = {
            inp
            for np_def in rule.nodes
            for inp in np_def.inputs
            if inp in pat_by_out
        }
        sink_defs = [
            np_def
            for np_def in rule.nodes
            if not all(o in consumed_internal for o in np_def.outputs if o)
        ]
        if not sink_defs:
            return model
        root_def = sink_defs[-1]

        analysis = get_analysis_context(model, run_shape_inference=False)
        node_by_output = analysis.node_by_output
        consumer_map = analysis.consumer_map
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs

        def _op_matches(actual_op: str, spec_op: str) -> bool:
            op_alts = [op.strip() for op in spec_op.split("|") if op.strip()]
            for alt in op_alts:
                if alt == "*":
                    return True
                if alt.endswith("*") and actual_op.startswith(alt[:-1]):
                    return True
                if actual_op == alt:
                    return True
            return False

        def _extract_attr(node: onnx.NodeProto, name: str) -> Any:
            for a in node.attribute:
                if a.name == name:
                    return onnx.helper.get_attribute_value(a)
            return None

        def _node_matches_def(
            actual: onnx.NodeProto, np_def: NodePattern
        ) -> bool:
            if not _op_matches(actual.op_type, np_def.op_type):
                return False
            if len(actual.input) < len(np_def.inputs):
                return False
            if len(actual.output) < len(np_def.outputs):
                return False
            if np_def.attributes:
                for k, v in np_def.attributes.items():
                    av = _extract_attr(actual, k)
                    if av is None or av != v:
                        return False
            return True

        candidate_roots = [n for n in model.graph.node if _node_matches_def(n, root_def)]
        if not candidate_roots:
            return model

        def _match_dag_recursive(
            np_def: NodePattern,
            actual: onnx.NodeProto,
            node_map: dict[str, onnx.NodeProto],
            tensor_bindings: dict[str, str],
        ) -> bool:
            if np_def.id in node_map:
                return node_map[np_def.id] is actual
            if not _node_matches_def(actual, np_def):
                return False

            node_map[np_def.id] = actual
            for p_out, a_out in zip(np_def.outputs, actual.output):
                if p_out:
                    prev = tensor_bindings.get(p_out)
                    if prev is not None and prev != a_out:
                        return False
                    tensor_bindings[p_out] = a_out

            from neuron_toolkit.pattern._matcher import COMMUTATIVE_OPS

            p_inps = list(np_def.inputs)
            a_inps = list(actual.input[: len(p_inps)])
            orders = (
                [a_inps, list(reversed(a_inps))]
                if actual.op_type in COMMUTATIVE_OPS and len(p_inps) == 2
                else [a_inps]
            )
            for candidate_inps in orders:
                saved_nodes = dict(node_map)
                saved_tensors = dict(tensor_bindings)
                ok = True
                for p_inp, a_inp in zip(p_inps, candidate_inps):
                    if p_inp:
                        prev = tensor_bindings.get(p_inp)
                        if prev is not None and prev != a_inp:
                            ok = False
                            break
                        tensor_bindings[p_inp] = a_inp
                    if p_inp in pat_by_out:
                        cand_def = pat_by_out[p_inp]
                        prod = node_by_output.get(a_inp)
                        if prod is not None and _match_dag_recursive(
                            cand_def, prod, node_map, tensor_bindings
                        ):
                            continue
                        if cand_def.optional:
                            pass_in = cand_def.passthrough_input or (
                                cand_def.inputs[0] if cand_def.inputs else ""
                            )
                            if pass_in:
                                prev_pass = tensor_bindings.get(pass_in)
                                if prev_pass is not None and prev_pass != a_inp:
                                    ok = False
                                    break
                                tensor_bindings[pass_in] = a_inp
                                if pass_in in pat_by_out:
                                    if prod is None or not _match_dag_recursive(
                                        pat_by_out[pass_in], prod, node_map, tensor_bindings
                                    ):
                                        ok = False
                                        break
                            continue
                        ok = False
                        break
                if ok:
                    return True
                node_map.clear()
                node_map.update(saved_nodes)
                tensor_bindings.clear()
                tensor_bindings.update(saved_tensors)
            return False

        used_node_ids: set[int] = set()
        drop_nodes: list[onnx.NodeProto] = []
        replacement_nodes: list[onnx.NodeProto] = []

        def _resolve_computed_attrs(
            comp_spec: dict[str, Any],
            matched_nodes_map: dict[str, onnx.NodeProto],
            tensor_bindings: dict[str, str],
        ) -> dict[str, Any]:
            resolved: dict[str, Any] = {}
            for attr_name, expr in comp_spec.items():
                if not isinstance(expr, dict):
                    resolved[attr_name] = expr
                    continue
                if "compose_perms" in expr:
                    refs = expr["compose_perms"]
                    perms: list[list[int]] = []
                    valid_p = True
                    for ref in refs:
                        nid, aname = str(ref).split(".", 1)
                        mn = matched_nodes_map.get(nid)
                        pval = _extract_attr(mn, aname) if mn is not None else None
                        if not isinstance(pval, (list, tuple)):
                            valid_p = False
                            break
                        perms.append([int(v) for v in pval])
                    if valid_p and perms:
                        comp = list(perms[0])
                        for nxt_p in perms[1:]:
                            comp = [comp[idx] for idx in nxt_p]
                        resolved[attr_name] = comp
                elif "from_attr" in expr:
                    nid, aname = str(expr["from_attr"]).split(".", 1)
                    mn = matched_nodes_map.get(nid)
                    if mn is not None:
                        val = _extract_attr(mn, aname)
                        if val is not None:
                            resolved[attr_name] = val
                elif "from_scalar" in expr:
                    t_var = str(expr["from_scalar"])
                    t_name = tensor_bindings.get(t_var, t_var)
                    arr = init_arrays.get(t_name)
                    if arr is not None and arr.size == 1:
                        resolved[attr_name] = (
                            int(arr.item())
                            if np.issubdtype(arr.dtype, np.integer)
                            else float(arr.item())
                        )
                elif "from_int_array" in expr:
                    t_var = str(expr["from_int_array"])
                    t_name = tensor_bindings.get(t_var, t_var)
                    arr = init_arrays.get(t_name)
                    if arr is not None:
                        resolved[attr_name] = [int(v) for v in arr.reshape(-1)]
            return resolved

        for root_actual in candidate_roots:
            if id(root_actual) in used_node_ids:
                continue
            matched_nodes_map: dict[str, onnx.NodeProto] = {}
            tensor_bindings: dict[str, str] = {}
            if not _match_dag_recursive(root_def, root_actual, matched_nodes_map, tensor_bindings):
                continue
            if not all(nd.optional or nd.id in matched_nodes_map for nd in rule.nodes):
                continue

            sub_nodes = list(matched_nodes_map.values())
            sub_ids = {id(n) for n in sub_nodes}
            if sub_ids & used_node_ids:
                continue

            # Evaluate RuleConditions (skip conditions bound exclusively to skipped optional nodes)
            cond_ok = True
            for cond in rule.conditions:
                if cond.node and cond.node not in matched_nodes_map:
                    cond_def = next((nd for nd in rule.nodes if nd.id == cond.node), None)
                    if cond_def and cond_def.optional:
                        continue
                if cond.tensor and cond.tensor.startswith("$") and cond.tensor not in tensor_bindings:
                    # Skip condition if tensor belongs solely to an omitted optional pattern node
                    if cond.tensor in pat_by_out and pat_by_out[cond.tensor].optional:
                        continue
                t_name = tensor_bindings.get(cond.tensor, cond.tensor)
                if cond.condition_type in ("is_initializer", "is_constant"):
                    if t_name not in init_arrays:
                        cond_ok = False
                        break
                elif cond.condition_type == "scalar_approx":
                    arr = init_arrays.get(t_name)
                    if arr is None or arr.size != 1 or abs(float(arr.item()) - float(cond.value)) > cond.tolerance:
                        cond_ok = False
                        break
                elif cond.condition_type == "first_elem_eq":
                    arr = init_arrays.get(t_name)
                    if arr is None or arr.size < 1 or int(arr.flat[0]) != int(cond.value):
                        cond_ok = False
                        break
                elif cond.condition_type == "init_len_eq":
                    arr = init_arrays.get(t_name)
                    if arr is None or arr.ndim != 1 or len(arr) != int(cond.value):
                        cond_ok = False
                        break
                elif cond.condition_type == "array_eq":
                    arr = init_arrays.get(t_name)
                    if arr is None or arr.tolist() != list(cond.value):
                        cond_ok = False
                        break
                elif cond.condition_type == "tensor_ndim":
                    sh = analysis.tensor_shapes.get(t_name)
                    if sh is None or len(sh) != int(cond.value):
                        cond_ok = False
                        break
                elif cond.condition_type == "attr_eq":
                    mnode = matched_nodes_map.get(cond.node)
                    if mnode is None or _extract_attr(mnode, cond.attr_name) != cond.value:
                        cond_ok = False
                        break
                elif cond.condition_type == "no_external_consumers":
                    for cons in consumer_map.get(t_name, []):
                        if id(cons) not in sub_ids:
                            cond_ok = False
                            break
                    if not cond_ok:
                        break
            if not cond_ok:
                continue

            # Optional bounded subgraph span extension (collect intermediate DAGs cleanly)
            if rule.subgraph_span:
                span_mode = rule.subgraph_span.get("mode", "closed_backward")
                exit_vars = rule.action.outputs or [o for o in root_actual.output if o]
                exit_set_span = {tensor_bindings.get(v, v) for v in exit_vars}
                span_max = int(rule.subgraph_span.get("max_nodes", 192))

                if span_mode == "between":
                    entry_t = tensor_bindings.get(
                        str(rule.subgraph_span.get("entry", "")),
                        str(rule.subgraph_span.get("entry", "")),
                    )
                    exit_t = tensor_bindings.get(
                        str(rule.subgraph_span.get("exit", "")),
                        str(rule.subgraph_span.get("exit", "")),
                    )
                    if not entry_t or not exit_t:
                        continue
                    fwd_reach: set[str] = set()
                    q_fwd: collections.deque[str] = collections.deque([entry_t])
                    while q_fwd:
                        cur = q_fwd.popleft()
                        if cur in fwd_reach:
                            continue
                        fwd_reach.add(cur)
                        if cur == exit_t:
                            continue
                        for cnode in consumer_map.get(cur, []):
                            for cout in cnode.output:
                                if cout and cout not in fwd_reach:
                                    q_fwd.append(cout)
                    bwd_reach: set[str] = set()
                    q_bwd: collections.deque[str] = collections.deque([exit_t])
                    while q_bwd:
                        cur = q_bwd.popleft()
                        if cur in bwd_reach:
                            continue
                        bwd_reach.add(cur)
                        if cur == entry_t:
                            continue
                        pnode = node_by_output.get(cur)
                        if pnode is not None:
                            for pinp in pnode.input:
                                if pinp and pinp not in bwd_reach:
                                    q_bwd.append(pinp)
                    span_tensors = fwd_reach & bwd_reach
                    span_nodes = [
                        gn
                        for gn in model.graph.node
                        if any(o in span_tensors and o != entry_t for o in gn.output)
                    ]
                    if not span_nodes or len(span_nodes) > span_max:
                        continue
                    if rule.subgraph_span.get("span_only", False):
                        sub_nodes = span_nodes
                        sub_ids = {id(sn) for sn in sub_nodes}
                    else:
                        seen_ids = set(sub_ids)
                        for sn in span_nodes:
                            if id(sn) not in seen_ids:
                                sub_nodes.append(sn)
                                seen_ids.add(id(sn))
                        sub_ids = seen_ids
                    if sub_ids & used_node_ids:
                        continue
                else:
                    stop_vars = rule.subgraph_span.get("stop_tensors", [])
                    stop_set = {tensor_bindings.get(v, v) for v in stop_vars}
                    anchor_ids = rule.subgraph_span.get("anchor_nodes", [root_def.id])
                    anchors = [matched_nodes_map[aid] for aid in anchor_ids if aid in matched_nodes_map]
                    span_nodes, is_closed = SubgraphRewriter.extract_closed_subgraph(
                        anchors=anchors,
                        stop_tensors=stop_set,
                        node_by_output=node_by_output,
                        consumer_map=consumer_map,
                        graph_outputs=graph_outputs,
                        allowed_exit_tensors=exit_set_span,
                        max_nodes=span_max,
                    )
                    if not is_closed:
                        continue
                    seen_ids = set(sub_ids)
                    for sn in span_nodes:
                        if id(sn) not in seen_ids:
                            sub_nodes.append(sn)
                            seen_ids.add(id(sn))
                    sub_ids = seen_ids
                    if sub_ids & used_node_ids:
                        continue

            # Resolve external inputs and outputs (supporting optional inputs via '?')
            internal_outs = {o for n in sub_nodes for o in n.output if o}
            if rule.action.outputs:
                ext_outs = [tensor_bindings.get(v, v) for v in rule.action.outputs]
            else:
                ext_outs = [o for o in matched_nodes_map[root_def.id].output if o]
            opt_set = set(rule.action.optional_inputs)
            if rule.action.inputs:
                ext_inps = []
                for v in rule.action.inputs:
                    is_opt = v.endswith("?") or v in opt_set
                    clean_v = v.rstrip("?")
                    if is_opt and clean_v not in tensor_bindings:
                        continue
                    ext_inps.append(tensor_bindings.get(clean_v, clean_v))
                if rule.action.action_type != "replace_op":
                    for n in sub_nodes:
                        for inp in n.input:
                            if inp and inp not in internal_outs and inp not in ext_inps:
                                ext_inps.append(inp)
            else:
                ext_inps = []
                for n in sub_nodes:
                    for inp in n.input:
                        if inp and inp not in internal_outs and inp not in ext_inps:
                            ext_inps.append(inp)

            # Safety: verify intermediate internal outputs do not escape to external nodes or graph.output
            exit_set = set(ext_outs)
            safe_closure = True
            for n in sub_nodes:
                for out in n.output:
                    if not out or out in exit_set:
                        continue
                    if out in graph_outputs:
                        safe_closure = False
                        break
                    if any(id(c) not in sub_ids for c in consumer_map.get(out, [])):
                        safe_closure = False
                        break
                if not safe_closure:
                    break
            if not safe_closure:
                continue

            # Determine target op_type & domain cleanly respecting 2-tier discipline
            op_name = rule.action.op_type or rule.rule_id
            action_domain = rule.action.domain if rule.action.domain is not None else FUNCTION_DOMAIN
            if rule.action.action_type in ("fuse_to_function", "fuse_macro"):
                from neuron_toolkit.runtime.registry import global_registry

                if action_domain == "custom.pytorch" and not global_registry.is_supported(
                    "custom.pytorch", op_name
                ):
                    action_domain = FUNCTION_DOMAIN

            rep_idx = len(replacement_nodes)
            if rule.action.target_nodes and rule.action.action_type == "replace_op":
                local_tmp_map: dict[str, str] = {}

                def _resolve_target_var(v: str) -> str:
                    clean_v = v.rstrip("?")
                    if clean_v in tensor_bindings:
                        return tensor_bindings[clean_v]
                    if clean_v not in local_tmp_map:
                        local_tmp_map[clean_v] = f"json_{rule.rule_id}_{rep_idx}_{clean_v.lstrip('$')}"
                    return local_tmp_map[clean_v]

                for t_idx, tn in enumerate(rule.action.target_nodes):
                    t_op = str(tn.get("op_type", ""))
                    t_dom = str(tn.get("domain", ""))
                    t_inps = [
                        _resolve_target_var(iv)
                        for iv in tn.get("inputs", [])
                        if not (iv.endswith("?") and iv.rstrip("?") not in tensor_bindings)
                    ]
                    t_outs = [_resolve_target_var(ov) for ov in tn.get("outputs", [])]
                    t_attrs: dict[str, Any] = {}
                    copy_from = tn.get("copy_attributes_from", "")
                    if copy_from and copy_from in matched_nodes_map:
                        for attr in matched_nodes_map[copy_from].attribute:
                            t_attrs[attr.name] = onnx.helper.get_attribute_value(attr)
                    if tn.get("attributes"):
                        t_attrs.update(tn["attributes"])
                    if tn.get("computed_attributes"):
                        t_attrs.update(
                            _resolve_computed_attrs(
                                tn["computed_attributes"], matched_nodes_map, tensor_bindings
                            )
                        )
                    replacement_nodes.append(
                        helper.make_node(
                            t_op,
                            inputs=t_inps,
                            outputs=t_outs,
                            name=f"json_rule_{rule.rule_id}_{rep_idx}_{t_idx}",
                            domain=t_dom,
                            doc_string=rule.description,
                            **t_attrs,
                        )
                    )
            elif self.mode == "function_proto" and action_domain == FUNCTION_DOMAIN and rule.action.action_type in ("fuse_to_function", "fuse_macro"):
                merged_fn_attrs = dict(rule.action.attributes or {})
                if rule.action.computed_attributes:
                    merged_fn_attrs.update(
                        _resolve_computed_attrs(
                            rule.action.computed_attributes, matched_nodes_map, tensor_bindings
                        )
                    )
                rep_node = SubgraphRewriter.lift_subgraph_to_node(
                    model,
                    sub_nodes,
                    ext_outs,
                    base_op_type=op_name,
                    node_name=f"json_rule_{rule.rule_id}_{rep_idx}",
                    mode=self.mode,
                    external_inputs=ext_inps,
                    monomorphize=rule.action.monomorphize,
                    doc_string=rule.description or f"Declarative JSON rule: {rule.rule_id}",
                    attrs=merged_fn_attrs or None,
                )
                replacement_nodes.append(rep_node)
            else:
                node_attrs: dict[str, Any] = {}
                if rule.action.copy_attributes_from:
                    src_n = matched_nodes_map.get(rule.action.copy_attributes_from)
                    if src_n is not None:
                        for attr in src_n.attribute:
                            node_attrs[attr.name] = onnx.helper.get_attribute_value(attr)
                if rule.action.attributes:
                    node_attrs.update(rule.action.attributes)
                if rule.action.computed_attributes:
                    node_attrs.update(
                        _resolve_computed_attrs(
                            rule.action.computed_attributes, matched_nodes_map, tensor_bindings
                        )
                    )
                rep_node = helper.make_node(
                    op_name,
                    inputs=ext_inps,
                    outputs=ext_outs,
                    name=f"json_rule_{rule.rule_id}_{rep_idx}",
                    domain=action_domain,
                    doc_string=rule.description,
                    **node_attrs,
                )
                replacement_nodes.append(rep_node)
            drop_nodes.extend(sub_nodes)
            used_node_ids.update(sub_ids)

        if not replacement_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(
            model, drop_nodes, replacement_nodes
        )
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Backward-Compatible Pass Delegates
    # -------------------------------------------------------------------------
    def apply_reshape_collapsing(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Collapse consecutive Reshape operations."""
        return self.pipeline.shape_pass.apply_reshape_collapsing(model)

    def apply_pad_conv_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Pad into Conv with combined pads."""
        return self.pipeline.shape_pass.apply_pad_conv_fusion(model)

    def apply_redundant_cast_elimination(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Eliminate redundant chained Cast ops."""
        return self.pipeline.shape_pass.apply_redundant_cast_elimination(model)

    def apply_squeeze_unsqueeze_cancellation(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Cancel matching Unsqueeze + Squeeze operations."""
        return self.pipeline.shape_pass.apply_squeeze_unsqueeze_cancellation(model)

    def apply_gemma2_softcapping_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse Gemma-2 style logits soft-capping."""
        return self.pipeline.attn_pass.apply_gemma2_softcapping_fusion(
            model, mode=self.mode
        )

    def apply_deepseek_mla_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Synthesize DeepSeek MLA low-rank KV latent projection."""
        return self.pipeline.attn_pass.apply_deepseek_mla_fusion(
            model, mode=self.mode
        )

    def apply_cast_initializer_folding(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fold Cast nodes converting static initializers."""
        return self.pipeline.shape_pass.apply_cast_initializer_folding(model)

    def apply_cast_conv_weight_folding(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Alias for backward compatibility."""
        return self.pipeline.shape_pass.apply_cast_conv_weight_folding(model)

    def apply_erf_gelu_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse ERF GELU expansion."""
        return self.pipeline.act_pass.apply_erf_gelu_fusion(model, mode=self.mode)

    def apply_tanh_gelu_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Tanh GELU approximation."""
        return self.pipeline.act_pass.apply_tanh_gelu_fusion(model, mode=self.mode)

    def apply_silu_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse SiLU / Swish."""
        return self.pipeline.act_pass.apply_silu_fusion(model, mode=self.mode)

    def apply_hardswish_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse HardSwish."""
        return self.pipeline.act_pass.apply_hardswish_fusion(model, mode=self.mode)

    def apply_relu6_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Relu6."""
        return self.pipeline.act_pass.apply_relu6_fusion(model, mode=self.mode)

    def apply_mish_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Mish."""
        return self.pipeline.act_pass.apply_mish_fusion(model, mode=self.mode)

    def apply_rmsnorm_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse RMSNorm expansions."""
        return self.pipeline.norm_pass.apply_rmsnorm_fusion(model, mode=self.mode)

    def apply_groupnorm_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse GroupNorm expansions."""
        return self.pipeline.norm_pass.apply_groupnorm_fusion(model, mode=self.mode)

    def apply_layernorm_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse LayerNorm expansions."""
        return self.pipeline.norm_pass.apply_layernorm_fusion(model, mode=self.mode)

    def apply_skip_norm_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse SkipNorms."""
        return self.pipeline.norm_pass.apply_skip_norm_fusion(model, mode=self.mode)

    def apply_index_tensor_routing(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse index routing."""
        return self.pipeline.axial_pass.apply_index_tensor_routing(
            model, mode=self.mode
        )

    def apply_identity_elimination(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Prune identity nodes."""
        return self.pipeline.shape_pass.apply_identity_elimination(model)

    def apply_rope_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse RoPE."""
        return self.pipeline.attn_pass.apply_rope_fusion(model, mode=self.mode)

    def apply_gated_unit_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse GatedUnit."""
        return self.pipeline.attn_pass.apply_gated_unit_fusion(model, mode=self.mode)

    def apply_softmax_matmul_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse SoftmaxMatMul."""
        return self.pipeline.attn_pass.apply_softmax_matmul_fusion(
            model, mode=self.mode
        )

    def apply_scaled_dot_product_attention_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse SDPA."""
        return self.pipeline.attn_pass.apply_scaled_dot_product_attention_fusion(
            model, mode=self.mode
        )

    def apply_linear_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Linear."""
        return self.pipeline.math_pass.apply_linear_fusion(model, mode=self.mode)

    def apply_feedforward_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse FeedForward GELU."""
        return self.pipeline.ffn_pass.apply_feedforward_fusion(model, mode=self.mode)

    def apply_feedforward_swiglu_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse FeedForward SwiGLU."""
        return self.pipeline.ffn_pass.apply_feedforward_swiglu_fusion(
            model, mode=self.mode
        )

    def apply_merge_heads_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse MergeHeads."""
        return self.pipeline.attn_pass.apply_merge_heads_fusion(model, mode=self.mode)

    def apply_axial_rearrange_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse AxialRearrange."""
        return self.pipeline.axial_pass.apply_axial_rearrange_fusion(
            model, mode=self.mode
        )

    def apply_unbind_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Unbind."""
        return self.pipeline.axial_pass.apply_unbind_fusion(model, mode=self.mode)

    def apply_split_qkv_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse SplitQKV."""
        return self.pipeline.attn_pass.apply_split_qkv_fusion(model, mode=self.mode)

    def apply_common_subexpression_elimination(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Eliminate duplicate subexpressions."""
        return self.pipeline.shape_pass.apply_common_subexpression_elimination(model)

    def apply_continuous_math_collapse(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Collapse constant math."""
        return self.pipeline.math_pass.apply_continuous_math_collapse(model)

    def apply_dead_code_elimination(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Prune dead code."""
        return self.pipeline.shape_pass.apply_dead_code_elimination(model)

    def apply_multi_field_embedding_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse cascading multi-feature Gather tables and Add tree into MultiFieldEmbedding."""
        return self.pipeline.macro_pass.apply_multi_field_embedding_fusion(
            model, mode=self.mode
        )

    def apply_attention_key_padding_mask_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse key padding mask Cast and Where into AttentionKeyPaddingMask."""
        return self.pipeline.macro_pass.apply_attention_key_padding_mask_fusion(
            model, mode=self.mode
        )

    def apply_sequence_classifier_head_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse Norm -> Linear -> Squeeze/Pool into SequenceClassifierHead."""
        return self.pipeline.macro_pass.apply_sequence_classifier_head_fusion(
            model, mode=self.mode
        )

    def apply_transformer_encoder_layer_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse PyTorch nn.TransformerEncoderLayer subgraphs into TransformerBlock."""
        return self.pipeline.macro_pass.apply_transformer_encoder_layer_fusion(
            model, mode=self.mode
        )
