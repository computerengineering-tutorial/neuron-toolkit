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
from neuron_toolkit.compiler.rewriter import SubgraphRewriter, get_analysis_context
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
            if rule.rule_id in _BUILTIN_IDS:
                continue
            if active_ids is not None and rule.rule_id not in active_ids:
                continue
            if rule.nodes:
                model = self.execute_declarative_rule(model, rule)

        return model

    def execute_declarative_rule(
        self, model: onnx.ModelProto, rule: JSONRule
    ) -> onnx.ModelProto:
        """Compile and execute a declarative ``JSONRule`` via PatternDetector + SubgraphRewriter."""
        if not rule.nodes:
            return model

        from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
            ShapeCanonicalizer,
        )
        from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
            _canonicalize_subgraph_nodes,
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

        def _make_op_pat(np_def: NodePattern) -> Pattern:
            op_alts = [op.strip() for op in np_def.op_type.split("|") if op.strip()]
            if len(op_alts) > 1:
                pat = Pattern.any_of(*(Pattern.op(op) for op in op_alts))
            elif op_alts == ["*"]:
                pat = Pattern.any()
            else:
                pat = Pattern.op(op_alts[0])
            if np_def.attributes:
                pat = pat.where(**np_def.attributes)
            return pat.capture(np_def.id)

        root_pat = _make_op_pat(root_def)
        detector = PatternDetector(model)
        matches = detector.find_all(root_pat)
        if not matches:
            return model

        analysis = get_analysis_context(model)
        node_by_output = analysis.node_by_output
        consumer_map = analysis.consumer_map
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs

        def _node_matches_def(
            actual: onnx.NodeProto, np_def: NodePattern
        ) -> bool:
            op_alts = [op.strip() for op in np_def.op_type.split("|") if op.strip()]
            if op_alts != ["*"] and actual.op_type not in op_alts:
                return False
            if len(actual.input) < len(np_def.inputs):
                return False
            if len(actual.output) < len(np_def.outputs):
                return False
            if np_def.attributes:
                attrs = detector._extract_node_attrs(actual)
                for k, v in np_def.attributes.items():
                    if k not in attrs or attrs[k] != v:
                        return False
            return True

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
                        prod = node_by_output.get(a_inp)
                        if prod is None or not _match_dag_recursive(
                            pat_by_out[p_inp], prod, node_map, tensor_bindings
                        ):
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

        for m in matches:
            root_actual = m.bindings.get(root_def.id)
            if root_actual is None or not isinstance(root_actual, onnx.NodeProto):
                continue
            matched_nodes_map: dict[str, onnx.NodeProto] = {}
            tensor_bindings: dict[str, str] = {}
            if not _match_dag_recursive(root_def, root_actual, matched_nodes_map, tensor_bindings):
                continue
            if len(matched_nodes_map) != len(rule.nodes):
                continue

            sub_nodes = list(matched_nodes_map.values())
            sub_ids = {id(n) for n in sub_nodes}
            if sub_ids & used_node_ids:
                continue

            # Evaluate RuleConditions
            cond_ok = True
            for cond in rule.conditions:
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
                elif cond.condition_type == "no_external_consumers":
                    for cons in consumer_map.get(t_name, []):
                        if id(cons) not in sub_ids:
                            cond_ok = False
                            break
                    if not cond_ok:
                        break
            if not cond_ok:
                continue

            # Resolve external inputs and outputs
            internal_outs = {o for n in sub_nodes for o in n.output if o}
            if rule.action.outputs:
                ext_outs = [tensor_bindings.get(v, v) for v in rule.action.outputs]
            else:
                ext_outs = [o for o in matched_nodes_map[root_def.id].output if o]

            if rule.action.inputs:
                ext_inps = [tensor_bindings.get(v, v) for v in rule.action.inputs]
                # Ensure every external input referenced inside sub_nodes is included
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
            action_domain = rule.action.domain or FUNCTION_DOMAIN
            if rule.action.action_type in ("fuse_to_function", "fuse_macro"):
                from neuron_toolkit.runtime.registry import global_registry

                if action_domain == "custom.pytorch" and not global_registry.is_supported(
                    "custom.pytorch", op_name
                ):
                    action_domain = FUNCTION_DOMAIN

            if self.mode == "function_proto" and action_domain == FUNCTION_DOMAIN:
                canon_nodes, f_in, f_out = _canonicalize_subgraph_nodes(
                    sub_nodes, ext_inps, ext_outs
                )
                resolved_fn = ensure_specialized_function_proto(
                    model,
                    domain=FUNCTION_DOMAIN,
                    fname=op_name,
                    formal_inputs=f_in,
                    formal_outputs=f_out,
                    body_nodes=canon_nodes,
                    doc_string=rule.description or f"Declarative JSON rule: {rule.rule_id}",
                )
                op_name = resolved_fn.name

            rep_node = helper.make_node(
                op_name,
                inputs=ext_inps,
                outputs=ext_outs,
                name=f"json_rule_{rule.rule_id}_{len(replacement_nodes)}",
                domain=action_domain,
                doc_string=rule.description,
                **(rule.action.attributes or {}),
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

    def _attach_gelu_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.act_pass._attach_gelu_function_def(model)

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

    def _attach_rmsnorm_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.norm_pass._attach_rmsnorm_function_def(model)

    def apply_groupnorm_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse GroupNorm expansions."""
        return self.pipeline.norm_pass.apply_groupnorm_fusion(model, mode=self.mode)

    def _attach_groupnorm_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.norm_pass._attach_groupnorm_function_def(model)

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

    def _attach_tensor_route_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.axial_pass._attach_tensor_route_function_def(model)

    def apply_identity_elimination(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Prune identity nodes."""
        return self.pipeline.shape_pass.apply_identity_elimination(model)

    def apply_rope_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse RoPE."""
        return self.pipeline.attn_pass.apply_rope_fusion(model, mode=self.mode)

    def _attach_rope_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.attn_pass._attach_rope_function_def(model)

    def apply_gated_unit_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse GatedUnit."""
        return self.pipeline.attn_pass.apply_gated_unit_fusion(model, mode=self.mode)

    def _attach_gated_unit_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.attn_pass._attach_gated_unit_function_def(model)

    def apply_softmax_matmul_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse SoftmaxMatMul."""
        return self.pipeline.attn_pass.apply_softmax_matmul_fusion(
            model, mode=self.mode
        )

    def _attach_softmax_matmul_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.attn_pass._attach_softmax_matmul_function_def(model)

    def apply_scaled_dot_product_attention_fusion(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Fuse SDPA."""
        return self.pipeline.attn_pass.apply_scaled_dot_product_attention_fusion(
            model, mode=self.mode
        )

    def _attach_sdpa_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.attn_pass._attach_sdpa_function_def(model)

    def apply_linear_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Linear."""
        return self.pipeline.math_pass.apply_linear_fusion(model, mode=self.mode)

    def _attach_linear_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.math_pass._attach_linear_function_def(model)

    def apply_feedforward_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse FeedForward GELU."""
        return self.pipeline.ffn_pass.apply_feedforward_fusion(model, mode=self.mode)

    def _attach_feedforward_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.ffn_pass._attach_feedforward_function_def(model)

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

    def _attach_merge_heads_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.attn_pass._attach_merge_heads_function_def(model)

    def apply_axial_rearrange_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse AxialRearrange."""
        return self.pipeline.axial_pass.apply_axial_rearrange_fusion(
            model, mode=self.mode
        )

    def _attach_axial_rearrange_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.axial_pass._attach_axial_rearrange_function_def(model)

    def apply_unbind_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Unbind."""
        return self.pipeline.axial_pass.apply_unbind_fusion(model, mode=self.mode)

    def _attach_unbind_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.axial_pass._attach_unbind_function_def(model)

    def apply_split_qkv_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse SplitQKV."""
        return self.pipeline.attn_pass.apply_split_qkv_fusion(model, mode=self.mode)

    def _attach_split_qkv_function_def(self, model: onnx.ModelProto) -> None:
        self.pipeline.attn_pass._attach_split_qkv_function_def(model)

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
