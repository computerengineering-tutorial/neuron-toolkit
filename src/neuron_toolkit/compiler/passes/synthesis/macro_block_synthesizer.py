"""Declarative JSON-Driven Macro Architecture Block Synthesis Passes.

Unifies core MLP/Embedding/Classifier/Quantized macro synthesis with cohesive
Transformer/Attention and Vision/Audio/SSM mixins, delegating canonical
``FunctionProto`` lifting and topological replacement to ``SubgraphRewriter``.
"""

from __future__ import annotations

import collections
import copy
import json
import logging
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext, CompilerPass
from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
    ShapeCanonicalizer,
)
from neuron_toolkit.compiler.passes.synthesis.transformer_macro_synthesizer import (
    _TransformerMacroMixin,
)
from neuron_toolkit.compiler.passes.synthesis.vision_audio_synthesizer import (
    _VisionAudioMacroMixin,
)
from neuron_toolkit.compiler.rewriter import (
    SubgraphRewriter,
    canonicalize_subgraph_nodes as _canonicalize_subgraph_nodes,
)
from neuron_toolkit.pattern.detector import PatternDetector
from neuron_toolkit.pattern.dsl import Pattern
from neuron_toolkit.rules.schema import JSONRule

log = logging.getLogger(__name__)


def _replace_nodes_topologically(
    graph_or_model: onnx.GraphProto | onnx.ModelProto,
    nodes_to_drop: set[str | int],
    new_nodes: list[onnx.NodeProto],
) -> None:
    """Backward-compatible helper dropping nodes by name, output, or ``id(node)``."""
    from neuron_toolkit.compiler.base import ensure_model_latest_opset
    from neuron_toolkit.runtime.runner import _toposort_nodes

    if isinstance(graph_or_model, onnx.ModelProto):
        model = graph_or_model
        graph = model.graph
    else:
        model = None
        graph = graph_or_model

    clean_names = {x for x in nodes_to_drop if isinstance(x, str) and x}
    drop_ids = {x for x in nodes_to_drop if isinstance(x, int)}
    new_node_map = {out: n for n in new_nodes for out in n.output if out}
    new_graph_nodes: list[onnx.NodeProto] = []
    # Materialize list(graph.node) once so C++ protobuf wrapper ids stay distinct
    for n in list(graph.node):
        is_dropped = (
            (id(n) in drop_ids)
            or (bool(n.name) and n.name in clean_names)
            or any(out in clean_names for out in n.output)
        )
        if is_dropped:
            for out in n.output:
                if out in new_node_map:
                    new_node = new_node_map.pop(out)
                    new_graph_nodes.append(new_node)
                    for other_out in new_node.output:
                        new_node_map.pop(other_out, None)
                    break
        else:
            new_graph_nodes.append(n)
    if new_node_map:
        new_graph_nodes.extend(new_node_map.values())
    sorted_nodes = _toposort_nodes(new_graph_nodes)
    del graph.node[:]
    graph.node.extend(sorted_nodes)
    if model is not None:
        ensure_model_latest_opset(model)


class MacroBlockSynthesizer(CompilerPass, _TransformerMacroMixin, _VisionAudioMacroMixin):
    """Synthesizes high-level macro architectural blocks using declarative JSON rules and pattern matching."""

    _cached_rules: dict[str, JSONRule] = {}

    def __init__(self) -> None:
        self._defer_dce: bool = False
        self._dce_dirty: bool = False

    @property
    def name(self) -> str:
        return "macro_block_synthesizer"

    def _finalize_dce(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Defer DCE until end of batched run(), or prune immediately on standalone calls."""
        if self._defer_dce:
            self._dce_dirty = True
            return model
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    @classmethod
    def load_rule(cls, rule_id: str) -> JSONRule:
        """Load a declarative JSON rule from definitions."""
        if rule_id in cls._cached_rules:
            return cls._cached_rules[rule_id]
        definitions_dir = Path(__file__).resolve().parents[3] / "rules" / "definitions"
        rule_path = definitions_dir / f"{rule_id}.json"
        if not rule_path.exists():
            msg = f"Rule definition file not found: {rule_path}"
            raise FileNotFoundError(msg)
        with open(rule_path, encoding="utf-8") as f:
            rule = JSONRule.from_dict(json.load(f))
        cls._cached_rules[rule_id] = rule
        return rule

    def run(
        self,
        model: onnx.ModelProto,
        mode: str = "function_proto",
        context: CompilerContext | None = None,
    ) -> onnx.ModelProto:
        """Run macro block synthesis passes in safe hierarchical macro-to-micro order."""
        self._defer_dce = True
        self._dce_dirty = False
        collapse_parametric = bool(
            context.options.get("collapse_parametric_functions", True)
            if context is not None
            else True
        )
        try:
            from neuron_toolkit.rules.engine import run_declarative_json_rules

            model = self.apply_dynamic_quant_linear_fusion(model, mode=mode)
            model = run_declarative_json_rules(
                model, phase="synthesis", mode=mode, context=context
            )
            model = self.apply_transformer_encoder_layer_fusion(model, mode=mode)
            model = self.apply_parallel_transformer_block_fusion(model, mode=mode)
            model = self.apply_shifted_window_attention_fusion(model, mode=mode)
            model = self.apply_moe_fusion(model, mode=mode)
            model = self.apply_mamba_ssm_fusion(model, mode=mode)
            model = self.apply_differential_attention_fusion(model, mode=mode)
            model = self.apply_deepseek_mla_macro_fusion(model, mode=mode)
            model = self.apply_preactivation_resnet_fusion(
                model, mode=mode, parametric=collapse_parametric
            )
            model = self.apply_vit_patch_embedding_fusion(model, mode=mode)
            model = self.apply_mha_composite_fusion(model, mode=mode)
            model = self.apply_grouped_query_attention_fusion(model, mode=mode)
            model = self.apply_multi_field_embedding_fusion(model, mode=mode)
            model = self.apply_attention_key_padding_mask_fusion(model, mode=mode)
            model = self.apply_sequence_classifier_head_fusion(model, mode=mode)
            model = self.apply_multi_task_audio_head_fusion(model, mode=mode)
            model = self.apply_spatial_gating_unit_fusion(model, mode=mode)
            model = self.apply_highway_block_fusion(model, mode=mode)
            model = self.apply_squeeze_excitation_fusion(model, mode=mode)
            model = self.apply_audio_logmel_compressor_fusion(model, mode=mode)
            model = self.apply_deep_mlp_norm_act_fusion(model, mode=mode)
            if self._dce_dirty:
                model = ShapeCanonicalizer().apply_dead_code_elimination(model)
        finally:
            self._defer_dce = False
            self._dce_dirty = False
        return model

    # -------------------------------------------------------------------------
    # 1. DeepMLP_Norm_Act Fusion: LayerNorm / RMSNorm -> Linear -> Activation
    # -------------------------------------------------------------------------
    def apply_deep_mlp_norm_act_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Norm -> Linear -> Activation into DeepMLP_Norm_Act."""
        rule = self.load_rule("deep_mlp_norm_act_fusion")
        _, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(model.graph)

        norm_pat = Pattern.any_of(
            Pattern.op("RMSNorm"),
            Pattern.op("RMSNormalization"),
            Pattern.op("LayerNormalization"),
            Pattern.op("SimplifiedLayerNormalization"),
        ).capture("norm")
        lin_pat = Pattern.any_of(
            Pattern.op("Linear", norm_pat),
            Pattern.op("Gemm", norm_pat),
            Pattern.op("MatMul", norm_pat),
        ).capture("linear")
        act_pat = Pattern.any_of(
            Pattern.op("Gelu", lin_pat),
            Pattern.op("FastGelu", lin_pat),
            Pattern.op("Relu", lin_pat),
            Pattern.op("SiLU", lin_pat),
            Pattern.op("Swish", lin_pat),
            Pattern.op("ScaledSiLU", lin_pat),
            Pattern.op("Mish", lin_pat),
            Pattern.op("HardSwish", lin_pat),
        ).capture("act")

        matches = PatternDetector(model, infer_shapes=False).find_all(act_pat)
        if not matches:
            return model

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for match in matches:
            act_node = match.bindings.get("act")
            lin_node = match.bindings.get("linear")
            norm_node = match.bindings.get("norm")
            if not act_node or not lin_node or not norm_node:
                continue
            if id(lin_node) in nodes_to_drop or id(act_node) in nodes_to_drop:
                continue
            if len(consumer_map.get(lin_node.output[0], [])) > 1 or lin_node.output[0] in graph_outputs:
                continue
            if any(c.op_type in ("Linear", "MatMul", "Gemm") for c in consumer_map.get(act_node.output[0], [])):
                continue

            nodes_to_drop.update({id(act_node), id(lin_node)})
            if len(consumer_map.get(norm_node.output[0], [])) <= 1 and norm_node.output[0] not in graph_outputs:
                nodes_to_drop.add(id(norm_node))
                has_norm = 1
                sub_nodes = [norm_node, lin_node, act_node]
            else:
                has_norm = 0
                sub_nodes = [lin_node, act_node]

            new_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [act_node.output[0]],
                base_op_type=rule.action.op_type,
                node_name=f"{act_node.name or 'act'}_fused_{rule.rule_id}_{len(new_nodes)}",
                mode=mode,
                monomorphize=True,
                variant_hint=act_node.op_type,
                doc_string=f"Specialized DeepMLP Norm Act block: {rule.description}",
                node_doc_string=rule.description,
                attrs={"activation": act_node.op_type, "has_norm": has_norm},
            )
            new_nodes.append(new_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("DeepMLP Norm Act Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # 2. Spatial Gating Unit (SGU) Fusion
    # -------------------------------------------------------------------------
    def apply_spatial_gating_unit_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Norm -> Linear -> Mul into SpatialGatingUnit."""
        rule = self.load_rule("spatial_gating_unit_fusion")

        norm_pat = Pattern.any_of(
            Pattern.op("RMSNorm"),
            Pattern.op("RMSNormalization"),
            Pattern.op("LayerNormalization"),
        ).capture("norm")
        proj_pat = Pattern.any_of(
            Pattern.op("Linear", norm_pat),
            Pattern.op("MatMul", norm_pat),
            Pattern.op("Gemm", norm_pat),
        ).capture("proj")
        mul_pat = Pattern.op("Mul", proj_pat, Pattern.any()).capture("mul")

        matches = PatternDetector(model, infer_shapes=False).find_all(mul_pat)
        if not matches:
            return model

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        sgu_meta: list[tuple[str, bool, bool]] = []

        for match in matches:
            mul_node = match.bindings.get("mul")
            proj_node = match.bindings.get("proj")
            norm_node = match.bindings.get("norm")
            if not mul_node or not proj_node or not norm_node:
                continue
            if id(mul_node) in nodes_to_drop or id(proj_node) in nodes_to_drop:
                continue

            branch_a = mul_node.input[1] if mul_node.input[0] == proj_node.output[0] else mul_node.input[0]
            nodes_to_drop.update({id(mul_node), id(proj_node), id(norm_node)})

            sgu_in = [branch_a, norm_node.input[0]]
            has_gamma = len(norm_node.input) > 1 and bool(norm_node.input[1])
            if has_gamma:
                sgu_in.append(norm_node.input[1])
            has_bias = len(proj_node.input) > 2 and bool(proj_node.input[2])
            sgu_in.extend(proj_node.input[1:])

            new_nodes.append(
                helper.make_node(
                    rule.action.op_type,
                    inputs=sgu_in,
                    outputs=[mul_node.output[0]],
                    name=f"{mul_node.name}_fused_{rule.rule_id}",
                    domain=FUNCTION_DOMAIN,
                    doc_string=rule.description,
                )
            )
            sgu_meta.append((norm_node.op_type, has_gamma, has_bias))

        if not new_nodes:
            return model

        if mode == "function_proto":
            for sgu_node, (norm_op, has_gamma, has_bias) in zip(new_nodes, sgu_meta):
                f_in = ["v", "u"] + (["gamma"] if has_gamma else []) + ["w"] + (["b"] if has_bias else [])
                norm_kind = "LayerNormalization" if "LayerNormalization" in norm_op else "RMSNormalization"
                norm_inputs = ["u", "gamma"] if has_gamma else ["u"]
                sgu_body: list[onnx.NodeProto] = [
                    helper.make_node(norm_kind, norm_inputs, ["u_norm"], axis=-1, epsilon=1e-12),
                ]
                if has_bias:
                    sgu_body.append(helper.make_node("MatMul", ["u_norm", "w"], ["mm"]))
                    sgu_body.append(helper.make_node("Add", ["mm", "b"], ["proj"]))
                else:
                    sgu_body.append(helper.make_node("MatMul", ["u_norm", "w"], ["proj"]))
                sgu_body.append(helper.make_node("Mul", ["v", "proj"], ["y"]))
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname=rule.action.op_type,
                    formal_inputs=f_in,
                    formal_outputs=["y"],
                    body_nodes=sgu_body,
                    doc_string="Canonical ONNX Spatial Gating Unit",
                )
                sgu_node.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("SpatialGatingUnit Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # 3. Highway Block Fusion
    # -------------------------------------------------------------------------
    def apply_highway_block_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Highway transformation branch and carry gate into HighwayBlock."""
        rule = self.load_rule("highway_block_fusion")
        graph = model.graph

        x = Pattern.any().capture("x")
        lin_h = Pattern.any_of(
            Pattern.op("Linear", x), Pattern.op("Gemm", x), Pattern.op("MatMul", x)
        ).capture("lin_h")
        act_h = Pattern.any_of(
            Pattern.op("Relu", lin_h), Pattern.op("Gelu", lin_h), Pattern.op("Tanh", lin_h)
        ).capture("act_h")
        lin_t = Pattern.any_of(
            Pattern.op("Linear", x), Pattern.op("Gemm", x), Pattern.op("MatMul", x)
        ).capture("lin_t")
        sig_t = Pattern.op("Sigmoid", lin_t).capture("sig_t")
        mul_h = (act_h * sig_t).capture("mul_h")
        mul_x = (x * (Pattern.const(1.0) - sig_t)).capture("mul_x")
        add_out = (mul_h + mul_x).capture("add_out")

        matches = PatternDetector(model, infer_shapes=False).find_all(add_out)
        if not matches:
            node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
            nodes_to_drop: set[int] = set()
            new_nodes: list[onnx.NodeProto] = []
            for n in graph.node:
                if n.op_type != "Add" or len(n.input) != 2:
                    continue
                m1, m2 = node_by_output.get(n.input[0]), node_by_output.get(n.input[1])
                if not m1 or not m2:
                    continue
                gated_cand = m1 if m1.op_type.startswith("GatedUnit") else (m2 if m2.op_type.startswith("GatedUnit") else None)
                carry_mul = m2 if gated_cand is m1 else (m1 if gated_cand is m2 else None)
                if not (gated_cand and carry_mul and carry_mul.op_type == "Mul"):
                    continue
                p0, p1 = node_by_output.get(carry_mul.input[0]), node_by_output.get(carry_mul.input[1])
                sub_cand = p0 if (p0 and p0.op_type == "Sub") else (p1 if (p1 and p1.op_type == "Sub") else None)
                x_tensor = carry_mul.input[1] if sub_cand is p0 else carry_mul.input[0]
                if not sub_cand:
                    continue
                sig_node = node_by_output.get(sub_cand.input[1]) or node_by_output.get(sub_cand.input[0])
                if sig_node and sig_node.op_type == "Sigmoid" and sig_node.input and sig_node.input[0] == gated_cand.input[1]:
                    nodes_to_drop.update({id(n), id(gated_cand), id(carry_mul), id(sub_cand), id(sig_node)})
                    new_nodes.append(
                        helper.make_node(
                            "HighwayBlock",
                            inputs=[gated_cand.input[0], sig_node.input[0], x_tensor],
                            outputs=[n.output[0]],
                            name=f"{n.name}_fused_highway",
                            domain=FUNCTION_DOMAIN,
                            activation="Sigmoid",
                        )
                    )
            if not new_nodes:
                return model
            if mode == "function_proto":
                one_t = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="one")
                hw_carry_body = [
                    helper.make_node("Constant", [], ["one"], value=one_t),
                    helper.make_node("Sigmoid", ["gate_in"], ["t"]),
                    helper.make_node("Sub", ["one", "t"], ["inv_t"]),
                    helper.make_node("Mul", ["h", "t"], ["ht"]),
                    helper.make_node("Mul", ["x", "inv_t"], ["xt"]),
                    helper.make_node("Add", ["ht", "xt"], ["y"]),
                ]
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="HighwayBlock",
                    formal_inputs=["h", "gate_in", "x"],
                    formal_outputs=["y"],
                    body_nodes=hw_carry_body,
                    doc_string="Canonical ONNX Highway Carry Block",
                )
                for hn in new_nodes:
                    hn.op_type = fn.name
            model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
            log.info("HighwayBlock Fusion: Fused %d instances", len(new_nodes))
            return self._finalize_dce(model)

        nodes_to_drop = set()
        new_nodes = []
        hw_meta: list[tuple[str, bool]] = []

        for match in matches:
            add_node = match.bindings.get("add_out")
            act_node = match.bindings.get("act_h")
            sig_node = match.bindings.get("sig_t")
            lin_h_node = match.bindings.get("lin_h")
            lin_t_node = match.bindings.get("lin_t")
            mul_h_node = match.bindings.get("mul_h")
            mul_x_node = match.bindings.get("mul_x")
            x_node = match.bindings.get("x")
            if not add_node or not act_node or not sig_node:
                continue

            for n_m in (act_node, sig_node, lin_h_node, lin_t_node, mul_h_node, mul_x_node, add_node):
                if n_m is not None:
                    nodes_to_drop.add(id(n_m))

            hw_inputs = [x_node.output[0] if hasattr(x_node, "output") else str(x_node)]
            has_b_h = bool(lin_h_node and len(lin_h_node.input) > 2 and lin_h_node.input[2])
            has_b_t = bool(lin_t_node and len(lin_t_node.input) > 2 and lin_t_node.input[2])
            has_both_b = has_b_h and has_b_t
            if has_both_b and lin_h_node and lin_t_node:
                hw_inputs.extend([lin_h_node.input[1], lin_h_node.input[2], lin_t_node.input[1], lin_t_node.input[2]])
            else:
                if lin_h_node and len(lin_h_node.input) > 1:
                    hw_inputs.append(lin_h_node.input[1])
                if lin_t_node and len(lin_t_node.input) > 1:
                    hw_inputs.append(lin_t_node.input[1])

            new_nodes.append(
                helper.make_node(
                    rule.action.op_type,
                    inputs=hw_inputs,
                    outputs=[add_node.output[0]],
                    name=f"{add_node.name}_fused_{rule.rule_id}",
                    domain=FUNCTION_DOMAIN,
                    activation=act_node.op_type,
                    doc_string=rule.description,
                )
            )
            hw_meta.append((act_node.op_type, has_both_b))

        if not new_nodes:
            return model

        if mode == "function_proto":
            for hw_node, (act_op, has_b) in zip(new_nodes, hw_meta):
                f_in = ["x", "wh", "bh", "wt", "bt"] if has_b else ["x", "wh", "wt"]
                one_t = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="one")
                hw_body: list[onnx.NodeProto] = [
                    helper.make_node("Constant", [], ["one"], value=one_t),
                ]
                if has_b:
                    hw_body.extend([
                        helper.make_node("MatMul", ["x", "wh"], ["h_mm"]),
                        helper.make_node("Add", ["h_mm", "bh"], ["h_raw"]),
                        helper.make_node("MatMul", ["x", "wt"], ["t_mm"]),
                        helper.make_node("Add", ["t_mm", "bt"], ["t_raw"]),
                    ])
                else:
                    hw_body.extend([
                        helper.make_node("MatMul", ["x", "wh"], ["h_raw"]),
                        helper.make_node("MatMul", ["x", "wt"], ["t_raw"]),
                    ])
                act_op_norm = "Gelu" if act_op.lower() == "gelu" else ("Tanh" if act_op.lower() == "tanh" else "Relu")
                hw_body.extend([
                    helper.make_node(act_op_norm, ["h_raw"], ["h"]),
                    helper.make_node("Sigmoid", ["t_raw"], ["t"]),
                    helper.make_node("Sub", ["one", "t"], ["inv_t"]),
                    helper.make_node("Mul", ["h", "t"], ["ht"]),
                    helper.make_node("Mul", ["x", "inv_t"], ["xt"]),
                    helper.make_node("Add", ["ht", "xt"], ["y"]),
                ])
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname=rule.action.op_type,
                    formal_inputs=f_in,
                    formal_outputs=["y"],
                    body_nodes=hw_body,
                    doc_string=f"Canonical ONNX HighwayBlock ({act_op})",
                )
                hw_node.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("HighwayBlock Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # 4. Multi-Field Embedding Table Cascade Fusion
    # -------------------------------------------------------------------------
    def apply_multi_field_embedding_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse cascading multi-feature Gather tables and Add tree into MultiFieldEmbedding."""
        rule = self.load_rule("multi_field_embedding_fusion")
        graph = model.graph
        node_by_out, consumer_map, init_map, _ = SubgraphRewriter.build_graph_maps(graph)

        feature_slice_map: dict[str, list[onnx.NodeProto]] = collections.defaultdict(list)
        for n in graph.node:
            if n.op_type == "Gather" and len(n.input) >= 2:
                feature_slice_map[n.input[0]].append(n)

        candidate_features = [f for f, gs in feature_slice_map.items() if len(gs) >= 2]
        if not candidate_features:
            return model

        for feat_name in candidate_features:
            slice_gathers = feature_slice_map[feat_name]
            slice_outs = {gn.output[0] for gn in slice_gathers if gn.output}
            weight_gathers = [
                gn for gn in graph.node
                if gn.op_type == "Gather" and len(gn.input) >= 2 and gn.input[1] in slice_outs
            ]
            if len(weight_gathers) < 2:
                continue

            weight_gather_outs = {wn.output[0] for wn in weight_gathers if wn.output}
            cascade_adds: list[onnx.NodeProto] = []
            active_terms = set(weight_gather_outs)
            progress = True
            used_adds: set[int] = set()
            while progress and len(active_terms) > 1:
                progress = False
                for n in graph.node:
                    if id(n) not in used_adds and n.op_type == "Add" and len(n.input) >= 2:
                        in0, in1 = n.input[0], n.input[1]
                        if in0 in active_terms and in1 in active_terms:
                            cascade_adds.append(n)
                            used_adds.add(id(n))
                            active_terms.discard(in0)
                            active_terms.discard(in1)
                            active_terms.add(n.output[0])
                            progress = True
                            break

            if len(active_terms) != 1 or len(cascade_adds) < len(weight_gather_outs) - 1:
                continue

            accum_t = next(iter(active_terms))
            for n in consumer_map.get(accum_t, []):
                if n.op_type == "Add" and len(n.input) >= 2:
                    other_inp = n.input[0] if n.input[1] == accum_t else n.input[1]
                    other_prod = node_by_out.get(other_inp)
                    if other_inp in init_map or (
                        other_prod and other_prod.op_type in ("Constant", "Gather", "Unsqueeze", "Reshape")
                    ):
                        cascade_adds.append(n)
                        accum_t = n.output[0]
                        break

            slice_consts = [
                c_n
                for gn in slice_gathers
                if (c_n := node_by_out.get(gn.input[1])) is not None and c_n.op_type == "Constant"
            ]
            sub_nodes = slice_consts + slice_gathers + weight_gathers + cascade_adds
            sub_node_ids = {id(n) for n in sub_nodes}
            ext_outs = [accum_t]
            nodes_to_drop = {
                id(n)
                for n in sub_nodes
                if any(out in ext_outs for out in n.output)
                or all(id(user) in sub_node_ids for out in n.output for user in consumer_map.get(out, []))
            }

            emb_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                ext_outs,
                base_op_type=rule.action.op_type,
                node_name=f"fused_multi_field_embedding_{len(weight_gathers)}",
                mode=mode,
                monomorphize=True,
                doc_string="Formal Multi-Field Categorical Feature Embedding Composite",
                node_doc_string=rule.description,
            )
            model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, [emb_node])
            log.info("MultiFieldEmbedding Fusion: Fused %d embedding tables", len(weight_gathers))
            return self.apply_multi_field_embedding_fusion(self._finalize_dce(model), mode=mode)

        return model

    # -------------------------------------------------------------------------
    # 5. Sequence Classifier Head Fusion
    # -------------------------------------------------------------------------
    def apply_sequence_classifier_head_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Norm -> Linear (MatMul+Add) -> Squeeze/Pool into SequenceClassifierHead."""
        rule = self.load_rule("sequence_classifier_head_fusion")
        graph = model.graph
        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        terminal_nodes = [
            n
            for n in graph.node
            if any(out in graph_outputs for out in n.output)
            and n.op_type in ("Squeeze", "ReduceMean", "Linear", "Add")
        ]
        if not terminal_nodes:
            return model

        new_head_nodes: list[onnx.NodeProto] = []
        all_nodes_to_drop: set[int] = set()

        for term_node in terminal_nodes:
            prev_nodes: list[onnx.NodeProto] = []
            curr: onnx.NodeProto | None = term_node
            if curr.op_type in ("Squeeze", "ReduceMean"):
                lin_prod = node_by_output.get(curr.input[0])
                if not lin_prod:
                    continue
                prev_nodes.append(curr)
                if len(curr.input) > 1 and (c_n := node_by_output.get(curr.input[1])) is not None and c_n.op_type == "Constant":
                    prev_nodes.append(c_n)
                curr = lin_prod

            norm_node: onnx.NodeProto | None = None
            if curr.op_type == "Linear":
                prev_nodes.append(curr)
                norm_cand = node_by_output.get(curr.input[0])
                if norm_cand and norm_cand.op_type == "ReduceMean":
                    prev_nodes.append(norm_cand)
                    norm_cand = node_by_output.get(norm_cand.input[0])
                if norm_cand and "Norm" in norm_cand.op_type:
                    norm_node = norm_cand
                    prev_nodes.append(norm_node)
            elif curr.op_type == "Add":
                prev_nodes.append(curr)
                mm_cand = next(
                    (node_by_output.get(inp) for inp in curr.input if (p := node_by_output.get(inp)) and p.op_type == "MatMul"),
                    None,
                )
                if mm_cand:
                    prev_nodes.append(mm_cand)
                    norm_cand = node_by_output.get(mm_cand.input[0])
                    if norm_cand and norm_cand.op_type == "ReduceMean":
                        prev_nodes.append(norm_cand)
                        norm_cand = node_by_output.get(norm_cand.input[0])
                    if norm_cand and "Norm" in norm_cand.op_type:
                        norm_node = norm_cand
                        prev_nodes.append(norm_node)

            if not norm_node:
                continue

            sub_ids = {id(n) for n in prev_nodes}
            ext_outs = [term_node.output[0]]
            all_nodes_to_drop.update(
                id(n)
                for n in prev_nodes
                if any(out in ext_outs for out in n.output)
                or all(id(user) in sub_ids for out in n.output for user in consumer_map.get(out, []))
            )
            head_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                prev_nodes,
                ext_outs,
                base_op_type=rule.action.op_type,
                node_name=f"fused_sequence_classifier_head_{len(new_head_nodes)}",
                mode=mode,
                monomorphize=True,
                doc_string="Formal Sequence Classification Head",
                node_doc_string=rule.description,
            )
            new_head_nodes.append(head_node)

        if not new_head_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, all_nodes_to_drop, new_head_nodes)
        log.info("SequenceClassifierHead Fusion: Fused %d head(s)", len(new_head_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # 6. DynamicQuantLinear Fusion
    # -------------------------------------------------------------------------
    def apply_dynamic_quant_linear_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse DynamicQuantizeLinear -> DequantizeLinear -> MatMul [-> Add] into DynamicQuantLinear."""
        graph = model.graph
        _, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        dql_records: list[tuple[list[onnx.NodeProto], list[str], str, bool]] = []

        for dql in graph.node:
            if dql.op_type != "DynamicQuantizeLinear" or not dql.output:
                continue
            q_out = dql.output[0]
            dq_act = next(
                (c for c in consumer_map.get(q_out, []) if c.op_type == "DequantizeLinear" and c.output),
                None,
            )
            if not dq_act:
                continue
            act_dq_out = dq_act.output[0]
            mm_cands = [
                c
                for c in consumer_map.get(act_dq_out, [])
                if c.op_type in ("MatMul", "Linear") and len(c.input) >= 2 and c.input[0] == act_dq_out
            ]
            if not mm_cands:
                continue

            fused_mm_count = 0
            for mm_node in mm_cands:
                mm_out, w_input = mm_node.output[0], mm_node.input[1]
                if mm_node.op_type == "Linear":
                    b_input = mm_node.input[2] if len(mm_node.input) >= 3 and mm_node.input[2] else None
                    add_node = None
                    final_out = mm_out
                    mm_body = helper.make_node("MatMul", [mm_node.input[0], w_input], [f"{mm_out}__mm" if b_input else mm_out])
                    sub_core = [mm_body] + (
                        [helper.make_node("Add", [f"{mm_out}__mm", b_input], [mm_out])] if b_input else []
                    )
                else:
                    consumers_mm = consumer_map.get(mm_out, [])
                    add_node = (
                        consumers_mm[0]
                        if len(consumers_mm) == 1 and consumers_mm[0].op_type == "Add"
                        else None
                    )
                    final_out = add_node.output[0] if add_node else mm_out
                    b_input = (
                        (add_node.input[1] if add_node.input[0] == mm_out else add_node.input[0])
                        if add_node
                        else None
                    )
                    sub_core = [mm_node] + ([add_node] if add_node else [])
                inputs = [dql.input[0], w_input] + ([b_input] if b_input else [])
                sub_nodes = [dql, dq_act] + sub_core
                dql_records.append((sub_nodes, inputs, final_out, b_input is not None))
                nodes_to_drop.add(id(mm_node))
                if add_node:
                    nodes_to_drop.add(id(add_node))
                fused_mm_count += 1

            if len(consumer_map.get(act_dq_out, [])) == fused_mm_count and act_dq_out not in graph_outputs:
                nodes_to_drop.add(id(dq_act))
            if all(id(u) in nodes_to_drop for u in consumer_map.get(q_out, [])) and q_out not in graph_outputs:
                nodes_to_drop.add(id(dql))

        if not dql_records:
            return model

        # Ensure uniform arity across mixed biased & unbiased instances in the same model
        has_any_bias = any(has_b for _, _, _, has_b in dql_records)
        has_any_unbiased = any(not has_b for _, _, _, has_b in dql_records)
        zero_bias_name = "neuron_dql_zero_bias"
        if has_any_bias and has_any_unbiased:
            if not any(i.name == zero_bias_name for i in graph.initializer):
                graph.initializer.append(
                    numpy_helper.from_array(np.array([0.0], dtype=np.float32), name=zero_bias_name)
                )

        new_nodes: list[onnx.NodeProto] = []
        for idx, (sub_nodes, inputs, final_out, has_b) in enumerate(dql_records):
            if has_any_bias and not has_b:
                mm_node = sub_nodes[-1]
                pre_zero = f"{mm_node.output[0]}__pre_zero"
                mm_copy = copy.deepcopy(mm_node)
                mm_copy.output[0] = pre_zero
                pad_add = helper.make_node("Add", [pre_zero, zero_bias_name], [final_out])
                sub_nodes_body = sub_nodes[:-1] + [mm_copy, pad_add]
                eff_inputs = inputs + [zero_bias_name]
            else:
                sub_nodes_body = sub_nodes
                eff_inputs = inputs

            fnode = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes_body,
                [final_out],
                base_op_type="DynamicQuantLinear",
                node_name=f"dynamic_quant_linear_{idx}",
                mode=mode,
                external_inputs=eff_inputs,
                monomorphize=False,
                doc_string="Formal Dynamic Quantized Linear projection",
            )
            new_nodes.append(fnode)

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("DynamicQuantLinear Fusion: Fused %d instances", len(new_nodes))
        return model
