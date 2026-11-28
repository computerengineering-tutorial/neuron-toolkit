"""FeedForward / MLP Block Synthesizer Pass.

Synthesizes macro-blocks using PyTorch-exported ``neuron.functions`` ``FunctionProto``s:
- FeedForward (Norm -> Linear -> Activation -> Linear) -> ``neuron.functions::FeedForward_*``
- FeedForward SwiGLU/GeGLU/ReGLU -> ``neuron.functions::FeedForwardSwiGLU`` / ``FeedForwardGeGLU`` / ``FeedForwardReGLU``
"""

from __future__ import annotations

import logging

import onnx
from onnx import helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    build_monomorphized_op_type,
    compute_subgraph_fingerprint,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext, Pass, ensure_model_latest_opset
from neuron_toolkit.compiler.rewriter import SubgraphRewriter

log = logging.getLogger("neuron_toolkit.compiler.feedforward_synthesizer")

_NORM_OPS = ("RMSNorm", "RMSNormalization", "LayerNormalization", "SimplifiedLayerNormalization")
_ACT_OPS = ("Gelu", "FastGelu", "Relu", "SiLU", "Swish", "ScaledSiLU", "Tanh", "Mish", "HardSwish")


def _emit_act_nodes(in_name: str, out_name: str, act_name: str, prefix: str = "act") -> list[onnx.NodeProto]:
    """Build pure ONNX activation nodes matching canonical FFN semantics."""
    act_l = act_name.lower()
    if act_l in ("gelu", "fastgelu"):
        return [helper.make_node("Gelu", [in_name], [out_name], name=prefix)]
    if act_l == "relu":
        return [helper.make_node("Relu", [in_name], [out_name], name=prefix)]
    if act_l == "tanh":
        return [helper.make_node("Tanh", [in_name], [out_name], name=prefix)]
    if act_l == "mish":
        return [helper.make_node("Mish", [in_name], [out_name], name=prefix)]
    if act_l == "hardswish":
        return [helper.make_node("HardSwish", [in_name], [out_name], name=prefix)]
    sig_out = f"{in_name}_sig"
    return [
        helper.make_node("Sigmoid", [in_name], [sig_out], name=f"{prefix}_sig"),
        helper.make_node("Mul", [in_name, sig_out], [out_name], name=f"{prefix}_mul"),
    ]


class FeedForwardSynthesizer(Pass):
    """Synthesizes high-level FeedForward / MLP transformer blocks."""

    @property
    def name(self) -> str:
        return "feedforward_synthesizer"

    @property
    def category(self) -> str:
        return "synthesis"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)
        if context.should_run("feedforward"):
            model = self.apply_feedforward_fusion(model, mode=context.mode)
        if context.should_run("feedforward_swiglu") or context.should_run("swiglu"):
            model = self.apply_feedforward_swiglu_fusion(model, mode=context.mode)
        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    # -------------------------------------------------------------------------
    # FeedForward GELU/Act Fusion
    # -------------------------------------------------------------------------
    def apply_feedforward_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Norm -> Linear -> Act -> Linear`` into PyTorch-exported ``FeedForward``."""
        graph = model.graph
        node_by_output, consumer_map, init_arrays, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        ff_count = 0

        for n in graph.node:
            if n.op_type not in _ACT_OPS or not n.input:
                continue
            lin1 = node_by_output.get(n.input[0])
            if not lin1 or lin1.op_type != "Linear":
                continue
            norm = node_by_output.get(lin1.input[0])
            if not norm or norm.op_type not in _NORM_OPS:
                continue
            cons = consumer_map.get(n.output[0], [])
            if len(cons) != 1 or cons[0].op_type != "Linear":
                continue
            if len(consumer_map.get(lin1.output[0], [])) != 1:
                continue
            lin2 = cons[0]

            act_name = "SiLU" if n.op_type in ("Swish", "ScaledSiLU") else n.op_type
            norm_op = norm.op_type
            fp = compute_subgraph_fingerprint([norm, lin1, n, lin2])
            specialized_op = build_monomorphized_op_type("FeedForward", act_name, fp)

            x, norm_gamma = norm.input[0], norm.input[1]
            fc1_w = lin1.input[1]
            fc1_b = lin1.input[2] if len(lin1.input) > 2 else ""
            fc2_w = lin2.input[1]
            fc2_b = lin2.input[2] if len(lin2.input) > 2 else ""
            norm_beta = norm.input[2] if len(norm.input) > 2 else ""

            ff_inputs = [x, norm_gamma, fc1_w]
            formal_inputs = ["X", "gamma", "fc1_w"]
            if fc1_b:
                ff_inputs.append(fc1_b)
                formal_inputs.append("fc1_b")
            ff_inputs.append(fc2_w)
            formal_inputs.append("fc2_w")
            if fc2_b:
                ff_inputs.append(fc2_b)
                formal_inputs.append("fc2_b")
            if norm_beta:
                ff_inputs.append(norm_beta)
                formal_inputs.append("beta")

            new_nodes.append(
                helper.make_node(
                    specialized_op,
                    inputs=ff_inputs,
                    outputs=[lin2.output[0]],
                    name=f"{norm.name}_fused_feedforward_{ff_count}",
                    domain=FUNCTION_DOMAIN,
                    activation=act_name.lower(),
                    norm_type=norm_op,
                    doc_string=f"Fused polymorphic FeedForward ({act_name}) block",
                )
            )
            nodes_to_drop.update({id(lin1), id(n), id(lin2)})
            if len(consumer_map.get(norm.output[0], [])) == 1 and norm.output[0] not in graph_outputs:
                nodes_to_drop.add(id(norm))
            ff_count += 1

            if mode == "function_proto":
                eps = next((float(a.f) for a in norm.attribute if a.name == "epsilon" and a.f > 0), 1e-12)
                body_nodes: list[onnx.NodeProto] = []
                if "LayerNormalization" in norm_op and "Simplified" not in norm_op:
                    ln_in = ["X", "gamma", "beta"] if norm_beta else ["X", "gamma"]
                    body_nodes.append(
                        helper.make_node("LayerNormalization", ln_in, ["h_norm"], name="norm", axis=-1, epsilon=eps)
                    )
                else:
                    body_nodes.append(
                        helper.make_node("RMSNormalization", ["X", "gamma"], ["h_norm"], name="norm", axis=-1, epsilon=eps)
                    )
                act_l = act_name.lower()
                approx_none = next(
                    (a.s.decode("utf-8", errors="ignore") for a in n.attribute if a.name == "approximate"),
                    "none",
                ) == "none"
                fc1_b_arr = init_arrays.get(fc1_b) if fc1_b else None
                use_bias_gelu = (
                    act_l == "gelu"
                    and approx_none
                    and fc1_b_arr is not None
                    and fc1_b_arr.ndim == 1
                    and fc1_b_arr.dtype == np.float32
                )
                mm1_out = "h_mm1" if fc1_b else "h_fc1"
                body_nodes.append(helper.make_node("MatMul", ["h_norm", "fc1_w"], [mm1_out], name="fc1_mm"))
                if use_bias_gelu:
                    body_nodes.append(
                        helper.make_node("BiasGelu", ["h_mm1", "fc1_b"], ["h_act"], name="act_bias_gelu", domain="com.microsoft")
                    )
                else:
                    if fc1_b:
                        body_nodes.append(helper.make_node("Add", ["h_mm1", "fc1_b"], ["h_fc1"], name="fc1_add"))
                    if act_l in ("gelu", "fastgelu"):
                        body_nodes.append(helper.make_node("Gelu", ["h_fc1"], ["h_act"], name="act"))
                    elif act_l == "relu":
                        body_nodes.append(helper.make_node("Relu", ["h_fc1"], ["h_act"], name="act"))
                    elif act_l == "tanh":
                        body_nodes.append(helper.make_node("Tanh", ["h_fc1"], ["h_act"], name="act"))
                    elif act_l == "mish":
                        body_nodes.append(helper.make_node("Mish", ["h_fc1"], ["h_act"], name="act"))
                    elif act_l == "hardswish":
                        body_nodes.append(helper.make_node("HardSwish", ["h_fc1"], ["h_act"], name="act"))
                    else:
                        body_nodes.append(helper.make_node("Sigmoid", ["h_fc1"], ["h_sig"], name="act_sig"))
                        body_nodes.append(helper.make_node("Mul", ["h_fc1", "h_sig"], ["h_act"], name="act_mul"))
                mm2_out = "h_mm2" if fc2_b else "Y"
                body_nodes.append(helper.make_node("MatMul", ["h_act", "fc2_w"], [mm2_out], name="fc2_mm"))
                if fc2_b:
                    body_nodes.append(helper.make_node("Add", ["h_mm2", "fc2_b"], ["Y"], name="fc2_add"))
                ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname=specialized_op,
                    formal_inputs=formal_inputs,
                    formal_outputs=["Y"],
                    body_nodes=body_nodes,
                    doc_string=f"Canonical FeedForward ({act_name}) [{fp}]",
                )

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("FeedForward Fusion: Fused %d FFN blocks", ff_count)
        return model

    # -------------------------------------------------------------------------
    # FeedForward SwiGLU / GeGLU / ReGLU Fusion
    # -------------------------------------------------------------------------
    def apply_feedforward_swiglu_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse SwiGLU/GeGLU/ReGLU FFN block into PyTorch-exported ``FeedForward*GLU``."""
        graph = model.graph
        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        meta_by_node: list[tuple[str, str, str, bool, bool, float]] = []
        count = 0

        for cand_node in graph.node:
            gate_node, up_node, silu_node, mul_node = None, None, None, None
            act_name = "SiLU"

            if cand_node.op_type.startswith("GatedUnit"):
                cand_act = next(
                    (
                        (a.s.decode("utf-8") if isinstance(a.s, bytes) else str(a.s))
                        for a in cand_node.attribute
                        if a.name == "activation"
                    ),
                    None,
                )
                if cand_act is None and "_" in cand_node.op_type:
                    cand_act = cand_node.op_type.split("_")[1].lower()
                if cand_act:
                    act_name = cand_act
                p0, p1 = node_by_output.get(cand_node.input[0]), node_by_output.get(cand_node.input[1])
                if p0 and p1 and p0.op_type == "Linear" and p1.op_type == "Linear":
                    up_node, gate_node, mul_node = p0, p1, cand_node
            elif cand_node.op_type == "Mul":
                mul_node = cand_node
                in0, in1 = mul_node.input[0], mul_node.input[1]
                valid_acts = ("SiLU", "Swish", "ScaledSiLU", "Gelu", "FastGelu", "Relu")
                act_node = None
                if in0 in node_by_output and node_by_output[in0].op_type in valid_acts:
                    act_node, up_node = node_by_output[in0], node_by_output.get(in1)
                elif in1 in node_by_output and node_by_output[in1].op_type in valid_acts:
                    act_node, up_node = node_by_output[in1], node_by_output.get(in0)
                if act_node and up_node and up_node.op_type == "Linear":
                    p_gate = node_by_output.get(act_node.input[0])
                    if p_gate and p_gate.op_type == "Linear":
                        gate_node, silu_node = p_gate, act_node
                        act_name = "SiLU" if act_node.op_type in ("Swish", "ScaledSiLU") else act_node.op_type

            if not gate_node or not up_node or not mul_node or gate_node.input[0] != up_node.input[0]:
                continue

            x_common = gate_node.input[0]
            norm_node = node_by_output.get(x_common)
            norm_gamma, norm_op, eps = "", "", 1e-12
            if norm_node and norm_node.op_type in _NORM_OPS:
                norm_op = norm_node.op_type
                x, norm_gamma = norm_node.input[0], norm_node.input[1]
                eps = next((float(a.f) for a in norm_node.attribute if a.name == "epsilon" and a.f > 0), 1e-12)
            else:
                norm_node = None
                x = x_common

            down_node = next((c for c in consumer_map.get(mul_node.output[0], []) if c.op_type == "Linear"), None)
            if not down_node:
                continue

            w_gate, b_gate = gate_node.input[1], (gate_node.input[2] if len(gate_node.input) > 2 else "")
            w_up, b_up = up_node.input[1], (up_node.input[2] if len(up_node.input) > 2 else "")
            w_down, b_down = down_node.input[1], (down_node.input[2] if len(down_node.input) > 2 else "")

            nodes_to_drop.update({id(gate_node), id(up_node), id(mul_node), id(down_node)})
            if silu_node:
                nodes_to_drop.add(id(silu_node))
            if norm_node and len(consumer_map.get(norm_node.output[0], [])) <= 2 and norm_node.output[0] not in graph_outputs:
                nodes_to_drop.add(id(norm_node))

            has_norm = bool(norm_gamma)
            has_bias = bool(b_gate or b_up or b_down)
            if has_bias:
                swiglu_inputs = ([x, norm_gamma] if has_norm else [x]) + [w_gate, b_gate, w_up, b_up, w_down, b_down]
            else:
                swiglu_inputs = ([x, norm_gamma] if has_norm else [x]) + [w_gate, w_up, w_down]

            act_l = act_name.lower()
            base_op = "FeedForwardGeGLU" if act_l in ("gelu", "fastgelu") else ("FeedForwardReGLU" if act_l == "relu" else "FeedForwardSwiGLU")
            op_type = base_op

            sw_node = helper.make_node(
                op_type,
                inputs=swiglu_inputs,
                outputs=[down_node.output[0]],
                name=f"{base_op.lower()}_{count}",
                domain=FUNCTION_DOMAIN,
                activation=act_l,
                norm_type=norm_op,
            )
            new_nodes.append(sw_node)
            meta_by_node.append((sw_node, op_type, act_l, norm_op or "RMSNormalization", has_norm, has_bias, eps))
            count += 1

        if not new_nodes:
            return model

        ensure_model_latest_opset(model)

        if mode == "function_proto":
            for sw_node, op_type, act_l, norm_op, has_norm, has_bias, eps in meta_by_node:
                formal_in = ["X"] + (["gamma"] if has_norm else [])
                formal_in += (
                    ["w_gate", "b_gate", "w_up", "b_up", "w_down", "b_down"]
                    if has_bias
                    else ["w_gate", "w_up", "w_down"]
                )
                body_nodes: list[onnx.NodeProto] = []
                if has_norm:
                    norm_kind = (
                        "LayerNormalization"
                        if ("LayerNormalization" in norm_op and "Simplified" not in norm_op)
                        else "RMSNormalization"
                    )
                    body_nodes.append(
                        helper.make_node(norm_kind, ["X", "gamma"], ["h"], name="norm", axis=-1, epsilon=eps)
                    )
                    h_in = "h"
                else:
                    h_in = "X"

                if has_bias:
                    body_nodes.append(helper.make_node("MatMul", [h_in, "w_gate"], ["g_mm"], name="gate_mm"))
                    body_nodes.append(helper.make_node("Add", ["g_mm", "b_gate"], ["g_lin"], name="gate_add"))
                    body_nodes.append(helper.make_node("MatMul", [h_in, "w_up"], ["u_mm"], name="up_mm"))
                    body_nodes.append(helper.make_node("Add", ["u_mm", "b_up"], ["u_lin"], name="up_add"))
                else:
                    body_nodes.append(helper.make_node("MatMul", [h_in, "w_gate"], ["g_lin"], name="gate_mm"))
                    body_nodes.append(helper.make_node("MatMul", [h_in, "w_up"], ["u_lin"], name="up_mm"))

                body_nodes.extend(_emit_act_nodes("g_lin", "g_act", act_l, prefix="gate_act"))
                body_nodes.append(helper.make_node("Mul", ["g_act", "u_lin"], ["fused_glu"], name="glu_mul"))
                if has_bias:
                    body_nodes.append(helper.make_node("MatMul", ["fused_glu", "w_down"], ["d_mm"], name="down_mm"))
                    body_nodes.append(helper.make_node("Add", ["d_mm", "b_down"], ["Y"], name="down_add"))
                else:
                    body_nodes.append(helper.make_node("MatMul", ["fused_glu", "w_down"], ["Y"], name="down_mm"))

                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname=op_type,
                    formal_inputs=formal_in,
                    formal_outputs=["Y"],
                    body_nodes=body_nodes,
                    doc_string=f"Canonical ONNX {op_type} ({act_l})",
                )
                sw_node.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("FeedForward SwiGLU Fusion: Fused %d gated FFN blocks", count)
        return model
