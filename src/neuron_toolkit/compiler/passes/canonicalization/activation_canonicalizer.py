"""Activation Canonicalizer Pass.

Canonicalizes decomposed activation patterns into modern Core ONNX / Microsoft ORT
operators where natively supported, or PyTorch-exported ``neuron.functions``
``FunctionProto``s where ORT lacks a native CPU kernel:
- ERF GELU -> ``Gelu(approximate="none")`` (Core ONNX)
- Tanh GELU -> ``Gelu(approximate="tanh")`` (Core ONNX)
- HardSwish -> ``HardSwish`` (Core ONNX)
- Mish -> ``Mish`` (Core ONNX)
- Softmax -> ``Softmax(axis=...)`` (Core ONNX)
- SiLU / Swish -> ``com.microsoft::ScaledSiLU`` (ORT native CPU kernel)
- Relu6 -> ``Clip(0, 6)`` (``modern_onnx``) or PyTorch-exported ``neuron.functions::Relu6``
"""

from __future__ import annotations

import logging

import onnx
from onnx import helper, numpy_helper
import numpy as np

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext, Pass, ensure_model_latest_opset
from neuron_toolkit.compiler.rewriter import SubgraphRewriter

log = logging.getLogger("neuron_toolkit.compiler.activation_canonicalizer")


class ActivationCanonicalizer(Pass):
    """Canonicalizes non-linear activations."""

    @property
    def name(self) -> str:
        return "activation_canonicalizer"

    @property
    def category(self) -> str:
        return "canonicalization"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)

        if context.should_run("softmax"):
            model = self.apply_softmax_fusion(model)
        if context.should_run("erf_gelu") or context.should_run("gelu"):
            model = self.apply_erf_gelu_fusion(model, mode=context.mode)
        if context.should_run("tanh_gelu") or context.should_run("fast_gelu"):
            model = self.apply_tanh_gelu_fusion(model, mode=context.mode)
        if context.should_run("bias_gelu") or context.should_run("gelu"):
            model = self.apply_bias_gelu_fusion(model)
        if context.should_run("silu") or context.should_run("swish"):
            model = self.apply_silu_fusion(model, mode=context.mode)
        if context.should_run("hard_swish") or context.should_run("hardswish"):
            model = self.apply_hardswish_fusion(model, mode=context.mode)
        if context.should_run("mish"):
            model = self.apply_mish_fusion(model, mode=context.mode)
        if context.should_run("relu6"):
            model = self.apply_relu6_fusion(model, mode=context.mode)

        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    # -------------------------------------------------------------------------
    # ERF-GELU Fusion -> Core ONNX Gelu(approximate="none")
    # -------------------------------------------------------------------------
    def apply_erf_gelu_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse 7-node ERF GELU expansion into Core ONNX ``Gelu(approximate='none')``."""
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        constants = SubgraphRewriter.extract_scalar_constants(graph)

        def is_approx(name: str, target: float, tol: float = 1e-3) -> bool:
            return name in constants and abs(constants[name] - target) < tol

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for erf_node in graph.node:
            if erf_node.op_type != "Erf" or not erf_node.input:
                continue
            div_node = node_by_output.get(erf_node.input[0])
            if not div_node or len(div_node.input) < 2:
                continue

            if div_node.op_type == "Div" and is_approx(div_node.input[1], 1.41421356):
                x_tensor, sqrt2_tensor = div_node.input[0], div_node.input[1]
            elif div_node.op_type == "Mul":
                if is_approx(div_node.input[1], 0.70710678):
                    x_tensor, sqrt2_tensor = div_node.input[0], div_node.input[1]
                elif is_approx(div_node.input[0], 0.70710678):
                    x_tensor, sqrt2_tensor = div_node.input[1], div_node.input[0]
                else:
                    continue
            else:
                continue

            erf_out = erf_node.output[0]
            add_node = next(
                (c for c in consumer_map.get(erf_out, []) if c.op_type == "Add" and len(c.input) == 2),
                None,
            )
            if not add_node:
                continue
            c_one_tensor = add_node.input[1] if add_node.input[0] == erf_out else add_node.input[0]
            if not is_approx(c_one_tensor, 1.0):
                continue

            add_out = add_node.output[0]
            mul_cand = next(
                (c for c in consumer_map.get(add_out, []) if c.op_type == "Mul" and len(c.input) == 2),
                None,
            )
            if not mul_cand:
                continue
            other_input = mul_cand.input[0] if mul_cand.input[1] == add_out else mul_cand.input[1]

            if other_input == x_tensor:
                mul2 = next(
                    (c for c in consumer_map.get(mul_cand.output[0], []) if c.op_type == "Mul" and len(c.input) == 2),
                    None,
                )
                if not mul2:
                    continue
                c_half_tensor = mul2.input[1] if mul2.input[0] == mul_cand.output[0] else mul2.input[0]
                if not is_approx(c_half_tensor, 0.5):
                    continue
                final_output = mul2.output[0]
                matched = (div_node, erf_node, add_node, mul_cand, mul2)
            elif is_approx(other_input, 0.5):
                mul2 = next(
                    (c for c in consumer_map.get(mul_cand.output[0], []) if c.op_type == "Mul" and len(c.input) == 2),
                    None,
                )
                if not mul2 or x_tensor not in mul2.input:
                    continue
                c_half_tensor = other_input
                final_output = mul2.output[0]
                matched = (div_node, erf_node, add_node, mul_cand, mul2)
            elif other_input in node_by_output and node_by_output[other_input].op_type == "Mul":
                half_mul = node_by_output[other_input]
                h0, h1 = half_mul.input[0], half_mul.input[1]
                half_c = h1 if h0 == x_tensor else (h0 if h1 == x_tensor else None)
                if half_c is None or not is_approx(half_c, 0.5):
                    continue
                c_half_tensor = half_c
                final_output = mul_cand.output[0]
                matched = (div_node, erf_node, add_node, half_mul, mul_cand)
            else:
                continue

            nodes_to_drop.update(id(n) for n in matched)
            SubgraphRewriter.drop_isolated_constants(
                (sqrt2_tensor, c_one_tensor, c_half_tensor),
                node_by_output,
                consumer_map,
                nodes_to_drop,
            )

            prefix = final_output.rsplit("/", 1)[0] if "/" in final_output else ""
            gelu_name = f"{prefix}/gelu_{count}" if prefix else f"gelu_{count}"
            count += 1
            new_nodes.append(
                helper.make_node(
                    "Gelu",
                    inputs=[x_tensor],
                    outputs=[final_output],
                    name=gelu_name,
                    approximate="none",
                    doc_string="Standard ONNX Gelu activation",
                )
            )

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("ERF-GELU Fusion: Fused %d instances into Core ONNX Gelu", count)
        return model

    # -------------------------------------------------------------------------
    # Tanh GELU Fusion -> Core ONNX Gelu(approximate="tanh")
    # -------------------------------------------------------------------------
    def apply_tanh_gelu_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Tanh-based GELU polynomial expansion into Core ONNX ``Gelu(approximate='tanh')``."""
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for tanh_node in graph.node:
            if tanh_node.op_type != "Tanh" or len(tanh_node.input) != 1:
                continue
            add_node = next(
                (c for c in consumer_map.get(tanh_node.output[0], []) if c.op_type == "Add"),
                None,
            )
            if not add_node:
                continue
            mul_x_node = next(
                (c for c in consumer_map.get(add_node.output[0], []) if c.op_type == "Mul"),
                None,
            )
            if not mul_x_node:
                continue
            mul_half_node = next(
                (c for c in consumer_map.get(mul_x_node.output[0], []) if c.op_type == "Mul"),
                None,
            )
            if not mul_half_node:
                continue

            x_in = (
                mul_x_node.input[0]
                if mul_x_node.input[1] == add_node.output[0]
                else mul_x_node.input[1]
            )
            sub_nodes = [tanh_node, add_node, mul_x_node, mul_half_node]
            curr: str | None = tanh_node.input[0]
            while curr and curr in node_by_output and curr != x_in:
                p_node = node_by_output[curr]
                if p_node in sub_nodes:
                    break
                sub_nodes.append(p_node)
                curr = p_node.input[0] if p_node.input else None

            nodes_to_drop.update(id(sn) for sn in sub_nodes)
            new_nodes.append(
                helper.make_node(
                    "Gelu",
                    inputs=[x_in],
                    outputs=[mul_half_node.output[0]],
                    name=f"gelu_tanh_{count}",
                    approximate="tanh",
                )
            )
            count += 1

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("Tanh-GELU Fusion: Fused %d instances into Core ONNX Gelu(tanh)", count)
        return model

    # -------------------------------------------------------------------------
    # SiLU / Swish Fusion -> com.microsoft::ScaledSiLU
    # -------------------------------------------------------------------------
    def apply_silu_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``x * Sigmoid(x)`` into Microsoft ORT native ``com.microsoft::ScaledSiLU``."""
        graph = model.graph
        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        scale_name = "neuron_silu_unit_scale"
        existing_inits = {i.name for i in graph.initializer}
        if scale_name not in existing_inits:
            graph.initializer.append(
                numpy_helper.from_array(np.array(1.0, dtype=np.float32), name=scale_name)
            )

        for n in graph.node:
            if n.op_type == "Mul" and len(n.input) == 2:
                in0, in1 = n.input[0], n.input[1]
                p0, p1 = node_by_output.get(in0), node_by_output.get(in1)
                if p0 and p0.op_type == "Sigmoid" and p0.input and p0.input[0] == in1:
                    sig_node, x_tensor = p0, in1
                elif p1 and p1.op_type == "Sigmoid" and p1.input and p1.input[0] == in0:
                    sig_node, x_tensor = p1, in0
                else:
                    continue

                nodes_to_drop.update({id(n), id(sig_node)})
                node_name = f"silu_{count}"
                count += 1
                new_nodes.append(
                    helper.make_node(
                        "ScaledSiLU",
                        inputs=[x_tensor, scale_name],
                        outputs=[n.output[0]],
                        name=node_name,
                        domain="com.microsoft",
                        alpha=1.0,
                    )
                )

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        return model

    # -------------------------------------------------------------------------
    # HardSwish Fusion -> Core ONNX HardSwish
    # -------------------------------------------------------------------------
    def apply_hardswish_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``x * Clip(x + 3, 0, 6) / 6`` into Core ONNX ``HardSwish``."""
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for clip_node in graph.node:
            if clip_node.op_type != "Clip" or not clip_node.input:
                continue
            add_node = node_by_output.get(clip_node.input[0])
            if not add_node or add_node.op_type != "Add":
                continue

            matched = False
            for x_in in add_node.input:
                if matched:
                    break
                for c in consumer_map.get(clip_node.output[0], []):
                    if c.op_type == "Mul" and x_in in c.input:
                        div_candidates = consumer_map.get(c.output[0], [])
                        if div_candidates:
                            div_node = div_candidates[0]
                            nodes_to_drop.update(
                                {id(add_node), id(clip_node), id(c), id(div_node)}
                            )
                            new_nodes.append(
                                helper.make_node(
                                    "HardSwish",
                                    inputs=[x_in],
                                    outputs=[div_node.output[0]],
                                    name=f"hardswish_{count}",
                                )
                            )
                            count += 1
                            matched = True
                            break

        if not new_nodes:
            return model

        return SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)

    # -------------------------------------------------------------------------
    # Relu6 Fusion -> Core ONNX Clip(0, 6) or neuron.functions::Relu6
    # -------------------------------------------------------------------------
    def apply_relu6_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Canonicalize ``Clip(min=0, max=6)`` into ``Relu6`` (in function_proto mode) or keep ``Clip``."""
        if mode == "modern_onnx":
            return model

        graph = model.graph
        scalars = SubgraphRewriter.extract_scalar_constants(graph)
        fused = False

        for n in graph.node:
            if n.op_type != "Clip":
                continue
            min_val = next((a.f for a in n.attribute if a.name == "min"), None)
            max_val = next((a.f for a in n.attribute if a.name == "max"), None)
            if min_val is None and len(n.input) > 1:
                min_val = scalars.get(n.input[1])
            if max_val is None and len(n.input) > 2:
                max_val = scalars.get(n.input[2])

            if min_val == 0.0 and max_val == 6.0:
                n.op_type = "Relu6"
                n.domain = FUNCTION_DOMAIN
                del n.attribute[:]
                if len(n.input) > 1:
                    del n.input[1:]
                fused = True

        if fused:
            ensure_model_latest_opset(model)
            min_t = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="min_val")
            max_t = numpy_helper.from_array(np.array(6.0, dtype=np.float32), name="max_val")
            relu6_body = [
                helper.make_node("Constant", [], ["min_val"], value=min_t),
                helper.make_node("Constant", [], ["max_val"], value=max_t),
                helper.make_node("Clip", ["x", "min_val", "max_val"], ["y"]),
            ]
            ensure_specialized_function_proto(
                model=model,
                domain=FUNCTION_DOMAIN,
                fname="Relu6",
                formal_inputs=["x"],
                formal_outputs=["y"],
                body_nodes=relu6_body,
                doc_string="Canonical ONNX Relu6 activation",
            )
        return model

    # -------------------------------------------------------------------------
    # Mish Fusion -> Core ONNX Mish
    # -------------------------------------------------------------------------
    def apply_mish_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``x * Tanh(Softplus(x))`` into Core ONNX ``Mish``."""
        graph = model.graph
        _, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for sp_node in graph.node:
            if sp_node.op_type != "Softplus" or not sp_node.input:
                continue
            x_in = sp_node.input[0]
            tanh_node = next(
                (c for c in consumer_map.get(sp_node.output[0], []) if c.op_type == "Tanh"),
                None,
            )
            if not tanh_node:
                continue
            mul_node = next(
                (
                    c
                    for c in consumer_map.get(tanh_node.output[0], [])
                    if c.op_type == "Mul" and x_in in c.input
                ),
                None,
            )
            if not mul_node:
                continue

            nodes_to_drop.update({id(sp_node), id(tanh_node), id(mul_node)})
            new_nodes.append(
                helper.make_node(
                    "Mish",
                    inputs=[x_in],
                    outputs=[mul_node.output[0]],
                    name=f"mish_{count}",
                )
            )
            count += 1

        if not new_nodes:
            return model

        return SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)

    # -------------------------------------------------------------------------
    # Decomposed Softmax Fusion -> Core ONNX Softmax
    # -------------------------------------------------------------------------
    def apply_softmax_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse decomposed Softmax (ReduceMax -> Sub -> Exp -> ReduceSum -> Div) into ``Softmax``."""
        graph = model.graph
        node_by_output, consumer_map, init_arrays, graph_outputs = (
            SubgraphRewriter.build_graph_maps(graph)
        )
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for cand_node in graph.node:
            recip_node = None
            if cand_node.op_type == "Div" and len(cand_node.input) >= 2:
                num_in, denom_in, div_node = cand_node.input[0], cand_node.input[1], cand_node
            elif cand_node.op_type == "Mul" and len(cand_node.input) >= 2:
                in0, in1 = node_by_output.get(cand_node.input[0]), node_by_output.get(cand_node.input[1])
                if in0 and in0.op_type == "Reciprocal":
                    recip_node, denom_in, num_in, div_node = in0, in0.input[0], cand_node.input[1], cand_node
                elif in1 and in1.op_type == "Reciprocal":
                    recip_node, denom_in, num_in, div_node = in1, in1.input[0], cand_node.input[0], cand_node
                else:
                    continue
            else:
                continue

            exp_node = node_by_output.get(num_in)
            sum_node = node_by_output.get(denom_in)
            if not exp_node or exp_node.op_type != "Exp":
                continue
            if not sum_node or sum_node.op_type != "ReduceSum" or not sum_node.input:
                continue
            if sum_node.input[0] != exp_node.output[0]:
                continue

            axis = -1
            for attr in sum_node.attribute:
                if attr.name == "axes" and attr.ints:
                    axis = int(attr.ints[-1])
            if len(sum_node.input) > 1 and sum_node.input[1] in init_arrays:
                arr = init_arrays[sum_node.input[1]]
                if arr.size > 0:
                    axis = int(arr.flat[-1])

            exp_in = exp_node.input[0]
            sub_node = node_by_output.get(exp_in)
            x_tensor = None
            max_node = None
            if sub_node and sub_node.op_type == "Sub" and len(sub_node.input) >= 2:
                cand_x = sub_node.input[0]
                cand_max = node_by_output.get(sub_node.input[1])
                if cand_max and cand_max.op_type == "ReduceMax" and cand_max.input and cand_max.input[0] == cand_x:
                    x_tensor, max_node = cand_x, cand_max

            if x_tensor is None:
                x_tensor = exp_in

            new_nodes.append(
                helper.make_node(
                    "Softmax",
                    inputs=[x_tensor],
                    outputs=list(div_node.output),
                    name=f"{div_node.name}_fused_softmax",
                    axis=axis,
                )
            )
            count += 1
            nodes_to_drop.add(id(div_node))
            if recip_node:
                nodes_to_drop.add(id(recip_node))
            if len(consumer_map.get(sum_node.output[0], [])) <= 1 and sum_node.output[0] not in graph_outputs:
                nodes_to_drop.add(id(sum_node))
            if len(consumer_map.get(exp_node.output[0], [])) <= 2 and exp_node.output[0] not in graph_outputs:
                nodes_to_drop.add(id(exp_node))
            if sub_node and max_node:
                if len(consumer_map.get(sub_node.output[0], [])) <= 1 and sub_node.output[0] not in graph_outputs:
                    nodes_to_drop.add(id(sub_node))
                if len(consumer_map.get(max_node.output[0], [])) <= 1 and max_node.output[0] not in graph_outputs:
                    nodes_to_drop.add(id(max_node))

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("Softmax Canonicalization: Fused %d decomposed Softmax instances", count)
        return model

    def apply_bias_gelu_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse ``Add(x, bias_1d) -> Gelu(approximate='none')`` into ``com.microsoft::BiasGelu``."""
        from neuron_toolkit.compiler.rewriter import get_analysis_context

        graph = model.graph
        analysis = get_analysis_context(model, run_shape_inference=False)
        node_by_output = analysis.node_by_output
        consumer_map = analysis.consumer_map
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs
        tensor_shapes = analysis.tensor_shapes

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for n in graph.node:
            if n.domain not in ("", "ai.onnx") or n.op_type != "Gelu" or not n.input:
                continue
            approx = next(
                (a.s.decode("utf-8", errors="ignore") for a in n.attribute if a.name == "approximate"),
                "none",
            )
            if approx != "none":
                continue
            add_node = node_by_output.get(n.input[0])
            if (
                not add_node
                or add_node.domain not in ("", "ai.onnx")
                or add_node.op_type != "Add"
                or len(add_node.input) != 2
                or len(consumer_map.get(add_node.output[0], [])) != 1
                or add_node.output[0] in graph_outputs
            ):
                continue

            a_in, b_in = add_node.input[0], add_node.input[1]
            # ORT BiasGelu requires 1D bias B matching last dimension of float activation A
            x_tensor, bias_tensor = None, None
            for cand_x, cand_b in ((a_in, b_in), (b_in, a_in)):
                arr = init_arrays.get(cand_b)
                if arr is not None and arr.ndim == 1 and arr.dtype == np.float32:
                    sh_x = tensor_shapes.get(cand_x)
                    if (sh_x and len(sh_x) >= 1 and (not isinstance(sh_x[-1], int) or sh_x[-1] == arr.shape[0])) or (
                        sh_x is None and cand_x not in init_arrays
                    ):
                        x_tensor, bias_tensor = cand_x, cand_b
                        break
            if not x_tensor or not bias_tensor:
                continue

            nodes_to_drop.update({id(add_node), id(n)})
            new_nodes.append(
                helper.make_node(
                    "BiasGelu",
                    inputs=[x_tensor, bias_tensor],
                    outputs=[n.output[0]],
                    name=f"{n.name}_bias_gelu_{count}",
                    domain="com.microsoft",
                )
            )
            count += 1

        if not new_nodes:
            return model
        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        ensure_model_latest_opset(model)
        log.info("BiasGelu Fusion: Fused %d Add + Gelu pairs into com.microsoft::BiasGelu", count)
        return model
