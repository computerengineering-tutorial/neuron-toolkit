"""Math & Linear Canonicalizer Pass.

Canonicalizes mathematical operations into clean ONNX / PyTorch-exported primitives:
- 2D Gemm / MatMul+Add -> ``Gemm`` (when ``modern_onnx`` and 2D) or PyTorch-exported ``neuron.functions::Linear``
- ``Mul(num, Reciprocal(denom))`` -> ``Div(num, denom)``
- Continuous constant arithmetic chains collapse
"""

from __future__ import annotations

import logging

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext, Pass, ensure_model_latest_opset
from neuron_toolkit.compiler.rewriter import SubgraphRewriter

log = logging.getLogger("neuron_toolkit.compiler.math_canonicalizer")


class MathCanonicalizer(Pass):
    """Canonicalizes matrix multiplication, Gemm, and continuous constant math chains."""

    @property
    def name(self) -> str:
        return "math_canonicalizer"

    @property
    def category(self) -> str:
        return "canonicalization"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)

        if context.should_run("linear"):
            model = self.apply_linear_fusion(model, mode=context.mode)
        if context.should_run("continuous_math"):
            model = self.apply_continuous_math_collapse(model)
        model = self.apply_reciprocal_mul_fold(model)

        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    # -------------------------------------------------------------------------
    # Linear Fusion (MatMul + Add, Gemm -> neuron.functions::Linear)
    # -------------------------------------------------------------------------
    def apply_linear_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``MatMul(X, W) + bias`` or ``Gemm`` into PyTorch-exported ``neuron.functions::Linear``."""
        graph = model.graph
        node_by_output, consumer_map, init_arrays, graph_outputs = (
            SubgraphRewriter.build_graph_maps(graph)
        )
        inits = set(init_arrays.keys())

        new_nodes: list[onnx.NodeProto] = []
        nodes_to_drop: set[int] = set()

        # Step 1: MatMul + Add -> Linear
        for n in graph.node:
            if n.op_type == "Add" and len(n.input) == 2:
                inp0, inp1 = n.input[0], n.input[1]
                mm_node, bias_name = None, None
                if inp0 in inits and inp1 in node_by_output and node_by_output[inp1].op_type == "MatMul":
                    bias_name, mm_node = inp0, node_by_output[inp1]
                elif inp1 in inits and inp0 in node_by_output and node_by_output[inp0].op_type == "MatMul":
                    bias_name, mm_node = inp1, node_by_output[inp0]

                if (
                    mm_node
                    and len(consumer_map.get(mm_node.output[0], [])) == 1
                    and mm_node.output[0] not in graph_outputs
                ):
                    new_nodes.append(
                        helper.make_node(
                            "Linear",
                            inputs=[mm_node.input[0], mm_node.input[1], bias_name],
                            outputs=list(n.output),
                            name=f"{n.name or 'fused'}_linear_{len(new_nodes)}",
                            domain=FUNCTION_DOMAIN,
                        )
                    )
                    nodes_to_drop.update({id(n), id(mm_node)})

        # Step 2: Gemm(X, W, B) -> Linear
        for n in graph.node:
            if n.op_type != "Gemm" or id(n) in nodes_to_drop:
                continue
            attrs = {a.name: a for a in n.attribute}
            trans_a = attrs["transA"].i if "transA" in attrs else 0
            trans_b = attrs["transB"].i if "transB" in attrs else 0
            alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
            beta = attrs["beta"].f if "beta" in attrs else 1.0
            if trans_a != 0 or alpha != 1.0 or beta != 1.0:
                continue

            x, w_name = n.input[0], n.input[1]
            bias_name = n.input[2] if len(n.input) > 2 else ""
            if trans_b:
                if w_name not in init_arrays:
                    continue
                trans_name = f"{w_name}_transposed"
                if trans_name not in init_arrays:
                    w_trans = np.ascontiguousarray(init_arrays[w_name].T)
                    init_arrays[trans_name] = w_trans
                    graph.initializer.append(numpy_helper.from_array(w_trans, name=trans_name))
                w_name = trans_name

            new_nodes.append(
                helper.make_node(
                    "Linear",
                    inputs=[x, w_name, bias_name] if bias_name else [x, w_name],
                    outputs=list(n.output),
                    name=f"{n.name or 'fused'}_linear_{len(new_nodes)}",
                    domain=FUNCTION_DOMAIN,
                )
            )
            nodes_to_drop.add(id(n))

        # Step 3: Unbiased MatMul(X, W) -> Linear(X, W)
        for n in graph.node:
            if n.op_type == "MatMul" and id(n) not in nodes_to_drop:
                inp0, inp1 = n.input[0], n.input[1]
                if inp1 in init_arrays and init_arrays[inp1].ndim == 2:
                    new_nodes.append(
                        helper.make_node(
                            "Linear",
                            inputs=[inp0, inp1],
                            outputs=list(n.output),
                            name=f"{n.name or 'fused'}_linear_{len(new_nodes)}",
                            domain=FUNCTION_DOMAIN,
                        )
                    )
                    nodes_to_drop.add(id(n))

        if not new_nodes:
            return model

        has_biased = any(len(n.input) >= 3 and n.input[2] for n in new_nodes)
        if mode == "function_proto" and has_biased:
            filtered_new: list[onnx.NodeProto] = []
            for n in new_nodes:
                if len(n.input) == 2:
                    w_name = n.input[1]
                    out_features = None
                    w_dtype = np.float32
                    if w_name in init_arrays:
                        w_arr = init_arrays[w_name]
                        out_features = w_arr.shape[-1] if w_arr.ndim >= 1 else 1
                        w_dtype = w_arr.dtype
                    else:
                        for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
                            if vi.name == n.output[0] and vi.type.tensor_type.shape.dim:
                                last_d = vi.type.tensor_type.shape.dim[-1]
                                if last_d.dim_value > 0:
                                    out_features = last_d.dim_value
                                break
                            if vi.name == w_name and vi.type.tensor_type.shape.dim:
                                last_d = vi.type.tensor_type.shape.dim[-1]
                                if last_d.dim_value > 0:
                                    out_features = last_d.dim_value
                                elem_t = vi.type.tensor_type.elem_type
                                if hasattr(helper, "tensor_dtype_to_np_dtype"):
                                    w_dtype = helper.tensor_dtype_to_np_dtype(elem_t)
                                break

                    if out_features is not None:
                        zero_b_name = f"{w_name}_zero_bias"
                        if zero_b_name not in init_arrays:
                            zero_arr = np.zeros(out_features, dtype=w_dtype)
                            init_arrays[zero_b_name] = zero_arr
                            graph.initializer.append(
                                numpy_helper.from_array(zero_arr, name=zero_b_name)
                            )
                        n.input.append(zero_b_name)
                        filtered_new.append(n)
                    else:
                        orig = node_by_output.get(n.output[0])
                        if orig is not None:
                            nodes_to_drop.discard(id(orig))
                else:
                    filtered_new.append(n)
            new_nodes = filtered_new

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        ensure_model_latest_opset(model)

        if mode == "function_proto":
            lin_nodes = [n for n in model.graph.node if n.op_type == "Linear" and n.domain == FUNCTION_DOMAIN]
            if any(len(n.input) >= 3 and n.input[2] for n in lin_nodes):
                ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="Linear",
                    formal_inputs=["X", "W", "bias"],
                    formal_outputs=["Y"],
                    body_nodes=[
                        helper.make_node("MatMul", ["X", "W"], ["mm"], name="lin_mm"),
                        helper.make_node("Add", ["mm", "bias"], ["Y"], name="lin_add"),
                    ],
                    doc_string="Canonical ONNX Linear projection with bias",
                )
            else:
                ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="Linear",
                    formal_inputs=["X", "W"],
                    formal_outputs=["Y"],
                    body_nodes=[
                        helper.make_node("MatMul", ["X", "W"], ["Y"], name="lin_mm"),
                    ],
                    doc_string="Canonical ONNX Linear projection (unbiased)",
                )

        log.info("Linear Fusion: Fused %d Linear instances", len(new_nodes))
        return model

    # -------------------------------------------------------------------------
    # Continuous Math Collapse
    # -------------------------------------------------------------------------
    def apply_continuous_math_collapse(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Collapse consecutive constant arithmetic chains into folded ``Constant`` nodes."""
        graph = model.graph
        _, consumer_map, constant_values, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        math_count = 0

        node_by_output = {out: n for n in graph.node for out in n.output if out}

        for node in list(graph.node):
            if node.op_type not in ("Add", "Sub", "Mul", "Div") or len(node.input) != 2:
                continue
            in1, in2 = node.input[0], node.input[1]
            if in1 not in constant_values or in2 not in constant_values:
                continue

            val1, val2 = constant_values[in1], constant_values[in2]
            try:
                if node.op_type == "Add":
                    res, expr_str = val1 + val2, f"({in1} + {in2})"
                elif node.op_type == "Sub":
                    res, expr_str = val1 - val2, f"({in1} - {in2})"
                elif node.op_type == "Mul":
                    res, expr_str = val1 * val2, f"({in1} * {in2})"
                else:
                    if np.issubdtype(val1.dtype, np.integer) and np.issubdtype(val2.dtype, np.integer):
                        res = np.trunc(val1 / val2).astype(val1.dtype)
                    else:
                        res = val1 / val2
                    expr_str = f"({in1} / {in2})"

                out_name = node.output[0]
                constant_values[out_name] = res
                new_nodes.append(
                    helper.make_node(
                        "Constant",
                        inputs=[],
                        outputs=[out_name],
                        name=f"math_fold_{math_count}",
                        value=numpy_helper.from_array(res, name=out_name),
                        doc_string=expr_str,
                    )
                )
                nodes_to_drop.add(id(node))
                SubgraphRewriter.drop_isolated_constants((in1, in2), node_by_output, consumer_map, nodes_to_drop)
                math_count += 1
            except Exception:
                pass

        if not nodes_to_drop:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("Continuous Math Collapse: Folded %d constant math operations", math_count)
        return model

    def apply_reciprocal_mul_fold(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fold ``Mul(num, Reciprocal(denom))`` -> ``Div(num, denom)``."""
        graph = model.graph
        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for n in graph.node:
            if n.op_type != "Mul" or len(n.input) != 2:
                continue
            in0, in1 = n.input[0], n.input[1]
            p0, p1 = node_by_output.get(in0), node_by_output.get(in1)
            if p0 and p0.op_type == "Reciprocal" and len(p0.input) == 1:
                recip_node, num_input = p0, in1
            elif p1 and p1.op_type == "Reciprocal" and len(p1.input) == 1:
                recip_node, num_input = p1, in0
            else:
                continue

            new_nodes.append(
                helper.make_node(
                    "Div",
                    inputs=[num_input, recip_node.input[0]],
                    outputs=list(n.output),
                    name=f"{n.name}_folded_div",
                )
            )
            nodes_to_drop.add(id(n))
            if len(consumer_map.get(recip_node.output[0], [])) <= 1 and recip_node.output[0] not in graph_outputs:
                nodes_to_drop.add(id(recip_node))

        if not new_nodes:
            return model

        return SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
