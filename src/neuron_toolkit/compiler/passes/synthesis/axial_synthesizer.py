"""Axial, Routing & Dynamic Tensor Arrangement Synthesizer Pass.

Synthesizes tensor re-orderings and layout transformations using PyTorch-exported
``neuron.functions`` ``FunctionProto`` definitions (zero ``custom.pytorch`` boilerplate):
- ``TensorRoute`` (constant Gather + Slice chain)
- ``Unbind`` (Split + Squeeze)
- ``AxialRearrange`` (Conformer ``freq_in``, ``freq_to_time``, ``time_to_conv``, ``flatten_fc``, ``add_channel``)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext, Pass, ensure_model_latest_opset
from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import ShapeCanonicalizer
from neuron_toolkit.compiler.rewriter import SubgraphRewriter, get_analysis_context

log = logging.getLogger("neuron_toolkit.compiler.axial_synthesizer")


class AxialSynthesizer(Pass):
    """Synthesizes tensor routes, axial rearranges, and unbind decompositions."""

    @property
    def name(self) -> str:
        return "axial_synthesizer"

    @property
    def category(self) -> str:
        return "synthesis"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)
        if context.should_run("index") or context.should_run("routing"):
            model = self.apply_index_tensor_routing(model, mode=context.mode)
        if context.should_run("unbind"):
            model = self.apply_unbind_fusion(model, mode=context.mode)
        if context.should_run("axial") or context.should_run("rearrange"):
            model = self.apply_axial_rearrange_fusion(model, mode=context.mode)
        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    # -------------------------------------------------------------------------
    # Index Tensor Routing
    # -------------------------------------------------------------------------
    def apply_index_tensor_routing(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Gather on constant index and dynamic slice chains into ``neuron.functions::TensorRoute``."""
        graph = model.graph
        node_by_output, consumer_map, constant_values, graph_outputs = (
            SubgraphRewriter.build_graph_maps(graph)
        )
        nodes_to_drop: set[int] = set()
        new_route_nodes: list[onnx.NodeProto] = []
        route_cfgs: list[tuple[int, int, int | None, int, int | None, int]] = []
        route_count = 0

        for gather_node in graph.node:
            if gather_node.op_type != "Gather" or len(gather_node.input) < 2:
                continue
            idx_name = gather_node.input[1]
            if idx_name not in constant_values or constant_values[idx_name].size != 1:
                continue
            idx_arr = constant_values[idx_name]
            index_val = int(idx_arr.item())
            gather_axis = next((int(a.i) for a in gather_node.attribute if a.name == "axis"), 1)
            gather_out = gather_node.output[0]

            slice_node = next((c for c in consumer_map.get(gather_out, []) if c.op_type == "Slice"), None)
            if not slice_node:
                continue

            starts_name = slice_node.input[1] if len(slice_node.input) > 1 else None
            ends_name = slice_node.input[2] if len(slice_node.input) > 2 else None
            axes_name = slice_node.input[3] if len(slice_node.input) > 3 else None

            slice_axis = int(constant_values[axes_name][0]) if axes_name and axes_name in constant_values else 1
            slice_start = int(constant_values[starts_name][0]) if starts_name and starts_name in constant_values else 0
            slice_end: int | None = None

            if ends_name:
                if ends_name in constant_values:
                    end_val = int(constant_values[ends_name][0])
                    if end_val < 9223372036854775000:
                        slice_end = end_val
                elif ends_name in node_by_output:
                    end_node = node_by_output[ends_name]
                    sub_node = end_node if end_node.op_type == "Sub" else node_by_output.get(end_node.input[0])
                    if sub_node and sub_node.op_type == "Sub" and len(sub_node.input) >= 2:
                        if sub_node.input[1] in constant_values:
                            slice_end = -int(constant_values[sub_node.input[1]].item())

            keepdims = int(idx_arr.ndim > 0)
            route_expr = f"x[:, {index_val}, {slice_start}:{slice_end if slice_end is not None else ''}]"
            route_attrs: dict[str, Any] = {
                "axis": gather_axis,
                "index": index_val,
                "keepdims": keepdims,
                "slice_axis": slice_axis,
                "slice_start": slice_start,
                "route_expr": route_expr,
            }
            if slice_end is not None:
                route_attrs["slice_end"] = slice_end

            new_route_nodes.append(
                helper.make_node(
                    "TensorRoute",
                    inputs=[gather_node.input[0]],
                    outputs=[slice_node.output[0]],
                    name=f"tensor_route_{route_count}",
                    domain=FUNCTION_DOMAIN,
                    doc_string=f"Fused index selection and routing: {route_expr}",
                    **route_attrs,
                )
            )
            route_cfgs.append((gather_axis, index_val, slice_axis, slice_start, slice_end, keepdims))
            route_count += 1

            if len(consumer_map.get(gather_out, [])) <= 1 and gather_out not in graph_outputs:
                nodes_to_drop.add(id(gather_node))
            nodes_to_drop.add(id(slice_node))

            if ends_name and ends_name in node_by_output:
                curr_n: onnx.NodeProto | None = node_by_output[ends_name]
                while curr_n:
                    curr_out = curr_n.output[0] if curr_n.output else ""
                    if curr_out in graph_outputs or not all(id(u) in nodes_to_drop for u in consumer_map.get(curr_out, [])):
                        break
                    nodes_to_drop.add(id(curr_n))
                    prev = node_by_output.get(curr_n.input[0]) if curr_n.input else None
                    curr_n = prev if prev and prev.op_type in ("Unsqueeze", "Sub", "Gather", "Shape") else None

        if not new_route_nodes:
            return model

        ensure_model_latest_opset(model)

        if mode == "function_proto":
            for rn, (g_axis, idx_val, sl_axis, sl_start, sl_end, kp) in zip(new_route_nodes, route_cfgs):
                idx_arr = (
                    np.array([idx_val], dtype=np.int64)
                    if kp
                    else np.array(idx_val, dtype=np.int64)
                )
                route_body: list[onnx.NodeProto] = [
                    helper.make_node("Constant", [], ["idx"], value=numpy_helper.from_array(idx_arr, name="idx")),
                ]
                if sl_axis is not None:
                    eff_end = sl_end if sl_end is not None else 9223372036854775807
                    route_body.extend([
                        helper.make_node("Gather", ["x", "idx"], ["gathered"], axis=g_axis),
                        helper.make_node("Constant", [], ["sl_st"], value=numpy_helper.from_array(np.array([sl_start], dtype=np.int64), name="sl_st")),
                        helper.make_node("Constant", [], ["sl_en"], value=numpy_helper.from_array(np.array([eff_end], dtype=np.int64), name="sl_en")),
                        helper.make_node("Constant", [], ["sl_ax"], value=numpy_helper.from_array(np.array([sl_axis], dtype=np.int64), name="sl_ax")),
                        helper.make_node("Slice", ["gathered", "sl_st", "sl_en", "sl_ax"], ["y"]),
                    ])
                else:
                    route_body.append(helper.make_node("Gather", ["x", "idx"], ["y"], axis=g_axis))

                spec_fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="TensorRoute",
                    formal_inputs=["x"],
                    formal_outputs=["y"],
                    body_nodes=route_body,
                    doc_string="Canonical ONNX TensorRoute (Gather + Slice)",
                )
                rn.op_type = spec_fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_route_nodes)
        log.info("Index Tensor Routing: Fused %d routing patterns", route_count)
        return model

    # -------------------------------------------------------------------------
    # Unbind Fusion
    # -------------------------------------------------------------------------
    def apply_unbind_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Split -> Squeeze`` into PyTorch-exported ``neuron.functions::Unbind``."""
        graph = model.graph
        graph_nodes = list(graph.node)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        unbind_count = 0

        for s in graph_nodes:
            if s.op_type == "Split" and len(s.output) > 1:
                squeezes = []
                for out in s.output:
                    c = [cn for cn in graph_nodes if out in cn.input and cn.op_type == "Squeeze"]
                    if len(c) == 1:
                        squeezes.append(c[0])
                if len(squeezes) == len(s.output):
                    axis = next((int(a.i) for a in s.attribute if a.name == "axis"), 0)
                    new_nodes.append(
                        helper.make_node(
                            "Unbind",
                            inputs=[s.input[0]],
                            outputs=[sq.output[0] for sq in squeezes],
                            name=f"{s.name}_unbind",
                            domain=FUNCTION_DOMAIN,
                            axis=axis,
                        )
                    )
                    nodes_to_drop.add(id(s))
                    nodes_to_drop.update(id(sq) for sq in squeezes)
                    unbind_count += 1

        if not new_nodes:
            return model

        if mode == "function_proto":
            for un in new_nodes:
                num_out = len(un.output)
                axis = next((int(a.i) for a in un.attribute if a.name == "axis"), 0)
                ax_t = numpy_helper.from_array(np.array([axis], dtype=np.int64), name="ax")
                unbind_body = [
                    helper.make_node("Constant", [], ["ax"], value=ax_t),
                    helper.make_node("Split", ["x"], [f"s_{i}" for i in range(num_out)], axis=axis, num_outputs=num_out),
                ] + [
                    helper.make_node("Squeeze", [f"s_{i}", "ax"], [f"y{i}"]) for i in range(num_out)
                ]
                spec_fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="Unbind",
                    formal_inputs=["x"],
                    formal_outputs=[f"y{i}" for i in range(num_out)],
                    body_nodes=unbind_body,
                    doc_string=f"Canonical Unbind along axis={axis}",
                )
                un.op_type = spec_fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("Unbind Fusion: Fused %d Unbind instances", unbind_count)
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Axial Conformer Rearrange Fusion
    # -------------------------------------------------------------------------
    def apply_axial_rearrange_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Conformer axial rearrangements into PyTorch-exported ``neuron.functions::AxialRearrange``."""
        graph = model.graph
        node_by_output, consumer_map, constant_values, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        cfgs: list[tuple[str, tuple[int, ...] | None]] = []
        rearrange_count = 0

        for n in graph.node:
            if id(n) in nodes_to_drop:
                continue
            if n.op_type == "Transpose":
                perm = next((list(a.ints) for a in n.attribute if a.name == "perm"), [])
                prod = node_by_output.get(n.input[0])
                consumers = consumer_map.get(n.output[0], [])

                if perm == [0, 3, 2, 1] and len(consumers) == 1 and consumers[0].op_type == "Reshape":
                    r = consumers[0]
                    nodes_to_drop.update({id(n), id(r)})
                    new_nodes.append(
                        helper.make_node(
                            "AxialRearrange", inputs=[n.input[0]], outputs=[r.output[0]],
                            name=f"{n.name}_fused_freq_in", domain=FUNCTION_DOMAIN, mode="freq_in", batch_size=1,
                        )
                    )
                    cfgs.append(("freq_in", tuple(perm)))
                    rearrange_count += 1
                elif perm == [0, 2, 1, 3] and prod and prod.op_type == "Reshape" and len(consumers) == 1 and consumers[0].op_type == "Reshape":
                    r1, r2 = prod, consumers[0]
                    nodes_to_drop.update({id(r1), id(n), id(r2)})
                    new_nodes.append(
                        helper.make_node(
                            "AxialRearrange", inputs=[r1.input[0]], outputs=[r2.output[0]],
                            name=f"{n.name}_fused_freq_to_time", domain=FUNCTION_DOMAIN, mode="freq_to_time", batch_size=1, perm=perm,
                        )
                    )
                    cfgs.append(("freq_to_time", tuple(perm)))
                    rearrange_count += 1
                elif perm == [0, 3, 1, 2] and prod and prod.op_type == "Reshape":
                    r3 = prod
                    target_shape = (
                        [int(v) for v in constant_values[r3.input[1]].flatten()]
                        if len(r3.input) > 1 and r3.input[1] in constant_values
                        else []
                    )
                    if len(target_shape) == 4:
                        nodes_to_drop.update({id(r3), id(n)})
                        new_nodes.append(
                            helper.make_node(
                                "AxialRearrange",
                                inputs=[r3.input[0]],
                                outputs=[n.output[0]],
                                name=f"{n.name}_fused_time_to_conv",
                                domain=FUNCTION_DOMAIN,
                                mode="time_to_conv",
                                batch_size=1,
                                target_shape=target_shape,
                            )
                        )
                        cfgs.append(("time_to_conv", tuple(perm)))
                        rearrange_count += 1
                elif perm == [0, 3, 1, 2] and len(consumers) == 1 and consumers[0].op_type == "Reshape":
                    r = consumers[0]
                    nodes_to_drop.update({id(n), id(r)})
                    new_nodes.append(
                        helper.make_node(
                            "AxialRearrange", inputs=[n.input[0]], outputs=[r.output[0]],
                            name=f"{n.name}_fused_flatten_fc", domain=FUNCTION_DOMAIN, mode="flatten_fc", batch_size=1,
                        )
                    )
                    cfgs.append(("flatten_fc", tuple(perm)))
                    rearrange_count += 1
            elif n.op_type == "Reshape":
                consumers = consumer_map.get(n.output[0], [])
                prod = node_by_output.get(n.input[0])
                if prod and any(c.op_type in ("Conv", "ConvTranspose") for c in consumers):
                    shape_node = node_by_output.get(n.input[1])
                    if shape_node and shape_node.op_type == "Concat" and len(shape_node.input) == 4:
                        dim1_const = constant_values.get(shape_node.input[1])
                        if dim1_const is not None and dim1_const.size == 1 and int(dim1_const.item()) == 1:
                            nodes_to_drop.add(id(n))
                            new_nodes.append(
                                helper.make_node(
                                    "AxialRearrange", inputs=[n.input[0]], outputs=[n.output[0]],
                                    name=f"{n.name}_fused_add_channel", domain=FUNCTION_DOMAIN, mode="add_channel", batch_size=1,
                                )
                            )
                            cfgs.append(("add_channel", None))
                            rearrange_count += 1

        if not new_nodes:
            return model

        ensure_model_latest_opset(model)

        if mode == "function_proto":
            analysis = get_analysis_context(model, run_shape_inference=False)
            for node, (ax_mode, perm_val) in zip(new_nodes, cfgs):
                t_shape_attr = next((tuple(int(v) for v in a.ints) for a in node.attribute if a.name == "target_shape"), None)
                x_sh = analysis.tensor_shapes.get(node.input[0], [])
                ax_body: list[onnx.NodeProto] | None = None

                if ax_mode == "add_channel":
                    ax_t = numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax")
                    ax_body = [
                        helper.make_node("Constant", [], ["ax"], value=ax_t),
                        helper.make_node("Unsqueeze", ["x", "ax"], ["y"]),
                    ]
                elif ax_mode == "flatten_fc":
                    sh_t = numpy_helper.from_array(np.array([0, 0, -1], dtype=np.int64), name="sh")
                    ax_body = [
                        helper.make_node("Constant", [], ["sh"], value=sh_t),
                        helper.make_node("Transpose", ["x"], ["tr"], perm=list(perm_val or (0, 3, 1, 2))),
                        helper.make_node("Reshape", ["tr", "sh"], ["y"]),
                    ]
                elif ax_mode == "freq_to_time":
                    perm_l = list(perm_val or (0, 2, 1, 3))
                    if len(x_sh) == 3 and isinstance(x_sh[1], int) and isinstance(x_sh[2], int):
                        freq, ch = int(x_sh[1]), int(x_sh[2])
                        sh4_t = numpy_helper.from_array(np.array([1, -1, freq, ch], dtype=np.int64), name="sh4")
                        sh3_t = numpy_helper.from_array(np.array([freq, -1, ch], dtype=np.int64), name="sh3")
                        ax_body = [
                            helper.make_node("Constant", [], ["sh4"], value=sh4_t),
                            helper.make_node("Constant", [], ["sh3"], value=sh3_t),
                            helper.make_node("Reshape", ["x", "sh4"], ["r4"]),
                            helper.make_node("Transpose", ["r4"], ["tr"], perm=perm_l),
                            helper.make_node("Reshape", ["tr", "sh3"], ["y"]),
                        ]
                    else:
                        ax_body = [
                            helper.make_node("Shape", ["x"], ["x_sh"]),
                            helper.make_node("Constant", [], ["c_one"], value=numpy_helper.from_array(np.array([1], dtype=np.int64), name="c_one")),
                            helper.make_node("Constant", [], ["c_neg"], value=numpy_helper.from_array(np.array([-1], dtype=np.int64), name="c_neg")),
                            helper.make_node("Constant", [], ["i1"], value=numpy_helper.from_array(np.array([1], dtype=np.int64), name="i1")),
                            helper.make_node("Constant", [], ["i2"], value=numpy_helper.from_array(np.array([2], dtype=np.int64), name="i2")),
                            helper.make_node("Gather", ["x_sh", "i1"], ["f_dim"], axis=0),
                            helper.make_node("Gather", ["x_sh", "i2"], ["c_dim"], axis=0),
                            helper.make_node("Concat", ["c_one", "c_neg", "f_dim", "c_dim"], ["sh4"], axis=0),
                            helper.make_node("Concat", ["f_dim", "c_neg", "c_dim"], ["sh3"], axis=0),
                            helper.make_node("Reshape", ["x", "sh4"], ["r4"]),
                            helper.make_node("Transpose", ["r4"], ["tr"], perm=perm_l),
                            helper.make_node("Reshape", ["tr", "sh3"], ["y"]),
                        ]
                elif ax_mode == "freq_in":
                    perm_l = list(perm_val or (0, 3, 2, 1))
                    if len(x_sh) == 4 and isinstance(x_sh[1], int) and isinstance(x_sh[2], int):
                        sh_t = numpy_helper.from_array(np.array([-1, int(x_sh[2]), int(x_sh[1])], dtype=np.int64), name="sh")
                        ax_body = [
                            helper.make_node("Constant", [], ["sh"], value=sh_t),
                            helper.make_node("Transpose", ["x"], ["tr"], perm=perm_l),
                            helper.make_node("Reshape", ["tr", "sh"], ["y"]),
                        ]
                    else:
                        ax_body = [
                            helper.make_node("Transpose", ["x"], ["tr"], perm=perm_l),
                            helper.make_node("Shape", ["tr"], ["tr_sh"]),
                            helper.make_node("Constant", [], ["c_neg"], value=numpy_helper.from_array(np.array([-1], dtype=np.int64), name="c_neg")),
                            helper.make_node("Constant", [], ["i2"], value=numpy_helper.from_array(np.array([2], dtype=np.int64), name="i2")),
                            helper.make_node("Constant", [], ["i3"], value=numpy_helper.from_array(np.array([3], dtype=np.int64), name="i3")),
                            helper.make_node("Gather", ["tr_sh", "i2"], ["f_dim"], axis=0),
                            helper.make_node("Gather", ["tr_sh", "i3"], ["c_dim"], axis=0),
                            helper.make_node("Concat", ["c_neg", "f_dim", "c_dim"], ["sh3"], axis=0),
                            helper.make_node("Reshape", ["tr", "sh3"], ["y"]),
                        ]
                elif ax_mode == "time_to_conv":
                    perm_l = list(perm_val or (0, 3, 1, 2))
                    if t_shape_attr and len(t_shape_attr) == 4 and t_shape_attr[1] > 0 and t_shape_attr[2] > 0 and t_shape_attr[3] > 0:
                        sh_t = numpy_helper.from_array(np.array([-1, t_shape_attr[1], t_shape_attr[2], t_shape_attr[3]], dtype=np.int64), name="sh")
                        ax_body = [
                            helper.make_node("Constant", [], ["sh"], value=sh_t),
                            helper.make_node("Reshape", ["x", "sh"], ["r"]),
                            helper.make_node("Transpose", ["r"], ["y"], perm=perm_l),
                        ]
                    else:
                        ax_body = [helper.make_node("Transpose", ["x"], ["y"], perm=perm_l)]

                if ax_body is None:
                    ax_body = [helper.make_node("Transpose", ["x"], ["y"], perm=list(perm_val or (0, 3, 1, 2)))]

                spec_fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="AxialRearrange",
                    formal_inputs=["x"],
                    formal_outputs=["y"],
                    body_nodes=ax_body,
                    doc_string=f"Canonical ONNX AxialRearrange ({ax_mode})",
                )
                node.op_type = spec_fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("AxialRearrange Fusion: Fused %d instances", rearrange_count)
        return ShapeCanonicalizer().apply_dead_code_elimination(model)
