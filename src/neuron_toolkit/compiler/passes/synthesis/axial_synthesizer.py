"""Axial, Routing & Dynamic Tensor Arrangement Synthesizer Pass.

Synthesizes tensor re-orderings and layout transformations:
- AxialRearrange (freq_in, freq_to_time, time_to_conv, add_channel for Conformer blocks)
- TensorRoute (multi-index slicing, constant gather and dynamic padding routing)
- Unbind (Split + Squeeze decomposition into multi-output Unbind)
Attaches formal FunctionProto definitions for Netron expandable hierarchical visualization.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.base import (
    CompilerContext,
    Pass,
    LATEST_OPSET,
    ensure_model_latest_opset,
)
from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
    ShapeCanonicalizer,
)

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

        nodes_after = len(model.graph.node)
        context.record_pass(self.name, nodes_before, nodes_after)
        return model

    # -------------------------------------------------------------------------
    # Index Tensor Routing
    # -------------------------------------------------------------------------
    def apply_index_tensor_routing(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Gather on constant index and dynamic slice chains into TensorRoute."""
        graph = model.graph
        node_by_output: dict[str, onnx.NodeProto] = {
            out: n for n in graph.node for out in n.output
        }
        consumer_map: dict[str, list[onnx.NodeProto]] = {}
        for n in graph.node:
            for inp in n.input:
                consumer_map.setdefault(inp, []).append(n)
        graph_outputs = {o.name for o in graph.output}

        constant_values: dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in graph.initializer
        }
        for n in graph.node:
            if n.op_type == "Constant" and len(n.output) == 1:
                for attr in n.attribute:
                    if attr.name == "value":
                        try:
                            constant_values[n.output[0]] = numpy_helper.to_array(attr.t)
                        except Exception:
                            pass

        nodes_to_drop: set[int] = set()
        new_route_nodes: list[onnx.NodeProto] = []
        route_count = 0

        for gather_node in graph.node:
            if gather_node.op_type != "Gather" or len(gather_node.input) < 2:
                continue

            idx_name = gather_node.input[1]
            if idx_name not in constant_values:
                continue
            idx_arr = constant_values[idx_name]
            if idx_arr.size != 1:
                continue
            index_val = int(idx_arr.item())

            gather_axis = 1
            for attr in gather_node.attribute:
                if attr.name == "axis":
                    gather_axis = attr.i

            gather_out = gather_node.output[0]
            consumers = consumer_map.get(gather_out, [])

            slice_candidates = [c for c in consumers if c.op_type == "Slice"]
            if slice_candidates:
                slice_node = slice_candidates[0]
                starts_name = slice_node.input[1] if len(slice_node.input) > 1 else None
                ends_name = slice_node.input[2] if len(slice_node.input) > 2 else None
                axes_name = slice_node.input[3] if len(slice_node.input) > 3 else None

                slice_axis = (
                    int(constant_values[axes_name][0])
                    if axes_name and axes_name in constant_values
                    else 1
                )
                slice_start = (
                    int(constant_values[starts_name][0])
                    if starts_name and starts_name in constant_values
                    else 0
                )
                slice_end = None

                if ends_name:
                    if ends_name in constant_values:
                        end_val = int(constant_values[ends_name][0])
                        if end_val < 9223372036854775000:
                            slice_end = end_val
                    elif ends_name in node_by_output:
                        end_node = node_by_output[ends_name]
                        sub_node = (
                            end_node
                            if end_node.op_type == "Sub"
                            else node_by_output.get(end_node.input[0])
                        )
                        if (
                            sub_node
                            and sub_node.op_type == "Sub"
                            and len(sub_node.input) >= 2
                        ):
                            pad_inp = sub_node.input[1]
                            if pad_inp in constant_values:
                                pad_val = int(constant_values[pad_inp].item())
                                slice_end = -pad_val

                route_expr = f"x[:, {index_val}, {slice_start}:{slice_end if slice_end is not None else ''}]"
                final_out = slice_node.output[0]

                route_attrs: dict[str, Any] = {
                    "axis": gather_axis,
                    "index": index_val,
                    "keepdims": int(idx_arr.ndim > 0),
                    "slice_axis": slice_axis,
                    "slice_start": slice_start,
                    "route_expr": route_expr,
                }
                if slice_end is not None:
                    route_attrs["slice_end"] = slice_end

                new_route = helper.make_node(
                    "TensorRoute",
                    inputs=[gather_node.input[0]],
                    outputs=[final_out],
                    name=f"tensor_route_{route_count}",
                    domain="custom.pytorch",
                    doc_string=f"Fused index selection and routing: {route_expr}",
                    **route_attrs,
                )
                new_route_nodes.append(new_route)
                route_count += 1

                if (
                    len(consumer_map.get(gather_out, [])) <= 1
                    and gather_out not in graph_outputs
                ):
                    nodes_to_drop.add(id(gather_node))
                nodes_to_drop.add(id(slice_node))

                if ends_name and ends_name in node_by_output:
                    curr_n = node_by_output[ends_name]
                    while curr_n:
                        curr_out = curr_n.output[0] if curr_n.output else ""
                        if curr_out in graph_outputs:
                            break
                        users = consumer_map.get(curr_out, [])
                        can_delete = all(id(u) in nodes_to_drop for u in users)
                        if not can_delete:
                            break

                        nodes_to_drop.add(id(curr_n))
                        if curr_n.input and curr_n.input[0] in node_by_output:
                            prev = node_by_output[curr_n.input[0]]
                            if prev.op_type in (
                                "Unsqueeze",
                                "Sub",
                                "Gather",
                                "Shape",
                            ):
                                curr_n = prev
                            else:
                                break
                        else:
                            break

        if not new_route_nodes:
            return model

        kept_nodes = [n for n in graph.node if id(n) not in nodes_to_drop]
        kept_nodes.extend(new_route_nodes)
        del graph.node[:]
        graph.node.extend(kept_nodes)
        from neuron_toolkit.runtime.runner import toposort_graph
        sorted_nodes = toposort_graph(model)
        del graph.node[:]
        graph.node.extend(sorted_nodes)

        custom_domain = "custom.pytorch"
        if not any(op.domain == custom_domain for op in model.opset_import):
            model.opset_import.append(helper.make_opsetid(custom_domain, 1))

        if mode == "function_proto":
            def _extract_route_cfg(rn: onnx.NodeProto) -> tuple[int, int, int | None, int, int | None, int]:
                attrs = {
                    a.name: (
                        int(a.i)
                        if a.type == onnx.AttributeProto.INT
                        else (
                            a.s.decode("utf-8")
                            if a.type == onnx.AttributeProto.STRING and isinstance(a.s, bytes)
                            else a.s
                        )
                    )
                    for a in rn.attribute
                }
                return (
                    int(attrs.get("axis", 1)),
                    int(attrs.get("index", 0)),
                    attrs.get("slice_axis"),
                    int(attrs.get("slice_start", 0)),
                    attrs.get("slice_end"),
                    int(attrs.get("keepdims", 0)),
                )

            unique_cfgs = {_extract_route_cfg(rn) for rn in new_route_nodes}
            if len(unique_cfgs) == 1:
                cfg = next(iter(unique_cfgs))
                self._attach_tensor_route_function_def(
                    model,
                    axis=cfg[0],
                    index=cfg[1],
                    slice_axis=cfg[2],
                    slice_start=cfg[3],
                    slice_end=cfg[4],
                    keepdims=cfg[5],
                )
            else:
                # Multiple heterogeneous TensorRoute configs: monomorphize each in neuron.functions
                from neuron_toolkit.compiler.architectures.fingerprint import (
                    FUNCTION_DOMAIN,
                    ensure_specialized_function_proto,
                )

                for rn in new_route_nodes:
                    cfg = _extract_route_cfg(rn)
                    tmp = onnx.ModelProto()
                    tmp.CopyFrom(model)
                    del tmp.functions[:]
                    self._attach_tensor_route_function_def(
                        tmp,
                        axis=cfg[0],
                        index=cfg[1],
                        slice_axis=cfg[2],
                        slice_start=cfg[3],
                        slice_end=cfg[4],
                        keepdims=cfg[5],
                    )
                    tr_fn = next(f for f in tmp.functions if f.name == "TensorRoute")
                    spec_fn = ensure_specialized_function_proto(
                        model,
                        domain=FUNCTION_DOMAIN,
                        fname="TensorRoute",
                        formal_inputs=list(tr_fn.input),
                        formal_outputs=list(tr_fn.output),
                        body_nodes=list(tr_fn.node),
                        doc_string=tr_fn.doc_string,
                    )
                    rn.domain = FUNCTION_DOMAIN
                    rn.op_type = spec_fn.name

        log.info("Index Tensor Routing: Fused %d routing patterns", route_count)
        return model

    def _attach_tensor_route_function_def(
        self,
        model: onnx.ModelProto,
        axis: int = 1,
        index: int = 0,
        slice_axis: int | None = None,
        slice_start: int = 0,
        slice_end: int | None = None,
        keepdims: int = 1,
    ) -> None:
        """Attach formal ONNX FunctionProto definition for TensorRoute."""
        func_name = "TensorRoute"
        domain = "custom.pytorch"
        surviving = [f for f in model.functions if not (f.name == func_name and f.domain == domain)]
        del model.functions[:]
        model.functions.extend(surviving)

        ensure_model_latest_opset(model)
        opset_standard = helper.make_opsetid("", LATEST_OPSET)
        idx_shape = [1] if keepdims else []
        c_idx = helper.make_node(
            "Constant",
            inputs=[],
            outputs=["idx_const"],
            value=helper.make_tensor("idx_const", onnx.TensorProto.INT64, idx_shape, [index]),
        )
        nodes = [c_idx]
        g_out_name = "g_out" if slice_axis is not None else "y"
        gather_node = helper.make_node(
            "Gather", inputs=["x", "idx_const"], outputs=[g_out_name], axis=axis
        )
        nodes.append(gather_node)

        if slice_axis is not None:
            c_start = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["start_const"],
                value=helper.make_tensor("start_const", onnx.TensorProto.INT64, [1], [slice_start]),
            )
            c_end = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["end_const"],
                value=helper.make_tensor(
                    "end_const",
                    onnx.TensorProto.INT64,
                    [1],
                    [slice_end if slice_end is not None else 9223372036854775807],
                ),
            )
            c_axis = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["axis_const"],
                value=helper.make_tensor("axis_const", onnx.TensorProto.INT64, [1], [slice_axis]),
            )
            s_node = helper.make_node(
                "Slice",
                inputs=[g_out_name, "start_const", "end_const", "axis_const"],
                outputs=["y"],
            )
            nodes.extend([c_start, c_end, c_axis, s_node])

        route_func = helper.make_function(
            domain=domain,
            fname=func_name,
            inputs=["x"],
            outputs=["y"],
            nodes=nodes,
            opset_imports=[opset_standard],
            doc_string="Tensor Index Routing layer preserving Gather and Slice",
        )
        model.functions.append(route_func)

    # -------------------------------------------------------------------------
    # Unbind Fusion
    # -------------------------------------------------------------------------
    def apply_unbind_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Split into multiple singletons followed by Squeeze nodes into a single Unbind."""
        graph = model.graph
        nodes_to_remove: set[str] = set()
        new_nodes: list[onnx.NodeProto] = []
        unbind_count = 0

        for s in graph.node:
            if s.op_type == "Split" and len(s.output) > 1:
                squeezes = []
                for out in s.output:
                    c = [
                        cn
                        for cn in graph.node
                        if out in cn.input and cn.op_type == "Squeeze"
                    ]
                    if len(c) == 1:
                        squeezes.append(c[0])
                if len(squeezes) == len(s.output):
                    unbind_outputs = [sq.output[0] for sq in squeezes]
                    axis = 0
                    for a in s.attribute:
                        if a.name == "axis":
                            axis = a.i
                    unbind_node = helper.make_node(
                        "Unbind",
                        inputs=[s.input[0]],
                        outputs=unbind_outputs,
                        name=f"{s.name}_unbind",
                        domain="custom.pytorch",
                        axis=axis,
                    )
                    new_nodes.append(unbind_node)
                    nodes_to_remove.add(s.name)
                    for sq in squeezes:
                        nodes_to_remove.add(sq.name)
                    unbind_count += 1

        if not new_nodes:
            return model

        surviving = [n for n in graph.node if n.name not in nodes_to_remove] + new_nodes
        del graph.node[:]
        graph.node.extend(surviving)
        from neuron_toolkit.runtime.runner import toposort_graph
        sorted_nodes = toposort_graph(model)
        del graph.node[:]
        graph.node.extend(sorted_nodes)

        if mode == "function_proto":
            num_outputs = len(new_nodes[0].output) if new_nodes else 3
            axis = 0
            if new_nodes:
                for a in new_nodes[0].attribute:
                    if a.name == "axis":
                        axis = a.i
            self._attach_unbind_function_def(model, num_outputs=num_outputs, axis=axis)

        log.info("Unbind Fusion: Fused %d Unbind instances", unbind_count)
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    def _attach_unbind_function_def(
        self, model: onnx.ModelProto, num_outputs: int = 3, axis: int = 0
    ) -> None:
        """Attach formal ONNX FunctionProto definition for Unbind."""
        func_name = "Unbind"
        domain = "custom.pytorch"
        surviving = [
            f
            for f in model.functions
            if not (f.name == func_name and f.domain == domain)
        ]
        del model.functions[:]
        model.functions.extend(surviving)

        ensure_model_latest_opset(model)
        opset_standard = helper.make_opsetid("", LATEST_OPSET)
        s_outputs = [f"s{i}" for i in range(num_outputs)]
        y_outputs = [f"y{i}" for i in range(num_outputs)]
        sp_node = helper.make_node("Split", inputs=["x"], outputs=s_outputs, axis=axis)
        axes_const = helper.make_node(
            "Constant",
            inputs=[],
            outputs=["axes_const"],
            value=helper.make_tensor("axes_const", onnx.TensorProto.INT64, [1], [axis]),
        )
        sq_nodes = [
            helper.make_node("Squeeze", inputs=[s_outputs[i], "axes_const"], outputs=[y_outputs[i]])
            for i in range(num_outputs)
        ]
        unbind_func = helper.make_function(
            domain=domain,
            fname=func_name,
            inputs=["x"],
            outputs=y_outputs,
            nodes=[sp_node, axes_const] + sq_nodes,
            opset_imports=[opset_standard],
            doc_string=f"Unbind multi-head projections along axis={axis}",
        )
        model.functions.append(unbind_func)

    # -------------------------------------------------------------------------
    # Axial Conformer Rearrange Fusion
    # -------------------------------------------------------------------------
    def apply_axial_rearrange_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Conformer axial rearrangements (freq_in, freq_to_time, time_to_conv, add_channel)."""
        graph = model.graph
        node_by_output: dict[str, onnx.NodeProto] = {
            out: n for n in graph.node for out in n.output
        }
        nodes_to_drop: set[str] = set()
        new_nodes: list[onnx.NodeProto] = []
        rearrange_count = 0

        constant_values: dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in graph.initializer
        }
        for n in graph.node:
            if n.op_type == "Constant" and len(n.output) == 1:
                for attr in n.attribute:
                    if attr.name == "value":
                        try:
                            constant_values[n.output[0]] = numpy_helper.to_array(attr.t)
                        except Exception:
                            pass

        for n in graph.node:
            # 1. freq_in: Transpose(perm=[0, 3, 2, 1]) -> Reshape
            if n.op_type == "Transpose":
                perm = [a.ints for a in n.attribute if a.name == "perm"]
                if perm and list(perm[0]) == [0, 3, 2, 1]:
                    consumers = [cn for cn in graph.node if n.output[0] in cn.input]
                    if len(consumers) == 1 and consumers[0].op_type == "Reshape":
                        r = consumers[0]
                        nodes_to_drop.update({n.name, r.name})
                        new_nodes.append(
                            helper.make_node(
                                "AxialRearrange",
                                inputs=[n.input[0]],
                                outputs=[r.output[0]],
                                name=f"{n.name}_fused_freq_in",
                                domain="custom.pytorch",
                                mode="freq_in",
                                batch_size=1,
                            )
                        )
                        rearrange_count += 1

            # 2. freq_to_time: Reshape -> Transpose(perm=[0, 2, 1, 3]) -> Reshape
            if n.op_type == "Transpose" and n.name not in nodes_to_drop:
                perm = [a.ints for a in n.attribute if a.name == "perm"]
                perm_val = list(perm[0]) if perm else []
                prod = node_by_output.get(n.input[0])
                consumers = [cn for cn in graph.node if n.output[0] in cn.input]
                if (
                    perm_val == [0, 2, 1, 3]
                    and prod
                    and prod.op_type == "Reshape"
                    and len(consumers) == 1
                    and consumers[0].op_type == "Reshape"
                ):
                    r1 = prod
                    r2 = consumers[0]
                    nodes_to_drop.update({r1.name, n.name, r2.name})
                    new_nodes.append(
                        helper.make_node(
                            "AxialRearrange",
                            inputs=[r1.input[0]],
                            outputs=[r2.output[0]],
                            name=f"{n.name}_fused_freq_to_time",
                            domain="custom.pytorch",
                            mode="freq_to_time",
                            batch_size=1,
                            perm=perm_val,
                        )
                    )
                    rearrange_count += 1

            # 3. time_to_conv: Reshape -> Transpose(perm=[0, 3, 1, 2])
            if n.op_type == "Transpose" and n.name not in nodes_to_drop:
                perm = [a.ints for a in n.attribute if a.name == "perm"]
                if perm and list(perm[0]) == [0, 3, 1, 2]:
                    prod = node_by_output.get(n.input[0])
                    if prod and prod.op_type == "Reshape":
                        r3 = prod
                        target_shape = []
                        if len(r3.input) > 1 and r3.input[1] in constant_values:
                            target_shape = [
                                int(v) for v in constant_values[r3.input[1]].flatten()
                            ]
                        nodes_to_drop.update({r3.name, n.name})
                        kwargs = {"mode": "time_to_conv", "batch_size": 1}
                        if target_shape:
                            kwargs["target_shape"] = target_shape
                        new_nodes.append(
                            helper.make_node(
                                "AxialRearrange",
                                inputs=[r3.input[0]],
                                outputs=[n.output[0]],
                                name=f"{n.name}_fused_time_to_conv",
                                domain="custom.pytorch",
                                **kwargs,
                            )
                        )
                        rearrange_count += 1

            # 4. flatten_fc: Transpose(perm=[0, 3, 1, 2]) -> Reshape
            if n.op_type == "Transpose" and n.name not in nodes_to_drop:
                perm = [a.ints for a in n.attribute if a.name == "perm"]
                if perm and list(perm[0]) == [0, 3, 1, 2]:
                    consumers = [cn for cn in graph.node if n.output[0] in cn.input]
                    if len(consumers) == 1 and consumers[0].op_type == "Reshape":
                        r = consumers[0]
                        nodes_to_drop.update({n.name, r.name})
                        new_nodes.append(
                            helper.make_node(
                                "AxialRearrange",
                                inputs=[n.input[0]],
                                outputs=[r.output[0]],
                                name=f"{n.name}_fused_flatten_fc",
                                domain="custom.pytorch",
                                mode="flatten_fc",
                                batch_size=1,
                            )
                        )
                        rearrange_count += 1

            # 5. add_channel: Reshape inserting channel dimension before Conv
            if n.op_type == "Reshape" and n.name not in nodes_to_drop:
                consumers = [cn for cn in graph.node if n.output[0] in cn.input]
                prod = node_by_output.get(n.input[0])
                if prod and any(
                    c.op_type in ("Conv", "ConvTranspose") for c in consumers
                ):
                    shape_node = node_by_output.get(n.input[1])
                    if (
                        shape_node
                        and shape_node.op_type == "Concat"
                        and len(shape_node.input) == 4
                    ):
                        dim1_const = constant_values.get(shape_node.input[1])
                        if (
                            dim1_const is not None
                            and dim1_const.size == 1
                            and int(dim1_const.item()) == 1
                        ):
                            nodes_to_drop.add(n.name)
                            new_nodes.append(
                                helper.make_node(
                                    "AxialRearrange",
                                    inputs=[n.input[0]],
                                    outputs=[n.output[0]],
                                    name=f"{n.name}_fused_add_channel",
                                    domain="custom.pytorch",
                                    mode="add_channel",
                                    batch_size=1,
                                )
                            )
                            rearrange_count += 1

        if not new_nodes:
            return model

        surviving = [
            node for node in graph.node if node.name not in nodes_to_drop
        ] + new_nodes
        del graph.node[:]
        graph.node.extend(surviving)
        from neuron_toolkit.runtime.runner import toposort_graph
        sorted_nodes = toposort_graph(model)
        del graph.node[:]
        graph.node.extend(sorted_nodes)

        custom_domain = "custom.pytorch"
        if not any(op.domain == custom_domain for op in model.opset_import):
            model.opset_import.append(helper.make_opsetid(custom_domain, 1))

        if mode == "function_proto":
            mode_str = "freq_to_time"
            perm_val = None
            if new_nodes:
                for a in new_nodes[0].attribute:
                    if a.name == "mode":
                        mode_str = (
                            a.s.decode("utf-8")
                            if isinstance(a.s, bytes)
                            else str(a.s)
                        )
                    elif a.name == "perm":
                        perm_val = list(a.ints)
            self._attach_axial_rearrange_function_def(model, mode=mode_str, perm=perm_val)

        log.info(
            "AxialRearrange Fusion: Fused %d AxialRearrange instances", rearrange_count
        )
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    def _attach_axial_rearrange_function_def(
        self,
        model: onnx.ModelProto,
        mode: str = "freq_to_time",
        perm: list[int] | None = None,
    ) -> None:
        """Attach formal ONNX FunctionProto definition for AxialRearrange."""
        func_name = "AxialRearrange"
        domain = "custom.pytorch"
        surviving = [f for f in model.functions if not (f.name == func_name and f.domain == domain)]
        del model.functions[:]
        model.functions.extend(surviving)

        ensure_model_latest_opset(model)
        opset_standard = helper.make_opsetid("", LATEST_OPSET)

        # Inspect if any AxialRearrange node in the graph provides explicit mode/perm
        valid_modes = ("add_channel", "freq_in", "freq_to_time", "time_to_conv", "flatten_fc")
        if mode not in valid_modes:
            for n in model.graph.node:
                if n.op_type == "AxialRearrange":
                    for a in n.attribute:
                        if a.name == "mode":
                            attr_m = (
                                a.s.decode("utf-8")
                                if isinstance(a.s, bytes)
                                else str(a.s)
                            )
                            if attr_m in valid_modes:
                                mode = attr_m
                        elif a.name == "perm" and perm is None:
                            perm = list(a.ints)
            if mode not in valid_modes:
                mode = "freq_in"

        if mode == "add_channel":
            axes_const = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["axes_const"],
                value=helper.make_tensor("axes_const", onnx.TensorProto.INT64, [1], [1]),
            )
            node = helper.make_node("Unsqueeze", inputs=["x", "axes_const"], outputs=["y"])
            nodes = [axes_const, node]
        elif mode == "freq_in":
            t = helper.make_node("Transpose", inputs=["x"], outputs=["t_out"], perm=perm or [0, 3, 2, 1])
            c_shape = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["shape_const"],
                value=helper.make_tensor("shape_const", onnx.TensorProto.INT64, [3], [-1, 0, 0]),
            )
            r = helper.make_node("Reshape", inputs=["t_out", "shape_const"], outputs=["y"])
            nodes = [t, c_shape, r]
        elif mode == "freq_to_time":
            # Reshape 3D -> 4D, Transpose 4D -> 4D, Reshape 4D -> 3D
            c_shape1 = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["shape_4d"],
                value=helper.make_tensor("shape_4d", onnx.TensorProto.INT64, [4], [1, -1, 0, 0]),
            )
            r1 = helper.make_node("Reshape", inputs=["x", "shape_4d"], outputs=["x_4d"])
            t = helper.make_node("Transpose", inputs=["x_4d"], outputs=["t_out"], perm=perm or [0, 2, 1, 3])
            c_shape2 = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["shape_3d"],
                value=helper.make_tensor("shape_3d", onnx.TensorProto.INT64, [3], [-1, 0, 0]),
            )
            r2 = helper.make_node("Reshape", inputs=["t_out", "shape_3d"], outputs=["y"])
            nodes = [c_shape1, r1, t, c_shape2, r2]
        elif mode == "time_to_conv":
            t = helper.make_node("Transpose", inputs=["x"], outputs=["y"], perm=perm or [0, 3, 1, 2])
            nodes = [t]
        elif mode == "flatten_fc":
            t = helper.make_node("Transpose", inputs=["x"], outputs=["t_out"], perm=perm or [0, 3, 1, 2])
            c_shape = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["shape_const"],
                value=helper.make_tensor("shape_const", onnx.TensorProto.INT64, [3], [0, 0, -1]),
            )
            r = helper.make_node("Reshape", inputs=["t_out", "shape_const"], outputs=["y"])
            nodes = [t, c_shape, r]
        else:
            t = helper.make_node("Transpose", inputs=["x"], outputs=["t_out"], perm=perm or [0, 3, 2, 1])
            c_shape = helper.make_node(
                "Constant",
                inputs=[],
                outputs=["shape_const"],
                value=helper.make_tensor("shape_const", onnx.TensorProto.INT64, [3], [-1, 0, 0]),
            )
            r = helper.make_node("Reshape", inputs=["t_out", "shape_const"], outputs=["y"])
            nodes = [t, c_shape, r]

        rearrange_func = helper.make_function(
            domain=domain,
            fname=func_name,
            inputs=["x"],
            outputs=["y"],
            nodes=nodes,
            opset_imports=[opset_standard],
            doc_string=f"Axial conformer rearrangement function ({mode})",
        )
        model.functions.append(rearrange_func)
