"""Shape & Tensor Cleansing Canonicalizer Pass.

Handles:
- Cast-initializer folding (absorb static casting into weights)
- Identity operation pruning (Mul 1.0, Add 0.0, Sub 0.0, Div 1.0)
- Common Subexpression Elimination (CSE)
- Dead Code Elimination (DCE)
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

from neuron_toolkit.compiler.base import CompilerContext, Pass, is_external_tensor

log = logging.getLogger("neuron_toolkit.compiler.shape_canonicalizer")


class ShapeCanonicalizer(Pass):
    """Canonicalizes shapes, eliminates duplicate deterministic ops, folds casts and prunes dead code."""

    @property
    def name(self) -> str:
        return "shape_canonicalizer"

    @property
    def category(self) -> str:
        return "canonicalization"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)

        if context.should_run("cast"):
            model = self.apply_cast_initializer_folding(model)
            model = self.apply_tflite_shape_cast_elimination(model)
            model = self.apply_redundant_cast_elimination(model)
        if context.should_run("identity"):
            model = self.apply_identity_elimination(model)
        if context.should_run("reshape") or context.should_run("shape"):
            model = self.apply_reshape_collapsing(model)
            model = self.apply_squeeze_unsqueeze_cancellation(model)
        if context.should_run("pad_conv") or context.should_run("conv"):
            model = self.apply_pad_conv_fusion(model)
        if context.should_run("transpose") or context.should_run("shape"):
            model = self.apply_transpose_cancellation(model)
        if context.should_run("algebraic") or context.should_run("shape"):
            model = self.apply_algebraic_structure_cleanup(model, context)
        if context.should_run("cse") or context.should_run("common_subexpression"):
            model = self.apply_common_subexpression_elimination(model)
        if context.should_run("dce") or context.should_run("dead_code"):
            model = self.apply_dead_code_elimination(model)

        nodes_after = len(model.graph.node)
        context.record_pass(self.name, nodes_before, nodes_after)
        return model

    # -------------------------------------------------------------------------
    # Rule: Cast-Initializer Folding
    # -------------------------------------------------------------------------
    def apply_cast_initializer_folding(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fold all Cast nodes converting raw initializers into casted initializers for any consumer op."""
        graph = model.graph
        init_arrays: dict[str, np.ndarray] = {}
        for init in graph.initializer:
            if is_external_tensor(init):
                continue
            try:
                init_arrays[init.name] = numpy_helper.to_array(init)
            except Exception:
                pass

        consumer_map: dict[str, list[onnx.NodeProto]] = {}
        for n in graph.node:
            for inp in n.input:
                consumer_map.setdefault(inp, []).append(n)

        nodes_to_remove: set[str] = set()
        new_initializers: dict[str, onnx.TensorProto] = {}
        modified = False

        for node in graph.node:
            if (
                node.op_type == "Cast"
                and len(node.input) == 1
                and len(node.output) == 1
            ):
                raw_in = node.input[0]
                if raw_in in init_arrays:
                    to_type = 1
                    for attr in node.attribute:
                        if attr.name == "to":
                            to_type = attr.i
                            break
                    raw_arr = init_arrays[raw_in]
                    try:
                        np_dtype = onnx.helper.tensor_dtype_to_np_dtype(to_type)
                        target_arr = raw_arr.astype(np_dtype)
                    except Exception:
                        if to_type == 1:
                            target_arr = raw_arr.astype(np.float32)
                        elif to_type == 10:
                            target_arr = raw_arr.astype(np.float16)
                        elif to_type == 7:
                            target_arr = raw_arr.astype(np.int64)
                        else:
                            target_arr = raw_arr

                    out_name = node.output[0]
                    folded_init = numpy_helper.from_array(target_arr, name=out_name)
                    new_initializers[out_name] = folded_init
                    nodes_to_remove.add(node.name or out_name)
                    modified = True

        if not modified:
            return model

        # Update initializers: remove old inits if no remaining consumers outside nodes_to_remove
        consumed_raw: set[str] = set()

        def collect_consumed(g_proto: onnx.GraphProto) -> None:
            for n in g_proto.node:
                if (n.name or (n.output[0] if n.output else "")) not in nodes_to_remove:
                    for inp in n.input:
                        if inp:
                            consumed_raw.add(inp)
                for attr in n.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH and attr.g:
                        collect_consumed(attr.g)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sub_g in attr.graphs:
                            collect_consumed(sub_g)

        collect_consumed(graph)
        filtered_inits = [
            init
            for init in graph.initializer
            if init.name in consumed_raw and init.name not in new_initializers
        ]
        for folded in new_initializers.values():
            filtered_inits.append(folded)

        del graph.initializer[:]
        graph.initializer.extend(filtered_inits)

        if hasattr(graph, "input"):
            retained_inputs = [
                inp
                for inp in graph.input
                if inp.name in consumed_raw or inp.name not in init_arrays
            ]
            del graph.input[:]
            graph.input.extend(retained_inputs)

        filtered_nodes = [
            n
            for n in graph.node
            if (n.name or n.output[0] if n.output else "") not in nodes_to_remove
            and not (
                n.op_type == "Cast" and n.output and n.output[0] in new_initializers
            )
        ]
        del graph.node[:]
        graph.node.extend(filtered_nodes)

        log.info(
            "Cast-Initializer Folding: Removed %d Cast nodes", len(nodes_to_remove)
        )
        return model

    def apply_cast_conv_weight_folding(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Alias for backward compatibility."""
        return self.apply_cast_initializer_folding(model)

    # -------------------------------------------------------------------------
    # Rule: Identity Arithmetic Elimination
    # -------------------------------------------------------------------------
    def apply_identity_elimination(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Eliminate redundant identity operations (Mul 1.0, Add 0.0, Sub 0.0, Div 1.0, Identity)."""
        graph = model.graph
        const_map: dict[str, np.ndarray] = {}
        for n in graph.node:
            if n.op_type == "Constant":
                for attr in n.attribute:
                    if attr.name == "value":
                        try:
                            const_map[n.output[0]] = numpy_helper.to_array(attr.t)
                        except Exception:
                            pass
        for init in graph.initializer:
            try:
                const_map[init.name] = numpy_helper.to_array(init)
            except Exception:
                pass

        rewrites: dict[str, str] = {}
        identity_drops: set[str] = set()
        graph_outputs = {o.name for o in graph.output}

        for n in graph.node:
            if (
                n.op_type == "Identity"
                and len(n.input) == 1
                and n.output[0] not in graph_outputs
            ):
                rewrites[n.output[0]] = n.input[0]
                identity_drops.add(n.name or n.output[0])
            elif (
                n.op_type == "Mul"
                and len(n.input) == 2
                and n.output[0] not in graph_outputs
            ):
                for i in (0, 1):
                    inp, other = n.input[i], n.input[1 - i]
                    if inp in const_map:
                        v = const_map[inp]
                        if v.size == 1 and float(v.item()) == 1.0:
                            rewrites[n.output[0]] = other
                            identity_drops.add(n.name or n.output[0])
                            break
            elif (
                n.op_type == "Add"
                and len(n.input) == 2
                and n.output[0] not in graph_outputs
            ):
                for i in (0, 1):
                    inp, other = n.input[i], n.input[1 - i]
                    if inp in const_map:
                        v = const_map[inp]
                        if v.size == 1 and float(v.item()) == 0.0:
                            rewrites[n.output[0]] = other
                            identity_drops.add(n.name or n.output[0])
                            break
            elif (
                n.op_type == "Sub"
                and len(n.input) == 2
                and n.output[0] not in graph_outputs
            ):
                inp, other = n.input[1], n.input[0]
                if inp in const_map:
                    v = const_map[inp]
                    if v.size == 1 and float(v.item()) == 0.0:
                        rewrites[n.output[0]] = other
                        identity_drops.add(n.name or n.output[0])
            elif (
                n.op_type == "Div"
                and len(n.input) == 2
                and n.output[0] not in graph_outputs
            ):
                inp, other = n.input[1], n.input[0]
                if inp in const_map:
                    v = const_map[inp]
                    if v.size == 1 and float(v.item()) == 1.0:
                        rewrites[n.output[0]] = other
                        identity_drops.add(n.name or n.output[0])

        if not identity_drops:
            return model

        def canonical(name: str) -> str:
            while name in rewrites:
                name = rewrites[name]
            return name

        new_nodes: list[onnx.NodeProto] = []
        for n in graph.node:
            if (n.name or n.output[0]) in identity_drops:
                continue
            new_n = copy.deepcopy(n)
            for idx, inp in enumerate(new_n.input):
                new_n.input[idx] = canonical(inp)
            new_nodes.append(new_n)

        del graph.node[:]
        graph.node.extend(new_nodes)
        log.info("Identity Elimination: Removed %d identity ops", len(identity_drops))
        return model

    # -------------------------------------------------------------------------
    # Rule: Transpose Ping-Pong & Identity Transpose Cancellation
    # -------------------------------------------------------------------------
    def apply_transpose_cancellation(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Cancel redundant identity transposes and collapse consecutive Transpose pairs."""
        graph = model.graph
        graph_outputs = {o.name for o in graph.output}

        def get_perm(n: onnx.NodeProto) -> list[int] | None:
            for a in n.attribute:
                if a.name == "perm":
                    return list(a.ints)
            return None

        for _ in range(25):
            node_by_output = {out: n for n in graph.node for out in n.output}
            consumer_map: dict[str, list[onnx.NodeProto]] = {}
            for n in graph.node:
                for inp in n.input:
                    consumer_map.setdefault(inp, []).append(n)

            rewrites: dict[str, str] = {}
            nodes_to_drop: set[str] = set()
            modified = False

            for n in graph.node:
                if n.op_type != "Transpose" or len(n.input) != 1 or len(n.output) != 1:
                    continue

                perm = get_perm(n)
                if perm is None:
                    continue

                # Case 1: Standalone identity transpose (e.g. perm = [0, 1, 2])
                if perm == list(range(len(perm))):
                    if n.output[0] not in graph_outputs:
                        rewrites[n.output[0]] = n.input[0]
                        nodes_to_drop.add(n.name or n.output[0])
                        modified = True
                        continue
                    n.op_type = "Identity"
                    del n.attribute[:]
                    modified = True
                    continue

                # Case 2: Consecutive Transpose nodes
                prev_node = node_by_output.get(n.input[0])
                if (
                    prev_node
                    and prev_node.op_type == "Transpose"
                    and len(prev_node.input) == 1
                    and (prev_node.name or prev_node.output[0]) not in nodes_to_drop
                ):
                    p1 = get_perm(prev_node)
                    p2 = perm
                    if p1 is not None and len(p1) == len(p2):
                        # Composed permutation: dim i comes from dim p1[p2[i]] of raw input
                        p_comp = [p1[idx] for idx in p2]
                        if p_comp == list(range(len(p_comp))):
                            if n.output[0] not in graph_outputs:
                                rewrites[n.output[0]] = prev_node.input[0]
                                nodes_to_drop.add(n.name or n.output[0])
                                if (
                                    len(consumer_map.get(prev_node.output[0], [])) <= 1
                                    and prev_node.output[0] not in graph_outputs
                                ):
                                    nodes_to_drop.add(
                                        prev_node.name or prev_node.output[0]
                                    )
                                modified = True
                            else:
                                n.op_type = "Identity"
                                n.input[0] = prev_node.input[0]
                                del n.attribute[:]
                                if (
                                    len(consumer_map.get(prev_node.output[0], [])) <= 1
                                    and prev_node.output[0] not in graph_outputs
                                ):
                                    nodes_to_drop.add(
                                        prev_node.name or prev_node.output[0]
                                    )
                                modified = True
                        elif (
                            len(consumer_map.get(prev_node.output[0], [])) <= 1
                            and prev_node.output[0] not in graph_outputs
                        ):
                            n.input[0] = prev_node.input[0]
                            for a in n.attribute:
                                if a.name == "perm":
                                    del a.ints[:]
                                    a.ints.extend(p_comp)
                            nodes_to_drop.add(prev_node.name or prev_node.output[0])
                            modified = True

            if not modified:
                break

            def canonical(name: str, rewrites_map: dict[str, str] = rewrites) -> str:
                while name in rewrites_map:
                    name = rewrites_map[name]
                return name

            new_nodes: list[onnx.NodeProto] = []
            for n in graph.node:
                if (n.name or n.output[0]) in nodes_to_drop:
                    continue
                new_n = copy.deepcopy(n)
                for idx, inp in enumerate(new_n.input):
                    new_n.input[idx] = canonical(inp)
                new_nodes.append(new_n)

            del graph.node[:]
            graph.node.extend(new_nodes)

        return self.apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Rule: Consecutive Reshape Collapse
    # -------------------------------------------------------------------------
    def apply_reshape_collapsing(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Collapse consecutive Reshape operations: Reshape(X, s1) -> Reshape(..., s2) => Reshape(X, s2)."""
        graph = model.graph
        graph_outputs = {o.name for o in graph.output}

        for _ in range(25):
            node_by_output = {out: n for n in graph.node for out in n.output}
            consumer_map: dict[str, list[onnx.NodeProto]] = {}
            for n in graph.node:
                for inp in n.input:
                    consumer_map.setdefault(inp, []).append(n)

            nodes_to_drop: set[str] = set()
            modified = False

            for n in graph.node:
                if n.op_type != "Reshape" or len(n.input) < 2 or len(n.output) != 1:
                    continue

                prev_node = node_by_output.get(n.input[0])
                if (
                    prev_node
                    and prev_node.op_type == "Reshape"
                    and len(prev_node.input) >= 2
                    and (prev_node.name or prev_node.output[0]) not in nodes_to_drop
                ):
                    interm = prev_node.output[0]
                    if interm not in graph_outputs and len(consumer_map.get(interm, [])) <= 1:
                        n.input[0] = prev_node.input[0]
                        nodes_to_drop.add(prev_node.name or interm)
                        modified = True

            if not modified:
                break

            new_nodes = [
                n for n in graph.node if (n.name or n.output[0]) not in nodes_to_drop
            ]
            del graph.node[:]
            graph.node.extend(new_nodes)

        model = self._simplify_self_shape_reshapes(model)
        model = self._prune_empty_slices_from_concat(model)
        return self.apply_dead_code_elimination(model)

    def _simplify_self_shape_reshapes(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Collapse dynamic Shape->Gather->Unsqueeze->Concat->Reshape into Unsqueeze or Identity."""
        from onnx import helper

        graph = model.graph
        graph_outputs = {o.name for o in graph.output}
        node_by_output = {out: n for n in graph.node for out in n.output if out}
        const_map: dict[str, np.ndarray] = {}
        for init in graph.initializer:
            try:
                const_map[init.name] = numpy_helper.to_array(init)
            except Exception:
                pass
        for n in graph.node:
            if n.op_type == "Constant" and n.output:
                for a in n.attribute:
                    if a.name == "value" and a.HasField("t"):
                        try:
                            const_map[n.output[0]] = numpy_helper.to_array(a.t)
                        except Exception:
                            pass

        def _unwrap_cast(name: str) -> str:
            curr = name
            while curr in node_by_output and node_by_output[curr].op_type == "Cast":
                curr = node_by_output[curr].input[0]
            return curr

        def _match_gathered_dim(name: str) -> tuple[str, int] | None:
            curr = _unwrap_cast(name)
            unsq = node_by_output.get(curr)
            if not unsq or unsq.op_type != "Unsqueeze" or not unsq.input:
                return None
            g = node_by_output.get(_unwrap_cast(unsq.input[0]))
            if not g or g.op_type != "Gather" or len(g.input) < 2:
                return None
            idx_arr = const_map.get(g.input[1])
            if idx_arr is None or idx_arr.size != 1:
                return None
            sh = node_by_output.get(g.input[0])
            if not sh or sh.op_type != "Shape" or not sh.input:
                return None
            return sh.input[0], int(idx_arr.item())

        new_nodes: list[onnx.NodeProto] = []
        nodes_to_drop: set[int] = set()
        replacements: list[onnx.NodeProto] = []
        modified = False

        for n in graph.node:
            if n.op_type != "Reshape" or len(n.input) < 2 or len(n.output) != 1:
                continue
            data_t, shape_t = n.input[0], n.input[1]
            concat = node_by_output.get(_unwrap_cast(shape_t))
            if not concat or concat.op_type != "Concat" or not concat.input:
                continue

            # Map tensor -> perm from data_t if data_t is Transpose(src, perm)
            src_perm_map: dict[str, list[int] | None] = {data_t: None}
            data_prod = node_by_output.get(data_t)
            if data_prod and data_prod.op_type == "Transpose" and data_prod.input:
                perm = next((list(a.ints) for a in data_prod.attribute if a.name == "perm"), None)
                if perm is not None:
                    src_perm_map[data_prod.input[0]] = perm

            # Check if Concat inputs spell out data_t's axes in order with optional inserted 1-dims
            matched_dims: list[int | str] = []
            valid = True
            for cinp in concat.input:
                c_unwrapped = _unwrap_cast(cinp)
                if c_unwrapped in const_map and const_map[c_unwrapped].size == 1 and int(const_map[c_unwrapped].item()) == 1:
                    matched_dims.append("ONE")
                    continue
                gd = _match_gathered_dim(cinp)
                if gd is None:
                    valid = False
                    break
                src_tensor, src_ax = gd
                if src_tensor not in src_perm_map:
                    valid = False
                    break
                perm = src_perm_map[src_tensor]
                data_ax = perm.index(src_ax) if (perm is not None and src_ax in perm) else (src_ax if perm is None else -1)
                if data_ax < 0:
                    valid = False
                    break
                matched_dims.append(data_ax)

            if not valid:
                continue

            # Determine exact rank of data_t (must match gathered axes count!)
            data_rank = len(src_perm_map[data_prod.input[0]]) if (data_prod and data_prod.op_type == "Transpose" and data_prod.input and data_prod.input[0] in src_perm_map and src_perm_map[data_prod.input[0]] is not None) else None
            if data_rank is None:
                for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
                    if vi.name == data_t and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                        data_rank = len(vi.type.tensor_type.shape.dim)
                        break
            axis_seq = [d for d in matched_dims if isinstance(d, int)]
            if not axis_seq or data_rank is None or len(axis_seq) != data_rank or axis_seq != list(range(data_rank)):
                continue

            unsq_axes = [i for i, d in enumerate(matched_dims) if d == "ONE"]
            nodes_to_drop.add(id(n))
            modified = True
            if not unsq_axes:
                replacements.append(
                    helper.make_node("Identity", [data_t], list(n.output), name=f"{n.name}_id")
                )
            else:
                ax_name = f"{n.output[0]}__unsq_axes"
                ax_const = helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=[ax_name],
                    value=numpy_helper.from_array(np.array(unsq_axes, dtype=np.int64), name=ax_name),
                )
                replacements.append(ax_const)
                replacements.append(
                    helper.make_node("Unsqueeze", [data_t, ax_name], list(n.output), name=f"{n.name}_unsq")
                )

        if not modified:
            return model

        for n in graph.node:
            if id(n) in nodes_to_drop:
                continue
            new_nodes.append(n)
        new_nodes.extend(replacements)
        from neuron_toolkit.runtime.runner import _toposort_nodes
        sorted_nodes = _toposort_nodes(new_nodes)
        del graph.node[:]
        graph.node.extend(sorted_nodes)
        return model

    def _prune_empty_slices_from_concat(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Remove provably zero-length Slice(starts[i]==ends[i]) inputs from matching-axis Concat."""
        from onnx import helper

        graph = model.graph
        const_map: dict[str, np.ndarray] = {}
        for init in graph.initializer:
            try:
                const_map[init.name] = numpy_helper.to_array(init)
            except Exception:
                pass
        for n in graph.node:
            if n.op_type == "Constant" and n.output:
                for a in n.attribute:
                    if a.name == "value" and a.HasField("t"):
                        try:
                            const_map[n.output[0]] = numpy_helper.to_array(a.t)
                        except Exception:
                            pass

        zero_slice_axis: dict[str, int] = {}
        for n in graph.node:
            if n.op_type == "Slice" and len(n.input) >= 4 and len(n.output) == 1:
                st = const_map.get(n.input[1])
                en = const_map.get(n.input[2])
                ax = const_map.get(n.input[3])
                if st is not None and en is not None and ax is not None and st.size == 1 and en.size == 1 and ax.size == 1:
                    s_val, e_val = int(st.item()), int(en.item())
                    if s_val == e_val:
                        zero_slice_axis[n.output[0]] = int(ax.item())

        if not zero_slice_axis:
            return model

        for n in graph.node:
            if n.op_type != "Concat" or len(n.input) < 2:
                continue
            c_axis = next((int(a.i) for a in n.attribute if a.name == "axis"), None)
            if c_axis is None:
                continue
            kept = [inp for inp in n.input if zero_slice_axis.get(inp) != c_axis]
            if 1 <= len(kept) < len(n.input):
                if len(kept) == 1:
                    n.op_type = "Identity"
                    del n.attribute[:]
                    n.input[:] = [kept[0]]
                else:
                    n.input[:] = kept
        return model

    # -------------------------------------------------------------------------
    # Rule: Pad into Conv Fusion
    # -------------------------------------------------------------------------
    def apply_pad_conv_fusion(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fuse Pad -> Conv (1D, 2D, 3D) into Conv with combined pads when Pad mode is constant 0."""
        from onnx import helper

        graph = model.graph
        graph_outputs = {o.name for o in graph.output}
        node_by_output = {out: n for n in graph.node for out in n.output if out}
        consumer_map: dict[str, list[onnx.NodeProto]] = {}
        for n in graph.node:
            for inp in n.input:
                if inp:
                    consumer_map.setdefault(inp, []).append(n)

        init_map: dict[str, np.ndarray] = {}
        for init in graph.initializer:
            try:
                init_map[init.name] = numpy_helper.to_array(init)
            except Exception:
                pass
        for n in graph.node:
            if n.op_type == "Constant" and n.output:
                for attr in n.attribute:
                    if attr.name == "value" and attr.HasField("t"):
                        try:
                            init_map[n.output[0]] = numpy_helper.to_array(attr.t)
                        except Exception:
                            pass

        nodes_to_drop: set[int] = set()
        modified = False

        for n in graph.node:
            if n.op_type != "Conv" or len(n.input) < 2:
                continue

            pad_node = node_by_output.get(n.input[0])
            if not pad_node or pad_node.op_type != "Pad":
                continue

            pad_out = pad_node.output[0]
            if pad_out in graph_outputs or len(consumer_map.get(pad_out, [])) > 1:
                continue

            # Verify pad mode is constant (or default)
            pad_mode = "constant"
            for a in pad_node.attribute:
                if a.name == "mode":
                    pad_mode = (
                        a.s.decode("utf-8") if isinstance(a.s, bytes) else str(a.s)
                    )
                    break
            if pad_mode.lower() != "constant":
                continue

            # Check constant value is 0 (if provided)
            if len(pad_node.input) >= 3 and pad_node.input[2]:
                cval_name = pad_node.input[2]
                cval_arr = init_map.get(cval_name)
                if cval_arr is None or cval_arr.size != 1 or float(cval_arr.item()) != 0.0:
                    continue

            # Get pads array from Constant/initializer input or attribute
            raw_pads: list[int] | None = None
            if len(pad_node.input) >= 2 and pad_node.input[1] in init_map:
                raw_pads = [int(v) for v in init_map[pad_node.input[1]].ravel()]
            else:
                for a in pad_node.attribute:
                    if a.name == "pads":
                        raw_pads = [int(v) for v in a.ints]
                        break
            if raw_pads is None:
                continue

            # Determine spatial rank from Conv kernel/weight/pads (1D, 2D, or 3D)
            spatial_rank: int | None = None
            conv_pads: list[int] | None = None
            conv_pad_attr = None
            for a in n.attribute:
                if a.name == "pads":
                    conv_pads = list(a.ints)
                    conv_pad_attr = a
                    spatial_rank = len(conv_pads) // 2
                    break
                if a.name == "kernel_shape" and spatial_rank is None:
                    spatial_rank = len(a.ints)
            if spatial_rank is None and len(n.input) >= 2 and n.input[1] in init_map:
                w_ndim = init_map[n.input[1]].ndim
                if w_ndim >= 3:
                    spatial_rank = w_ndim - 2
            if spatial_rank is None:
                spatial_rank = 2

            full_ndim = spatial_rank + 2
            if len(pad_node.input) >= 4 and pad_node.input[3]:
                axes_name = pad_node.input[3]
                if axes_name not in init_map:
                    continue
                axes_vals = [int(a) for a in init_map[axes_name].ravel()]
                if len(raw_pads) != 2 * len(axes_vals):
                    continue
                begins = [0] * full_ndim
                ends = [0] * full_ndim
                valid_axes = True
                for idx, ax in enumerate(axes_vals):
                    norm_ax = ax if ax >= 0 else ax + full_ndim
                    if norm_ax < 0 or norm_ax >= full_ndim:
                        valid_axes = False
                        break
                    begins[norm_ax] = raw_pads[idx]
                    ends[norm_ax] = raw_pads[idx + len(axes_vals)]
                if not valid_axes:
                    continue
                pads = begins + ends
            else:
                pads = raw_pads

            if len(pads) == 2 * full_ndim:
                if pads[0] != 0 or pads[1] != 0 or pads[full_ndim] != 0 or pads[full_ndim + 1] != 0:
                    continue
                spatial_pad_begins = pads[2:full_ndim]
                spatial_pad_ends = pads[full_ndim + 2 : 2 * full_ndim]
            elif len(pads) == 2 * spatial_rank:
                spatial_pad_begins = pads[:spatial_rank]
                spatial_pad_ends = pads[spatial_rank:]
            else:
                continue

            if any(p < 0 for p in spatial_pad_begins + spatial_pad_ends):
                continue

            if conv_pads is None:
                conv_pads = [0] * (2 * spatial_rank)
            elif len(conv_pads) != 2 * spatial_rank:
                continue

            new_pads = [
                int(
                    conv_pads[i]
                    + (
                        spatial_pad_begins[i]
                        if i < spatial_rank
                        else spatial_pad_ends[i - spatial_rank]
                    )
                )
                for i in range(2 * spatial_rank)
            ]

            # Rewire Conv input[0] to Pad input[0]
            n.input[0] = pad_node.input[0]
            if conv_pad_attr is not None:
                del conv_pad_attr.ints[:]
                conv_pad_attr.ints.extend(new_pads)
            else:
                n.attribute.append(helper.make_attribute("pads", new_pads))

            nodes_to_drop.add(id(pad_node))
            modified = True

        if modified:
            new_nodes = [n for n in graph.node if id(n) not in nodes_to_drop]
            del graph.node[:]
            graph.node.extend(new_nodes)

        return self.apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Rule: Redundant Cast Elimination & TFLite INT64->INT32->INT64 Shape-Chain Elimination
    # -------------------------------------------------------------------------
    def apply_tflite_shape_cast_elimination(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Promote closed TFLite Shape->Cast(INT32)->shape ops->Cast(INT64) chains to INT64."""
        from onnx import helper

        graph = model.graph
        graph_outputs = {o.name for o in graph.output}
        node_by_out = {out: n for n in graph.node for out in n.output if out}
        consumer_map: dict[str, list[onnx.NodeProto]] = {}
        for n in graph.node:
            for inp in n.input:
                if inp:
                    consumer_map.setdefault(inp, []).append(n)

        int_const_info: dict[str, np.ndarray] = {}
        init_by_name: dict[str, onnx.TensorProto] = {}
        for init in graph.initializer:
            if is_external_tensor(init):
                continue
            init_by_name[init.name] = init
            if init.data_type in (onnx.TensorProto.INT32, onnx.TensorProto.INT64):
                try:
                    int_const_info[init.name] = numpy_helper.to_array(init)
                except Exception:
                    pass
        for n in graph.node:
            if n.op_type == "Constant" and n.output:
                for a in n.attribute:
                    if a.name == "value" and a.HasField("t") and not is_external_tensor(a.t):
                        if a.t.data_type in (onnx.TensorProto.INT32, onnx.TensorProto.INT64):
                            try:
                                int_const_info[n.output[0]] = numpy_helper.to_array(a.t)
                            except Exception:
                                pass

        shape_ops = frozenset(
            {"Slice", "Concat", "Gather", "Squeeze", "Unsqueeze", "Add", "Sub", "Mul", "Div", "Identity"}
        )

        # Find all Cast(to=INT32) whose input is natively INT64 (Shape output or INT64 const)
        promotable_tensors: set[str] = set()
        entry_casts: dict[str, onnx.NodeProto] = {}
        for n in graph.node:
            if n.op_type == "Cast" and len(n.input) == 1 and len(n.output) == 1:
                to_t = next((int(a.i) for a in n.attribute if a.name == "to"), 0)
                if to_t != onnx.TensorProto.INT32 or n.output[0] in graph_outputs:
                    continue
                src = n.input[0]
                src_node = node_by_out.get(src)
                is_i64_src = (
                    (src_node is not None and src_node.op_type == "Shape")
                    or (src in int_const_info and int_const_info[src].dtype == np.int64)
                )
                if is_i64_src:
                    promotable_tensors.add(n.output[0])
                    entry_casts[n.output[0]] = n

        if not promotable_tensors:
            return model

        promotable_nodes: dict[str, onnx.NodeProto] = {}
        changed = True
        while changed:
            changed = False
            for n in graph.node:
                if n.op_type not in shape_ops or len(n.output) != 1:
                    continue
                out = n.output[0]
                if out in promotable_tensors or out in graph_outputs:
                    continue
                # Verify all non-constant inputs are already promotable (or Gather data is promotable)
                if n.op_type in ("Gather", "Slice", "Squeeze", "Unsqueeze"):
                    data_in = n.input[0] if n.input else ""
                    if data_in not in promotable_tensors:
                        continue
                    aux_ok = all(
                        (inp in promotable_tensors or inp in int_const_info)
                        for inp in n.input[1:]
                        if inp
                    )
                    if not aux_ok:
                        continue
                else:
                    if not n.input or not all(
                        (inp in promotable_tensors or inp in int_const_info)
                        for inp in n.input
                        if inp
                    ):
                        continue
                promotable_tensors.add(out)
                promotable_nodes[out] = n
                changed = True

        # Check exit consumers: a promotable node/entry_cast is valid to promote iff
        # every consumer of every tensor in its connected promotable component is EITHER
        # another promotable node, a Cast(to=INT64), or a dtype-agnostic shape slot.
        def _is_valid_exit_consumer(tensor_name: str, consumer: onnx.NodeProto, valid_set: set[str]) -> bool:
            if any(o in valid_set for o in consumer.output):
                return True
            if consumer.op_type == "Cast":
                to_t = next((int(a.i) for a in consumer.attribute if a.name == "to"), 0)
                return to_t == onnx.TensorProto.INT64
            if consumer.op_type in ("Reshape", "Expand", "Tile") and len(consumer.input) >= 2:
                return consumer.input[0] != tensor_name and consumer.input[1] == tensor_name
            if consumer.op_type in ("Slice", "Gather", "Squeeze", "Unsqueeze"):
                return bool(consumer.input) and consumer.input[0] != tensor_name and tensor_name in consumer.input[1:]
            return False

        # Prune away any promotable tensor whose consumers violate INT64 exit soundness
        valid_promoted = set(promotable_tensors)
        pruned = True
        while pruned:
            pruned = False
            for t in list(valid_promoted):
                if t in graph_outputs:
                    valid_promoted.discard(t)
                    pruned = True
                    continue
                for cons in consumer_map.get(t, []):
                    if not _is_valid_exit_consumer(t, cons, valid_promoted):
                        valid_promoted.discard(t)
                        pruned = True
                        break
            # Re-verify dependencies after pruning upstream
            for t in list(valid_promoted):
                if t in entry_casts:
                    continue
                pn = promotable_nodes.get(t)
                if pn is None:
                    valid_promoted.discard(t)
                    pruned = True
                    continue
                if pn.op_type in ("Gather", "Slice", "Squeeze", "Unsqueeze"):
                    if pn.input[0] not in valid_promoted or not all(
                        (i in valid_promoted or i in int_const_info) for i in pn.input[1:] if i
                    ):
                        valid_promoted.discard(t)
                        pruned = True
                elif not all((i in valid_promoted or i in int_const_info) for i in pn.input if i):
                    valid_promoted.discard(t)
                    pruned = True

        # Only rewrite if there is at least one entry Cast(INT32) with valid downstream users
        active_entries = {t: entry_casts[t] for t in valid_promoted if t in entry_casts}
        if not active_entries:
            return model

        rewrites: dict[str, str] = {t: c.input[0] for t, c in active_entries.items()}
        new_const_nodes: list[onnx.NodeProto] = []
        promoted_consts: dict[str, str] = {}
        nodes_to_drop: set[int] = {id(c) for c in active_entries.values()}
        modified = False

        # Promote internal INT32 constants & rewrite consumers cleanly
        active_nodes = [entry_casts[t] for t in active_entries] + [
            promotable_nodes[t] for t in valid_promoted if t in promotable_nodes
        ]
        active_node_ids = {id(n) for n in active_nodes}

        for n in graph.node:
            # Promote Cast(to=INT64) consuming a valid_promoted tensor -> Identity
            if n.op_type == "Cast" and n.input and n.input[0] in valid_promoted:
                n.op_type = "Identity"
                del n.attribute[:]
                modified = True

            # Rewrite inputs for active internal nodes and all consumers of active entries
            for idx, inp in enumerate(list(n.input)):
                if inp in rewrites:
                    n.input[idx] = rewrites[inp]
                    modified = True
                elif (
                    id(n) in active_node_ids
                    and inp in int_const_info
                    and int_const_info[inp].dtype == np.int32
                ):
                    if inp not in promoted_consts:
                        promo_name = f"{inp}_i64"
                        if promo_name not in init_by_name and promo_name not in int_const_info:
                            promo_arr = int_const_info[inp].astype(np.int64)
                            new_const_nodes.append(
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[promo_name],
                                    name=f"const_{promo_name}",
                                    value=numpy_helper.from_array(promo_arr, name=promo_name),
                                )
                            )
                            int_const_info[promo_name] = promo_arr
                        promoted_consts[inp] = promo_name
                    n.input[idx] = promoted_consts[inp]
                    modified = True

        if not modified:
            return model

        kept = [n for n in graph.node if id(n) not in nodes_to_drop]
        from neuron_toolkit.runtime.runner import _toposort_nodes

        sorted_nodes = _toposort_nodes(new_const_nodes + kept)
        del graph.node[:]
        graph.node.extend(sorted_nodes)
        log.info("TFLite Shape-Cast Elimination: Promoted %d INT32 entry casts to INT64", len(active_entries))
        return self.apply_dead_code_elimination(model)

    def apply_redundant_cast_elimination(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Eliminate chained and no-op Cast ops using inferred scalar/shape dtypes."""
        from onnx import onnx_pb
        from neuron_toolkit.compiler.rewriter import get_analysis_context

        graph = model.graph
        graph_outputs = {o.name for o in graph.output}

        # First remove provably no-op Cast(X -> same dtype of X)
        analysis = get_analysis_context(model, run_shape_inference=False)
        known_dtypes: dict[str, int] = dict(analysis.tensor_dtypes)
        for name, arr in analysis.init_arrays.items():
            try:
                known_dtypes[name] = int(onnx.helper.np_dtype_to_tensor_dtype(arr.dtype))
            except Exception:
                pass

        for n in graph.node:
            if not n.output:
                continue
            out0 = n.output[0]
            if n.op_type in ("Shape", "Size"):
                known_dtypes[out0] = onnx_pb.TensorProto.INT64
            elif n.op_type == "Cast" and n.input:
                to_t = next((int(a.i) for a in n.attribute if a.name == "to"), 0)
                if to_t:
                    if known_dtypes.get(n.input[0]) == to_t and len(n.input) == 1:
                        n.op_type = "Identity"
                        del n.attribute[:]
                    else:
                        known_dtypes[out0] = to_t
            elif n.op_type in ("Identity", "Reshape", "Slice", "Gather", "Squeeze", "Unsqueeze", "Transpose", "Tile", "Expand"):
                if n.input and n.input[0] in known_dtypes:
                    known_dtypes[out0] = known_dtypes[n.input[0]]
            elif n.op_type == "Concat" and n.input:
                dts = {known_dtypes.get(inp) for inp in n.input if inp}
                if len(dts) == 1:
                    dt_only = next(iter(dts))
                    if dt_only is not None:
                        known_dtypes[out0] = dt_only
            elif n.op_type in ("Add", "Sub", "Mul", "Div") and len(n.input) == 2:
                d0 = known_dtypes.get(n.input[0])
                d1 = known_dtypes.get(n.input[1])
                if d0 is not None and d0 == d1:
                    known_dtypes[out0] = d0

        for _ in range(3):
            node_by_output = {out: n for n in graph.node for out in n.output}
            consumer_map: dict[str, list[onnx.NodeProto]] = {}
            for n in graph.node:
                for inp in n.input:
                    consumer_map.setdefault(inp, []).append(n)

            nodes_to_drop: set[str] = set()
            modified = False

            for n in graph.node:
                if n.op_type != "Cast" or len(n.input) != 1 or len(n.output) != 1:
                    continue

                prev_node = node_by_output.get(n.input[0])
                if (
                    prev_node
                    and prev_node.op_type == "Cast"
                    and len(prev_node.input) == 1
                    and len(prev_node.output) == 1
                    and (prev_node.name or prev_node.output[0]) not in nodes_to_drop
                ):
                    interm = prev_node.output[0]
                    if (
                        interm not in graph_outputs
                        and len(consumer_map.get(interm, [])) <= 1
                    ):
                        n.input[0] = prev_node.input[0]
                        nodes_to_drop.add(prev_node.name or interm)
                        modified = True

            if not modified:
                break

            new_nodes = [
                n for n in graph.node if (n.name or n.output[0]) not in nodes_to_drop
            ]
            del graph.node[:]
            graph.node.extend(new_nodes)

        return self.apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Rule: Squeeze / Unsqueeze Cancellation
    # -------------------------------------------------------------------------
    def apply_squeeze_unsqueeze_cancellation(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Cancel matching Unsqueeze immediately followed by Squeeze along the same axes."""
        graph = model.graph
        graph_outputs = {o.name for o in graph.output}
        init_map = {
            init.name: numpy_helper.to_array(init) for init in graph.initializer
        }

        for _ in range(3):
            node_by_output = {out: n for n in graph.node for out in n.output}
            consumer_map: dict[str, list[onnx.NodeProto]] = {}
            for n in graph.node:
                for inp in n.input:
                    consumer_map.setdefault(inp, []).append(n)

            rewrites: dict[str, str] = {}
            nodes_to_drop: set[str] = set()
            modified = False

            def get_axes(node: onnx.NodeProto) -> list[int] | None:
                if len(node.input) >= 2 and node.input[1] in init_map:
                    return [int(x) for x in init_map[node.input[1]].flatten()]
                for a in node.attribute:
                    if a.name == "axes":
                        return list(a.ints)
                return None

            for n in graph.node:
                if n.op_type != "Squeeze" or len(n.input) < 1:
                    continue

                prev_node = node_by_output.get(n.input[0])
                if (
                    prev_node
                    and prev_node.op_type == "Unsqueeze"
                    and (prev_node.name or prev_node.output[0]) not in nodes_to_drop
                ):
                    interm = prev_node.output[0]
                    if interm not in graph_outputs:
                        axes_sq = get_axes(n)
                        axes_unsq = get_axes(prev_node)
                        if (
                            axes_sq is not None
                            and axes_unsq is not None
                            and sorted(axes_sq) == sorted(axes_unsq)
                        ):
                            rewrites[n.output[0]] = prev_node.input[0]
                            nodes_to_drop.add(n.name or n.output[0])
                            if len(consumer_map.get(interm, [])) <= 1:
                                nodes_to_drop.add(prev_node.name or interm)
                            modified = True

            if not modified:
                break

            def canonical(name: str) -> str:
                while name in rewrites:
                    name = rewrites[name]
                return name

            new_nodes = []
            for n in graph.node:
                if (n.name or n.output[0]) in nodes_to_drop:
                    continue
                new_n = copy.deepcopy(n)
                for idx, inp in enumerate(new_n.input):
                    new_n.input[idx] = canonical(inp)
                new_nodes.append(new_n)
            del graph.node[:]
            graph.node.extend(new_nodes)

        return self.apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Rule: onnxslim-Style Algebraic & Structural Cleanups
    # -------------------------------------------------------------------------
    def apply_algebraic_structure_cleanup(
        self, model: onnx.ModelProto, context: CompilerContext | None = None
    ) -> onnx.ModelProto:
        """Flatten Concat, collapse static Gather(Concat/Shape), no-op Slice/Pad, static Where, eval Dropout."""
        from onnx import helper
        from neuron_toolkit.compiler.rewriter import get_analysis_context

        graph = model.graph
        analysis = get_analysis_context(model, context, run_shape_inference=False)
        node_by_out = analysis.node_by_output
        consumer_map = analysis.consumer_map
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs
        tensor_shapes = analysis.tensor_shapes

        modified = False
        extra_consts: list[onnx.NodeProto] = []
        drop_ids: set[int] = set()

        for n in graph.node:
            if (
                n.domain not in ("", "ai.onnx")
                and n.op_type not in ("QuantizedLinear", "DynamicQuantLinear", "DynamicQuantizeMatMul", "Linear")
            ) or not n.output:
                continue
            out0 = n.output[0]

            # 1. Single-input Concat -> Identity
            if n.op_type == "Concat" and len(n.input) == 1:
                n.op_type = "Identity"
                del n.attribute[:]
                modified = True

            # 2. Nested Concat flattening on matching axis & empty Slice omission
            elif n.op_type == "Concat" and len(n.input) >= 2:
                axis = next((int(a.i) for a in n.attribute if a.name == "axis"), None)
                if axis is not None:
                    new_inputs: list[str] = []
                    changed_here = False
                    for inp in n.input:
                        p = node_by_out.get(inp)
                        # Drop provably zero-length Slice(starts==ends along Concat axis)
                        if (
                            p is not None
                            and p.op_type == "Slice"
                            and len(p.input) >= 3
                            and inp not in graph_outputs
                            and len(consumer_map.get(inp, [])) == 1
                        ):
                            st_a = init_arrays.get(p.input[1])
                            en_a = init_arrays.get(p.input[2])
                            ax_a = init_arrays.get(p.input[3]) if len(p.input) >= 4 and p.input[3] else None
                            if (
                                st_a is not None
                                and en_a is not None
                                and st_a.size == 1
                                and en_a.size == 1
                                and int(st_a.item()) == int(en_a.item())
                            ):
                                s_ax = int(ax_a.item()) if ax_a is not None and ax_a.size == 1 else 0
                                p_sh = tensor_shapes.get(p.input[0])
                                in_sh_slice = tensor_shapes.get(inp)
                                has_zero_cat_dim = False
                                if in_sh_slice:
                                    n_ax = axis if axis >= 0 else axis + len(in_sh_slice)
                                    if 0 <= n_ax < len(in_sh_slice) and in_sh_slice[n_ax] == 0:
                                        has_zero_cat_dim = True
                                norm_s_ax = s_ax if s_ax >= 0 else (s_ax + len(p_sh) if p_sh else s_ax)
                                norm_c_ax = axis if axis >= 0 else (axis + len(p_sh) if p_sh else axis)
                                if (
                                    has_zero_cat_dim
                                    or s_ax == axis
                                    or (p_sh and norm_s_ax == norm_c_ax)
                                    or (axis == -1 and s_ax > 0)
                                ):
                                    drop_ids.add(id(p))
                                    changed_here = True
                                    continue
                        if (
                            p is not None
                            and p.op_type == "Concat"
                            and next((int(a.i) for a in p.attribute if a.name == "axis"), None) == axis
                            and inp not in graph_outputs
                            and len(consumer_map.get(inp, [])) == 1
                        ):
                            new_inputs.extend(p.input)
                            drop_ids.add(id(p))
                            changed_here = True
                        else:
                            new_inputs.append(inp)
                    if changed_here:
                        if len(new_inputs) == 1:
                            n.op_type = "Identity"
                            del n.attribute[:]
                            n.input[:] = new_inputs
                        elif len(new_inputs) >= 2:
                            n.input[:] = new_inputs
                        modified = True

            # 3. Eval Dropout(ratio=0 or training_mode=False) -> Identity
            elif n.op_type == "Dropout" and len(n.input) >= 1:
                mask_used = len(n.output) > 1 and n.output[1] and (
                    n.output[1] in graph_outputs or bool(consumer_map.get(n.output[1]))
                )
                if not mask_used:
                    training = False
                    if len(n.input) >= 3 and n.input[2] in init_arrays:
                        training = bool(init_arrays[n.input[2]].item())
                    ratio = 0.5
                    for a in n.attribute:
                        if a.name == "ratio":
                            ratio = float(a.f)
                    if len(n.input) >= 2 and n.input[1] in init_arrays:
                        ratio = float(init_arrays[n.input[1]].item())
                    if not training or ratio == 0.0:
                        n.op_type = "Identity"
                        del n.attribute[:]
                        n.input[:] = [n.input[0]]
                        if len(n.output) > 1:
                            del n.output[1:]
                        modified = True

            # 4. No-op Pad (all pads == 0) -> Identity
            elif n.op_type == "Pad" and len(n.input) >= 1:
                pads_arr = init_arrays.get(n.input[1]) if len(n.input) >= 2 else None
                if pads_arr is None:
                    p_attr = next((list(a.ints) for a in n.attribute if a.name == "pads"), None)
                    if p_attr is not None and all(v == 0 for v in p_attr):
                        n.op_type = "Identity"
                        del n.attribute[:]
                        n.input[:] = [n.input[0]]
                        modified = True
                elif np.all(pads_arr == 0):
                    n.op_type = "Identity"
                    del n.attribute[:]
                    n.input[:] = [n.input[0]]
                    modified = True

            # 5. No-op Slice (starts=0, steps=1, ends>=dim or INT64_MAX) -> Identity
            elif n.op_type == "Slice" and len(n.input) >= 3:
                st = init_arrays.get(n.input[1])
                en = init_arrays.get(n.input[2])
                ax = init_arrays.get(n.input[3]) if len(n.input) >= 4 and n.input[3] else None
                sp = init_arrays.get(n.input[4]) if len(n.input) >= 5 and n.input[4] else None
                in_sh = tensor_shapes.get(n.input[0])
                if st is not None and en is not None and st.size == en.size:
                    starts = [int(v) for v in st.reshape(-1)]
                    ends = [int(v) for v in en.reshape(-1)]
                    steps = [int(v) for v in sp.reshape(-1)] if sp is not None else [1] * len(starts)
                    axes = (
                        [int(v) for v in ax.reshape(-1)]
                        if ax is not None
                        else list(range(len(starts)))
                    )
                    if len(steps) == len(starts) and len(axes) == len(starts):
                        is_noop = True
                        for s_i, e_i, a_i, stp_i in zip(starts, ends, axes, steps):
                            if s_i != 0 or stp_i != 1:
                                is_noop = False
                                break
                            if e_i >= 9223372036854775000 or e_i >= 2147483647:
                                continue
                            if in_sh:
                                norm_ax = a_i if a_i >= 0 else a_i + len(in_sh)
                                if 0 <= norm_ax < len(in_sh) and isinstance(in_sh[norm_ax], int) and e_i >= int(in_sh[norm_ax]):
                                    continue
                            is_noop = False
                            break
                        if is_noop:
                            n.op_type = "Identity"
                            del n.attribute[:]
                            n.input[:] = [n.input[0]]
                            modified = True

            # 6. Static boolean Where -> Identity when shape matches
            elif n.op_type == "Where" and len(n.input) == 3 and n.input[0] in init_arrays:
                cond_arr = init_arrays[n.input[0]]
                if cond_arr.size == 1 or np.all(cond_arr == bool(cond_arr.flat[0])):
                    chosen = n.input[1] if bool(cond_arr.flat[0]) else n.input[2]
                    ch_sh = tensor_shapes.get(chosen)
                    out_sh = tensor_shapes.get(out0)
                    if ch_sh is not None and out_sh is not None and ch_sh == out_sh:
                        n.op_type = "Identity"
                        del n.attribute[:]
                        n.input[:] = [chosen]
                        modified = True

            # 7. Gather on static Concat (1-elem components) or concrete Shape -> bypass / Constant
            elif n.op_type == "Gather" and len(n.input) >= 2 and out0 not in graph_outputs:
                axis = next((int(a.i) for a in n.attribute if a.name == "axis"), 0)
                idx_arr = init_arrays.get(n.input[1])
                data_p = node_by_out.get(n.input[0])
                if axis == 0 and idx_arr is not None and idx_arr.size == 1:
                    idx_v = int(idx_arr.item())
                    if (
                        data_p is not None
                        and data_p.op_type == "Shape"
                        and data_p.input
                        and (x_sh := tensor_shapes.get(data_p.input[0])) is not None
                    ):
                        norm_i = idx_v if idx_v >= 0 else idx_v + len(x_sh)
                        if 0 <= norm_i < len(x_sh) and isinstance(x_sh[norm_i], int) and x_sh[norm_i] > 0:
                            arr_dtype = np.int64
                            val_arr = np.array(int(x_sh[norm_i]), dtype=arr_dtype)
                            if idx_arr.ndim >= 1:
                                val_arr = np.full(idx_arr.shape, int(x_sh[norm_i]), dtype=arr_dtype)
                            n.op_type = "Constant"
                            del n.input[:]
                            del n.attribute[:]
                            n.attribute.append(
                                helper.make_attribute("value", numpy_helper.from_array(val_arr, name=f"const_{out0}"))
                            )
                            init_arrays[out0] = val_arr
                            modified = True
                    elif data_p is not None and data_p.op_type == "Concat" and idx_arr.ndim == 0:
                        cat_ax = next((int(a.i) for a in data_p.attribute if a.name == "axis"), 0)
                        if cat_ax == 0 and all(
                            tensor_shapes.get(ci) == [1] for ci in data_p.input if ci
                        ):
                            norm_i = idx_v if idx_v >= 0 else idx_v + len(data_p.input)
                            if 0 <= norm_i < len(data_p.input):
                                elem = data_p.input[norm_i]
                                elem_p = node_by_out.get(elem)
                                if elem_p is not None and elem_p.op_type == "Unsqueeze" and elem_p.input:
                                    n.op_type = "Identity"
                                    del n.attribute[:]
                                    n.input[:] = [elem_p.input[0]]
                                    modified = True

            # 8. Concrete Shape(x) -> Constant when all dims of x are known positive ints
            elif n.op_type == "Shape" and len(n.input) == 1 and out0 not in graph_outputs:
                x_sh = tensor_shapes.get(n.input[0])
                if x_sh and all(isinstance(d, int) and d > 0 for d in x_sh):
                    start = next((int(a.i) for a in n.attribute if a.name == "start"), 0)
                    end = next((int(a.i) for a in n.attribute if a.name == "end"), None)
                    vals = [int(d) for d in x_sh[start:end]]
                    arr = np.array(vals, dtype=np.int64)
                    n.op_type = "Constant"
                    del n.input[:]
                    del n.attribute[:]
                    n.attribute.append(helper.make_attribute("value", numpy_helper.from_array(arr, name=f"shape_{out0}")))
                    init_arrays[out0] = arr
                    modified = True

            # 9. Dynamic Unsqueeze via Reshape(x, Concat([1], Unsqueeze(Gather(Shape(x), 0..r-1)))) -> Unsqueeze(x, [0])
            elif (
                n.op_type == "Reshape"
                and len(n.input) >= 2
                and (cat_n := node_by_out.get(n.input[1])) is not None
                and cat_n.op_type == "Concat"
                and len(cat_n.input) >= 3
                and cat_n.input[0] in init_arrays
                and init_arrays[cat_n.input[0]].size == 1
                and int(init_arrays[cat_n.input[0]].item()) == 1
            ):
                # Check remaining Concat inputs trace to Gather(Shape(x), 0), Gather(Shape(x), 1), ... in order
                matched_sh = True
                expected_sh_node = None
                for k_idx, c_inp in enumerate(cat_n.input[1:]):
                    unsq = node_by_out.get(c_inp)
                    if unsq is None or unsq.op_type != "Unsqueeze" or not unsq.input:
                        matched_sh = False
                        break
                    gat = node_by_out.get(unsq.input[0])
                    if gat is None or gat.op_type != "Gather" or len(gat.input) < 2:
                        matched_sh = False
                        break
                    idx_a = init_arrays.get(gat.input[1])
                    if idx_a is None or idx_a.size != 1 or int(idx_a.item()) != k_idx:
                        matched_sh = False
                        break
                    sh_n = node_by_out.get(gat.input[0])
                    if sh_n is None or sh_n.op_type != "Shape" or not sh_n.input or sh_n.input[0] != n.input[0]:
                        matched_sh = False
                        break
                    expected_sh_node = sh_n
                if matched_sh and expected_sh_node is not None:
                    ax0_name = f"const_unsq0_{out0}"
                    if ax0_name not in init_arrays:
                        ax0_arr = np.array([0], dtype=np.int64)
                        extra_consts.append(
                            helper.make_node("Constant", [], [ax0_name], name=ax0_name, value=numpy_helper.from_array(ax0_arr, name=ax0_name))
                        )
                        init_arrays[ax0_name] = ax0_arr
                    n.op_type = "Unsqueeze"
                    del n.attribute[:]
                    n.input[:] = [n.input[0], ax0_name]
                    modified = True

            # 10. Unwrap rank-flattening Reshape(x_nd, [-1, K]) -> LayerNormalization(axis=-1) / Linear/QLinear -> Reshape(y_2d, sh_nd)
            elif (
                n.op_type in ("LayerNormalization", "QuantizedLinear", "DynamicQuantLinear", "DynamicQuantizeMatMul", "Linear", "MatMul")
                and len(n.input) >= 2
                and out0 not in graph_outputs
                and len(consumer_map.get(out0, [])) == 1
                and consumer_map[out0][0].op_type == "Reshape"
                and (r1 := node_by_out.get(n.input[0])) is not None
                and r1.op_type == "Reshape"
                and len(r1.input) >= 2
                and len(consumer_map.get(r1.output[0], [])) == 1
                and r1.output[0] not in graph_outputs
            ):
                if n.op_type == "LayerNormalization" and next((int(a.i) for a in n.attribute if a.name == "axis"), -1) != -1:
                    continue
                r2 = consumer_map[out0][0]
                x_orig = r1.input[0]
                # Ensure r1 flattens [D0, D1, D2] -> [..., K] (const [-1, K] OR 2-elem shape) and r2 restores leading dims of x_orig (or another matching tensor)
                r1_sh_const = init_arrays.get(r1.input[1])
                r1_sh_p = node_by_out.get(r1.input[1])
                is_2d_flatten = (
                    (r1_sh_const is not None and r1_sh_const.size == 2)
                    or (r1_sh_p is not None and r1_sh_p.op_type == "Concat" and len(r1_sh_p.input) == 2)
                    or (r1.input[1] not in node_by_out and r1.input[1] not in init_arrays)
                )
                r2_cat = node_by_out.get(r2.input[1])
                sh_r1_in = tensor_shapes.get(x_orig)
                sh_r2_out = tensor_shapes.get(r2.output[0])
                restores_prefix = False
                if (
                    sh_r1_in
                    and sh_r2_out
                    and len(sh_r1_in) == len(sh_r2_out) >= 3
                    and sh_r1_in[:-1] == sh_r2_out[:-1]
                ):
                    restores_prefix = True
                elif (
                    r2_cat is not None
                    and r2_cat.op_type == "Concat"
                    and len(r2_cat.input) >= 2
                    and all(node_by_out.get(ci) and node_by_out[ci].op_type == "Slice" for ci in r2_cat.input[:-1])
                ):
                    # Verify prefix Slice chain derives directly from a tensor whose shape matches x_orig prefix (same node or downstream Reshape)
                    src_shapes = {
                        node_by_out[node_by_out[ci].input[0]].input[0]
                        for ci in r2_cat.input[:-1]
                        if node_by_out[ci].input and node_by_out.get(node_by_out[ci].input[0]) and node_by_out[node_by_out[ci].input[0]].op_type == "Shape"
                    }
                    # Walk up x_orig through LayerNormalization / Reshape to see if it shares the same base 3D tensor
                    x_roots = {x_orig}
                    cur_x = x_orig
                    for _ in range(3):
                        px = node_by_out.get(cur_x)
                        if px and px.input:
                            x_roots.add(px.input[0])
                            cur_x = px.input[0]
                        else:
                            break
                    if src_shapes & x_roots:
                        restores_prefix = True

                if is_2d_flatten and restores_prefix:
                    n.input[0] = x_orig
                    n.output[0] = r2.output[0]
                    drop_ids.add(id(r1))
                    drop_ids.add(id(r2))
                    modified = True

        if drop_ids:
            kept_nodes = [gn for gn in graph.node if id(gn) not in drop_ids]
            del graph.node[:]
            graph.node.extend(extra_consts + kept_nodes)
        elif extra_consts:
            graph.node.extend(extra_consts)

        if modified:
            return self.apply_identity_elimination(self.apply_dead_code_elimination(model))
        return model

    # -------------------------------------------------------------------------
    # Rule: Common Subexpression Elimination (CSE)
    # -------------------------------------------------------------------------
    def apply_common_subexpression_elimination(
        self, model: onnx.ModelProto
    ) -> onnx.ModelProto:
        """Deduplicate identical deterministic subexpressions across the graph."""
        from neuron_toolkit.compiler.rewriter import get_analysis_context

        graph = model.graph
        rewrites: dict[str, str] = {}
        nodes_to_drop: set[str] = set()
        graph_outputs = {o.name for o in graph.output}
        analysis = get_analysis_context(model, run_shape_inference=False)
        sym_values = analysis.sym_values
        tensor_dtypes = analysis.tensor_dtypes

        # Step 1: Constant Deduplication (skip external/huge payloads)
        const_val_map: dict[tuple[str, tuple[int, ...], bytes], str] = {}
        for n in graph.node:
            if n.op_type == "Constant":
                for attr in n.attribute:
                    if attr.name == "value" and attr.HasField("t") and not is_external_tensor(attr.t):
                        if attr.t.dims and int(np.prod(list(attr.t.dims))) > 4_000_000:
                            continue
                        try:
                            arr = numpy_helper.to_array(attr.t)
                            key = (arr.dtype.str, tuple(arr.shape), arr.tobytes())
                            if key in const_val_map:
                                if n.output and n.output[0] not in graph_outputs:
                                    rewrites[n.output[0]] = const_val_map[key]
                                    nodes_to_drop.add(n.name or n.output[0])
                            else:
                                const_val_map[key] = n.output[0]
                        except Exception:
                            pass

        # Step 1b: Symbolic Shape Expression Aliasing (e.g., identical dynamic RoPE Gather(Shape(Q/K)))
        shape_sym_map: dict[tuple[int | None, tuple[Any, ...]], str] = {}
        shape_expr_ops = {"Shape", "Gather", "Slice", "Unsqueeze", "Squeeze", "Concat"}
        for n in graph.node:
            if n.op_type in shape_expr_ops and len(n.output) == 1 and (n.name or n.output[0]) not in nodes_to_drop:
                out0 = n.output[0]
                if n.op_type != "Shape" and (not n.input or n.input[0] not in sym_values):
                    continue
                sv = sym_values.get(out0)
                if sv and not any(v is None or (isinstance(v, str) and v.startswith("unk__")) for v in sv):
                    dt = tensor_dtypes.get(out0)
                    sh_len = len(analysis.tensor_shapes.get(out0, []))
                    skey = (dt, (sh_len, tuple(sv)))
                    if skey in shape_sym_map and out0 not in graph_outputs:
                        rewrites[out0] = shape_sym_map[skey]
                        nodes_to_drop.add(n.name or out0)
                    else:
                        shape_sym_map[skey] = out0

        def canonical(name: str) -> str:
            while name in rewrites:
                name = rewrites[name]
            return name

        # Step 2: Cascading CSE on deterministic pure operations (including RoPE Cos/Sin)
        pure_ops = {
            "Shape",
            "Gather",
            "Unsqueeze",
            "Concat",
            "Squeeze",
            "Slice",
            "Cast",
            "Reshape",
            "Transpose",
            "Expand",
            "Cos",
            "Sin",
            "Sqrt",
            "Reciprocal",
            "Equal",
            "Not",
        }
        for _ in range(25):
            sig_map: dict[
                tuple[str, tuple[str, ...], tuple[tuple[str, Any], ...]], str
            ] = {}
            new_drops = 0
            for n in graph.node:
                if (n.name or n.output[0]) in nodes_to_drop:
                    continue
                c_inputs = tuple(canonical(inp) for inp in n.input)
                if n.op_type in pure_ops and len(n.output) == 1:
                    attrs = tuple(
                        sorted(
                            (
                                a.name,
                                (
                                    a.i
                                    if a.type == onnx.AttributeProto.INT
                                    else tuple(a.ints)
                                    if a.type == onnx.AttributeProto.INTS
                                    else a.f
                                    if a.type == onnx.AttributeProto.FLOAT
                                    else tuple(a.floats)
                                    if a.type == onnx.AttributeProto.FLOATS
                                    else a.s
                                    if a.type == onnx.AttributeProto.STRING
                                    else str(a)
                                ),
                            )
                            for a in n.attribute
                        )
                    )
                    sig = (n.op_type, c_inputs, attrs)
                    if sig in sig_map and n.output[0] not in graph_outputs:
                        rewrites[n.output[0]] = sig_map[sig]
                        nodes_to_drop.add(n.name or n.output[0])
                        new_drops += 1
                    else:
                        sig_map[sig] = n.output[0]
            if new_drops == 0:
                break

        if not nodes_to_drop:
            return model

        rewritten_nodes: list[onnx.NodeProto] = []
        for n in graph.node:
            if (n.name or n.output[0]) in nodes_to_drop:
                continue
            new_n = copy.deepcopy(n)
            for idx, inp in enumerate(new_n.input):
                new_n.input[idx] = canonical(inp)
            rewritten_nodes.append(new_n)

        del graph.node[:]
        graph.node.extend(rewritten_nodes)
        log.info(
            "Common Subexpression Elimination: Removed %d duplicate ops",
            len(nodes_to_drop),
        )
        return self.apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Rule: Dead Code Elimination (DCE)
    # -------------------------------------------------------------------------
    def apply_dead_code_elimination(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Remove unused unreachable nodes whose outputs have no consumers."""
        graph = model.graph
        graph_outputs = {o.name for o in graph.output}

        def collect_used_inputs(nodes) -> set[str]:
            used = set()
            for n in nodes:
                for inp in n.input:
                    used.add(inp)
                for attr in n.attribute:
                    if attr.HasField("g"):
                        used.update(collect_used_inputs(attr.g.node))
                    for sub_g in attr.graphs:
                        used.update(collect_used_inputs(sub_g.node))
            return used

        for _ in range(25):
            used_outputs = set(graph_outputs)
            used_outputs.update(collect_used_inputs(graph.node))

            surviving = [
                n
                for n in graph.node
                if any(out in used_outputs for out in n.output)
                or any(out in graph_outputs for out in n.output)
            ]
            if len(surviving) == len(graph.node):
                break
            del graph.node[:]
            graph.node.extend(surviving)

        # Prune unused initializers whose values are not consumed by any node or function
        all_used_inputs = collect_used_inputs(graph.node)
        for fn in model.functions:
            all_used_inputs.update(collect_used_inputs(fn.node))
        filtered_inits = [
            i
            for i in graph.initializer
            if i.name in all_used_inputs or i.name in graph_outputs
        ]
        del graph.initializer[:]
        graph.initializer.extend(filtered_inits)

        return model

    def prune_unused_functions(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Remove dead FunctionProtos not transitively referenced by graph nodes."""
        if not model.functions:
            return model
        fn_map = {(f.domain or "", f.name): f for f in model.functions}
        referenced: set[tuple[str, str]] = set()
        queue: list[tuple[str, str]] = []

        def _scan_nodes(nodes: Any) -> None:
            for n in nodes:
                key = (n.domain or "", n.op_type)
                if key in fn_map and key not in referenced:
                    referenced.add(key)
                    queue.append(key)
                for attr in n.attribute:
                    if attr.HasField("g"):
                        _scan_nodes(attr.g.node)
                    for sg in attr.graphs:
                        _scan_nodes(sg.node)

        _scan_nodes(model.graph.node)
        while queue:
            cur_key = queue.pop(0)
            _scan_nodes(fn_map[cur_key].node)

        if len(referenced) < len(model.functions):
            kept_funcs = [
                f for f in model.functions if (f.domain or "", f.name) in referenced
            ]
            removed = len(model.functions) - len(kept_funcs)
            del model.functions[:]
            model.functions.extend(kept_funcs)
            log.info("Function DCE: Pruned %d unused FunctionProtos", removed)

        return model

    def optimize_function_bodies(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Simplify internal node graphs inside every FunctionProto and deduplicate identical defs."""
        if not model.functions:
            return model

        from onnx import helper
        from neuron_toolkit.compiler.architectures.fingerprint import (
            FUNCTION_DOMAIN,
            canonical_toposort_nodes,
            compute_subgraph_fingerprint,
        )

        total_before = 0
        total_after = 0

        for fn in model.functions:
            if len(fn.node) <= 1:
                continue
            # Preserve functions that forward attributes with ref_attr_name on rewrite-sensitive ops
            has_ref_attrs = any(
                a.HasField("ref_attr_name") and bool(a.ref_attr_name)
                for n in fn.node
                for a in n.attribute
                if n.op_type in ("Cast", "Transpose", "Concat", "Reshape", "Slice", "Pad")
            )
            if has_ref_attrs:
                continue

            total_before += len(fn.node)
            f_in = [helper.make_tensor_value_info(name, onnx.TensorProto.UNDEFINED, None) for name in fn.input]
            f_out = [helper.make_tensor_value_info(name, onnx.TensorProto.UNDEFINED, None) for name in fn.output]
            tmp_graph = helper.make_graph(
                [copy.deepcopy(n) for n in fn.node],
                name=f"fn_{fn.name}",
                inputs=f_in,
                outputs=f_out,
            )
            tmp_opsets = list(fn.opset_import) or list(model.opset_import)
            tmp_model = helper.make_model(tmp_graph, opset_imports=tmp_opsets)

            from neuron_toolkit.compiler.passes.canonicalization.activation_canonicalizer import (
                ActivationCanonicalizer,
            )
            from neuron_toolkit.compiler.passes.canonicalization.norm_canonicalizer import (
                NormCanonicalizer,
            )

            tmp_model = self.apply_tflite_shape_cast_elimination(tmp_model)
            tmp_model = self.apply_redundant_cast_elimination(tmp_model)
            tmp_model = self.apply_identity_elimination(tmp_model)
            tmp_model = self.apply_reshape_collapsing(tmp_model)
            tmp_model = self.apply_squeeze_unsqueeze_cancellation(tmp_model)
            tmp_model = self.apply_pad_conv_fusion(tmp_model)
            tmp_model = self.apply_transpose_cancellation(tmp_model)
            tmp_model = self.apply_algebraic_structure_cleanup(tmp_model)
            tmp_model = ActivationCanonicalizer().apply_bias_gelu_fusion(tmp_model)
            tmp_model = NormCanonicalizer().apply_skip_norm_fusion(tmp_model)
            tmp_model = self.apply_common_subexpression_elimination(tmp_model)
            tmp_model = self.apply_dead_code_elimination(tmp_model)

            # Sync any new opset domains (e.g. com.microsoft) used inside the function body
            fn_doms = {n.domain for n in tmp_model.graph.node if n.domain and n.domain not in ("", "ai.onnx")}
            existing_fn_doms = {op.domain for op in fn.opset_import}
            for fd in sorted(fn_doms):
                if fd not in existing_fn_doms:
                    fn.opset_import.append(helper.make_opsetid(fd, 1))
                if not any(op.domain == fd for op in model.opset_import):
                    model.opset_import.append(helper.make_opsetid(fd, 1))

            # Convert any graph initializers back into inline Constant nodes (FunctionProto forbids initializers)
            const_nodes = [
                helper.make_node("Constant", inputs=[], outputs=[init.name], name=f"const_{idx}", value=init)
                for idx, init in enumerate(tmp_model.graph.initializer)
            ]
            body_nodes = canonical_toposort_nodes(const_nodes + list(tmp_model.graph.node))

            # Preserve passthrough Identity if any formal output became identical to a formal input
            produced = {o for n in body_nodes for o in n.output if o}
            f_in_set = set(fn.input)
            for out_name in fn.output:
                if out_name and out_name not in produced and out_name in f_in_set:
                    body_nodes.append(
                        helper.make_node("Identity", [out_name], [out_name], name=f"passthrough_{out_name}")
                    )

            del fn.node[:]
            fn.node.extend(body_nodes)
            total_after += len(fn.node)

        # Iteratively deduplicate FunctionProtos (collapses nested callers too!)
        for _ in range(4):
            canonical_map: dict[tuple[str, int, int, tuple[str, ...], str], str] = {}
            rename_ops: dict[tuple[str, str], str] = {}
            kept_funcs: list[onnx.FunctionProto] = []
            for fn in model.functions:
                fp = compute_subgraph_fingerprint(list(fn.node), list(fn.input), list(fn.output))
                sig = (fn.domain or "", len(fn.input), len(fn.output), tuple(fn.attribute), fp)
                if sig in canonical_map and fn.domain == FUNCTION_DOMAIN:
                    rename_ops[(fn.domain or "", fn.name)] = canonical_map[sig]
                else:
                    canonical_map[sig] = fn.name
                    kept_funcs.append(fn)

            if not rename_ops:
                break
            for n in model.graph.node:
                key = (n.domain or "", n.op_type)
                if key in rename_ops:
                    n.op_type = rename_ops[key]
            for fn in kept_funcs:
                for inner in fn.node:
                    key = (inner.domain or "", inner.op_type)
                    if key in rename_ops:
                        inner.op_type = rename_ops[key]
            del model.functions[:]
            model.functions.extend(kept_funcs)
            log.info("Function Deduplication: Collapsed %d identical FunctionProtos", len(rename_ops))

        if total_before > total_after:
            log.info("Intra-Function Simplifier: %d -> %d inner nodes", total_before, total_after)
        return model
