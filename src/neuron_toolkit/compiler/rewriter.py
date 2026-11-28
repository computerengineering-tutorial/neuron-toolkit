"""Shared compiler utilities: safe SubgraphRewriter, bounded extractor, and GraphAnalysisContext."""

from __future__ import annotations

import collections
import copy
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.base import (
    CompilerContext,
    ensure_model_latest_opset,
    is_external_tensor,
)

log = logging.getLogger("neuron_toolkit.compiler.rewriter")

_PARAMETRIC_OP_ATTRS: dict[str, tuple[str, ...]] = {
    "Conv": ("kernel_shape", "pads", "strides", "dilations", "group", "auto_pad"),
    "ConvTranspose": ("kernel_shape", "pads", "strides", "dilations", "group", "output_padding"),
    "Cast": ("to",),
    "Transpose": ("perm",),
    "Softmax": ("axis",),
    "ReduceMean": ("axes", "keepdims"),
    "ReduceSum": ("axes", "keepdims"),
}


def _parameterize_subgraph_for_function(
    canon_nodes: list[onnx.NodeProto],
) -> tuple[list[onnx.NodeProto], dict[str, Any]]:
    """Lift op attributes onto FunctionProto ref_attr_name parameters for call-site sharing."""
    param_nodes: list[onnx.NodeProto] = []
    call_attrs: dict[str, Any] = {}
    for idx, node in enumerate(canon_nodes):
        nc = copy.deepcopy(node)
        param_names = _PARAMETRIC_OP_ATTRS.get(nc.op_type, ())
        if param_names and nc.domain in ("", "ai.onnx"):
            kept_attrs = []
            for a in nc.attribute:
                if a.name in param_names:
                    pname = f"n{idx}_{a.name}"
                    val = helper.get_attribute_value(a)
                    call_attrs[pname] = val
                    ref_a = onnx.AttributeProto()
                    ref_a.name = a.name
                    ref_a.type = a.type
                    ref_a.ref_attr_name = pname
                    kept_attrs.append(ref_a)
                else:
                    kept_attrs.append(a)
            del nc.attribute[:]
            nc.attribute.extend(kept_attrs)
        param_nodes.append(nc)
    return param_nodes, call_attrs


def canonicalize_subgraph_nodes(
    sub_nodes: list[onnx.NodeProto],
    external_inputs: list[str],
    external_outputs: list[str],
) -> tuple[list[onnx.NodeProto], list[str], list[str]]:
    """Canonicalize internal tensor names of a subgraph for clean FunctionProto export."""
    from neuron_toolkit.runtime.runner import _toposort_nodes

    sub_nodes = _toposort_nodes(sub_nodes)
    input_map = {inp: f"in_{i}" for i, inp in enumerate(external_inputs)}
    output_map = {out: f"out_{j}" for j, out in enumerate(external_outputs)}
    internal_map: dict[str, str] = {}
    t_idx = 0
    for sn in sub_nodes:
        for out in sn.output:
            if out and out not in output_map and out not in input_map and out not in internal_map:
                internal_map[out] = f"t_{t_idx}"
                t_idx += 1

    canon_nodes: list[onnx.NodeProto] = []
    for j, out in enumerate(external_outputs):
        if out in input_map:
            canon_nodes.append(
                helper.make_node(
                    "Identity",
                    inputs=[input_map[out]],
                    outputs=[output_map[out]],
                    name=f"passthrough_identity_{j}",
                )
            )

    def _rename_tensor(name: str, is_output: bool = False) -> str:
        if not name:
            return name
        if is_output:
            return output_map.get(name) or internal_map.get(name) or name
        return internal_map.get(name) or input_map.get(name) or output_map.get(name) or name

    def _canon_node(sn: onnx.NodeProto) -> onnx.NodeProto:
        n_copy = copy.deepcopy(sn)
        n_copy.input[:] = [_rename_tensor(inp, is_output=False) for inp in sn.input]
        n_copy.output[:] = [_rename_tensor(out, is_output=True) for out in sn.output]
        for attr in n_copy.attribute:
            if attr.g and attr.g.node:
                attr.g.node[:] = [_canon_node(inner_n) for inner_n in attr.g.node]
        return n_copy

    for sn in sub_nodes:
        canon_nodes.append(_canon_node(sn))

    return (
        canon_nodes,
        [input_map[inp] for inp in external_inputs],
        [output_map[out] for out in external_outputs],
    )


class SubgraphRewriter:
    """Safe object-identity (``id(node)``) subgraph extractor and rewriter."""

    @staticmethod
    def collect_external_inputs(sub_nodes: list[onnx.NodeProto]) -> list[str]:
        """Collect ordered, deduplicated external inputs entering *sub_nodes*."""
        internal_producers = {out for sn in sub_nodes for out in sn.output if out}
        external_inputs: list[str] = []
        seen: set[str] = set()
        for sn in sub_nodes:
            for inp in sn.input:
                if inp and inp not in internal_producers and inp not in seen:
                    seen.add(inp)
                    external_inputs.append(inp)
        return external_inputs

    @staticmethod
    def lift_subgraph_to_node(
        model: onnx.ModelProto,
        sub_nodes: list[onnx.NodeProto],
        external_outputs: list[str],
        *,
        base_op_type: str,
        node_name: str,
        mode: str = "function_proto",
        external_inputs: list[str] | None = None,
        monomorphize: bool = True,
        variant_hint: str | None = None,
        doc_string: str = "",
        node_doc_string: str = "",
        attrs: dict[str, Any] | None = None,
        parametric: bool = False,
    ) -> onnx.NodeProto:
        """Attach a canonicalized ``neuron.functions`` ``FunctionProto`` and build its call node."""
        from neuron_toolkit.compiler.architectures.fingerprint import (
            FUNCTION_DOMAIN,
            build_monomorphized_op_type,
            compute_subgraph_fingerprint,
            ensure_specialized_function_proto,
        )

        ext_inps = (
            list(dict.fromkeys(inp for inp in external_inputs if inp))
            if external_inputs is not None
            else SubgraphRewriter.collect_external_inputs(sub_nodes)
        )
        ext_outs = [out for out in external_outputs if out]

        op_type = base_op_type
        merged_attrs = dict(attrs or {})

        if mode == "function_proto":
            canon_nodes, f_in, f_out = canonicalize_subgraph_nodes(
                sub_nodes, ext_inps, ext_outs
            )
            if parametric:
                canon_nodes, call_param_attrs = _parameterize_subgraph_for_function(canon_nodes)
                for k, v in call_param_attrs.items():
                    merged_attrs.setdefault(k, v)
            if monomorphize:
                fp = compute_subgraph_fingerprint(canon_nodes, f_in, f_out)
                op_type = (
                    build_monomorphized_op_type(base_op_type, variant_hint, fp)
                    if not parametric
                    else f"{base_op_type}_{fp}"
                )
            else:
                existing_fn = next(
                    (f for f in model.functions if f.name == op_type and f.domain == FUNCTION_DOMAIN),
                    None,
                )
                if existing_fn is not None and (
                    len(existing_fn.input) != len(f_in)
                    or len(existing_fn.output) != len(f_out)
                    or [n.op_type for n in existing_fn.node] != [n.op_type for n in canon_nodes]
                ):
                    fp = compute_subgraph_fingerprint(canon_nodes, f_in, f_out)
                    op_type = build_monomorphized_op_type(base_op_type, variant_hint, fp)

            resolved_fn = ensure_specialized_function_proto(
                model=model,
                domain=FUNCTION_DOMAIN,
                fname=op_type,
                formal_inputs=f_in,
                formal_outputs=f_out,
                body_nodes=canon_nodes,
                attributes=sorted(call_param_attrs.keys()) if parametric else None,
                doc_string=doc_string or node_doc_string or f"Synthesized {base_op_type} block",
            )
            op_type = resolved_fn.name
        elif monomorphize:
            fp = compute_subgraph_fingerprint(sub_nodes, ext_inps, ext_outs)
            op_type = build_monomorphized_op_type(base_op_type, variant_hint, fp)

        if not any(op.domain == FUNCTION_DOMAIN for op in model.opset_import):
            model.opset_import.append(helper.make_opsetid(FUNCTION_DOMAIN, 1))

        return helper.make_node(
            op_type,
            inputs=ext_inps,
            outputs=ext_outs,
            name=node_name,
            domain=FUNCTION_DOMAIN,
            doc_string=node_doc_string or doc_string,
            **merged_attrs,
        )

    @staticmethod
    def build_graph_maps(
        graph: onnx.GraphProto,
    ) -> tuple[
        dict[str, onnx.NodeProto],
        dict[str, list[onnx.NodeProto]],
        dict[str, np.ndarray],
        set[str],
    ]:
        """Build producer, consumer, constant array, and graph output maps."""
        node_by_output: dict[str, onnx.NodeProto] = {}
        consumer_map: dict[str, list[onnx.NodeProto]] = collections.defaultdict(list)
        init_arrays: dict[str, np.ndarray] = {}

        for init in graph.initializer:
            if is_external_tensor(init):
                continue
            try:
                init_arrays[init.name] = numpy_helper.to_array(init)
            except Exception:
                pass

        for n in graph.node:
            for out in n.output:
                if out:
                    node_by_output[out] = n
            for inp in n.input:
                if inp:
                    consumer_map[inp].append(n)
            if n.op_type == "Constant" and n.output:
                for attr in n.attribute:
                    if attr.name == "value" and attr.HasField("t") and not is_external_tensor(attr.t):
                        try:
                            init_arrays[n.output[0]] = numpy_helper.to_array(attr.t)
                        except Exception:
                            pass

        graph_outputs = {o.name for o in graph.output if o.name}
        return node_by_output, consumer_map, init_arrays, graph_outputs

    @staticmethod
    def extract_scalar_constants(graph: onnx.GraphProto) -> dict[str, float]:
        """Extract all 1-element numeric initializers and ``Constant`` nodes as floats."""
        scalars: dict[str, float] = {}
        for init in graph.initializer:
            if is_external_tensor(init):
                continue
            if init.dims and int(np.prod(list(init.dims))) != 1:
                continue
            try:
                arr = numpy_helper.to_array(init)
                if arr.size == 1:
                    scalars[init.name] = float(arr.item())
            except Exception:
                pass
        for n in graph.node:
            if n.op_type == "Constant" and n.output:
                for attr in n.attribute:
                    if attr.name == "value" and attr.HasField("t") and not is_external_tensor(attr.t):
                        try:
                            arr = numpy_helper.to_array(attr.t)
                            if arr.size == 1:
                                scalars[n.output[0]] = float(arr.item())
                        except Exception:
                            pass
        return scalars

    @staticmethod
    def drop_isolated_constants(
        tensor_names: list[str] | tuple[str, ...],
        node_by_output: dict[str, onnx.NodeProto],
        consumer_map: dict[str, list[onnx.NodeProto]],
        nodes_to_drop: set[int],
    ) -> None:
        """Mark ``Constant`` producer nodes for removal if all their consumers are dropped."""
        for t in tensor_names:
            prod = node_by_output.get(t)
            if prod is not None and prod.op_type == "Constant":
                if all(id(c) in nodes_to_drop for c in consumer_map.get(t, [])):
                    nodes_to_drop.add(id(prod))

    @staticmethod
    def extract_closed_subgraph(
        anchors: list[onnx.NodeProto],
        stop_tensors: set[str],
        node_by_output: dict[str, onnx.NodeProto],
        consumer_map: dict[str, list[onnx.NodeProto]],
        graph_outputs: set[str],
        *,
        allowed_exit_tensors: set[str] | None = None,
        max_nodes: int = 256,
    ) -> tuple[list[onnx.NodeProto], bool]:
        """Bounded backward BFS from *anchors* halting strictly at *stop_tensors*.

        Returns ``(sub_nodes, is_closed)`` where ``is_closed`` is ``True`` only when
        every non-exit output tensor produced inside the subgraph has zero external
        consumers and is not exposed in ``graph_outputs``.
        """
        exit_tensors = (
            set(allowed_exit_tensors)
            if allowed_exit_tensors is not None
            else {out for a in anchors for out in a.output if out}
        )

        sub_nodes: list[onnx.NodeProto] = []
        sub_ids: set[int] = set()
        queue: list[onnx.NodeProto] = list(anchors)

        while queue:
            curr = queue.pop(0)
            cid = id(curr)
            if cid in sub_ids:
                continue
            sub_ids.add(cid)
            sub_nodes.append(curr)

            if len(sub_nodes) > max_nodes:
                return sub_nodes, False

            for inp in curr.input:
                if not inp or inp in stop_tensors:
                    continue
                prod = node_by_output.get(inp)
                if prod is not None and id(prod) not in sub_ids:
                    queue.append(prod)

        # Closure check: verify no internal tensor escapes to external consumers or graph outputs
        for n in sub_nodes:
            for out in n.output:
                if not out or out in exit_tensors:
                    continue
                if out in graph_outputs:
                    return sub_nodes, False
                for cons in consumer_map.get(out, []):
                    if id(cons) not in sub_ids:
                        return sub_nodes, False

        return sub_nodes, True

    @staticmethod
    def replace_nodes_topologically(
        model: onnx.ModelProto,
        nodes_to_drop: list[onnx.NodeProto] | set[int],
        replacement_nodes: list[onnx.NodeProto],
    ) -> onnx.ModelProto:
        """Drop nodes strictly by ``id(node)``, insert *replacement_nodes*, and toposort."""
        if isinstance(nodes_to_drop, set) and all(isinstance(x, int) for x in nodes_to_drop):
            drop_ids = set(nodes_to_drop)
        else:
            drop_ids = {id(n) for n in nodes_to_drop}  # type: ignore[arg-type]

        graph = model.graph
        kept_nodes: list[onnx.NodeProto] = []
        insert_idx: int | None = None

        for idx, node in enumerate(graph.node):
            if id(node) in drop_ids:
                if insert_idx is None:
                    insert_idx = len(kept_nodes)
                continue
            kept_nodes.append(node)

        if insert_idx is None:
            insert_idx = len(kept_nodes)

        updated_nodes = (
            kept_nodes[:insert_idx] + list(replacement_nodes) + kept_nodes[insert_idx:]
        )
        del graph.node[:]
        graph.node.extend(updated_nodes)

        from neuron_toolkit.runtime.runner import toposort_graph

        sorted_nodes = toposort_graph(model)
        del graph.node[:]
        graph.node.extend(sorted_nodes)

        ensure_model_latest_opset(model)
        return model


@dataclass
class GraphAnalysisContext:
    """Cached graph topology, constant arrays, and inferred tensor shapes/dtypes."""

    node_by_output: dict[str, onnx.NodeProto] = field(default_factory=dict)
    consumer_map: dict[str, list[onnx.NodeProto]] = field(default_factory=dict)
    init_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    graph_outputs: set[str] = field(default_factory=set)
    tensor_shapes: dict[str, list[int | str | None]] = field(default_factory=dict)
    tensor_dtypes: dict[str, int] = field(default_factory=dict)
    sym_values: dict[str, list[int | str | None]] = field(default_factory=dict)
    _signature: tuple[Any, ...] | None = None
    _has_inferred_shapes: bool = False

    @staticmethod
    def _compute_signature(
        model: onnx.ModelProto,
    ) -> tuple[Any, ...]:
        nodes = model.graph.node
        return (
            len(nodes),
            len(model.graph.initializer),
            tuple((n.op_type, tuple(n.input), tuple(n.output)) for n in nodes),
        )

    def invalidate(self) -> None:
        """Mark cached maps stale so the next lookup refreshes cleanly."""
        self._signature = None
        self._has_inferred_shapes = False

    def ensure_fresh(
        self, model: onnx.ModelProto, *, run_shape_inference: bool = False
    ) -> None:
        """Refresh maps if the graph structure changed since the last build."""
        sig = self._compute_signature(model)
        if sig == self._signature and (
            not run_shape_inference or self._has_inferred_shapes
        ):
            return

        (
            self.node_by_output,
            self.consumer_map,
            self.init_arrays,
            self.graph_outputs,
        ) = SubgraphRewriter.build_graph_maps(model.graph)

        self.tensor_shapes.clear()
        self.tensor_dtypes.clear()
        self.sym_values.clear()

        inferred_model = model
        if run_shape_inference and model.ByteSize() < 1_800_000_000 and not any(
            is_external_tensor(init) for init in model.graph.initializer
        ):
            try:
                tmp = onnx.ModelProto()
                tmp.CopyFrom(model)
                kept_fns = [
                    f for f in tmp.functions if f.domain != "custom.pytorch"
                ]
                del tmp.functions[:]
                tmp.functions.extend(kept_fns)
                inferred_model = onnx.shape_inference.infer_shapes(tmp)
            except Exception:
                inferred_model = model

        g = inferred_model.graph
        for vi in list(g.input) + list(g.value_info) + list(g.output):
            if vi.type.HasField("tensor_type"):
                tt = vi.type.tensor_type
                if tt.elem_type:
                    self.tensor_dtypes[vi.name] = int(tt.elem_type)
                if tt.HasField("shape"):
                    dims: list[int | str | None] = []
                    for d in tt.shape.dim:
                        if d.HasField("dim_value") and d.dim_value > 0:
                            dims.append(int(d.dim_value))
                        elif d.HasField("dim_param") and d.dim_param:
                            dims.append(str(d.dim_param))
                        else:
                            dims.append(None)
                    self.tensor_shapes[vi.name] = dims

        for init in model.graph.initializer:
            if init.dims:
                self.tensor_shapes.setdefault(init.name, [int(d) for d in init.dims])
            if init.data_type:
                self.tensor_dtypes.setdefault(init.name, int(init.data_type))

        for name, arr in self.init_arrays.items():
            self.tensor_shapes.setdefault(name, list(arr.shape))
            try:
                dtype_fn = getattr(helper, "np_dtype_to_tensor_dtype", None)
                if dtype_fn is not None:
                    self.tensor_dtypes.setdefault(name, int(dtype_fn(arr.dtype)))
            except Exception:
                pass

        # Enrich with lightweight SymbolicShapeEngine to resolve unk__ dims & shape chains
        try:
            from neuron_toolkit.compiler.symbolic_shape import SymbolicShapeEngine

            sym_shapes, sym_vals = SymbolicShapeEngine(
                model, self.init_arrays, base_shapes=self.tensor_shapes
            ).propagate()
            self.tensor_shapes.update(sym_shapes)
            self.sym_values.update(sym_vals)
        except Exception:
            pass

        self._signature = sig
        self._has_inferred_shapes = run_shape_inference or bool(self.tensor_shapes)

    def get_scalar(self, name: str) -> float | None:
        """Return scalar float value if *name* resolves to a 1-element constant."""
        arr = self.init_arrays.get(name)
        if arr is not None and arr.size == 1:
            return float(arr.item())
        return None


def get_analysis_context(
    model: onnx.ModelProto,
    context: CompilerContext | None = None,
    *,
    run_shape_inference: bool = False,
) -> GraphAnalysisContext:
    """Retrieve or lazily populate the shared ``GraphAnalysisContext``."""
    analysis: GraphAnalysisContext | None = None
    if context is not None:
        analysis = getattr(context, "analysis", None)
    if analysis is None:
        analysis = GraphAnalysisContext()
        if context is not None and hasattr(context, "analysis"):
            context.analysis = analysis
    analysis.ensure_fresh(model, run_shape_inference=run_shape_inference)
    return analysis
