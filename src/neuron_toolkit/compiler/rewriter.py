"""Shared compiler utilities: safe SubgraphRewriter, bounded extractor, and GraphAnalysisContext."""

from __future__ import annotations

import collections
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.base import CompilerContext, ensure_model_latest_opset

log = logging.getLogger("neuron_toolkit.compiler.rewriter")


class SubgraphRewriter:
    """Safe object-identity (``id(node)``) subgraph extractor and rewriter."""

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
                    if attr.name == "value" and attr.HasField("t"):
                        try:
                            init_arrays[n.output[0]] = numpy_helper.to_array(attr.t)
                        except Exception:
                            pass

        graph_outputs = {o.name for o in graph.output if o.name}
        return node_by_output, consumer_map, init_arrays, graph_outputs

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
    _signature: tuple[int, tuple[str, ...], tuple[str, ...]] | None = None

    @staticmethod
    def _compute_signature(
        model: onnx.ModelProto,
    ) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
        nodes = model.graph.node
        return (
            len(nodes),
            tuple(n.op_type for n in nodes),
            tuple(n.output[0] if n.output else "" for n in nodes),
        )

    def invalidate(self) -> None:
        """Mark cached maps stale so the next lookup refreshes cleanly."""
        self._signature = None

    def ensure_fresh(
        self, model: onnx.ModelProto, *, run_shape_inference: bool = False
    ) -> None:
        """Refresh maps if the graph structure changed since the last build."""
        sig = self._compute_signature(model)
        if sig == self._signature and (
            not run_shape_inference or bool(self.tensor_shapes)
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

        inferred_model = model
        if run_shape_inference:
            try:
                tmp = onnx.ModelProto()
                tmp.CopyFrom(model)
                # Strip custom.pytorch stub FunctionProtos so shape inference never
                # applies stale 3D/stub bodies onto custom PyTorch kernels.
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

        for name, arr in self.init_arrays.items():
            self.tensor_shapes.setdefault(name, list(arr.shape))
            try:
                dtype_fn = getattr(helper, "np_dtype_to_tensor_dtype", None)
                if dtype_fn is not None:
                    self.tensor_dtypes.setdefault(name, int(dtype_fn(arr.dtype)))
            except Exception:
                pass

        self._signature = sig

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
