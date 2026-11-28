"""Hybrid ONNX + PyTorch Graph Execution Engine.

Partitions a compiled ONNX graph into contiguous execution stages:
- Standard ONNX nodes (and pure standard-ONNX ``FunctionProto`` modules) run on
  ONNX Runtime (``ort.InferenceSession``) in C++.
- ``custom.pytorch`` primitive nodes run on PyTorch via ``OpRegistry``.
- Hybrid ``FunctionProto`` modules (containing ``custom.pytorch`` ops inside
  their bodies) are inlined into an internal execution copy of the graph with
  strict lexical isolation while leaving the user's ``ModelProto`` untouched.
"""

from __future__ import annotations

import collections
import copy
import enum
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper, shape_inference

from neuron_toolkit.runtime.registry import (
    CUSTOM_PYTORCH_DOMAIN,
    OpRegistry,
    global_registry,
)

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph

log = logging.getLogger("neuron_toolkit.runtime.runner")

_NP_TO_ONNX_DTYPE: dict[np.dtype[Any], int] = {
    np.dtype(np.float32): onnx.TensorProto.FLOAT,
    np.dtype(np.float16): onnx.TensorProto.FLOAT16,
    np.dtype(np.float64): onnx.TensorProto.DOUBLE,
    np.dtype(np.int64): onnx.TensorProto.INT64,
    np.dtype(np.int32): onnx.TensorProto.INT32,
    np.dtype(np.int16): onnx.TensorProto.INT16,
    np.dtype(np.int8): onnx.TensorProto.INT8,
    np.dtype(np.uint8): onnx.TensorProto.UINT8,
    np.dtype(np.uint16): onnx.TensorProto.UINT16,
    np.dtype(np.bool_): onnx.TensorProto.BOOL,
}


def _collect_outer_inputs(node: onnx.NodeProto) -> list[str]:
    """Collect all tensor names consumed by a node, including nested subgraph outer references."""
    inputs: list[str] = [inp for inp in node.input if inp]
    seen = set(inputs)

    def _walk_subgraph(g: onnx.GraphProto) -> None:
        local_defs = {i.name for i in g.input} | {i.name for i in g.initializer}
        for sub_n in g.node:
            for out in sub_n.output:
                if out:
                    local_defs.add(out)
        for sub_n in g.node:
            for sub_inp in sub_n.input:
                if sub_inp and sub_inp not in local_defs and sub_inp not in seen:
                    inputs.append(sub_inp)
                    seen.add(sub_inp)
            for sub_attr in sub_n.attribute:
                if sub_attr.HasField("g"):
                    _walk_subgraph(sub_attr.g)
                for sg in sub_attr.graphs:
                    _walk_subgraph(sg)

    for attr in node.attribute:
        if attr.HasField("g"):
            _walk_subgraph(attr.g)
        for sg in attr.graphs:
            _walk_subgraph(sg)
    return inputs


def _toposort_nodes(nodes: list[onnx.NodeProto]) -> list[onnx.NodeProto]:
    """Sort an arbitrary list of ONNX NodeProtos topologically with deduplicated edges."""
    node_map = {id(n): n for n in nodes}
    out_to_node_id = {out: id(n) for n in nodes for out in n.output if out}

    dep_graph: dict[int, list[int]] = collections.defaultdict(list)
    in_degree: dict[int, int] = {}

    for n in nodes:
        nid = id(n)
        seen_prods: set[int] = set()
        for inp in _collect_outer_inputs(n):
            prod = out_to_node_id.get(inp)
            if prod is not None and prod != nid and prod not in seen_prods:
                seen_prods.add(prod)
                dep_graph[prod].append(nid)
        in_degree[nid] = len(seen_prods)

    queue = collections.deque([id(n) for n in nodes if in_degree[id(n)] == 0])
    sorted_nodes: list[onnx.NodeProto] = []
    while queue:
        nid = queue.popleft()
        sorted_nodes.append(node_map[nid])
        for nxt in dep_graph[nid]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(sorted_nodes) < len(nodes):
        seen = {id(n) for n in sorted_nodes}
        for n in nodes:
            if id(n) not in seen:
                sorted_nodes.append(n)
    return sorted_nodes


def toposort_graph(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    """Sort model.graph.node topologically according to tensor dependencies."""
    return _toposort_nodes(list(model.graph.node))


class PartitionPolicy(str, enum.Enum):
    """Strategy to partition ONNX graph nodes across backends."""

    AUTO_FALLBACK = "auto_fallback"  # Ops in OpRegistry -> PyTorch; all others -> ORT
    SPLIT_HALF = "split_half"  # First 50% nodes -> PyTorch (if supported); rest -> ORT
    SPLIT_HALF_REVERSE = "split_half_reverse"  # First 50% -> ORT; rest -> PyTorch
    CUSTOM = "custom"  # Custom per-node mapping callback


@dataclass
class HybridConfig:
    """Configuration for HybridRunner / PyTorchRunner."""

    policy: PartitionPolicy = PartitionPolicy.AUTO_FALLBACK
    device: str = "cpu"
    custom_node_selector: Callable[[onnx.NodeProto, int, int], str] | None = None
    ort_providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    log_execution: bool = False
    inline_functions: str = "hybrid"  # "hybrid" | "all" | "none"


@dataclass
class HybridStage:
    """Contiguous execution stage assigned to a single backend."""

    stage_id: int
    backend: str  # "pytorch" or "onnxruntime"
    nodes: list[onnx.NodeProto]
    input_names: list[str]
    output_names: list[str]
    pytorch_plan: list[tuple[Any, list[str], list[str], dict[str, Any], str]] = field(
        default_factory=list
    )
    ort_session: ort.InferenceSession | None = None
    ort_model_proto: onnx.ModelProto | None = None
    ort_session_cache: dict[
        tuple[tuple[int, ...], tuple[int, ...]], ort.InferenceSession
    ] = field(default_factory=dict)
    ort_referenced_functions: list[onnx.FunctionProto] = field(default_factory=list)


class HybridRunner:
    """Hybrid ONNX + PyTorch Execution Engine.

    Executes ``custom.pytorch`` ops via PyTorch (``OpRegistry``) and delegates
    all standard ONNX ops and pure-ONNX ``FunctionProto``s to contiguous
    ONNX Runtime (``ort.InferenceSession``) stages.
    """

    def __init__(
        self,
        model_or_graph: str | Path | onnx.ModelProto | NeuronGraph,
        registry: OpRegistry | None = None,
        device: str | torch.device = "cpu",
        config: HybridConfig | None = None,
    ) -> None:
        """Initialize hybrid runner with an ONNX model, path, or NeuronGraph."""
        if isinstance(model_or_graph, (str, Path)):
            self.model: onnx.ModelProto = onnx.load(str(model_or_graph))
        elif hasattr(model_or_graph, "_backend") and hasattr(
            model_or_graph._backend, "model"
        ):
            self.model = copy.deepcopy(model_or_graph._backend.model)
        elif isinstance(model_or_graph, onnx.ModelProto):
            self.model = copy.deepcopy(model_or_graph)
        else:
            msg = f"Unsupported input type for HybridRunner: {type(model_or_graph)}"
            raise TypeError(msg)

        if config is None:
            config = HybridConfig(device=str(device))
        else:
            config = copy.copy(config)
            if device != "cpu":
                config.device = str(device)
        self.config = config
        self.registry = registry or global_registry
        self.device = torch.device(self.config.device)

        # Build internal execution model (preserves self.model untouched)
        self._exec_model = copy.deepcopy(self.model)
        self.functions: dict[tuple[str, str], onnx.FunctionProto] = {
            (f.domain or "", f.name): f for f in self._exec_model.functions
        }

        # Expand FunctionProtos that require hybrid execution or cannot stay monolithic
        self._expand_functions_in_exec_model()

        # Run shape/type inference on internal model for clean ORT subgraph boundaries
        try:
            self.inferred_model = shape_inference.infer_shapes(self._exec_model)
        except Exception:
            self.inferred_model = copy.deepcopy(self._exec_model)

        self._value_info_map: dict[str, onnx.ValueInfoProto] = {
            vi.name: vi for vi in self.inferred_model.graph.value_info
        }
        for inp in self.inferred_model.graph.input:
            self._value_info_map[inp.name] = inp
        for out in self.inferred_model.graph.output:
            self._value_info_map[out.name] = out

        # Initializers
        self.raw_initializers: dict[str, onnx.TensorProto] = {
            init.name: init for init in self._exec_model.graph.initializer
        }
        self.initializers: dict[str, torch.Tensor] = {}
        for name, init in self.raw_initializers.items():
            try:
                arr = numpy_helper.to_array(init)
                self.initializers[name] = torch.from_numpy(
                    np.ascontiguousarray(arr.copy())
                ).to(self.device)
            except Exception as e:
                log.warning("Could not convert initializer %r: %s", name, e)

        # Catalog graph inputs & outputs
        init_names = set(self.raw_initializers.keys())
        self.input_names = [
            inp.name
            for inp in self._exec_model.graph.input
            if inp.name not in init_names
        ]
        self.output_names = [out.name for out in self._exec_model.graph.output]

        # Backend-aware topological scheduling + contiguous stage compilation
        self.sorted_nodes = self._schedule_nodes(list(self._exec_model.graph.node))
        self.node_backends = self._assign_backends(self.sorted_nodes)
        self.stages = self._build_stages()
        self.last_profile: dict[str, Any] = {}

    def _function_needs_inlining(
        self,
        domain: str,
        op_type: str,
        _seen: set[tuple[str, str]] | None = None,
    ) -> bool:
        """Return True if FunctionProto should be inlined rather than handed to ORT."""
        if self.config.inline_functions == "none":
            return False
        if self.config.inline_functions == "all":
            return (domain, op_type) in self.functions
        # Hybrid mode: inline if policy != AUTO_FALLBACK or body uses custom.pytorch ops
        fn = self.functions.get((domain, op_type))
        if fn is None:
            return False
        if self.config.policy != PartitionPolicy.AUTO_FALLBACK:
            return True
        seen = set(_seen or ())
        if (domain, op_type) in seen:
            return False
        seen.add((domain, op_type))

        for inner in fn.node:
            in_dom = inner.domain or ""
            if in_dom == CUSTOM_PYTORCH_DOMAIN or self.registry.is_supported(
                in_dom, inner.op_type
            ):
                return True
            if (in_dom, inner.op_type) in self.functions and self._function_needs_inlining(
                in_dom, inner.op_type, seen
            ):
                return True
        return False

    def _inline_single_function_call(
        self,
        call_node: onnx.NodeProto,
        fn: onnx.FunctionProto,
        call_id: int,
    ) -> list[onnx.NodeProto]:
        """Expand a single FunctionProto call node into lexically isolated nodes."""
        prefix = f"__fn_{call_id}_"
        formal_to_actual: dict[str, str] = {}
        for idx, formal_inp in enumerate(fn.input):
            actual = call_node.input[idx] if idx < len(call_node.input) else ""
            formal_to_actual[formal_inp] = actual

        formal_out_to_actual: dict[str, str] = {}
        for idx, formal_out in enumerate(fn.output):
            actual = call_node.output[idx] if idx < len(call_node.output) else ""
            formal_out_to_actual[formal_out] = actual

        call_attrs = {a.name: a for a in call_node.attribute}

        def _map_tensor(name: str, is_output: bool = False) -> str:
            if not name:
                return ""
            if is_output:
                if name in formal_out_to_actual:
                    actual = formal_out_to_actual[name]
                    return actual if actual else f"{prefix}{name}"
                return f"{prefix}{name}"
            if name in formal_to_actual:
                return formal_to_actual[name]
            if name in formal_out_to_actual and formal_out_to_actual[name]:
                return formal_out_to_actual[name]
            return f"{prefix}{name}"

        inlined_nodes: list[onnx.NodeProto] = []
        # Handle direct passthrough outputs (formal output == formal input)
        for idx, formal_out in enumerate(fn.output):
            if formal_out in formal_to_actual:
                actual_out = formal_out_to_actual[formal_out]
                actual_in = formal_to_actual[formal_out]
                if actual_out and actual_in:
                    inlined_nodes.append(
                        helper.make_node(
                            "Identity",
                            inputs=[actual_in],
                            outputs=[actual_out],
                            name=f"{prefix}passthrough_{idx}",
                        )
                    )

        for n_idx, inner in enumerate(_toposort_nodes(list(fn.node))):
            new_n = copy.deepcopy(inner)
            new_n.name = f"{prefix}{inner.name or inner.op_type}_{n_idx}"
            new_n.input[:] = [_map_tensor(inp, is_output=False) for inp in inner.input]
            new_n.output[:] = [_map_tensor(out, is_output=True) for out in inner.output]

            resolved_attrs = []
            for attr in new_n.attribute:
                if attr.HasField("ref_attr_name") and attr.ref_attr_name:
                    if attr.ref_attr_name in call_attrs:
                        bound = copy.deepcopy(call_attrs[attr.ref_attr_name])
                        bound.name = attr.name
                        resolved_attrs.append(bound)
                else:
                    resolved_attrs.append(attr)
            del new_n.attribute[:]
            new_n.attribute.extend(resolved_attrs)
            inlined_nodes.append(new_n)

        # Merge opset imports from fn into _exec_model if missing
        existing_opsets = {op.domain for op in self._exec_model.opset_import}
        for op in fn.opset_import:
            if op.domain not in existing_opsets:
                self._exec_model.opset_import.append(copy.deepcopy(op))
                existing_opsets.add(op.domain)

        return inlined_nodes

    def _expand_functions_in_exec_model(self) -> None:
        """Iteratively inline hybrid FunctionProtos inside _exec_model."""
        call_counter = 0
        for _ in range(16):
            expanded = False
            new_nodes: list[onnx.NodeProto] = []
            for node in self._exec_model.graph.node:
                domain = node.domain or ""
                op_type = node.op_type
                # Registered custom.pytorch ops run directly on PyTorch, not via FunctionProto
                if self.registry.is_supported(domain, op_type):
                    new_nodes.append(node)
                    continue
                if self._function_needs_inlining(domain, op_type):
                    fn = self.functions[(domain, op_type)]
                    new_nodes.extend(
                        self._inline_single_function_call(node, fn, call_counter)
                    )
                    call_counter += 1
                    expanded = True
                else:
                    new_nodes.append(node)
            if not expanded:
                break
            del self._exec_model.graph.node[:]
            self._exec_model.graph.node.extend(_toposort_nodes(new_nodes))

        # Remove FunctionProto stubs for registered custom.pytorch primitives from
        # _exec_model (leaving self.model intact for Netron) so ONNX shape_inference
        # does not infer stale stub shapes for attribute-parameterized PyTorch kernels.
        kept_fns = [
            fn
            for fn in self._exec_model.functions
            if not self.registry.is_supported(fn.domain or "", fn.name)
        ]
        if len(kept_fns) < len(self._exec_model.functions):
            del self._exec_model.functions[:]
            self._exec_model.functions.extend(kept_fns)
            self.functions = {
                (f.domain or "", f.name): f for f in self._exec_model.functions
            }

    def _backend_for_node(self, node: onnx.NodeProto) -> str:
        """Return default AUTO_FALLBACK backend for a single node."""
        domain = node.domain or ""
        if self.registry.is_supported(domain, node.op_type):
            return "pytorch"
        return "onnxruntime"

    def _schedule_nodes(self, nodes: list[onnx.NodeProto]) -> list[onnx.NodeProto]:
        """Backend-sticky topological scheduler minimizing PyTorch <-> ORT transitions."""
        if len(nodes) <= 1 or self.config.policy != PartitionPolicy.AUTO_FALLBACK:
            return _toposort_nodes(nodes)

        node_map = {id(n): n for n in nodes}
        order_idx = {id(n): i for i, n in enumerate(nodes)}
        out_to_node_id = {out: id(n) for n in nodes for out in n.output if out}

        dep_graph: dict[int, list[int]] = collections.defaultdict(list)
        in_degree: dict[int, int] = {}
        for n in nodes:
            nid = id(n)
            seen_prods: set[int] = set()
            for inp in _collect_outer_inputs(n):
                prod = out_to_node_id.get(inp)
                if prod is not None and prod != nid and prod not in seen_prods:
                    seen_prods.add(prod)
                    dep_graph[prod].append(nid)
            in_degree[nid] = len(seen_prods)

        ready: list[int] = [id(n) for n in nodes if in_degree[id(n)] == 0]
        sorted_nodes: list[onnx.NodeProto] = []
        current_backend = "onnxruntime"

        while ready:
            ready.sort(key=lambda nid: order_idx[nid])
            chosen_idx = 0
            for idx, nid in enumerate(ready):
                if self._backend_for_node(node_map[nid]) == current_backend:
                    chosen_idx = idx
                    break
            nid = ready.pop(chosen_idx)
            node = node_map[nid]
            current_backend = self._backend_for_node(node)
            sorted_nodes.append(node)
            for nxt in dep_graph[nid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)

        if len(sorted_nodes) < len(nodes):
            seen = {id(n) for n in sorted_nodes}
            for n in nodes:
                if id(n) not in seen:
                    sorted_nodes.append(n)
        return sorted_nodes

    def _assign_backends(self, nodes: list[onnx.NodeProto]) -> list[str]:
        """Assign backend ('pytorch' or 'onnxruntime') to each scheduled node."""
        total_nodes = len(nodes)
        backends: list[str] = []

        for idx, node in enumerate(nodes):
            domain = node.domain or ""
            op_type = node.op_type
            is_pt = self.registry.is_supported(domain, op_type)
            requires_pytorch = is_pt and domain not in ("", "ai.onnx")

            if self.config.policy == PartitionPolicy.SPLIT_HALF:
                if requires_pytorch or (idx < (total_nodes + 1) // 2 and is_pt):
                    backend = "pytorch"
                else:
                    backend = "onnxruntime"
            elif self.config.policy == PartitionPolicy.SPLIT_HALF_REVERSE:
                if requires_pytorch:
                    backend = "pytorch"
                elif idx < (total_nodes + 1) // 2:
                    backend = "onnxruntime"
                else:
                    backend = "pytorch" if is_pt else "onnxruntime"
            elif (
                self.config.policy == PartitionPolicy.CUSTOM
                and self.config.custom_node_selector is not None
            ):
                choice = self.config.custom_node_selector(node, idx, total_nodes)
                if choice == "pytorch" and not is_pt:
                    log.warning(
                        "Node %s (%s::%s) requested PyTorch but handler is missing. Using ORT.",
                        node.name or f"node_{idx}",
                        domain,
                        op_type,
                    )
                    choice = "onnxruntime"
                backend = choice
            else:
                backend = "pytorch" if is_pt else "onnxruntime"

            backends.append(backend)

        return backends

    def _build_stages(self) -> list[HybridStage]:
        """Group consecutive nodes with identical backends into stages with exact boundaries."""
        if not self.sorted_nodes:
            return []

        raw_groups: list[tuple[str, list[onnx.NodeProto]]] = []
        cur_backend = self.node_backends[0]
        cur_nodes: list[onnx.NodeProto] = []
        for node, backend in zip(self.sorted_nodes, self.node_backends, strict=True):
            if backend == cur_backend:
                cur_nodes.append(node)
            else:
                raw_groups.append((cur_backend, cur_nodes))
                cur_backend = backend
                cur_nodes = [node]
        if cur_nodes:
            raw_groups.append((cur_backend, cur_nodes))

        # Precompute downstream consumer tensor set for each stage boundary
        graph_output_set = set(self.output_names)
        downstream_needed: list[set[str]] = [set() for _ in raw_groups]
        running_needed = set(graph_output_set)
        for s_idx in range(len(raw_groups) - 1, -1, -1):
            downstream_needed[s_idx] = set(running_needed)
            _, s_nodes = raw_groups[s_idx]
            for n in s_nodes:
                for inp in _collect_outer_inputs(n):
                    running_needed.add(inp)

        stages: list[HybridStage] = []
        for stage_id, (backend, nodes) in enumerate(raw_groups):
            stages.append(
                self._compile_stage(
                    stage_id, backend, nodes, needed_after=downstream_needed[stage_id]
                )
            )
        return stages

    def _collect_stage_functions(
        self, nodes: list[onnx.NodeProto]
    ) -> list[onnx.FunctionProto]:
        """Collect all FunctionProtos transitively referenced by nodes in an ORT stage."""
        collected: dict[tuple[str, str], onnx.FunctionProto] = {}
        queue: list[tuple[str, str]] = [
            (n.domain or "", n.op_type) for n in nodes
        ]
        while queue:
            key = queue.pop(0)
            if key in collected or key not in self.functions:
                continue
            fn = self.functions[key]
            collected[key] = fn
            for inner in fn.node:
                queue.append((inner.domain or "", inner.op_type))
        return list(collected.values())

    def _compile_ort_session_for_stage(
        self,
        stage: HybridStage,
        runtime_input_dtypes: dict[str, tuple[int, tuple[int, ...] | None]] | None = None,
    ) -> ort.InferenceSession:
        """Build an in-memory ModelProto and compile an ORT InferenceSession for an ORT stage."""
        sub_inputs: list[onnx.ValueInfoProto] = []
        for name in stage.input_names:
            if runtime_input_dtypes and name in runtime_input_dtypes:
                elem_type, shape = runtime_input_dtypes[name]
                sub_inputs.append(
                    helper.make_tensor_value_info(name, elem_type, shape)
                )
            elif name in self._value_info_map:
                vi = self._value_info_map[name]
                if vi.type.tensor_type.elem_type != onnx.TensorProto.UNDEFINED:
                    sub_inputs.append(vi)
                else:
                    sub_inputs.append(
                        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
                    )
            else:
                sub_inputs.append(
                    helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
                )

        # Collect deduplicated initializers needed by stage nodes (and subgraphs)
        seen_inits: set[str] = set()
        sub_initializers: list[onnx.TensorProto] = []
        for node in stage.nodes:
            for inp in _collect_outer_inputs(node):
                if inp in self.raw_initializers and inp not in seen_inits:
                    seen_inits.add(inp)
                    sub_initializers.append(self.raw_initializers[inp])

        # Build initial output value infos
        sub_outputs: list[onnx.ValueInfoProto] = []
        missing_output_types = False
        for name in stage.output_names:
            if (
                name in self._value_info_map
                and self._value_info_map[name].type.tensor_type.elem_type
                != onnx.TensorProto.UNDEFINED
            ):
                sub_outputs.append(self._value_info_map[name])
            else:
                missing_output_types = True
                sub_outputs.append(
                    helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
                )

        sub_graph = helper.make_graph(
            nodes=stage.nodes,
            name=f"hybrid_subgraph_stage_{stage.stage_id}",
            inputs=sub_inputs,
            outputs=sub_outputs,
            initializer=sub_initializers,
        )

        # Preserve opset imports & attach referenced functions
        opset_map: dict[str, int] = {
            op.domain: op.version for op in self._exec_model.opset_import
        }
        if "" not in opset_map:
            opset_map[""] = onnx.defs.onnx_opset_version()
        for fn in stage.ort_referenced_functions:
            if fn.domain and fn.domain not in opset_map:
                opset_map[fn.domain] = 1
        for n in stage.nodes:
            dom = n.domain or ""
            if dom and dom not in opset_map:
                opset_map[dom] = 1
        opsets = [helper.make_opsetid(d, v) for d, v in opset_map.items()]

        ir_ver = self._exec_model.ir_version or onnx.IR_VERSION
        # Clamp ir_version to what ORT supports when onnx is newer than ort
        ir_ver = min(int(ir_ver), 10) if ir_ver else 9

        sub_model = helper.make_model(
            sub_graph,
            opset_imports=opsets,
            functions=stage.ort_referenced_functions,
            ir_version=ir_ver,
        )

        # Run shape inference on standard ORT sub-model when outputs lacked static types
        if missing_output_types or runtime_input_dtypes:
            try:
                # Clear placeholder output types so shape_inference populates real dtypes
                temp_model = copy.deepcopy(sub_model)
                for out_vi in temp_model.graph.output:
                    out_vi.ClearField("type")
                inferred_sub = shape_inference.infer_shapes(temp_model)
                inferred_outs = {vi.name: vi for vi in inferred_sub.graph.output}
                resolved_outs: list[onnx.ValueInfoProto] = []
                for out_vi in sub_model.graph.output:
                    cand = inferred_outs.get(out_vi.name)
                    if (
                        cand is not None
                        and cand.type.tensor_type.elem_type
                        != onnx.TensorProto.UNDEFINED
                    ):
                        resolved_outs.append(cand)
                    else:
                        resolved_outs.append(out_vi)
                del sub_model.graph.output[:]
                sub_model.graph.output.extend(resolved_outs)
            except Exception:
                pass

        stage.ort_model_proto = sub_model
        try:
            return ort.InferenceSession(
                sub_model.SerializeToString(),
                providers=self.config.ort_providers,
            )
        except Exception as err:
            # Fallback if model targets an ONNX opset newer than installed ORT supports
            if "Could not find an implementation for" in str(err) and opset_map.get("", 0) > 21:
                for fallback_opset in (27, 23, 21, 18):
                    if fallback_opset >= opset_map.get("", 0):
                        continue
                    try:
                        patched = copy.deepcopy(sub_model)
                        for op in patched.opset_import:
                            if op.domain in ("", "ai.onnx"):
                                op.version = fallback_opset
                        for fn in patched.functions:
                            for op in fn.opset_import:
                                if op.domain in ("", "ai.onnx"):
                                    op.version = fallback_opset
                        sess = ort.InferenceSession(
                            patched.SerializeToString(),
                            providers=self.config.ort_providers,
                        )
                        stage.ort_model_proto = patched
                        return sess
                    except Exception:
                        continue
            raise

    def _compile_stage(
        self,
        stage_id: int,
        backend: str,
        nodes: list[onnx.NodeProto],
        needed_after: set[str],
    ) -> HybridStage:
        """Compile a stage for PyTorch or ONNX Runtime execution."""
        produced_outputs: list[str] = []
        produced_set: set[str] = set()
        consumed_inputs: list[str] = []
        consumed_set: set[str] = set()

        for node in nodes:
            for out in node.output:
                if out and out not in produced_set:
                    produced_set.add(out)
                    produced_outputs.append(out)
            for inp in _collect_outer_inputs(node):
                if inp and inp not in consumed_set:
                    consumed_set.add(inp)
                    consumed_inputs.append(inp)

        boundary_inputs = [
            name
            for name in consumed_inputs
            if name not in produced_set and name not in self.raw_initializers
        ]
        boundary_outputs = [
            name for name in produced_outputs if name in needed_after
        ]
        # Guard: if a stage has no downstream consumers (rare side-effect/dead node), expose produced outputs
        if not boundary_outputs and produced_outputs:
            boundary_outputs = produced_outputs

        stage = HybridStage(
            stage_id=stage_id,
            backend=backend,
            nodes=nodes,
            input_names=boundary_inputs,
            output_names=boundary_outputs,
        )

        if backend == "pytorch":
            plan = []
            for node in nodes:
                domain = node.domain or ""
                op_type = node.op_type
                attrs = self._extract_attributes(node)
                handler = self.registry.get(domain, op_type)
                op_desc = f"{domain}::{op_type}" if domain else op_type
                plan.append(
                    (handler, list(node.input), list(node.output), attrs, op_desc)
                )
            stage.pytorch_plan = plan
        else:
            stage.ort_referenced_functions = self._collect_stage_functions(nodes)
            all_typed = all(
                (
                    name in self._value_info_map
                    and self._value_info_map[name].type.tensor_type.elem_type
                    != onnx.TensorProto.UNDEFINED
                )
                for name in boundary_inputs + boundary_outputs
            )
            if all_typed:
                try:
                    stage.ort_session = self._compile_ort_session_for_stage(stage)
                except Exception as e:
                    log.debug(
                        "Deferring ORT session compilation for stage %d: %s",
                        stage_id,
                        e,
                    )
                    stage.ort_session = None

        return stage

    def _extract_attributes(self, node: onnx.NodeProto) -> dict[str, Any]:
        """Convert ONNX NodeProto attributes to a Python dict."""
        attrs: dict[str, Any] = {}
        for attr in node.attribute:
            if attr.HasField("f"):
                attrs[attr.name] = attr.f
            elif attr.HasField("i"):
                attrs[attr.name] = attr.i
            elif attr.HasField("s"):
                attrs[attr.name] = attr.s.decode("utf-8", errors="ignore")
            elif attr.HasField("t"):
                attrs[attr.name] = numpy_helper.to_array(attr.t)
            elif attr.HasField("g"):
                attrs[attr.name] = attr.g
            elif attr.floats:
                attrs[attr.name] = list(attr.floats)
            elif attr.ints:
                attrs[attr.name] = list(attr.ints)
            elif attr.strings:
                attrs[attr.name] = [
                    s.decode("utf-8", errors="ignore") for s in attr.strings
                ]
        return attrs

    def _get_or_compile_ort_session(
        self, stage: HybridStage, ort_inputs: dict[str, np.ndarray]
    ) -> ort.InferenceSession:
        """Return precompiled ORT session or compile lazily keyed by ``(dtype_sig, rank_sig)``."""
        if stage.ort_session is not None:
            # Verify runtime input ranks match precompiled session input ranks when constrained
            rank_ok = True
            for meta in stage.ort_session.get_inputs():
                arr = ort_inputs.get(meta.name)
                if arr is not None and isinstance(meta.shape, list) and len(meta.shape) > 0:
                    if len(meta.shape) != arr.ndim:
                        rank_ok = False
                        break
            if rank_ok:
                return stage.ort_session

        dtype_sig = tuple(
            _NP_TO_ONNX_DTYPE.get(np.dtype(ort_inputs[name].dtype), onnx.TensorProto.FLOAT)
            for name in stage.input_names
        )
        rank_sig = tuple(int(ort_inputs[name].ndim) for name in stage.input_names)
        cache_key = (dtype_sig, rank_sig)
        if cache_key in stage.ort_session_cache:
            return stage.ort_session_cache[cache_key]

        runtime_types = {
            name: (
                _NP_TO_ONNX_DTYPE.get(
                    np.dtype(ort_inputs[name].dtype), onnx.TensorProto.FLOAT
                ),
                [None] * int(ort_inputs[name].ndim),
            )
            for name in stage.input_names
        }
        sess = self._compile_ort_session_for_stage(stage, runtime_input_dtypes=runtime_types)
        stage.ort_session_cache[cache_key] = sess
        return sess

    def run(
        self,
        inputs: dict[str, np.ndarray | torch.Tensor],
    ) -> dict[str, np.ndarray]:
        """Execute the hybrid partitioned graph across PyTorch and ONNX Runtime."""
        t0 = time.perf_counter()
        tensor_env: dict[str, torch.Tensor | np.ndarray] = {}

        for name, val in inputs.items():
            if isinstance(val, torch.Tensor):
                tensor_env[name] = val
            else:
                tensor_env[name] = np.asarray(val)

        stage_timings: list[dict[str, Any]] = []

        for stage in self.stages:
            st_start = time.perf_counter()

            if stage.backend == "pytorch":
                with torch.no_grad():
                    for (
                        handler,
                        node_inps_names,
                        node_outs_names,
                        attrs,
                        op_desc,
                    ) in stage.pytorch_plan:
                        node_inputs: list[torch.Tensor | None] = []
                        for inp_name in node_inps_names:
                            if not inp_name:
                                node_inputs.append(None)
                            elif inp_name in self.initializers:
                                node_inputs.append(self.initializers[inp_name])
                            elif inp_name in tensor_env:
                                val = tensor_env[inp_name]
                                if not isinstance(val, torch.Tensor):
                                    arr = np.ascontiguousarray(val)
                                    if not arr.flags.writeable:
                                        arr = arr.copy()
                                    val = torch.from_numpy(arr).to(self.device)
                                    tensor_env[inp_name] = val
                                elif val.device != self.device:
                                    val = val.to(self.device)
                                    tensor_env[inp_name] = val
                                node_inputs.append(val)
                            else:
                                msg = f"Operation {op_desc!r} requires missing input {inp_name!r}"
                                raise RuntimeError(msg)

                        if handler is None:
                            msg = f"No PyTorch runtime handler registered for operation {op_desc!r}"
                            raise NotImplementedError(msg)

                        out = handler(node_inputs, attrs)
                        if isinstance(out, (list, tuple)):
                            for idx, out_tensor in enumerate(out):
                                if (
                                    idx < len(node_outs_names)
                                    and node_outs_names[idx]
                                ):
                                    tensor_env[node_outs_names[idx]] = out_tensor
                        elif len(node_outs_names) >= 1 and node_outs_names[0]:
                            tensor_env[node_outs_names[0]] = out

            else:  # onnxruntime
                ort_inputs: dict[str, np.ndarray] = {}
                for inp_name in stage.input_names:
                    if inp_name not in tensor_env:
                        msg = f"Missing input {inp_name!r} for ORT stage {stage.stage_id}"
                        raise RuntimeError(msg)
                    val = tensor_env[inp_name]
                    if isinstance(val, torch.Tensor):
                        ort_inputs[inp_name] = val.detach().cpu().numpy()
                    else:
                        ort_inputs[inp_name] = np.asarray(val)

                sess = self._get_or_compile_ort_session(stage, ort_inputs)
                out_names = [out.name for out in sess.get_outputs()]
                raw_outputs = sess.run(out_names, ort_inputs)
                for name, arr in zip(out_names, raw_outputs, strict=True):
                    tensor_env[name] = arr

            st_duration = time.perf_counter() - st_start
            stage_timings.append(
                {
                    "stage_id": stage.stage_id,
                    "backend": stage.backend,
                    "node_count": len(stage.nodes),
                    "ops": [n.op_type for n in stage.nodes],
                    "duration_ms": round(st_duration * 1000, 3),
                }
            )

        results: dict[str, np.ndarray] = {}
        for out_name in self.output_names:
            if out_name not in tensor_env:
                if out_name in self.initializers:
                    results[out_name] = self.initializers[out_name].detach().cpu().numpy()
                    continue
                msg = f"Graph output {out_name!r} was not computed during forward pass."
                raise RuntimeError(msg)
            val = tensor_env[out_name]
            if isinstance(val, torch.Tensor):
                results[out_name] = val.detach().cpu().numpy()
            else:
                results[out_name] = np.asarray(val)

        total_duration = time.perf_counter() - t0
        self.last_profile = {
            "total_latency_ms": round(total_duration * 1000, 3),
            "stages_count": len(self.stages),
            "stages": stage_timings,
        }
        return results


class PyTorchRunner(HybridRunner):
    """Backward-compatible alias for ``HybridRunner``."""
