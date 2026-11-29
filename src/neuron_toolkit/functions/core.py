"""ONNX FunctionProto query, pattern-matching, call-site binding, and weight utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import onnx
from onnx import AttributeProto, numpy_helper

from neuron_toolkit._utils import ShapeInfo, _GraphShim

if TYPE_CHECKING:
    from torch import nn

    from neuron_toolkit.eval.pytorch_helpers import DynamicQuantizedLinear
    from neuron_toolkit.graph import NeuronGraph
    from neuron_toolkit.pattern import MatchResult, Pattern
    from neuron_toolkit.query import NeuronQuery
    from neuron_toolkit.viz.diff import GraphDiffResult


def _copy_array(arr: np.ndarray) -> np.ndarray:
    """Return a writable copy of a NumPy array (avoids PyTorch read-only tensor warnings)."""
    return np.array(arr, copy=True)


def _extract_attr_dict(node: Any) -> dict[str, Any]:
    """Extract attributes from an ONNX NodeProto into a plain dict."""
    attrs: dict[str, Any] = {}
    for a in getattr(node, "attribute", []):
        if a.type == AttributeProto.INT:
            attrs[a.name] = a.i
        elif a.type == AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == AttributeProto.STRING:
            attrs[a.name] = a.s.decode("utf-8", errors="replace")
        elif a.type == AttributeProto.INTS:
            attrs[a.name] = list(a.ints)
        elif a.type == AttributeProto.FLOATS:
            attrs[a.name] = list(a.floats)
        elif a.type == AttributeProto.TENSOR:
            attrs[a.name] = numpy_helper.to_array(a.t)
    return attrs


def _build_inline_const_map(nodes: Any) -> dict[str, np.ndarray]:
    """Extract Constant node values from a sequence of ONNX nodes."""
    consts: dict[str, np.ndarray] = {}
    for n in nodes:
        if getattr(n, "op_type", "") == "Constant" and getattr(n, "output", None):
            for a in getattr(n, "attribute", []):
                if a.name == "value":
                    consts[n.output[0]] = _copy_array(numpy_helper.to_array(a.t))
    return consts


@dataclass
class FunctionPortBinding:
    """Represents a single formal port binding at an ONNX FunctionProto call site."""

    port_index: int
    formal_name: str
    actual_name: str
    kind: Literal["dynamic", "initializer", "constant", "empty"]
    value: np.ndarray | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None


@dataclass
class QuantizedLinearWeights:
    """Extracted weights for an ONNX DynamicQuantizeMatMul / QuantizedLinear operator."""

    name: str
    weight_q: np.ndarray
    scale: np.ndarray
    zero_point: np.ndarray
    bias: np.ndarray | None = None
    op_type: str = "DynamicQuantizeMatMul"
    port_names: tuple[str, ...] = ()

    def to_module(self, *, simulate_dynamic_quant: bool = True) -> DynamicQuantizedLinear:
        """Instantiate and load a ``DynamicQuantizedLinear`` PyTorch module."""
        from neuron_toolkit.eval.pytorch_helpers import DynamicQuantizedLinear

        return DynamicQuantizedLinear.from_onnx_weights(
            _copy_array(self.weight_q),
            _copy_array(self.scale),
            _copy_array(self.zero_point),
            bias=_copy_array(self.bias) if self.bias is not None else None,
            simulate_dynamic_quant=simulate_dynamic_quant,
        )

    def load_into(self, module: DynamicQuantizedLinear) -> None:
        """Load these weights in-place into an existing ``DynamicQuantizedLinear`` module."""
        module.load_onnx_tensors(
            _copy_array(self.weight_q),
            _copy_array(self.scale),
            _copy_array(self.zero_point),
            bias=_copy_array(self.bias) if self.bias is not None else None,
        )


@dataclass
class LayerNormWeights:
    """Extracted scale/bias/epsilon parameters for LayerNormalization or SkipLayerNormalization."""

    name: str
    weight: np.ndarray
    bias: np.ndarray | None = None
    epsilon: float = 1e-5
    op_type: str = "LayerNormalization"

    def into_module(self, norm: nn.LayerNorm) -> None:
        """Load gamma (weight) and beta (bias) into a ``torch.nn.LayerNorm``."""
        import torch

        with torch.no_grad():
            norm.weight.copy_(torch.from_numpy(_copy_array(self.weight)))
            if self.bias is not None and norm.bias is not None:
                norm.bias.copy_(torch.from_numpy(_copy_array(self.bias)))


@dataclass
class LinearWeights:
    """Extracted weight/bias parameters for float ONNX ``Gemm`` or ``MatMul`` (+ ``Add``)."""

    name: str
    weight: np.ndarray
    bias: np.ndarray | None = None
    trans_b: bool = False
    op_type: str = "MatMul"

    def to_module(self) -> nn.Linear:
        """Instantiate and load a ``torch.nn.Linear`` module."""
        import torch
        from torch import nn

        w = _copy_array(self.weight)
        w_pt = w if self.trans_b else np.ascontiguousarray(w.T)
        out_f, in_f = int(w_pt.shape[0]), int(w_pt.shape[1])
        lin = nn.Linear(in_f, out_f, bias=self.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w_pt))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(torch.from_numpy(_copy_array(self.bias)))
        return lin


@dataclass
class ConvWeights:
    """Extracted weight/bias and spatial attributes for ONNX ``Conv``."""

    name: str
    weight: np.ndarray
    bias: np.ndarray | None = None
    strides: tuple[int, ...] = (1, 1)
    pads: tuple[int, ...] = (0, 0, 0, 0)
    dilations: tuple[int, ...] = (1, 1)
    groups: int = 1

    def to_module(self) -> nn.Conv2d:
        """Instantiate and load a ``torch.nn.Conv2d`` (for 4D weights)."""
        import torch
        from torch import nn

        w = _copy_array(self.weight)
        c_out, c_in_g, kh, kw = w.shape
        pad = (self.pads[0], self.pads[1]) if len(self.pads) >= 2 else (0, 0)
        conv = nn.Conv2d(
            c_in_g * self.groups,
            c_out,
            kernel_size=(kh, kw),
            stride=self.strides[:2] if len(self.strides) >= 2 else 1,
            padding=pad,
            dilation=self.dilations[:2] if len(self.dilations) >= 2 else 1,
            groups=self.groups,
            bias=self.bias is not None,
        )
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w))
            if self.bias is not None and conv.bias is not None:
                conv.bias.copy_(torch.from_numpy(_copy_array(self.bias)))
        return conv


@dataclass
class BatchNormWeights:
    """Extracted scale/bias/running stats for ONNX ``BatchNormalization``."""

    name: str
    weight: np.ndarray
    bias: np.ndarray
    running_mean: np.ndarray
    running_var: np.ndarray
    epsilon: float = 1e-5

    def into_module(self, bn: nn.Module) -> None:
        """Load parameters and running stats into ``torch.nn.BatchNorm1d/2d``."""
        import torch

        with torch.no_grad():
            bn.weight.copy_(torch.from_numpy(_copy_array(self.weight)))
            bn.bias.copy_(torch.from_numpy(_copy_array(self.bias)))
            bn.running_mean.copy_(torch.from_numpy(_copy_array(self.running_mean)))
            bn.running_var.copy_(torch.from_numpy(_copy_array(self.running_var)))


@dataclass
class _FunctionNodeBackendShim:
    """Minimal backend adapter so NeuronQuery / PatternDetector can query a FunctionProto body."""

    model: onnx.ModelProto
    nodes: list[Any]
    tensor_map: dict[str, np.ndarray] = field(default_factory=dict)
    shape_info: ShapeInfo = field(default_factory=dict)

    def get_node_attrs(self, node: object) -> dict[str, Any]:
        return _extract_attr_dict(node)


class NeuronFunction:
    """First-class wrapper around an ONNX ``FunctionProto`` with query, pattern, and call-site helpers."""

    def __init__(
        self,
        fn_proto: onnx.FunctionProto,
        parent_model: onnx.ModelProto,
        parent_graph: NeuronGraph | None = None,
    ) -> None:
        self._proto = fn_proto
        self._model = parent_model
        self._parent_graph = parent_graph

    @property
    def proto(self) -> onnx.FunctionProto:
        """Underlying ONNX ``FunctionProto``."""
        return self._proto

    @property
    def name(self) -> str:
        """Function name."""
        return self._proto.name

    @property
    def domain(self) -> str:
        """Function ONNX domain."""
        return self._proto.domain or "ai.onnx"

    @property
    def inputs(self) -> list[str]:
        """Formal input parameter names."""
        return list(self._proto.input)

    @property
    def outputs(self) -> list[str]:
        """Formal output parameter names."""
        return list(self._proto.output)

    @property
    def nodes(self) -> list[onnx.NodeProto]:
        """Inner body nodes of the function."""
        return list(self._proto.node)

    def query(self, tensor_map: dict[str, np.ndarray] | None = None) -> NeuronQuery:
        """Return a ``NeuronQuery`` scoped to the inner nodes of this ``FunctionProto``."""
        from neuron_toolkit.query import NeuronQuery

        tmap = dict(_build_inline_const_map(self._proto.node))
        if tensor_map:
            tmap.update(tensor_map)
        backend = _FunctionNodeBackendShim(
            model=self._model,
            nodes=list(self._proto.node),
            tensor_map=tmap,
        )
        return NeuronQuery(
            nodes=list(self._proto.node),
            tensor_map=tmap,
            all_nodes=list(self._proto.node),
            graph_inputs=set(self._proto.input),
            graph_outputs=set(self._proto.output),
            shape_info={},
            backend=backend,
        )

    def match(
        self, pattern: Pattern, tensor_map: dict[str, np.ndarray] | None = None
    ) -> MatchResult | None:
        """Match a ``Pattern`` inside this function body (returns first match or ``None``)."""
        matches = self.findall(pattern, tensor_map=tensor_map)
        return matches[0] if matches else None

    def findall(
        self, pattern: Pattern, tensor_map: dict[str, np.ndarray] | None = None
    ) -> list[MatchResult]:
        """Find all matches of a ``Pattern`` inside this function body."""
        from neuron_toolkit.pattern import PatternDetector

        tmap = dict(_build_inline_const_map(self._proto.node))
        if tensor_map:
            tmap.update(tensor_map)
        backend = _FunctionNodeBackendShim(model=self._model, nodes=list(self._proto.node), tensor_map=tmap)
        shim = _GraphShim(nodes=list(self._proto.node), tensor_map=tmap, shape_info={}, backend=backend)
        return PatternDetector(shim).find_all(pattern)

    def nested_functions(self) -> list[NeuronFunction]:
        """Return custom ``NeuronFunction`` definitions referenced inside this function body."""
        fn_map = {f.name: f for f in self._model.functions}
        seen: set[str] = set()
        nested: list[NeuronFunction] = []
        for n in self._proto.node:
            if n.op_type in fn_map and n.op_type not in seen:
                seen.add(n.op_type)
                nested.append(NeuronFunction(fn_map[n.op_type], self._model, self._parent_graph))
        return nested

    def call_sites(self, *, recursive: bool = True) -> list[FunctionCallSite]:
        """Return all bound call sites invoking this function (top-level and optionally nested)."""
        all_calls = find_call_sites(self._model, self._parent_graph, include_nested=recursive)
        return [c for c in all_calls if c.op_type == self.name]

    def port_summary(self) -> dict[str, Any]:
        """Summarize each formal input port across top-level call sites as dynamic vs weight/constant."""
        sites = self.call_sites(recursive=False)
        if not sites:
            return {
                "name": self.name,
                "inputs": len(self._proto.input),
                "outputs": len(self._proto.output),
                "ports": [],
            }
        ports: list[dict[str, Any]] = []
        for idx, formal in enumerate(self._proto.input):
            kinds = [s.bindings[idx].kind for s in sites if idx < len(s.bindings)]
            sample = sites[0].bindings[idx]
            role = (
                "dynamic"
                if any(k == "dynamic" for k in kinds)
                else ("constant" if all(k == "constant" for k in kinds) else kinds[0])
            )
            ports.append(
                {
                    "index": idx,
                    "formal": formal,
                    "role": role,
                    "sample_shape": list(sample.shape) if sample.shape is not None else None,
                    "sample_dtype": sample.dtype,
                }
            )
        return {"name": self.name, "calls": len(sites), "ports": ports}

    def to_graph(self, call_node: str | None = None) -> NeuronGraph:
        """Materialize this ``FunctionProto`` into a standalone ``NeuronGraph``."""
        from neuron_toolkit.eval.onnx_test import _extract_function_as_model
        from neuron_toolkit.graph import NeuronGraph

        extracted, _ = _extract_function_as_model(self._model, self.name, call_node=call_node)
        return NeuronGraph(extracted)

    def to_mermaid(self, *, include_attrs: bool = True, include_edge_labels: bool = True) -> str:
        """Render the function body as a Mermaid diagram with attributes."""
        from neuron_toolkit.viz import function_to_mermaid

        return function_to_mermaid(
            self._model,
            self.name,
            include_attrs=include_attrs,
            include_edge_labels=include_edge_labels,
        )

    def diff(self, other: str | NeuronFunction) -> GraphDiffResult:
        """Compute a git-style structural diff against another function."""
        from neuron_toolkit.viz import diff_functions

        other_name = other.name if isinstance(other, NeuronFunction) else other
        return diff_functions(self._model, self.name, other_name)

    def __repr__(self) -> str:
        return (
            f"NeuronFunction(name={self.name!r}, domain={self.domain!r}, "
            f"nodes={len(self._proto.node)}, inputs={len(self._proto.input)}, outputs={len(self._proto.output)})"
        )


class FunctionCallSite:
    """Bound call site of a ``NeuronFunction``, resolving inner ops/weights to concrete call-site tensors."""

    def __init__(
        self,
        call_node: onnx.NodeProto,
        neuron_fn: NeuronFunction,
        parent_tensors: dict[str, np.ndarray],
        *,
        parent_call: FunctionCallSite | None = None,
    ) -> None:
        self._node = call_node
        self._fn = neuron_fn
        self._parent_tensors = parent_tensors
        self._parent_call = parent_call
        self._bindings: list[FunctionPortBinding] | None = None

    @property
    def node(self) -> onnx.NodeProto:
        """Underlying call ``NodeProto``."""
        return self._node

    @property
    def name(self) -> str:
        """Call node name."""
        return self._node.name or self._fn.name

    @property
    def op_type(self) -> str:
        """Called function op_type."""
        return self._node.op_type

    @property
    def function(self) -> NeuronFunction:
        """The ``NeuronFunction`` invoked at this call site."""
        return self._fn

    @property
    def bindings(self) -> list[FunctionPortBinding]:
        """Ordered list of ``FunctionPortBinding`` objects for each formal input."""
        if self._bindings is not None:
            return self._bindings

        inits = self._parent_tensors
        # Also include inline constants from function body mapped if needed
        built: list[FunctionPortBinding] = []
        for idx, formal in enumerate(self._fn.inputs):
            actual = self._node.input[idx] if idx < len(self._node.input) else ""
            if not actual:
                built.append(FunctionPortBinding(idx, formal, "", "empty"))
            elif actual in inits:
                arr = _copy_array(inits[actual])
                kind: Literal["dynamic", "initializer", "constant", "empty"] = (
                    "constant" if (actual.startswith("const") or arr.size <= 4) else "initializer"
                )
                built.append(
                    FunctionPortBinding(
                        idx,
                        formal,
                        actual,
                        kind,
                        value=arr,
                        shape=tuple(arr.shape),
                        dtype=str(arr.dtype),
                    )
                )
            elif self._parent_call is not None and (resolved := self._parent_call.resolve_tensor(actual)) is not None:
                arr = _copy_array(resolved)
                built.append(
                    FunctionPortBinding(
                        idx,
                        formal,
                        actual,
                        "initializer",
                        value=arr,
                        shape=tuple(arr.shape),
                        dtype=str(arr.dtype),
                    )
                )
            else:
                built.append(FunctionPortBinding(idx, formal, actual, "dynamic"))
        self._bindings = built
        return built

    @property
    def bound_weights(self) -> dict[str, np.ndarray]:
        """Map formal port name -> resolved NumPy tensor for all bound weight/constant inputs."""
        return {b.formal_name: _copy_array(b.value) for b in self.bindings if b.value is not None}

    @property
    def dynamic_ports(self) -> list[FunctionPortBinding]:
        """Ordered dynamic (non-initializer) input port bindings."""
        return [b for b in self.bindings if b.kind == "dynamic"]

    def resolve_tensor(self, edge_or_formal: str) -> np.ndarray | None:
        """Resolve a formal port name or inline constant tensor name at this call site."""
        if edge_or_formal in self.bound_weights:
            return _copy_array(self.bound_weights[edge_or_formal])
        inline = _build_inline_const_map(self._fn.nodes)
        if edge_or_formal in inline:
            return _copy_array(inline[edge_or_formal])
        if edge_or_formal in self._parent_tensors:
            return _copy_array(self._parent_tensors[edge_or_formal])
        return None

    def query(self) -> NeuronQuery:
        """Return a ``NeuronQuery`` over this function's body with call-site weights pre-bound."""
        return self._fn.query(tensor_map=self.bound_weights)

    def bind_nested(self, inner_node: onnx.NodeProto) -> FunctionCallSite | None:
        """Bind a nested custom-function call node inside this call site."""
        fn_map = {f.name: f for f in self._fn._model.functions}
        if inner_node.op_type not in fn_map:
            return None
        nested_fn = NeuronFunction(fn_map[inner_node.op_type], self._fn._model, self._fn._parent_graph)
        merged_tensors = dict(self._parent_tensors)
        merged_tensors.update(self.bound_weights)
        return FunctionCallSite(inner_node, nested_fn, merged_tensors, parent_call=self)

    def extract_quantized_linears(self, *, recursive: bool = True) -> list[QuantizedLinearWeights]:
        """Extract all ``DynamicQuantizeMatMul`` / quantized linears (weight, scale, zp, bias) in topological order."""
        qlinears: list[QuantizedLinearWeights] = []
        nodes = self._fn.nodes
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for n in nodes:
            for inp in n.input:
                if inp:
                    consumers.setdefault(inp, []).append(n)

        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in nodes:
            if recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    qlinears.extend(nested_site.extract_quantized_linears(recursive=True))
                continue

            if n.op_type not in ("DynamicQuantizeMatMul", "QuantizedLinear", "DynamicQuantLinear"):
                continue
            if len(n.input) < 3:
                continue

            w_q = self.resolve_tensor(n.input[1])
            scale = self.resolve_tensor(n.input[2])
            zp = self.resolve_tensor(n.input[3]) if len(n.input) >= 4 and n.input[3] else np.array(0, dtype=np.int8)
            if w_q is None or scale is None:
                continue
            if zp is None:
                zp = np.array(0, dtype=np.int8)

            bias: np.ndarray | None = None
            bias_port = ""
            # Check optional 5th input bias on DynamicQuantizeMatMul
            if len(n.input) >= 5 and n.input[4]:
                bias = self.resolve_tensor(n.input[4])
                bias_port = n.input[4]
            # Otherwise check immediately trailing Add(dqm_out, bias_init)
            if bias is None and n.output:
                for cand in consumers.get(n.output[0], []):
                    if cand.op_type == "Add" and len(cand.input) == 2:
                        other_in = cand.input[1] if cand.input[0] == n.output[0] else cand.input[0]
                        cand_b = self.resolve_tensor(other_in)
                        if cand_b is not None and cand_b.ndim == 1 and w_q.ndim == 2 and cand_b.shape[0] == w_q.shape[-1]:
                            bias = cand_b
                            bias_port = other_in
                            break

            ports = tuple(p for p in [n.input[1], n.input[2], n.input[3] if len(n.input) > 3 else "", bias_port] if p)
            qlinears.append(
                QuantizedLinearWeights(
                    name=n.name or n.output[0],
                    weight_q=w_q,
                    scale=scale,
                    zero_point=zp,
                    bias=bias,
                    op_type=n.op_type,
                    port_names=ports,
                )
            )
        return qlinears

    def extract_layernorms(self, *, recursive: bool = False) -> list[LayerNormWeights]:
        """Extract all norm parameter tuples (LayerNorm, SkipLayerNorm, RMSNorm, SimplifiedLN) in topological order."""
        _NORM_OPS = {
            "LayerNormalization",
            "SkipLayerNormalization",
            "RMSNormalization",
            "SimplifiedLayerNormalization",
            "SkipSimplifiedLayerNormalization",
        }
        _SKIP_NORM_OPS = {"SkipLayerNormalization", "SkipSimplifiedLayerNormalization"}
        norms: list[LayerNormWeights] = []
        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in self._fn.nodes:
            if recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    norms.extend(nested_site.extract_layernorms(recursive=True))
                continue
            if n.op_type not in _NORM_OPS:
                continue
            attrs = _extract_attr_dict(n)
            eps = float(attrs.get("epsilon", 1e-5))
            # Skip* norms: (input, skip, gamma, [beta, ...]); others: (input, gamma, [beta])
            w_idx = 2 if n.op_type in _SKIP_NORM_OPS else 1
            b_idx = w_idx + 1
            w = self.resolve_tensor(n.input[w_idx]) if len(n.input) > w_idx else None
            b = self.resolve_tensor(n.input[b_idx]) if len(n.input) > b_idx and n.input[b_idx] else None
            if w is not None:
                norms.append(
                    LayerNormWeights(
                        name=n.name or n.op_type,
                        weight=w,
                        bias=b,
                        epsilon=eps,
                        op_type=n.op_type,
                    )
                )
        return norms

    extract_norms = extract_layernorms

    def extract_linears(self, *, recursive: bool = True) -> list[LinearWeights]:
        """Extract float ``Gemm`` / ``MatMul`` (+ trailing ``Add`` bias) layers in topological order."""
        linears: list[LinearWeights] = []
        nodes = self._fn.nodes
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for n in nodes:
            for inp in n.input:
                if inp:
                    consumers.setdefault(inp, []).append(n)

        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in nodes:
            if recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    linears.extend(nested_site.extract_linears(recursive=True))
                continue
            if n.op_type not in ("MatMul", "Gemm") or len(n.input) < 2:
                continue
            w = self.resolve_tensor(n.input[1])
            if w is None or w.ndim != 2:
                continue
            attrs = _extract_attr_dict(n)
            trans_b = bool(attrs.get("transB", 0)) if n.op_type == "Gemm" else False
            bias: np.ndarray | None = None
            if n.op_type == "Gemm" and len(n.input) >= 3 and n.input[2]:
                bias = self.resolve_tensor(n.input[2])
            if bias is None and n.output:
                out_features = w.shape[0] if trans_b else w.shape[1]
                for cand in consumers.get(n.output[0], []):
                    if cand.op_type == "Add" and len(cand.input) == 2:
                        other_in = cand.input[1] if cand.input[0] == n.output[0] else cand.input[0]
                        cand_b = self.resolve_tensor(other_in)
                        if cand_b is not None and cand_b.ndim == 1 and cand_b.shape[0] == out_features:
                            bias = cand_b
                            break
            linears.append(
                LinearWeights(
                    name=n.name or (n.output[0] if n.output else n.op_type),
                    weight=w,
                    bias=bias,
                    trans_b=trans_b,
                    op_type=n.op_type,
                )
            )
        return linears

    def extract_convs(self, *, recursive: bool = True) -> list[ConvWeights]:
        """Extract ``Conv`` weights and attributes in topological order."""
        convs: list[ConvWeights] = []
        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in self._fn.nodes:
            if recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    convs.extend(nested_site.extract_convs(recursive=True))
                continue
            if n.op_type != "Conv" or len(n.input) < 2:
                continue
            w = self.resolve_tensor(n.input[1])
            if w is None:
                continue
            b = self.resolve_tensor(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
            attrs = _extract_attr_dict(n)
            convs.append(
                ConvWeights(
                    name=n.name or (n.output[0] if n.output else "Conv"),
                    weight=w,
                    bias=b,
                    strides=tuple(int(x) for x in attrs.get("strides", [1, 1])),
                    pads=tuple(int(x) for x in attrs.get("pads", [0, 0, 0, 0])),
                    dilations=tuple(int(x) for x in attrs.get("dilations", [1, 1])),
                    groups=int(attrs.get("group", 1)),
                )
            )
        return convs

    def extract_batchnorms(self, *, recursive: bool = True) -> list[BatchNormWeights]:
        """Extract ``BatchNormalization`` parameters and running stats in topological order."""
        bns: list[BatchNormWeights] = []
        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in self._fn.nodes:
            if recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    bns.extend(nested_site.extract_batchnorms(recursive=True))
                continue
            if n.op_type != "BatchNormalization" or len(n.input) < 5:
                continue
            scale = self.resolve_tensor(n.input[1])
            bias = self.resolve_tensor(n.input[2])
            mean = self.resolve_tensor(n.input[3])
            var = self.resolve_tensor(n.input[4])
            if scale is None or bias is None or mean is None or var is None:
                continue
            attrs = _extract_attr_dict(n)
            bns.append(
                BatchNormWeights(
                    name=n.name or (n.output[0] if n.output else "BatchNormalization"),
                    weight=scale,
                    bias=bias,
                    running_mean=mean,
                    running_var=var,
                    epsilon=float(attrs.get("epsilon", 1e-5)),
                )
            )
        return bns

    def extract_constants(
        self,
        *,
        min_numel: int = 2,
        ndim: int | None = None,
        consumer_op: str | None = None,
        recursive: bool = True,
    ) -> list[tuple[str, np.ndarray]]:
        """Extract bound parameter tensors matching size/rank/consumer-op constraints."""
        results: list[tuple[str, np.ndarray]] = []
        fn_map = {f.name: f for f in self._fn._model.functions}
        allowed_names: set[str] | None = None
        if consumer_op is not None:
            allowed_names = {
                inp
                for node in self._fn.nodes
                if node.op_type == consumer_op
                for inp in node.input
                if inp
            }

        for b in self.bindings:
            if b.value is None:
                continue
            if b.value.size < min_numel:
                continue
            if ndim is not None and b.value.ndim != ndim:
                continue
            if allowed_names is not None and b.formal_name not in allowed_names:
                continue
            results.append((b.formal_name, _copy_array(b.value)))

        if recursive:
            for n in self._fn.nodes:
                if n.op_type in fn_map:
                    nested_site = self.bind_nested(n)
                    if nested_site is not None:
                        results.extend(
                            nested_site.extract_constants(
                                min_numel=min_numel,
                                ndim=ndim,
                                consumer_op=consumer_op,
                                recursive=True,
                            )
                        )
        return results

    def __repr__(self) -> str:
        return (
            f"FunctionCallSite(name={self.name!r}, fn={self.op_type!r}, "
            f"dynamic_ports={len(self.dynamic_ports)}, bound_weights={len(self.bound_weights)})"
        )


def build_parent_tensor_map(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """Build combined initializer + Constant-node tensor map from an ONNX ModelProto."""
    tmap: dict[str, np.ndarray] = {
        init.name: _copy_array(numpy_helper.to_array(init))
        for init in model.graph.initializer
    }
    tmap.update(_build_inline_const_map(model.graph.node))
    return tmap


def find_call_sites(
    model_or_graph: str | onnx.ModelProto | NeuronGraph | Any,
    parent_graph: NeuronGraph | None = None,
    *,
    pattern: str | None = None,
    prefix: bool = False,
    regex: bool = False,
    include_nested: bool = False,
) -> list[FunctionCallSite]:
    """Find all custom FunctionProto call sites in topological order."""
    from pathlib import Path

    if isinstance(model_or_graph, (str, Path)):
        model = onnx.load(str(model_or_graph))
    elif hasattr(model_or_graph, "_backend") and hasattr(model_or_graph._backend, "model"):
        parent_graph = model_or_graph
        model = model_or_graph._backend.model
    else:
        model = model_or_graph

    fn_map = {f.name: NeuronFunction(f, model, parent_graph) for f in model.functions}
    parent_tensors = build_parent_tensor_map(model)

    def _matches(op_name: str) -> bool:
        if pattern is None:
            return True
        if regex:
            return re.search(pattern, op_name) is not None
        if prefix:
            return op_name.startswith(pattern)
        if "*" in pattern or "?" in pattern:
            from fnmatch import fnmatch

            return fnmatch(op_name, pattern)
        return op_name == pattern

    calls: list[FunctionCallSite] = []
    for n in model.graph.node:
        if n.op_type in fn_map:
            site = FunctionCallSite(n, fn_map[n.op_type], parent_tensors)
            if _matches(n.op_type):
                calls.append(site)
            if include_nested:
                for inner in fn_map[n.op_type].nodes:
                    if inner.op_type in fn_map and _matches(inner.op_type):
                        nested = site.bind_nested(inner)
                        if nested is not None:
                            calls.append(nested)
    return calls


def extract_top_level_embeddings(graph: NeuronGraph) -> list[dict[str, Any]]:
    """Discover Gather (+ optional DequantizeLinear) embedding tables using Pattern & NeuronQuery."""
    from neuron_toolkit.pattern import Pattern

    gather_matches = graph.findall(Pattern.op("Gather").capture("gather"))
    results: list[dict[str, Any]] = []
    q_root = graph.query()
    tmap = graph.tensor_map

    for m in gather_matches:
        g_node = m.bindings["gather"]
        g_inputs = list(getattr(g_node, "input", []))
        if not g_inputs or g_inputs[0] not in tmap:
            continue
        table = _copy_array(np.asarray(tmap[g_inputs[0]]))
        if table.ndim < 2:
            continue

        entry: dict[str, Any] = {
            "name": getattr(g_node, "name", "") or "Gather",
            "weight": table,
            "scale": None,
            "zero_point": None,
        }
        # Trace downstream descendants for DequantizeLinear (within a few reshape hops)
        g_query = graph._backend.nodes
        _ = g_query
        if hasattr(g_node, "output") and g_node.output:
            sub_q = q_root.filter(lambda n, target=g_node: n is target).descendants(max_depth=3)
            deq = sub_q.op("DequantizeLinear").first()
            if deq is not None:
                d_in = list(getattr(deq, "input", []))
                if len(d_in) >= 2 and d_in[1] in tmap:
                    entry["scale"] = _copy_array(np.asarray(tmap[d_in[1]]))
                if len(d_in) >= 3 and d_in[2] in tmap:
                    entry["zero_point"] = _copy_array(np.asarray(tmap[d_in[2]]))
        results.append(entry)
    return results


def extract_top_level_norms(graph: NeuronGraph) -> list[LayerNormWeights]:
    """Extract top-level norm parameters (LayerNorm, RMSNorm, SimplifiedLN, Skip*Norm) via NeuronQuery."""
    norms: list[LayerNormWeights] = []
    tmap = graph.tensor_map
    backend = getattr(graph, "_backend", None)
    _norm_ops = (
        "LayerNormalization",
        "SkipLayerNormalization",
        "RMSNormalization",
        "SimplifiedLayerNormalization",
        "SkipSimplifiedLayerNormalization",
    )
    _skip_ops = {"SkipLayerNormalization", "SkipSimplifiedLayerNormalization"}
    for n in graph.query().filter(lambda node: getattr(node, "op_type", "") in _norm_ops):
        op_t = getattr(n, "op_type", "LayerNormalization")
        inps = list(getattr(n, "input", []))
        w_idx = 2 if op_t in _skip_ops else 1
        b_idx = w_idx + 1
        if len(inps) <= w_idx or inps[w_idx] not in tmap:
            continue
        w = _copy_array(np.asarray(tmap[inps[w_idx]]))
        b = _copy_array(np.asarray(tmap[inps[b_idx]])) if len(inps) > b_idx and inps[b_idx] in tmap else None
        attrs = backend.get_node_attrs(n) if backend and hasattr(backend, "get_node_attrs") else _extract_attr_dict(n)
        norms.append(
            LayerNormWeights(
                name=getattr(n, "name", "") or op_t,
                weight=w,
                bias=b,
                epsilon=float(attrs.get("epsilon", 1e-5)),
                op_type=op_t,
            )
        )
    return norms


def extract_top_level_linears(graph: NeuronGraph) -> list[LinearWeights]:
    """Extract top-level float ``Gemm`` / ``MatMul`` (+ trailing ``Add`` bias) layers via ``NeuronQuery``."""
    linears: list[LinearWeights] = []
    tmap = graph.tensor_map
    backend = getattr(graph, "_backend", None)
    nodes = list(graph._backend.nodes)
    consumers: dict[str, list[Any]] = {}
    for n in nodes:
        for inp in getattr(n, "input", []):
            if inp:
                consumers.setdefault(inp, []).append(n)

    for n in nodes:
        op_t = getattr(n, "op_type", "")
        if op_t not in ("MatMul", "Gemm"):
            continue
        inps = list(getattr(n, "input", []))
        if len(inps) < 2 or inps[1] not in tmap:
            continue
        w = _copy_array(np.asarray(tmap[inps[1]]))
        if w.ndim != 2:
            continue
        attrs = backend.get_node_attrs(n) if backend and hasattr(backend, "get_node_attrs") else _extract_attr_dict(n)
        trans_b = bool(attrs.get("transB", 0)) if op_t == "Gemm" else False
        bias = _copy_array(np.asarray(tmap[inps[2]])) if (op_t == "Gemm" and len(inps) >= 3 and inps[2] in tmap) else None
        outs = list(getattr(n, "output", []))
        if bias is None and outs:
            out_f = w.shape[0] if trans_b else w.shape[1]
            for cand in consumers.get(outs[0], []):
                if getattr(cand, "op_type", "") == "Add":
                    c_in = list(getattr(cand, "input", []))
                    if len(c_in) == 2:
                        other = c_in[1] if c_in[0] == outs[0] else c_in[0]
                        if other in tmap:
                            cand_b = _copy_array(np.asarray(tmap[other]))
                            if cand_b.ndim == 1 and cand_b.shape[0] == out_f:
                                bias = cand_b
                                break
        linears.append(
            LinearWeights(
                name=getattr(n, "name", "") or (outs[0] if outs else op_t),
                weight=w,
                bias=bias,
                trans_b=trans_b,
                op_type=op_t,
            )
        )
    return linears


def extract_top_level_convs(graph: NeuronGraph) -> list[ConvWeights]:
    """Extract top-level ``Conv`` weights and attributes in topological order."""
    convs: list[ConvWeights] = []
    tmap = graph.tensor_map
    backend = getattr(graph, "_backend", None)
    for n in graph.query().op("Conv"):
        inps = list(getattr(n, "input", []))
        if len(inps) < 2 or inps[1] not in tmap:
            continue
        w = _copy_array(np.asarray(tmap[inps[1]]))
        b = _copy_array(np.asarray(tmap[inps[2]])) if len(inps) >= 3 and inps[2] in tmap else None
        attrs = backend.get_node_attrs(n) if backend and hasattr(backend, "get_node_attrs") else _extract_attr_dict(n)
        outs = list(getattr(n, "output", []))
        convs.append(
            ConvWeights(
                name=getattr(n, "name", "") or (outs[0] if outs else "Conv"),
                weight=w,
                bias=b,
                strides=tuple(int(x) for x in attrs.get("strides", [1, 1])),
                pads=tuple(int(x) for x in attrs.get("pads", [0, 0, 0, 0])),
                dilations=tuple(int(x) for x in attrs.get("dilations", [1, 1])),
                groups=int(attrs.get("group", 1)),
            )
        )
    return convs


def extract_top_level_batchnorms(graph: NeuronGraph) -> list[BatchNormWeights]:
    """Extract top-level ``BatchNormalization`` parameters and running stats in topological order."""
    bns: list[BatchNormWeights] = []
    tmap = graph.tensor_map
    backend = getattr(graph, "_backend", None)
    for n in graph.query().op("BatchNormalization"):
        inps = list(getattr(n, "input", []))
        if len(inps) < 5 or any(inps[i] not in tmap for i in (1, 2, 3, 4)):
            continue
        attrs = backend.get_node_attrs(n) if backend and hasattr(backend, "get_node_attrs") else _extract_attr_dict(n)
        outs = list(getattr(n, "output", []))
        bns.append(
            BatchNormWeights(
                name=getattr(n, "name", "") or (outs[0] if outs else "BatchNormalization"),
                weight=_copy_array(np.asarray(tmap[inps[1]])),
                bias=_copy_array(np.asarray(tmap[inps[2]])),
                running_mean=_copy_array(np.asarray(tmap[inps[3]])),
                running_var=_copy_array(np.asarray(tmap[inps[4]])),
                epsilon=float(attrs.get("epsilon", 1e-5)),
            )
        )
    return bns


__all__ = [
    "BatchNormWeights",
    "ConvWeights",
    "FunctionCallSite",
    "FunctionPortBinding",
    "LayerNormWeights",
    "LinearWeights",
    "NeuronFunction",
    "QuantizedLinearWeights",
    "build_parent_tensor_map",
    "extract_top_level_batchnorms",
    "extract_top_level_convs",
    "extract_top_level_embeddings",
    "extract_top_level_linears",
    "extract_top_level_norms",
    "find_call_sites",
]
