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

    from neuron_toolkit.eval.pytorch_helpers import (
        DynamicQuantizedLinear,
        StaticQuantizedConv2d,
        StaticQuantizedLinear,
    )
    from neuron_toolkit.graph import NeuronGraph
    from neuron_toolkit.pattern import MatchResult, Pattern
    from neuron_toolkit.query import NeuronQuery
    from neuron_toolkit.viz.diff import GraphDiffResult


def _copy_array(arr: np.ndarray) -> np.ndarray:
    """Return a writable copy of a NumPy array (avoids PyTorch read-only tensor warnings)."""
    return np.array(arr, copy=True)


def _extract_attr_dict(
    node: Any,
    call_node: Any | None = None,
    fn_proto: Any | None = None,
) -> dict[str, Any]:
    """Extract attributes from an ONNX NodeProto, resolving ``ref_attr_name`` if bound."""
    call_attrs = {a.name: a for a in getattr(call_node, "attribute", [])} if call_node is not None else {}
    fn_defaults = (
        {a.name: a for a in getattr(fn_proto, "attribute_proto", [])} if fn_proto is not None else {}
    )

    def _decode_attr(a: Any) -> Any | None:
        val: Any | None = None
        if a.type == AttributeProto.INT:
            val = a.i
        elif a.type == AttributeProto.FLOAT:
            val = a.f
        elif a.type == AttributeProto.STRING:
            val = a.s.decode("utf-8", errors="replace")
        elif a.type == AttributeProto.INTS:
            val = list(a.ints)
        elif a.type == AttributeProto.FLOATS:
            val = list(a.floats)
        elif a.type == AttributeProto.TENSOR:
            val = numpy_helper.to_array(a.t)
        return val

    attrs: dict[str, Any] = {}
    for a in getattr(node, "attribute", []):
        ref_name = getattr(a, "ref_attr_name", "")
        src_attr = (call_attrs.get(ref_name) or fn_defaults.get(ref_name) or a) if ref_name else a
        val = _decode_attr(src_attr)
        if val is not None:
            attrs[a.name] = val
    return attrs


def _build_inline_const_map(nodes: Any) -> dict[str, np.ndarray]:
    """Extract Constant node values (value, value_int*, value_float*) from ONNX nodes."""
    consts: dict[str, np.ndarray] = {}
    for n in nodes:
        if getattr(n, "op_type", "") == "Constant" and getattr(n, "output", None):
            for a in getattr(n, "attribute", []):
                if a.name == "value":
                    consts[n.output[0]] = _copy_array(numpy_helper.to_array(a.t))
                elif a.name == "value_int":
                    consts[n.output[0]] = np.array(a.i, dtype=np.int64)
                elif a.name == "value_ints":
                    consts[n.output[0]] = np.array(list(a.ints), dtype=np.int64)
                elif a.name == "value_float":
                    consts[n.output[0]] = np.array(a.f, dtype=np.float32)
                elif a.name == "value_floats":
                    consts[n.output[0]] = np.array(list(a.floats), dtype=np.float32)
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
class StaticQuantizedWeights:
    """Extracted weights for static QDQ (``DequantizeLinear -> Linear/Conv``) or ``QLinearConv/MatMul``."""

    name: str
    op_type: str
    weight_q: np.ndarray
    weight_scale: np.ndarray
    weight_zero_point: np.ndarray
    bias: np.ndarray | None = None
    input_scale: np.ndarray | None = None
    input_zero_point: np.ndarray | None = None
    axis: int | None = None
    transpose_weight: bool = True
    strides: tuple[int, ...] = (1, 1)
    pads: tuple[int, ...] = (0, 0, 0, 0)
    dilations: tuple[int, ...] = (1, 1)
    groups: int = 1

    def to_module(self) -> StaticQuantizedLinear | StaticQuantizedConv2d:
        """Instantiate ``StaticQuantizedConv2d`` (if 4D weight) or ``StaticQuantizedLinear``."""
        from neuron_toolkit.eval.pytorch_helpers import (
            StaticQuantizedConv2d,
            StaticQuantizedLinear,
        )

        if self.weight_q.ndim >= 4 or self.op_type in ("Conv", "QLinearConv"):
            kh_pad = self.pads[0] if len(self.pads) >= 2 else 0
            kw_pad = self.pads[1] if len(self.pads) >= 2 else kh_pad
            return StaticQuantizedConv2d.from_onnx_weights(
                _copy_array(self.weight_q),
                _copy_array(self.weight_scale),
                _copy_array(self.weight_zero_point),
                bias=_copy_array(self.bias) if self.bias is not None else None,
                stride=(int(self.strides[0]), int(self.strides[1])) if len(self.strides) >= 2 else (1, 1),
                padding=(int(kh_pad), int(kw_pad)),
                dilation=(int(self.dilations[0]), int(self.dilations[1])) if len(self.dilations) >= 2 else (1, 1),
                groups=self.groups,
                weight_axis=self.axis,
            )
        return StaticQuantizedLinear.from_onnx_weights(
            _copy_array(self.weight_q),
            _copy_array(self.weight_scale),
            _copy_array(self.weight_zero_point),
            bias=_copy_array(self.bias) if self.bias is not None else None,
            input_scale=_copy_array(self.input_scale) if self.input_scale is not None else 1.0,
            input_zero_point=_copy_array(self.input_zero_point) if self.input_zero_point is not None else 0,
            transpose_weight=self.transpose_weight,
            weight_axis=self.axis,
        )


@dataclass
class KVCachePair:
    """Represents a detected past -> present KV-cache state update pair in ONNX."""

    past_input: str
    present_output: str
    update_op: str  # Concat or ScatterND
    node_name: str = ""
    axis: int = 2


@dataclass
class ControlFlowSubgraphInfo:
    """Metadata describing an ONNX ``If``, ``Loop``, or ``Scan`` node and its subgraphs."""

    node_name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    branches: dict[str, dict[str, Any]] = field(default_factory=dict)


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

    def into_module(self, lin: nn.Linear) -> None:
        """Load weights and optional bias in-place into an existing ``torch.nn.Linear``."""
        import torch

        w = _copy_array(self.weight)
        w_pt = w if self.trans_b else np.ascontiguousarray(w.T)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w_pt).to(device=lin.weight.device, dtype=lin.weight.dtype))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(torch.from_numpy(_copy_array(self.bias)).to(device=lin.bias.device, dtype=lin.bias.dtype))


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

    def to_module(self) -> nn.Module:
        """Instantiate and load ``nn.Conv1d``/``Conv2d``/``Conv3d`` (wrapping asymmetric padding if needed)."""
        import torch
        import torch.nn.functional as F  # noqa: N812
        from torch import nn

        w = _copy_array(self.weight)
        spatial_dims = max(1, w.ndim - 2)
        c_out, c_in_g = int(w.shape[0]), int(w.shape[1])
        kernel_size = tuple(int(d) for d in w.shape[2:])
        strides = self.strides[:spatial_dims] if len(self.strides) >= spatial_dims else (1,) * spatial_dims
        dilations = self.dilations[:spatial_dims] if len(self.dilations) >= spatial_dims else (1,) * spatial_dims

        pads = list(self.pads) if self.pads else [0] * (2 * spatial_dims)
        if len(pads) < 2 * spatial_dims:
            pads = pads + [0] * (2 * spatial_dims - len(pads))
        begins = pads[:spatial_dims]
        ends = pads[spatial_dims : 2 * spatial_dims]
        is_symmetric = begins == ends

        conv_cls = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}.get(spatial_dims)
        if conv_cls is None:
            msg = f"Unsupported Conv weight ndim={w.ndim}; expected 3, 4, or 5."
            raise ValueError(msg)

        conv = conv_cls(
            c_in_g * self.groups,
            c_out,
            kernel_size=kernel_size[0] if spatial_dims == 1 else kernel_size,
            stride=strides[0] if spatial_dims == 1 else strides,
            padding=tuple(begins) if is_symmetric else 0,
            dilation=dilations[0] if spatial_dims == 1 else dilations,
            groups=self.groups,
            bias=self.bias is not None,
        )
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w))
            if self.bias is not None and conv.bias is not None:
                conv.bias.copy_(torch.from_numpy(_copy_array(self.bias)))

        if is_symmetric:
            return conv

        # F.pad expects pairs in reverse spatial order: (left, right, top, bottom, ...)
        f_pad: list[int] = []
        for b_p, e_p in zip(reversed(begins), reversed(ends), strict=True):
            f_pad.extend([int(b_p), int(e_p)])

        class _AsymmetricPadConv(nn.Module):
            def __init__(self, inner: nn.Module, pad_spec: tuple[int, ...]) -> None:
                super().__init__()
                self.conv = inner
                self.pad_spec = pad_spec

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(F.pad(x, self.pad_spec))

        return _AsymmetricPadConv(conv, tuple(f_pad))


@dataclass
class GroupNormWeights:
    """Extracted scale/bias/num_groups/epsilon parameters for ONNX ``GroupNormalization``."""

    name: str
    weight: np.ndarray
    bias: np.ndarray | None = None
    num_groups: int = 1
    epsilon: float = 1e-5

    def to_module(self, num_channels: int | None = None) -> nn.GroupNorm:
        """Instantiate and load a ``torch.nn.GroupNorm`` (note ONNX GroupNorm may use per-group or per-channel scale)."""
        import torch
        from torch import nn

        n_ch = num_channels if num_channels is not None else int(self.weight.shape[0])
        gn = nn.GroupNorm(self.num_groups, n_ch, eps=self.epsilon, affine=(n_ch == int(self.weight.shape[0])))
        if gn.affine:
            with torch.no_grad():
                gn.weight.copy_(torch.from_numpy(_copy_array(self.weight)))
                if self.bias is not None and gn.bias is not None:
                    gn.bias.copy_(torch.from_numpy(_copy_array(self.bias)))
        return gn


@dataclass
class RotaryEmbeddingWeights:
    """Extracted frequencies/cos/sin parameters for ``RotaryEmbedding``."""

    name: str
    freqs: np.ndarray | None = None
    cos_cache: np.ndarray | None = None
    sin_cache: np.ndarray | None = None
    interleaved: bool = False
    rotary_embedding_dim: int = 0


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

    def query(
        self,
        tensor_map: dict[str, np.ndarray] | None = None,
        shape_info: ShapeInfo | None = None,
    ) -> NeuronQuery:
        """Return a ``NeuronQuery`` scoped to the inner nodes of this ``FunctionProto``."""
        from neuron_toolkit.query import NeuronQuery

        tmap = dict(_build_inline_const_map(self._proto.node))
        if tensor_map:
            tmap.update(tensor_map)
        s_info = dict(shape_info or {})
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
            shape_info=s_info,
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

    @property
    def shape_info(self) -> ShapeInfo:
        """Propagate parent graph & bound weight shapes through this FunctionProto body."""
        from neuron_toolkit.compiler.symbolic_shape import SymbolicShapeEngine

        # Only feed small constant/weight arrays + initializer shapes to SymbolicShapeEngine
        small_arrays = {
            k: v
            for k, v in self._parent_tensors.items()
            if hasattr(v, "shape")
        }
        top_engine = SymbolicShapeEngine(self._fn._model, small_arrays)
        top_shapes, top_sym = top_engine.propagate()

        in_shapes: dict[str, list[int | str | None]] = {}
        in_sym: dict[str, list[int | str | None]] = {}
        parent_s = dict(getattr(self._fn._parent_graph, "shape_info", {}) or {}) if self._fn._parent_graph else {}

        for b in self.bindings:
            if b.shape:
                in_shapes[b.formal_name] = list(b.shape)
            elif b.actual_name in top_shapes:
                in_shapes[b.formal_name] = list(top_shapes[b.actual_name])
            elif self._parent_call is not None:
                psh = self._parent_call.shape_info.get(b.actual_name)
                if isinstance(psh, dict) and psh.get("shape"):
                    in_shapes[b.formal_name] = list(psh["shape"])
            elif b.actual_name in parent_s and isinstance(parent_s[b.actual_name], dict) and parent_s[b.actual_name].get("shape"):
                in_shapes[b.formal_name] = list(parent_s[b.actual_name]["shape"])
            if b.actual_name in top_sym:
                in_sym[b.formal_name] = list(top_sym[b.actual_name])

        fn_engine = SymbolicShapeEngine(self._fn._model, self.bound_weights)
        prop_sh, _ = fn_engine.propagate_function_body(
            self._fn.proto,
            in_shapes,
            call_node=self._node,
            input_sym_values=in_sym,
        )
        out_info: ShapeInfo = {}
        for k, sh in prop_sh.items():
            out_info[k] = {"shape": list(sh), "dtype": "unknown"}
        for b in self.bindings:
            if b.dtype and b.formal_name in out_info:
                out_info[b.formal_name]["dtype"] = b.dtype
        return out_info

    def query(self) -> NeuronQuery:
        """Return a ``NeuronQuery`` over this function's body with call-site weights & propagated shapes bound."""
        return self._fn.query(tensor_map=self.bound_weights, shape_info=self.shape_info)

    def extract_static_quantized_linears(self, *, recursive: bool = True) -> list[StaticQuantizedWeights]:
        """Extract static QDQ (``DequantizeLinear -> MatMul/Gemm``) and ``QLinearMatMul`` layers."""
        results: list[StaticQuantizedWeights] = []
        nodes = self._fn.nodes
        producers = {o: n for n in nodes for o in n.output if o}
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for n in nodes:
            for inp in n.input:
                if inp:
                    consumers.setdefault(inp, []).append(n)
        fn_map = {f.name: f for f in self._fn._model.functions}

        for n in nodes:
            if recursive and n.op_type in fn_map:
                nested = self.bind_nested(n)
                if nested is not None:
                    results.extend(nested.extract_static_quantized_linears(recursive=True))
                continue

            if n.op_type == "QLinearMatMul" and len(n.input) >= 6:
                w_q = self.resolve_tensor(n.input[3])
                w_sc = self.resolve_tensor(n.input[4])
                w_zp = self.resolve_tensor(n.input[5])
                if w_q is not None and w_sc is not None:
                    results.append(
                        StaticQuantizedWeights(
                            name=n.name or (n.output[0] if n.output else "QLinearMatMul"),
                            op_type="QLinearMatMul",
                            weight_q=w_q,
                            weight_scale=w_sc,
                            weight_zero_point=w_zp if w_zp is not None else np.zeros((), dtype=w_q.dtype),
                            input_scale=self.resolve_tensor(n.input[1]),
                            input_zero_point=self.resolve_tensor(n.input[2]),
                            transpose_weight=False,
                        )
                    )
                continue

            if n.op_type in ("MatMul", "Gemm") and len(n.input) >= 2:
                w_prod = producers.get(n.input[1])
                if w_prod is None or w_prod.op_type != "DequantizeLinear" or len(w_prod.input) < 2:
                    continue
                w_q = self.resolve_tensor(w_prod.input[0])
                w_sc = self.resolve_tensor(w_prod.input[1])
                w_zp = (
                    self.resolve_tensor(w_prod.input[2])
                    if len(w_prod.input) >= 3 and w_prod.input[2]
                    else np.zeros((), dtype=np.int8)
                )
                if w_q is None or w_sc is None:
                    continue
                attrs = self._resolve_node_attrs(n)
                w_attrs = self._resolve_node_attrs(w_prod)
                trans_b = bool(attrs.get("transB", 0)) if n.op_type == "Gemm" else False
                bias = self.resolve_tensor(n.input[2]) if (n.op_type == "Gemm" and len(n.input) >= 3 and n.input[2]) else None
                if bias is None and n.output:
                    out_f = w_q.shape[0] if trans_b else w_q.shape[-1]
                    for cand in consumers.get(n.output[0], []):
                        if cand.op_type == "Add" and len(cand.input) >= 2:
                            other = cand.input[1] if cand.input[0] == n.output[0] else cand.input[0]
                            cb = self.resolve_tensor(other)
                            if cb is not None and cb.ndim == 1 and cb.shape[0] == out_f:
                                bias = cb
                                break
                x_sc = None
                x_zp = None
                x_prod = producers.get(n.input[0])
                if x_prod is not None and x_prod.op_type == "DequantizeLinear" and len(x_prod.input) >= 2:
                    x_sc = self.resolve_tensor(x_prod.input[1])
                    x_zp = self.resolve_tensor(x_prod.input[2]) if len(x_prod.input) >= 3 and x_prod.input[2] else None
                results.append(
                    StaticQuantizedWeights(
                        name=n.name or (n.output[0] if n.output else n.op_type),
                        op_type=n.op_type,
                        weight_q=w_q,
                        weight_scale=w_sc,
                        weight_zero_point=w_zp if w_zp is not None else np.zeros((), dtype=w_q.dtype),
                        bias=bias,
                        input_scale=x_sc,
                        input_zero_point=x_zp,
                        axis=w_attrs.get("axis"),
                        transpose_weight=trans_b,
                    )
                )
        return results

    def extract_static_quantized_convs(self, *, recursive: bool = True) -> list[StaticQuantizedWeights]:
        """Extract static QDQ (``DequantizeLinear -> Conv``) and ``QLinearConv`` layers."""
        results: list[StaticQuantizedWeights] = []
        nodes = self._fn.nodes
        producers = {o: n for n in nodes for o in n.output if o}
        fn_map = {f.name: f for f in self._fn._model.functions}

        for n in nodes:
            if recursive and n.op_type in fn_map:
                nested = self.bind_nested(n)
                if nested is not None:
                    results.extend(nested.extract_static_quantized_convs(recursive=True))
                continue
            attrs = self._resolve_node_attrs(n)
            strides = tuple(int(v) for v in attrs.get("strides", [1, 1]))
            pads = tuple(int(v) for v in attrs.get("pads", [0, 0, 0, 0]))
            dilations = tuple(int(v) for v in attrs.get("dilations", [1, 1]))
            groups = int(attrs.get("group", 1))

            if n.op_type == "QLinearConv" and len(n.input) >= 8:
                w_q = self.resolve_tensor(n.input[3])
                w_sc = self.resolve_tensor(n.input[4])
                w_zp = self.resolve_tensor(n.input[5])
                bias = self.resolve_tensor(n.input[8]) if len(n.input) >= 9 and n.input[8] else None
                if w_q is not None and w_sc is not None:
                    results.append(
                        StaticQuantizedWeights(
                            name=n.name or (n.output[0] if n.output else "QLinearConv"),
                            op_type="QLinearConv",
                            weight_q=w_q,
                            weight_scale=w_sc,
                            weight_zero_point=w_zp if w_zp is not None else np.zeros((), dtype=w_q.dtype),
                            bias=bias,
                            input_scale=self.resolve_tensor(n.input[1]),
                            input_zero_point=self.resolve_tensor(n.input[2]),
                            axis=0 if np.asarray(w_sc).ndim >= 1 and np.asarray(w_sc).size > 1 else None,
                            strides=strides,
                            pads=pads,
                            dilations=dilations,
                            groups=groups,
                        )
                    )
            elif n.op_type == "Conv" and len(n.input) >= 2:
                w_prod = producers.get(n.input[1])
                if w_prod is None or w_prod.op_type != "DequantizeLinear" or len(w_prod.input) < 2:
                    continue
                w_q = self.resolve_tensor(w_prod.input[0])
                w_sc = self.resolve_tensor(w_prod.input[1])
                w_zp = (
                    self.resolve_tensor(w_prod.input[2])
                    if len(w_prod.input) >= 3 and w_prod.input[2]
                    else np.zeros((), dtype=np.int8)
                )
                if w_q is None or w_sc is None:
                    continue
                bias = self.resolve_tensor(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
                w_attrs = self._resolve_node_attrs(w_prod)
                results.append(
                    StaticQuantizedWeights(
                        name=n.name or (n.output[0] if n.output else "Conv"),
                        op_type="Conv",
                        weight_q=w_q,
                        weight_scale=w_sc,
                        weight_zero_point=w_zp if w_zp is not None else np.zeros((), dtype=w_q.dtype),
                        bias=bias,
                        axis=w_attrs.get("axis", 0 if np.asarray(w_sc).size > 1 else None),
                        strides=strides,
                        pads=pads,
                        dilations=dilations,
                        groups=groups,
                    )
                )
        return results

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

    def _resolve_node_attrs(self, node: Any) -> dict[str, Any]:
        """Extract node attributes while resolving ``ref_attr_name`` against this call site."""
        return _extract_attr_dict(node, call_node=self._node, fn_proto=self._fn.proto)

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
            attrs = self._resolve_node_attrs(n)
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
        """Extract float ``Gemm`` / ``MatMul`` / ``neuron.functions::Linear`` (+ Add/BiasGelu bias) layers."""
        linears: list[LinearWeights] = []
        nodes = self._fn.nodes
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for n in nodes:
            for inp in n.input:
                if inp:
                    consumers.setdefault(inp, []).append(n)

        def _check_trailing_bias(out_edge: str, out_features: int, base_bias: np.ndarray | None) -> np.ndarray | None:
            bias = base_bias
            if not out_edge:
                return bias
            for cand in consumers.get(out_edge, []):
                if cand.op_type in ("Add", "BiasGelu") and len(cand.input) >= 2:
                    other_in = cand.input[1] if cand.input[0] == out_edge else cand.input[0]
                    cand_b = self.resolve_tensor(other_in)
                    if cand_b is not None and cand_b.ndim == 1 and cand_b.shape[0] == out_features:
                        bias = cand_b if bias is None else (bias + cand_b)
                        if cand.op_type == "Add":
                            # Also check if BiasGelu immediately follows Add
                            for post in consumers.get(cand.output[0] if cand.output else "", []):
                                if post.op_type == "BiasGelu" and len(post.input) >= 2:
                                    post_other = post.input[1] if post.input[0] == cand.output[0] else post.input[0]
                                    post_b = self.resolve_tensor(post_other)
                                    if post_b is not None and post_b.ndim == 1 and post_b.shape[0] == out_features:
                                        bias = bias + post_b
                        break
            return bias

        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in nodes:
            if n.op_type in fn_map and (n.domain == "neuron.functions" or n.op_type.startswith("Linear")):
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    nested_lins = nested_site.extract_linears(recursive=True)
                    if len(nested_lins) == 1 and n.op_type.startswith("Linear") and n.output:
                        lw = nested_lins[0]
                        out_f = lw.weight.shape[0] if lw.trans_b else lw.weight.shape[1]
                        lw.bias = _check_trailing_bias(n.output[0], out_f, lw.bias)
                        linears.append(lw)
                        continue
                    if recursive:
                        linears.extend(nested_lins)
                        continue
            elif recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    linears.extend(nested_site.extract_linears(recursive=True))
                continue

            if n.op_type not in ("MatMul", "Gemm") or len(n.input) < 2:
                continue
            w = self.resolve_tensor(n.input[1])
            if w is None or w.ndim != 2:
                continue
            attrs = self._resolve_node_attrs(n)
            trans_b = bool(attrs.get("transB", 0)) if n.op_type == "Gemm" else False
            bias: np.ndarray | None = None
            if n.op_type == "Gemm" and len(n.input) >= 3 and n.input[2]:
                bias = self.resolve_tensor(n.input[2])
            if n.output:
                out_features = w.shape[0] if trans_b else w.shape[1]
                bias = _check_trailing_bias(n.output[0], out_features, bias)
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
        """Extract ``Conv`` weights and attributes (resolving ``ref_attr_name``) in topological order."""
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
            attrs = self._resolve_node_attrs(n)
            spatial_dims = max(1, w.ndim - 2)
            convs.append(
                ConvWeights(
                    name=n.name or (n.output[0] if n.output else "Conv"),
                    weight=w,
                    bias=b,
                    strides=tuple(int(x) for x in attrs.get("strides", [1] * spatial_dims)),
                    pads=tuple(int(x) for x in attrs.get("pads", [0] * (2 * spatial_dims))),
                    dilations=tuple(int(x) for x in attrs.get("dilations", [1] * spatial_dims)),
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
            attrs = self._resolve_node_attrs(n)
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

    def extract_groupnorms(self, *, recursive: bool = True) -> list[GroupNormWeights]:
        """Extract ``GroupNormalization`` parameters in topological order."""
        gns: list[GroupNormWeights] = []
        fn_map = {f.name: f for f in self._fn._model.functions}
        for n in self._fn.nodes:
            if recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    gns.extend(nested_site.extract_groupnorms(recursive=True))
                continue
            if n.op_type != "GroupNormalization" or len(n.input) < 2:
                continue
            scale = self.resolve_tensor(n.input[1])
            bias = self.resolve_tensor(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
            if scale is None:
                continue
            attrs = self._resolve_node_attrs(n)
            gns.append(
                GroupNormWeights(
                    name=n.name or (n.output[0] if n.output else "GroupNormalization"),
                    weight=scale,
                    bias=bias,
                    num_groups=int(attrs.get("num_groups", 1)),
                    epsilon=float(attrs.get("epsilon", 1e-5)),
                )
            )
        return gns

    def extract_rotary_embeddings(self, *, recursive: bool = True) -> list[RotaryEmbeddingWeights]:
        """Extract ``RotaryEmbedding`` caches/frequencies and attributes in topological order."""
        ropes: list[RotaryEmbeddingWeights] = []
        fn_map = {f.name: f for f in self._fn._model.functions}
        einsum_freqs = [
            arr
            for _, arr in self.extract_constants(min_numel=2, consumer_op="Einsum", recursive=False)
        ]
        for n in self._fn.nodes:
            is_rope = n.op_type == "RotaryEmbedding" or n.op_type.startswith("RotaryEmbedding_")
            if is_rope:
                attrs = self._resolve_node_attrs(n)
                cos_c = self.resolve_tensor(n.input[1]) if len(n.input) >= 2 and n.input[1] else None
                sin_c = self.resolve_tensor(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
                ropes.append(
                    RotaryEmbeddingWeights(
                        name=n.name or n.op_type,
                        freqs=einsum_freqs[0] if einsum_freqs else None,
                        cos_cache=cos_c,
                        sin_cache=sin_c,
                        interleaved=bool(attrs.get("interleaved", 0)),
                        rotary_embedding_dim=int(attrs.get("rotary_embedding_dim", 0)),
                    )
                )
            elif recursive and n.op_type in fn_map:
                nested_site = self.bind_nested(n)
                if nested_site is not None:
                    ropes.extend(nested_site.extract_rotary_embeddings(recursive=True))
        return ropes

    def extract_constants(
        self,
        *,
        min_numel: int = 2,
        ndim: int | None = None,
        consumer_op: str | None = None,
        recursive: bool = True,
        include_inline: bool = True,
    ) -> list[tuple[str, np.ndarray]]:
        """Extract bound parameter tensors and inline FunctionProto Constants matching constraints."""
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

        seen_names: set[str] = set()
        for b in self.bindings:
            if b.value is None:
                continue
            if b.value.size < min_numel:
                continue
            if ndim is not None and b.value.ndim != ndim:
                continue
            if allowed_names is not None and b.formal_name not in allowed_names:
                continue
            seen_names.add(b.formal_name)
            results.append((b.formal_name, _copy_array(b.value)))

        if include_inline:
            for cname, arr in _build_inline_const_map(self._fn.nodes).items():
                if cname in seen_names:
                    continue
                if arr.size < min_numel:
                    continue
                if ndim is not None and arr.ndim != ndim:
                    continue
                if allowed_names is not None and cname not in allowed_names:
                    continue
                results.append((cname, _copy_array(arr)))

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
                                include_inline=include_inline,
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
    """Discover Gather (+ optional DequantizeLinear) and MultiFieldEmbedding tables."""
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
        # Trace linear reshape/transpose chain downstream to DequantizeLinear without jumping unrelated branches
        if hasattr(g_node, "output") and g_node.output:
            nodes_all = list(getattr(getattr(graph, "_backend", None), "nodes", []))
            prod_to_cons: dict[str, list[Any]] = {}
            for nd in nodes_all:
                for inp in getattr(nd, "input", []):
                    if inp:
                        prod_to_cons.setdefault(inp, []).append(nd)
            curr_nodes = [g_node]
            deq = None
            for _ in range(4):
                nxt_nodes: list[Any] = []
                for cn in curr_nodes:
                    for out in getattr(cn, "output", []):
                        for cand in prod_to_cons.get(out, []):
                            op = getattr(cand, "op_type", "")
                            if op == "DequantizeLinear":
                                deq = cand
                                break
                            if op in ("Reshape", "Transpose", "Squeeze", "Unsqueeze", "Identity"):
                                nxt_nodes.append(cand)
                        if deq is not None:
                            break
                    if deq is not None:
                        break
                if deq is not None or not nxt_nodes:
                    break
                curr_nodes = nxt_nodes
            if deq is None:
                sub_q = q_root.filter(lambda n, target=g_node: n is target).descendants(max_depth=2)
                deq = sub_q.op("DequantizeLinear").first()
            if deq is not None:
                d_in = list(getattr(deq, "input", []))
                if len(d_in) >= 2 and d_in[1] in tmap:
                    entry["scale"] = _copy_array(np.asarray(tmap[d_in[1]]))
                if len(d_in) >= 3 and d_in[2] in tmap:
                    entry["zero_point"] = _copy_array(np.asarray(tmap[d_in[2]]))
        results.append(entry)

    # Also inspect MultiFieldEmbedding* custom FunctionProto call sites
    model = getattr(getattr(graph, "_backend", None), "model", None)
    if model is not None and getattr(model, "functions", None):
        for site in find_call_sites(model, graph, pattern="MultiFieldEmbedding*"):
            tables = [
                (b.formal_name, _copy_array(b.value))
                for b in site.bindings
                if b.value is not None and b.value.ndim >= 2
            ]
            if tables:
                results.append(
                    {
                        "name": site.name,
                        "op_type": site.op_type,
                        "weight": tables[0][1],
                        "tables": tables,
                        "scale": None,
                        "zero_point": None,
                    }
                )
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
    """Extract top-level float ``Gemm`` / ``MatMul`` / ``neuron.functions::Linear`` layers via ``NeuronQuery``."""
    linears: list[LinearWeights] = []
    tmap = graph.tensor_map
    backend = getattr(graph, "_backend", None)
    model = getattr(backend, "model", None)
    fn_map = {f.name: NeuronFunction(f, model, graph) for f in getattr(model, "functions", [])} if model else {}
    nodes = list(graph._backend.nodes)
    consumers: dict[str, list[Any]] = {}
    for n in nodes:
        for inp in getattr(n, "input", []):
            if inp:
                consumers.setdefault(inp, []).append(n)

    for n in nodes:
        op_t = getattr(n, "op_type", "")
        if op_t in fn_map and op_t.startswith("Linear"):
            parent_tensors = build_parent_tensor_map(model) if model is not None else {}
            site = FunctionCallSite(n, fn_map[op_t], parent_tensors)
            linears.extend(site.extract_linears(recursive=True))
            continue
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
                if getattr(cand, "op_type", "") in ("Add", "BiasGelu"):
                    c_in = list(getattr(cand, "input", []))
                    if len(c_in) >= 2:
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


def extract_top_level_groupnorms(graph: NeuronGraph) -> list[GroupNormWeights]:
    """Extract top-level ``GroupNormalization`` parameters in topological order."""
    gns: list[GroupNormWeights] = []
    tmap = graph.tensor_map
    backend = getattr(graph, "_backend", None)
    for n in graph.query().op("GroupNormalization"):
        inps = list(getattr(n, "input", []))
        if len(inps) < 2 or inps[1] not in tmap:
            continue
        attrs = backend.get_node_attrs(n) if backend and hasattr(backend, "get_node_attrs") else _extract_attr_dict(n)
        outs = list(getattr(n, "output", []))
        gns.append(
            GroupNormWeights(
                name=getattr(n, "name", "") or (outs[0] if outs else "GroupNormalization"),
                weight=_copy_array(np.asarray(tmap[inps[1]])),
                bias=_copy_array(np.asarray(tmap[inps[2]])) if len(inps) >= 3 and inps[2] in tmap else None,
                num_groups=int(attrs.get("num_groups", 1)),
                epsilon=float(attrs.get("epsilon", 1e-5)),
            )
        )
    return gns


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


def _graph_proto_from_source(source: Any) -> onnx.GraphProto | None:
    model = getattr(getattr(source, "_backend", None), "model", source)
    if isinstance(model, onnx.ModelProto):
        return model.graph
    return None


def detect_kv_cache_pairs(model_or_graph: Any) -> list[KVCachePair]:
    """Detect autoregressive KV-cache input/output pairs updated via ``Concat`` or ``ScatterND``."""
    graph_proto = _graph_proto_from_source(model_or_graph)
    if graph_proto is None:
        return []
    init_names = {i.name for i in graph_proto.initializer}
    in_names = {i.name for i in graph_proto.input if i.name not in init_names}
    out_names = {o.name for o in graph_proto.output}
    pairs: list[KVCachePair] = []
    for n in graph_proto.node:
        if n.op_type in ("Concat", "ScatterND", "ScatterElements") and n.output:
            in_matches = [i for i in n.input if i in in_names]
            out_matches = [o for o in n.output if o in out_names]
            if in_matches and out_matches:
                attrs = _extract_attr_dict(n)
                pairs.append(
                    KVCachePair(
                        past_input=in_matches[0],
                        present_output=out_matches[0],
                        update_op=n.op_type,
                        node_name=n.name or n.op_type,
                        axis=int(attrs.get("axis", 2)),
                    )
                )
    return pairs


def extract_control_flow_subgraphs(model_or_graph: Any) -> list[ControlFlowSubgraphInfo]:
    """Inspect ONNX ``If``, ``Loop``, and ``Scan`` nodes and summarize their inner branch subgraphs."""
    graph_proto = _graph_proto_from_source(model_or_graph)
    if graph_proto is None:
        return []

    def _walk(nodes: Any, prefix: str = "") -> list[ControlFlowSubgraphInfo]:
        out: list[ControlFlowSubgraphInfo] = []
        for idx, n in enumerate(nodes):
            if n.op_type not in ("If", "Loop", "Scan"):
                continue
            node_id = n.name or f"{prefix}{n.op_type}_{idx}"
            branches: dict[str, dict[str, Any]] = {}
            for a in n.attribute:
                if a.type == AttributeProto.GRAPH and a.g is not None:
                    sub = a.g
                    branches[a.name] = {
                        "inputs": [i.name for i in sub.input],
                        "outputs": [o.name for o in sub.output],
                        "num_nodes": len(sub.node),
                        "op_types": [sn.op_type for sn in sub.node],
                        "nested": _walk(sub.node, prefix=f"{node_id}.{a.name}."),
                    }
            out.append(
                ControlFlowSubgraphInfo(
                    node_name=node_id,
                    op_type=n.op_type,
                    inputs=list(n.input),
                    outputs=list(n.output),
                    branches=branches,
                )
            )
        return out

    return _walk(graph_proto.node)


def extract_top_level_static_quantized_linears(graph: NeuronGraph) -> list[StaticQuantizedWeights]:
    """Extract top-level static QDQ / ``QLinearMatMul`` linear layers."""
    model = getattr(getattr(graph, "_backend", None), "model", None)
    if model is None:
        return []
    pseudo_fn = onnx.helper.make_function(
        domain="local",
        fname="_TopGraph",
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        nodes=list(model.graph.node),
        opset_imports=list(model.opset_import),
    )
    nf = NeuronFunction(pseudo_fn, model, graph)
    pseudo_call = onnx.helper.make_node("_TopGraph", list(graph.inputs), list(graph.outputs), domain="local")
    site = FunctionCallSite(pseudo_call, nf, build_parent_tensor_map(model))
    return site.extract_static_quantized_linears(recursive=False)


def extract_top_level_static_quantized_convs(graph: NeuronGraph) -> list[StaticQuantizedWeights]:
    """Extract top-level static QDQ / ``QLinearConv`` convolution layers."""
    model = getattr(getattr(graph, "_backend", None), "model", None)
    if model is None:
        return []
    pseudo_fn = onnx.helper.make_function(
        domain="local",
        fname="_TopGraph",
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        nodes=list(model.graph.node),
        opset_imports=list(model.opset_import),
    )
    nf = NeuronFunction(pseudo_fn, model, graph)
    pseudo_call = onnx.helper.make_node("_TopGraph", list(graph.inputs), list(graph.outputs), domain="local")
    site = FunctionCallSite(pseudo_call, nf, build_parent_tensor_map(model))
    return site.extract_static_quantized_convs(recursive=False)


__all__ = [
    "BatchNormWeights",
    "ControlFlowSubgraphInfo",
    "ConvWeights",
    "FunctionCallSite",
    "FunctionPortBinding",
    "GroupNormWeights",
    "KVCachePair",
    "LayerNormWeights",
    "LinearWeights",
    "NeuronFunction",
    "QuantizedLinearWeights",
    "RotaryEmbeddingWeights",
    "StaticQuantizedWeights",
    "build_parent_tensor_map",
    "detect_kv_cache_pairs",
    "extract_control_flow_subgraphs",
    "extract_top_level_batchnorms",
    "extract_top_level_convs",
    "extract_top_level_embeddings",
    "extract_top_level_groupnorms",
    "extract_top_level_linears",
    "extract_top_level_norms",
    "extract_top_level_static_quantized_convs",
    "extract_top_level_static_quantized_linears",
    "find_call_sites",
]
