"""ONNX backend parser."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import ItemsView, Iterator, KeysView, Mapping, Sequence, ValuesView
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import onnx
from onnx import ModelProto, numpy_helper
from onnx.onnx_pb import NodeProto

from neuron_toolkit._utils import ShapeInfo, _GraphShim
from neuron_toolkit.backends.base import BaseParser, BaseRewriter
from neuron_toolkit.backends.onnx.utils import _build_shape_info
from neuron_toolkit.query import NeuronQuery

if TYPE_CHECKING:
    from neuron_toolkit.pattern import MatchResult, Pattern

log = logging.getLogger("neuron_toolkit.backends.onnx")


class LazyTensorMap(dict[str, "np.ndarray"]):
    """Lazy-loading map for ONNX initializers with non-materializing shape/dtype metadata."""

    _ONNX_DTYPE_NAMES: ClassVar[dict[int, str]] = {
        int(onnx.TensorProto.FLOAT): "float32",
        int(onnx.TensorProto.UINT8): "uint8",
        int(onnx.TensorProto.INT8): "int8",
        int(onnx.TensorProto.UINT16): "uint16",
        int(onnx.TensorProto.INT16): "int16",
        int(onnx.TensorProto.INT32): "int32",
        int(onnx.TensorProto.INT64): "int64",
        int(onnx.TensorProto.BOOL): "bool",
        int(onnx.TensorProto.FLOAT16): "float16",
        int(onnx.TensorProto.BFLOAT16): "bfloat16",
        int(onnx.TensorProto.DOUBLE): "float64",
    }

    def __init__(self, initializers: Sequence[onnx.TensorProto]) -> None:
        super().__init__()
        self._initializers = {t.name: t for t in initializers}
        self._keys: set[str] = set(self._initializers.keys())
        self._shapes: dict[str, tuple[int, ...]] = {
            t.name: tuple(int(d) for d in t.dims) for t in initializers
        }
        self._dtypes: dict[str, str] = {
            t.name: self._ONNX_DTYPE_NAMES.get(int(t.data_type), "float32") for t in initializers
        }
        self._external: set[str] = {
            t.name
            for t in initializers
            if int(getattr(t, "data_location", 0)) == int(getattr(onnx.TensorProto, "EXTERNAL", 1))
        }
        self._cache: dict[str, np.ndarray] = {}

    def tensor_shape(self, key: str) -> tuple[int, ...] | None:
        """Return initializer shape without materializing >2GB weight arrays."""
        if key in self._cache:
            return tuple(self._cache[key].shape)
        if key in self._shapes:
            return self._shapes[key]
        if super().__contains__(key):
            return tuple(super().__getitem__(key).shape)
        return None

    def tensor_dtype(self, key: str) -> str | None:
        """Return initializer dtype string without materializing >2GB weight arrays."""
        if key in self._cache:
            return str(self._cache[key].dtype)
        if key in self._dtypes:
            return self._dtypes[key]
        if super().__contains__(key):
            return str(super().__getitem__(key).dtype)
        return None

    def is_external_initializer(self, key: str) -> bool:
        """Return True if the initializer points to external data storage."""
        return key in self._external

    def total_initializer_elements(self) -> int:
        """Sum total parameter/buffer elements across all initializers without loading data."""
        total = 0
        for key in self._keys:
            sh = self.tensor_shape(key)
            if sh is not None:
                prod = 1
                for d in sh:
                    prod *= int(d)
                total += prod
        return total

    def get_readonly(self, key: str) -> np.ndarray | None:
        """Return cached array view without triggering an extra writable copy."""
        if key not in self._keys and not super().__contains__(key):
            return None
        return self[key]

    def __getitem__(self, key: str) -> np.ndarray:
        if key in self._cache:
            return self._cache[key]
        if key in self._initializers:
            proto = self._initializers.pop(key)
            try:
                arr = numpy_helper.to_array(proto)
            except Exception as exc:
                log.warning("Could not convert initializer %s to array: %s", key, exc)
                arr = np.zeros((0,), dtype=np.float32)
            self._cache[key] = arr
            self._shapes[key] = tuple(arr.shape)
            self._dtypes[key] = str(arr.dtype)
            return arr
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: np.ndarray) -> None:
        self._cache[key] = value
        self._keys.add(key)
        self._shapes[key] = tuple(int(d) for d in value.shape)
        self._dtypes[key] = str(value.dtype)
        self._external.discard(key)
        self._initializers.pop(key, None)

    def __contains__(self, key: object) -> bool:
        return key in self._keys or key in self._cache or super().__contains__(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Get tensor by key with optional default."""
        try:
            return self[key]
        except KeyError:
            return default

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def keys(self) -> KeysView[str]:
        return self._keys  # type: ignore[return-value]

    def values(self) -> ValuesView[np.ndarray]:
        """Materialize and return all initializer values."""
        return {k: self[k] for k in self._keys}.values()  # type: ignore[return-value]

    def items(self) -> ItemsView[str, np.ndarray]:
        return {k: self[k] for k in self._keys}.items()

    def copy(self) -> dict[str, np.ndarray]:
        """Return a materialized shallow dict copy of all tensors."""
        return {k: self[k] for k in self._keys}

    def pop(self, key: str, *default: Any) -> Any:
        if key in self._keys:
            val = self[key]
            self._keys.discard(key)
            self._cache.pop(key, None)
            self._initializers.pop(key, None)
            return val
        if default:
            return default[0]
        raise KeyError(key)

    def update(self, other: Any = (), /, **kwargs: np.ndarray) -> None:
        if isinstance(other, Mapping):
            for k, v in other.items():
                self[k] = v
        else:
            for k, v in other:
                self[k] = v
        for k, v in kwargs.items():
            self[k] = v

    def setdefault(self, key: str, default: np.ndarray | None = None) -> np.ndarray:
        if key in self:
            return self[key]
        if default is None:
            default = np.zeros((0,), dtype=np.float32)
        self[key] = default
        return default


class ONNXParser(BaseParser):
    """Load an ONNX model and expose it for querying and pattern matching."""

    def __init__(
        self,
        onnx_source: str | bytes | ModelProto,
        *,
        infer_shapes: bool = True,
        **_kwargs: object,
    ) -> None:
        """Initialize the ONNXParser with model file, bytes, or ModelProto."""
        if isinstance(onnx_source, ModelProto):
            self.model = onnx_source
        elif isinstance(onnx_source, bytes):
            self.model = onnx.load_model_from_string(onnx_source)
        else:
            log.info("Loading ONNX model from %r", onnx_source)
            load_ext = _kwargs.get("load_external_data", True)
            try:
                self.model = onnx.load(onnx_source, load_external_data=bool(load_ext))
            except Exception as exc:
                if load_ext:
                    log.warning(
                        "Loading ONNX model with external data failed (%s). Retrying with load_external_data=False...",
                        exc,
                    )
                    self.model = onnx.load(onnx_source, load_external_data=False)
                else:
                    raise

        shape_source = self.model
        if infer_shapes:
            try:
                tmp_model = onnx.ModelProto()
                tmp_model.CopyFrom(self.model)
                kept_fns = [
                    f for f in tmp_model.functions if f.domain != "custom.pytorch"
                ]
                del tmp_model.functions[:]
                tmp_model.functions.extend(kept_fns)
                shape_source = onnx.shape_inference.infer_shapes(tmp_model)
                log.debug("Shape inference completed.")
            except Exception as exc:
                log.warning("Shape inference failed: %s", exc)
                shape_source = self.model

        self.nodes: list[NodeProto] = list(self.model.graph.node)
        self.tensor_map = LazyTensorMap(self.model.graph.initializer)
        init_names = {init.name for init in self.model.graph.initializer}
        self.inputs: list[str] = [i.name for i in self.model.graph.input if i.name not in init_names]
        self.outputs: list[str] = [o.name for o in self.model.graph.output]
        self.graph_inputs: set[str] = {i.name for i in self.model.graph.input}
        self.graph_outputs: set[str] = {o.name for o in self.model.graph.output}
        self.shape_info: ShapeInfo = _build_shape_info(shape_source)

        log.info(
            "Model loaded: %d nodes, %d tensors, %d inputs, "
            "%d outputs, %d shape annotations",
            len(self.nodes),
            len(self.tensor_map),
            len(self.graph_inputs),
            len(self.graph_outputs),
            len(self.shape_info),
        )

    def replace_weights(
        self,
        weights_dict: Mapping[str, Any],
        strict: bool = False,
    ) -> dict[str, list[str]]:
        """Replace model weights and initializers in-place from a weights dictionary."""
        import numpy as np
        from onnx import numpy_helper

        model_keys = set(self.tensor_map.keys())
        provided_keys = set(weights_dict.keys())

        missing_keys = sorted(model_keys - provided_keys)
        unexpected_keys = sorted(provided_keys - model_keys)

        if strict:
            if missing_keys:
                msg = f"Missing key(s) in weights: {missing_keys}"
                raise ValueError(msg)
            if unexpected_keys:
                msg = f"Unexpected key(s) in weights: {unexpected_keys}"
                raise ValueError(msg)

        for init in self.model.graph.initializer:
            if init.name in weights_dict:
                new_arr = np.asarray(weights_dict[init.name])
                new_proto = numpy_helper.from_array(new_arr, name=init.name)
                init.CopyFrom(new_proto)
                if hasattr(self.tensor_map, "_cache"):
                    self.tensor_map._cache[init.name] = new_arr
                if hasattr(self.tensor_map, "_initializers"):
                    self.tensor_map._initializers[init.name] = new_proto

        return {
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }

    def load_safetensors(
        self,
        path: str,
        strict: bool = False,
    ) -> dict[str, list[str]]:
        """Load weights from a .safetensors file and replace model initializers in-place."""
        from neuron_toolkit.exporter import load_safetensors

        weights = load_safetensors(path)
        return self.replace_weights(weights, strict=strict)

    # ------------------------------------------------------------------

    def find(self) -> NeuronQuery:
        """Return an NeuronQuery over **all** nodes in the graph."""
        return NeuronQuery(
            list(self.nodes),
            self.tensor_map,
            self.nodes,
            self.graph_inputs,
            self.graph_outputs,
            self.shape_info,
            backend=self,
        )

    def pattern_detect(
        self,
        pattern: Pattern,
        start_node: object | None = None,
        end_node: object | None = None,
    ) -> MatchResult | None:
        """Create a PatternDetector bound to this model and call match()."""
        from neuron_toolkit.pattern import PatternDetector

        shim = _GraphShim(self.nodes, self.tensor_map, self.shape_info, backend=self)
        det = PatternDetector(shim, start_node=start_node, end_node=end_node)
        return det.match(pattern)

    def rewriter(self) -> BaseRewriter:
        """Return a rewriter bound to this model."""
        from neuron_toolkit.backends.onnx.rewriter import ONNXRewriter

        return ONNXRewriter(self)

    def get_node_attrs(self, node: object) -> dict[str, object]:
        """Extract attributes from an ONNX node."""
        from neuron_toolkit.backends.onnx.utils import _node_attrs

        return _node_attrs(cast(NodeProto, node))

    def is_constant_node(self, node: object) -> bool:
        """Check if node is an ONNX Constant."""
        return getattr(node, "op_type", None) == "Constant"

    def get_constant_value(self, node: object) -> object | None:
        """Extract value from ONNX Constant node."""
        from onnx import numpy_helper

        for attr in getattr(node, "attribute", []):
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
        return None

    def summary(self) -> str:
        """Return a human-readable summary of the model."""
        op_counts = Counter(n.op_type for n in self.nodes)
        lines = [
            "ONNX model summary",
            f"  Nodes        : {len(self.nodes)}",
            f"  Tensors      : {len(self.tensor_map)}",
            f"  Graph inputs : {len(self.graph_inputs)}",
            f"  Graph outputs: {len(self.graph_outputs)}",
            f"  Shape info   : {len(self.shape_info)} annotated tensors",
            f"  Op types ({len(op_counts)}):",
        ]
        for op, cnt in op_counts.most_common():
            lines.append(f"    {op:<24} {cnt:>5}")
        return "\n".join(lines)

    def slice(
        self,
        start_points: list[str | object] | str | object,
        end_points: list[str | object] | str | object,
        output_path: str | None = None,
    ) -> ONNXParser:
        """Slice the ONNX model between start and end points and return a new ONNXParser."""
        import tempfile

        import onnx
        import onnx.utils

        from neuron_toolkit._utils import trace_subgraph_boundaries

        # 1. Trace boundaries to find inputs and outputs tensor names
        _, inputs, outputs = trace_subgraph_boundaries(
            self.nodes, self.tensor_map, start_points, end_points, self.graph_outputs
        )

        from pathlib import Path

        # 2. Extract using onnx.utils.extract_model via a temporary directory
        with tempfile.TemporaryDirectory(prefix="neuron_toolkit_slice_") as temp_dir:
            in_path = str(Path(temp_dir) / "in.onnx")
            out_path = str(Path(temp_dir) / "out.onnx")

            onnx.save(self.model, in_path)
            onnx.utils.extract_model(
                input_path=in_path,
                output_path=out_path,
                input_names=inputs,
                output_names=outputs,
                check_model=True,
                infer_shapes=True,
            )
            extracted_model = onnx.load(out_path)

            if output_path:
                onnx.save(extracted_model, output_path)

            return ONNXParser(extracted_model)
