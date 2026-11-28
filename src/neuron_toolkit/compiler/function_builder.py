"""PyTorch nn.Module -> ONNX FunctionProto Builder (DEPRECATED Compatibility Shim).

All compiler canonicalization and synthesis passes now construct pure-ONNX
``FunctionProto`` subgraphs directly via ``onnx.helper`` +
``ensure_specialized_function_proto`` without ``torch.onnx.export``.
This module is retained only for backward compatibility with external callers.
"""

from __future__ import annotations

import copy
import io
import warnings
from typing import Any

import onnx
import torch
import torch.nn as nn
from onnx import helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import LATEST_OPSET

_EXPORT_OPSET = min(LATEST_OPSET, 20)
_FUNCTION_PROTO_CACHE: dict[tuple[Any, ...], tuple[list[str], list[str], list[onnx.NodeProto]]] = {}


def export_module_to_nodes(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    formal_inputs: list[str],
    formal_outputs: list[str],
    *,
    cache_key: tuple[Any, ...] | None = None,
    opset_version: int = _EXPORT_OPSET,
) -> tuple[list[str], list[str], list[onnx.NodeProto]]:
    """Export a PyTorch ``nn.Module`` in-memory and return ``(inputs, outputs, body_nodes)``.

    Any ONNX initializers produced by ``torch.onnx.export`` (e.g., scalar literals)
    are converted into inline ``Constant`` nodes so the resulting node list is valid
    inside an ``onnx.FunctionProto``. Results are cached by ``cache_key``.
    """
    if cache_key is not None and cache_key in _FUNCTION_PROTO_CACHE:
        f_in, f_out, nodes = _FUNCTION_PROTO_CACHE[cache_key]
        return list(f_in), list(f_out), [copy.deepcopy(n) for n in nodes]

    module_eval = module.eval()
    dynamic_axes = {
        name: {idx: f"d_{idx}" for idx in range(t.ndim)}
        for name, t in zip(formal_inputs, dummy_inputs)
        if t.ndim > 0
    }
    for name in formal_outputs:
        dynamic_axes[name] = {0: "d_0"}

    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.no_grad():
            torch.onnx.export(
                module_eval,
                dummy_inputs,
                buf,
                input_names=formal_inputs,
                output_names=formal_outputs,
                opset_version=opset_version,
                do_constant_folding=True,
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )

    exported = onnx.load_from_string(buf.getvalue())
    body_nodes: list[onnx.NodeProto] = []

    # Convert exported graph initializers into inline Constant nodes for FunctionProto compatibility
    for idx, init in enumerate(exported.graph.initializer):
        body_nodes.append(
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=[init.name],
                name=f"const_{idx}",
                value=init,
            )
        )

    # Canonicalize internal intermediate names so FunctionProto bodies stay clean & collision-free
    formal_in_set = set(formal_inputs)
    formal_out_set = set(formal_outputs)
    rename: dict[str, str] = {}
    t_idx = 0
    for node in exported.graph.node:
        for out in node.output:
            if out and out not in formal_in_set and out not in formal_out_set and out not in rename:
                rename[out] = f"t_{t_idx}"
                t_idx += 1
    for init in exported.graph.initializer:
        if init.name not in formal_in_set and init.name not in formal_out_set and init.name not in rename:
            rename[init.name] = f"c_{t_idx}"
            t_idx += 1

    # Rewrite Constant outputs first, then exported nodes
    for c_node in body_nodes:
        c_node.output[:] = [rename.get(o, o) for o in c_node.output]

    for n in exported.graph.node:
        nc = copy.deepcopy(n)
        nc.input[:] = [rename.get(i, i) if i else "" for i in nc.input]
        nc.output[:] = [rename.get(o, o) if o else "" for o in nc.output]
        body_nodes.append(nc)

    result = (list(formal_inputs), list(formal_outputs), body_nodes)
    if cache_key is not None:
        _FUNCTION_PROTO_CACHE[cache_key] = (
            list(formal_inputs),
            list(formal_outputs),
            [copy.deepcopy(n) for n in body_nodes],
        )
    return result


def attach_pytorch_function_proto(
    model: onnx.ModelProto,
    fname: str,
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    formal_inputs: list[str],
    formal_outputs: list[str],
    *,
    domain: str = FUNCTION_DOMAIN,
    cache_key: tuple[Any, ...] | None = None,
    doc_string: str = "",
) -> onnx.FunctionProto:
    """[Deprecated] Export ``module`` to ONNX nodes and register it as a specialized ``FunctionProto``."""
    warnings.warn(
        "attach_pytorch_function_proto is deprecated; construct pure-ONNX FunctionProto nodes directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    f_in, f_out, body_nodes = export_module_to_nodes(
        module,
        dummy_inputs,
        formal_inputs,
        formal_outputs,
        cache_key=cache_key or (domain, fname, tuple(formal_inputs), tuple(formal_outputs)),
    )
    return ensure_specialized_function_proto(
        model=model,
        domain=domain,
        fname=fname,
        formal_inputs=f_in,
        formal_outputs=f_out,
        body_nodes=body_nodes,
        doc_string=doc_string or f"PyTorch-exported FunctionProto for {fname}",
    )
