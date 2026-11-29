"""Unit tests for DynamicQuantizedLinear, weight exporter, and numerical bisection debugger."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnx
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.eval import (
    DynamicQuantizedLinear,
    bisect_onnx_divergence,
    bisect_with_hooks,
    export_pytorch_weights,
    test_from_onnx,
)


def _make_dqmm_onnx(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    w_q = rng.integers(-120, 120, size=(8, 4), dtype=np.int8)
    scale = np.array(0.0045, dtype=np.float32)
    zp = np.array(2, dtype=np.int8)
    bias = rng.standard_normal((4,)).astype(np.float32)

    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["b", 8])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["b", 4])
    nodes = [
        helper.make_node("DynamicQuantizeMatMul", ["X", "W", "S", "ZP"], ["h"], domain="com.microsoft", name="dqmm"),
        helper.make_node("Add", ["h", "B"], ["Y"], name="add_bias"),
    ]
    inits = [
        numpy_helper.from_array(w_q, "W"),
        numpy_helper.from_array(scale, "S"),
        numpy_helper.from_array(zp, "ZP"),
        numpy_helper.from_array(bias, "B"),
    ]
    graph = helper.make_graph(nodes, "dqmm_test", [x_vi], [y_vi], initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    onnx.save(model, str(path))
    return w_q, scale, zp, bias


def _make_5layer_onnx(path) -> None:
    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    y_vi = helper.make_tensor_value_info("e4", TensorProto.FLOAT, [2, 4])
    nodes = [
        helper.make_node("Relu", ["X"], ["e0"], name="layer_0"),
        helper.make_node("Tanh", ["e0"], ["e1"], name="layer_1"),
        helper.make_node("Sigmoid", ["e1"], ["e2"], name="layer_2"),
        helper.make_node("Abs", ["e2"], ["e3"], name="layer_3"),
        helper.make_node("Neg", ["e3"], ["e4"], name="layer_4"),
    ]
    graph = helper.make_graph(nodes, "chain5", [x_vi], [y_vi])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(path))


def test_dynamic_quantized_linear_parity_and_weight_export(tmp_path):
    onnx_path = tmp_path / "dqmm.onnx"
    _make_dqmm_onnx(onnx_path)

    @test_from_onnx(
        onnx_path,
        start_edges=["X"],
        end_edges=["Y"],
        save_dir=tmp_path / "cuts",
        rtol=1e-5,
        atol=1e-5,
        min_cosine=0.99999,
    )
    def build_dq(weights):
        return DynamicQuantizedLinear.from_onnx_weights(
            weights["W"],
            weights["S"],
            weights["ZP"],
            bias=weights["B"],
            simulate_dynamic_quant=True,
        )

    report = build_dq()
    assert report.all_passed is True

    # Verify weight export (both quantized and dequantized safetensors)
    _, _, weights = build_dq.cut_onnx()
    mod = build_dq.verify(raise_error=False)
    assert mod.all_passed
    dq_mod = DynamicQuantizedLinear.from_onnx_weights(
        weights["W"], weights["S"], weights["ZP"], bias=weights["B"]
    )
    float_lin = dq_mod.to_float_linear()
    assert isinstance(float_lin, torch.nn.Linear)
    assert tuple(float_lin.weight.shape) == (4, 8)

    wrapper_mod = torch.nn.Sequential(dq_mod)
    out_st = tmp_path / "weights.safetensors"
    manifest = export_pytorch_weights(wrapper_mod, out_st, dequantize=True)
    assert out_st.exists()
    assert manifest["dequantized"] is True
    assert "0.weight" in manifest["tensors"]
    assert manifest["tensors"]["0.weight"]["shape"] == [4, 8]
    assert json.loads((tmp_path / "weights_manifest.json").read_text(encoding="utf-8"))["tensor_count"] == 2


def test_bisect_onnx_divergence_isolates_first_failing_layer(tmp_path):
    onnx_path = tmp_path / "chain5.onnx"
    _make_5layer_onnx(onnx_path)
    x = np.random.default_rng(3).standard_normal((2, 4)).astype(np.float32)

    t0 = np.maximum(x, 0)
    t1 = np.tanh(t0)
    t2_buggy = np.tanh(t1)  # Bug injected at layer_2 (should be sigmoid)
    t3 = np.abs(t2_buggy)
    t4 = -t3

    rep = bisect_onnx_divergence(
        onnx_path,
        {"X": x},
        {"e0": t0, "e1": t1, "e2": t2_buggy, "e3": t3, "e4": t4},
    )
    assert rep.all_passed is False
    assert rep.first_diverging_edge == "e2"
    assert rep.first_diverging_op == "Sigmoid"
    assert rep.first_diverging_node_name == "layer_2"
    assert rep.last_passing_edge == "e1"
    assert rep.probes_executed <= 4


def test_bisect_with_hooks_on_pytorch_module(tmp_path):
    onnx_path = tmp_path / "chain5.onnx"
    _make_5layer_onnx(onnx_path)

    class BuggyChain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = torch.nn.ReLU()
            self.l1 = torch.nn.Tanh()
            self.l2 = torch.nn.ReLU()  # Bug: should be Sigmoid
            self.l3 = torch.nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h0 = self.l0(x)
            h1 = self.l1(h0)
            h2 = self.l2(h1)
            return -torch.abs(self.l3(h2))

    x = np.random.default_rng(11).standard_normal((2, 4)).astype(np.float32)
    rep = bisect_with_hooks(
        onnx_path,
        BuggyChain(),
        {"X": x},
        {"e0": "l0", "e1": "l1", "e2": "l2", "e4": ""},
    )
    assert rep.all_passed is False
    assert rep.first_diverging_edge == "e2"
    assert rep.first_diverging_node_name == "layer_2"
