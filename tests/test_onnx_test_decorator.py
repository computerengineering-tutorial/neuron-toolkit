"""Unit tests for @test_from_onnx decorator, subgraph cutting, weight loading, and multi-case verification."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnx
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.eval import cut_onnx_subgraph, test_from_onnx


def _build_two_stage_onnx(path) -> tuple[np.ndarray, np.ndarray]:
    """Build ONNX: X -> MatMul(W1) -> Add(B1) -> Relu -> mid -> MatMul(W2) -> Add(B2) -> Y."""
    rng = np.random.default_rng(123)
    w1 = rng.standard_normal((4, 6)).astype(np.float32)
    b1 = rng.standard_normal((6,)).astype(np.float32)
    w2 = rng.standard_normal((6, 3)).astype(np.float32)
    b2 = rng.standard_normal((3,)).astype(np.float32)

    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 4])
    mid_vi = helper.make_tensor_value_info("mid", TensorProto.FLOAT, ["batch", 6])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 3])

    inits = [
        numpy_helper.from_array(w1, name="layer1.weight_onnx"),
        numpy_helper.from_array(b1, name="layer1.bias"),
        numpy_helper.from_array(w2, name="layer2.weight_onnx"),
        numpy_helper.from_array(b2, name="layer2.bias"),
    ]
    nodes = [
        helper.make_node("MatMul", ["X", "layer1.weight_onnx"], ["h0"], name="mm1"),
        helper.make_node("Add", ["h0", "layer1.bias"], ["h1"], name="add1"),
        helper.make_node("Relu", ["h1"], ["mid"], name="relu1"),
        helper.make_node("MatMul", ["mid", "layer2.weight_onnx"], ["h2"], name="mm2"),
        helper.make_node("Add", ["h2", "layer2.bias"], ["Y"], name="add2"),
    ]
    graph = helper.make_graph(nodes, "two_stage", [x_vi], [y_vi], initializer=inits, value_info=[mid_vi])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(path))
    return w1, w2


def _build_model_with_function(path) -> None:
    opset = [helper.make_opsetid("", 18), helper.make_opsetid("neuron.functions", 1)]
    fn = helper.make_function(
        domain="neuron.functions",
        fname="AffineRelu",
        inputs=["x", "w", "b"],
        outputs=["y"],
        nodes=[
            helper.make_node("MatMul", ["x", "w"], ["h0"]),
            helper.make_node("Add", ["h0", "b"], ["h1"]),
            helper.make_node("Relu", ["h1"], ["y"]),
        ],
        opset_imports=opset,
    )
    rng = np.random.default_rng(7)
    w = rng.standard_normal((4, 5)).astype(np.float32)
    b = rng.standard_normal((5,)).astype(np.float32)
    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 4])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 5])
    call = helper.make_node("AffineRelu", ["X", "W_init", "B_init"], ["Y"], domain="neuron.functions", name="blk_0")
    graph = helper.make_graph(
        [call],
        "fn_host",
        [x_vi],
        [y_vi],
        initializer=[numpy_helper.from_array(w, "W_init"), numpy_helper.from_array(b, "B_init")],
    )
    model = helper.make_model(graph, opset_imports=opset, ir_version=9, functions=[fn])
    onnx.save(model, str(path))


def test_cut_onnx_subgraph_and_save(tmp_path):
    model_path = tmp_path / "model.onnx"
    _build_two_stage_onnx(model_path)
    cut_path = tmp_path / "cuts" / "stage1.onnx"

    cut_model, saved, weights = cut_onnx_subgraph(
        model_path,
        start_edges=["X"],
        end_edges=["mid"],
        save_path=cut_path,
    )
    assert saved == cut_path
    assert cut_path.exists()
    assert len(cut_model.graph.node) == 3
    assert "layer1.weight_onnx" in weights
    assert "layer2.weight_onnx" not in weights


def test_decorator_with_weight_map_and_multiple_cases(tmp_path):
    model_path = tmp_path / "model.onnx"
    _build_two_stage_onnx(model_path)
    cut_path = tmp_path / "stage2_cut.onnx"

    class Stage2Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(6, 3)

        def forward(self, mid: torch.Tensor) -> torch.Tensor:
            return self.proj(mid)

    @test_from_onnx(
        model_path,
        start_edges=["mid"],
        end_edges=["Y"],
        save_path=cut_path,
        weight_map={
            "layer2.weight_onnx": "proj.weight",  # auto-transposes (6,3) -> (3,6)
            "layer2.bias": "proj.bias",
        },
        rtol=1e-5,
        atol=1e-5,
        min_cosine=0.99999,
    )
    def build_stage2():
        return Stage2Block()

    build_stage2.add_case(
        name="zeros",
        inputs={"mid": np.zeros((2, 6), dtype=np.float32)},
    )
    build_stage2.add_case(
        name="custom_batch4",
        inputs={"mid": np.random.default_rng(9).standard_normal((4, 6)).astype(np.float32)},
    )

    report = build_stage2()
    assert cut_path.exists()
    assert report.all_passed is True
    assert len(report.cases) == 2
    assert report.cases[0].case_name == "zeros"
    assert report.cases[1].case_name == "custom_batch4"
    assert report.cases[1].outputs["Y"].cosine_similarity > 0.99999


def test_decorator_on_function_proto_with_bound_weights(tmp_path):
    model_path = tmp_path / "fn_model.onnx"
    _build_model_with_function(model_path)
    cut_path = tmp_path / "fn_cut.onnx"

    @test_from_onnx(
        model_path,
        function_name="AffineRelu",
        call_node="blk_0",
        save_path=cut_path,
        weight_map={"w": "linear.weight", "b": "linear.bias"},
        test_cases=[
            {"name": "batch2", "inputs": {"x": np.ones((2, 4), dtype=np.float32)}},
            {"name": "batch3", "inputs": {"x": np.random.default_rng(1).standard_normal((3, 4)).astype(np.float32)}},
        ],
    )
    class PyAffineRelu(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.linear(x))

    report = PyAffineRelu.verify()
    assert cut_path.exists()
    assert report.all_passed is True
    assert len(report.cases) == 2


def test_decorator_detects_wrong_implementation(tmp_path):
    model_path = tmp_path / "model.onnx"
    _build_two_stage_onnx(model_path)

    @test_from_onnx(
        model_path,
        start_edges=["mid"],
        end_edges=["Y"],
        save_dir=tmp_path / "cuts",
        weight_map={"layer2.weight_onnx": "proj.weight", "layer2.bias": "proj.bias"},
        trials=1,
        raise_on_fail=False,
    )
    class WrongStage2(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(6, 3)

        def forward(self, mid: torch.Tensor) -> torch.Tensor:
            return -self.proj(mid)  # wrong sign

    report = WrongStage2.verify()
    assert report.all_passed is False
    assert report.cases[0].passed is False
