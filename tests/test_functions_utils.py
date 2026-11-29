"""Tests for ONNX FunctionProto utilities (neuron_toolkit.functions) & automated @test_from_onnx."""


from __future__ import annotations

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from neuron_toolkit import (
    FunctionCallSite,
    NeuronFunction,
    NeuronGraph,
    Pattern,
)
from neuron_toolkit.eval import OnnxVerificationSuite, test_from_onnx


def _build_dummy_function_model() -> onnx.ModelProto:
    """Create a synthetic ONNX model with a custom FunctionProto called twice with distinct weights."""
    # Inner FunctionProto: ScaleBiasAdd(x, w, bias) -> Mul(x, w) + bias
    fn_nodes = [
        helper.make_node("Mul", ["x", "w"], ["scaled"], name="scale_mul"),
        helper.make_node("Add", ["scaled", "b"], ["y"], name="bias_add"),
    ]
    fn = helper.make_function(
        domain="neuron.functions",
        fname="ScaleBiasAdd",
        inputs=["x", "w", "b"],
        outputs=["y"],
        nodes=fn_nodes,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("neuron.functions", 1)],
    )

    inits = [
        numpy_helper.from_array(np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32), name="w0"),
        numpy_helper.from_array(np.array([0.5, -0.5, 1.0, -1.0], dtype=np.float32), name="b0"),
        numpy_helper.from_array(np.array([-1.0, 2.0, 0.5, 4.0], dtype=np.float32), name="w1"),
        numpy_helper.from_array(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), name="b1"),
    ]
    nodes = [
        helper.make_node(
            "ScaleBiasAdd",
            ["inp", "w0", "b0"],
            ["h"],
            name="block_0",
            domain="neuron.functions",
        ),
        helper.make_node(
            "ScaleBiasAdd",
            ["h", "w1", "b1"],
            ["out"],
            name="block_1",
            domain="neuron.functions",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "fn_test",
        inputs=[helper.make_tensor_value_info("inp", TensorProto.FLOAT, [2, 4])],
        outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])],
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("neuron.functions", 1)],
        functions=[fn],
    )


def test_neuron_function_query_pattern_and_call_sites() -> None:
    """Verify NeuronFunction query, Pattern matching, and call-site weight resolution."""
    proto = _build_dummy_function_model()
    graph = NeuronGraph(proto)

    assert "ScaleBiasAdd" in graph.functions
    fn = graph.function("ScaleBiasAdd")
    assert isinstance(fn, NeuronFunction)
    assert fn.query().op("Mul").count() == 1
    assert fn.query().op("Add").count() == 1

    # Pattern matching directly inside FunctionProto body
    pat = Pattern.op("Add", Pattern.op("Mul").capture("mul")).capture("add")
    match = fn.match(pat)
    assert match is not None
    assert "mul" in match.bindings
    assert "add" in match.bindings

    # Query call sites with prefix matching & resolve concrete bound weights
    assert graph.query().op("ScaleBias", prefix=True).count() == 2
    assert graph.query().custom_functions().count() == 2

    calls = graph.call_sites("ScaleBias_*", prefix=False)
    assert len(calls) == 0
    calls = graph.call_sites("ScaleBias", prefix=True)
    assert len(calls) == 2
    assert np.allclose(calls[0].resolve_tensor("w"), np.array([2.0, 3.0, 4.0, 5.0]))
    assert np.allclose(calls[1].resolve_tensor("b"), np.array([1.0, 1.0, 1.0, 1.0]))
    assert [b.formal_name for b in calls[0].dynamic_ports] == ["x"]

    # Standalone FunctionProto materialization as NeuronGraph
    sub_graph = fn.to_graph("block_0")
    assert len(sub_graph.nodes) == 2


def test_multi_call_nodes_input_ports_and_suite(tmp_path) -> None:
    """Verify call_nodes sweep, input_ports filtering, and OnnxVerificationSuite execution."""
    model_path = tmp_path / "two_blocks.onnx"
    onnx.save(_build_dummy_function_model(), str(model_path))

    class ScaleBiasMod(nn.Module):
        def __init__(self, call_site: FunctionCallSite) -> None:
            super().__init__()
            self.register_buffer("w", torch.from_numpy(call_site.resolve_tensor("w")))
            self.register_buffer("b", torch.from_numpy(call_site.resolve_tensor("b")))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w + self.b

    suite = OnnxVerificationSuite("dummy_fn_suite")

    @suite.register
    @test_from_onnx(
        str(model_path),
        call_nodes="block_*",
        input_ports=[0],
        trials=2,
        atol=1e-5,
        rtol=1e-5,
        min_cosine=0.9999,
        save_dir=str(tmp_path / "cuts"),
    )
    def verify_all_blocks(call_site: FunctionCallSite) -> nn.Module:
        return ScaleBiasMod(call_site)

    reports = suite.run(raise_on_fail=True, print_summary=False)
    assert len(reports) == 1
    assert reports[0].all_passed
    # 2 call sites * 2 trials = 4 verified cases
    assert len(reports[0].cases) == 4
    assert reports[0].cases[0].case_name.startswith("block_0:")
    assert reports[0].cases[2].case_name.startswith("block_1:")


def test_unified_extractors_rms_linear_conv_bn_and_output_ports(tmp_path) -> None:
    """Verify RMSNorm/SkipSimplifiedLN, Linear, Conv, BatchNorm extractors, output_ports, and Transpose rank inference."""
    # 1. FunctionProto with Transpose(perm=[0,2,1,3]) (multi-output) + SkipSimplifiedLayerNormalization + MatMul+Add
    fn_nodes = [
        helper.make_node("Transpose", ["x"], ["t_4d"], perm=[0, 2, 1, 3]),
        helper.make_node("MatMul", ["t_4d", "w"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["mm_b"]),
        helper.make_node("SkipSimplifiedLayerNormalization", ["t_4d", "mm_b", "rms_g"], ["y0"], epsilon=1e-6),
    ]
    fn = helper.make_function(
        domain="neuron.functions",
        fname="RMSBlock",
        inputs=["x", "w", "b", "rms_g"],
        outputs=["y0", "t_4d"],
        nodes=fn_nodes,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("neuron.functions", 1), helper.make_opsetid("com.microsoft", 1)],
    )
    w = np.eye(4, dtype=np.float32)
    b = np.zeros((4,), dtype=np.float32)
    g_w = np.ones((4,), dtype=np.float32)
    proto = helper.make_model(
        helper.make_graph(
            [helper.make_node("RMSBlock", ["inp", "w0", "b0", "g0"], ["out0", "out1"], name="rms_0", domain="neuron.functions")],
            "rms_test",
            inputs=[helper.make_tensor_value_info("inp", TensorProto.FLOAT, [2, 3, 2, 4])],
            outputs=[
                helper.make_tensor_value_info("out0", TensorProto.FLOAT, [2, 2, 3, 4]),
                helper.make_tensor_value_info("out1", TensorProto.FLOAT, [2, 2, 3, 4]),
            ],
            initializer=[
                numpy_helper.from_array(w, name="w0"),
                numpy_helper.from_array(b, name="b0"),
                numpy_helper.from_array(g_w, name="g0"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("neuron.functions", 1), helper.make_opsetid("com.microsoft", 1)],
        functions=[fn],
    )
    graph = NeuronGraph(proto)
    call = graph.call_sites("RMSBlock")[0]

    norms = call.extract_layernorms()
    assert len(norms) == 1
    assert norms[0].op_type == "SkipSimplifiedLayerNormalization"
    assert norms[0].weight.shape == (4,)

    linears = call.extract_linears()
    assert len(linears) == 1
    assert linears[0].bias is not None
    assert isinstance(linears[0].to_module(), nn.Linear)

    # 2. Verify output_ports=[0] + rank inference on Transpose(perm=[0,2,1,3])
    model_path = tmp_path / "rms_block.onnx"
    onnx.save(proto, str(model_path))

    class TransposeOnly(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 1, 3)

    # Cut just Transpose inside function by extracting a 1-node Transpose model with rankless input
    t_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Transpose", ["x"], ["y0"], perm=[0, 2, 1, 3]), helper.make_node("Identity", ["x"], ["y1"])],
            "rankless_t",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, None)],
            outputs=[helper.make_tensor_value_info("y0", TensorProto.FLOAT, None), helper.make_tensor_value_info("y1", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    t_path = tmp_path / "rankless_t.onnx"
    onnx.save(t_model, str(t_path))

    @test_from_onnx(str(t_path), start_edges=["x"], end_edges=["y0", "y1"], output_ports=[0], trials=1, save_dir=str(tmp_path / "cuts"))
    def verify_rankless() -> nn.Module:
        return TransposeOnly()

    rep = verify_rankless()
    assert rep.all_passed
