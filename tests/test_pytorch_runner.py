"""Tests for Vectorized PyTorch Runtime Graph Execution Engine."""

from __future__ import annotations

import numpy as np
import torch
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.runtime.runner import PyTorchRunner, toposort_graph


def test_pytorch_runner_basic_math_and_activations():
    """Test PyTorch execution of basic arithmetic and activation functions."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])

    c2 = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c2"],
        value=helper.make_tensor("c2_t", TensorProto.FLOAT, [1], [2.0]),
    )
    mul = helper.make_node("Mul", inputs=["X", "c2"], outputs=["mul_out"])
    relu = helper.make_node("Relu", inputs=["mul_out"], outputs=["Y"])

    graph = helper.make_graph(
        nodes=[c2, mul, relu], name="MathAct", inputs=[X], outputs=[Y]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    runner = PyTorchRunner(model)
    x_input = np.array(
        [[-1.0, 2.0, -3.0, 4.0], [0.5, -0.5, 1.5, -2.5]], dtype=np.float32
    )
    outs = runner.run({"X": x_input})

    expected = np.maximum(0.0, x_input * 2.0)
    assert np.allclose(outs["Y"], expected)


def test_pytorch_runner_conv2d_and_pooling():
    """Test PyTorch execution of Conv2d and MaxPool2d."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 8, 8])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 4, 4])

    w_arr = np.ones((4, 2, 3, 3), dtype=np.float32) * 0.1
    b_arr = np.zeros(4, dtype=np.float32)
    w_init = numpy_helper.from_array(w_arr, name="W")
    b_init = numpy_helper.from_array(b_arr, name="B")

    conv = helper.make_node(
        "Conv",
        inputs=["X", "W", "B"],
        outputs=["conv_out"],
        pads=[1, 1, 1, 1],
        kernel_shape=[3, 3],
    )
    pool = helper.make_node(
        "MaxPool",
        inputs=["conv_out"],
        outputs=["Y"],
        kernel_shape=[2, 2],
        strides=[2, 2],
    )

    graph = helper.make_graph(
        nodes=[conv, pool],
        name="ConvPool",
        inputs=[X],
        outputs=[Y],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    runner = PyTorchRunner(model)
    x_input = np.ones((1, 2, 8, 8), dtype=np.float32)
    outs = runner.run({"X": x_input})

    assert outs["Y"].shape == (1, 4, 4, 4)
    assert not np.isnan(outs["Y"]).any()


def test_pytorch_runner_custom_gelu_and_math():
    """Test PyTorch execution of custom domain Gelu and Math ops."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])

    gelu = helper.make_node(
        "Gelu", inputs=["X"], outputs=["gelu_out"], domain="custom.pytorch"
    )
    math_node = helper.make_node(
        "Math",
        inputs=["gelu_out"],
        outputs=["Y"],
        domain="custom.pytorch",
        expr="x * 2.0 + 1.0",
    )

    graph = helper.make_graph(
        nodes=[gelu, math_node], name="CustomOps", inputs=[X], outputs=[Y]
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 14),
            helper.make_opsetid("custom.pytorch", 1),
        ],
    )

    runner = PyTorchRunner(model)
    x_input = np.array([[0.0, 1.0, -1.0, 2.0]], dtype=np.float32)
    outs = runner.run({"X": x_input})

    # Torch reference
    t_x = torch.from_numpy(x_input)
    expected = (torch.nn.functional.gelu(t_x) * 2.0 + 1.0).numpy()
    assert np.allclose(outs["Y"], expected, atol=1e-5)


def test_toposort_graph():
    """Verify graph topological sorting algorithm."""
    # Nodes in reverse dependency order
    c = helper.make_node("Add", inputs=["b_out", "const"], outputs=["c_out"])
    b = helper.make_node("Relu", inputs=["a_out"], outputs=["b_out"])
    a = helper.make_node("Mul", inputs=["X", "const"], outputs=["a_out"])
    const = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["const"],
        value=helper.make_tensor("c", TensorProto.FLOAT, [1], [1.0]),
    )

    graph = helper.make_graph(
        nodes=[c, b, a, const],
        name="Unsorted",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
        outputs=[helper.make_tensor_value_info("c_out", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    sorted_nodes = toposort_graph(model)
    names = [n.op_type for n in sorted_nodes]
    # 'a' must come before 'b', 'b' must come before 'c'
    idx_a = names.index("Mul")
    idx_b = names.index("Relu")
    idx_c = names.index("Add")
    assert idx_a < idx_b < idx_c


def test_registry_strictly_custom_pytorch_only():
    """Verify OpRegistry rejects standard ONNX ops and macro prefix fallbacks."""
    from neuron_toolkit.runtime.registry import OpRegistry

    reg = OpRegistry()
    # Standard ONNX ops must NOT be registered in OpRegistry
    for std_op in ("Add", "Sub", "Mul", "Div", "Conv", "MatMul", "Gemm", "Relu", "Reshape", "Cast", "LSTM", "TopK"):
        assert reg.get("", std_op) is None, f"Standard ONNX op {std_op!r} should not be in OpRegistry"
        assert reg.get("ai.onnx", std_op) is None
        assert not reg.is_supported("", std_op)

    # Prefix fallbacks for monomorphized architecture blocks must NOT exist
    for macro_op in ("FeedForward_Gelu_abcd1234", "DeepMLP_Gelu_abcd1234", "GatedUnit_SiLU_abcd1234"):
        assert reg.get("custom.pytorch", macro_op) is None
        assert reg.get("neuron.functions", macro_op) is None

    # Atomic custom.pytorch primitives remain registered
    for custom_op in ("Gelu", "SiLU", "Linear", "RMSNorm", "ScaledDotProductAttention", "RotaryEmbedding", "AxialRearrange"):
        assert reg.get("custom.pytorch", custom_op) is not None
        assert reg.is_supported("custom.pytorch", custom_op)


def test_hybrid_runner_mixed_ort_custom_and_function_module():
    """Verify HybridRunner partitions standard ONNX (ORT), custom.pytorch (PyTorch), and neuron.functions."""
    import pytest
    from neuron_toolkit.compiler.architectures.fingerprint import (
        FUNCTION_DOMAIN,
        compute_subgraph_fingerprint,
        ensure_specialized_function_proto,
    )
    from neuron_toolkit.runtime.runner import HybridConfig, HybridRunner, PartitionPolicy

    # Build a graph:
    # X -> Add(X, bias) [ORT] -> custom.pytorch::Gelu [PyTorch] -> neuron.functions::ScaleShift [FunctionProto] -> TopK [ORT]
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 6])
    V = helper.make_tensor_value_info("V", TensorProto.FLOAT, [2, 2])
    I = helper.make_tensor_value_info("I", TensorProto.INT64, [2, 2])

    bias_arr = np.array([0.5, -0.5, 0.1, 0.2, -0.3, 0.4], dtype=np.float32)
    scale_arr = np.array([2.0], dtype=np.float32)
    bias_init = numpy_helper.from_array(bias_arr, name="bias")
    scale_init = numpy_helper.from_array(scale_arr, name="scale")
    k_init = numpy_helper.from_array(np.array([2], dtype=np.int64), name="k_val")

    # FunctionProto in neuron.functions calling both custom.pytorch::SiLU and standard Mul
    fn_silu = helper.make_node("SiLU", ["fn_in"], ["fn_silu"], domain="custom.pytorch")
    fn_mul = helper.make_node("Mul", ["fn_silu", "fn_scale"], ["fn_out"])
    # Deliberately reuse outer name "X" inside FunctionProto to verify lexical isolation
    fn_id = helper.make_node("Identity", ["fn_out"], ["X"])
    fn_id2 = helper.make_node("Identity", ["X"], ["fn_final"])

    n_add = helper.make_node("Add", ["X", "bias"], ["added"])
    n_gelu = helper.make_node("Gelu", ["added"], ["gelued"], domain="custom.pytorch")
    n_fn = helper.make_node("ScaleSiluBlock", ["gelued", "scale"], ["scaled"], domain=FUNCTION_DOMAIN)
    n_topk = helper.make_node("TopK", ["scaled", "k_val"], ["V", "I"], axis=-1)

    graph = helper.make_graph(
        [n_add, n_gelu, n_fn, n_topk],
        "HybridMixedGraph",
        [X],
        [V, I],
        initializer=[bias_init, scale_init, k_init],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 18),
            helper.make_opsetid("custom.pytorch", 1),
            helper.make_opsetid(FUNCTION_DOMAIN, 1),
        ],
    )
    ensure_specialized_function_proto(
        model,
        domain=FUNCTION_DOMAIN,
        fname="ScaleSiluBlock",
        formal_inputs=["fn_in", "fn_scale"],
        formal_outputs=["fn_final"],
        body_nodes=[fn_silu, fn_mul, fn_id, fn_id2],
    )

    # Confirm fingerprint strictly rejects custom.pytorch as a FunctionProto module domain
    with pytest.raises(ValueError):
        ensure_specialized_function_proto(
            model,
            domain="custom.pytorch",
            fname="BadArch",
            formal_inputs=["x"],
            formal_outputs=["y"],
            body_nodes=[helper.make_node("Relu", ["x"], ["y"])],
        )

    # Confirm compute_subgraph_fingerprint distinguishes different Constant tensor payloads
    c_a = helper.make_node("Constant", [], ["c"], value=helper.make_tensor("c", TensorProto.FLOAT, [1], [1.0]))
    c_b = helper.make_node("Constant", [], ["c"], value=helper.make_tensor("c", TensorProto.FLOAT, [1], [2.0]))
    assert compute_subgraph_fingerprint([c_a]) != compute_subgraph_fingerprint([c_b])

    runner = HybridRunner(model, config=HybridConfig(policy=PartitionPolicy.AUTO_FALLBACK))
    x_np = np.random.randn(2, 6).astype(np.float32)
    outs = runner.run({"X": x_np})

    # Verify stage partitioning includes both onnxruntime and pytorch stages
    backends = [s.backend for s in runner.stages]
    assert "onnxruntime" in backends and "pytorch" in backends
    assert runner.last_profile["stages_count"] == len(runner.stages)

    # PyTorch reference
    t_x = torch.from_numpy(x_np) + torch.from_numpy(bias_arr)
    t_g = torch.nn.functional.gelu(t_x)
    t_s = torch.nn.functional.silu(t_g) * 2.0
    exp_v, exp_i = torch.topk(t_s, k=2, dim=-1)

    np.testing.assert_allclose(outs["V"], exp_v.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(outs["I"], exp_i.numpy())


def test_hybrid_runner_native_ort_function_proto_and_policies():
    """Verify pure-ONNX FunctionProto executes via ORT and SPLIT_HALF policy works."""
    from neuron_toolkit.compiler.architectures.fingerprint import (
        FUNCTION_DOMAIN,
        ensure_specialized_function_proto,
    )
    from neuron_toolkit.runtime.runner import HybridConfig, HybridRunner, PartitionPolicy

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])

    n_fn = helper.make_node("PureReluShift", ["X"], ["fn_out"], domain=FUNCTION_DOMAIN)
    n_gelu = helper.make_node("Gelu", ["fn_out"], ["Y"], domain="custom.pytorch")
    model = helper.make_model(
        helper.make_graph([n_fn, n_gelu], "PureFnAndCustom", [X], [Y]),
        opset_imports=[
            helper.make_opsetid("", 18),
            helper.make_opsetid("custom.pytorch", 1),
            helper.make_opsetid(FUNCTION_DOMAIN, 1),
        ],
    )
    c1 = helper.make_node("Constant", [], ["one"], value=helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0]))
    add = helper.make_node("Add", ["x", "one"], ["added"])
    relu = helper.make_node("Relu", ["added"], ["y"])
    ensure_specialized_function_proto(
        model,
        domain=FUNCTION_DOMAIN,
        fname="PureReluShift",
        formal_inputs=["x"],
        formal_outputs=["y"],
        body_nodes=[c1, add, relu],
    )

    x_np = np.array([[-2.0, -0.5, 0.0, 1.5], [1.0, -1.0, 2.0, -3.0]], dtype=np.float32)
    expected = torch.nn.functional.gelu(torch.relu(torch.from_numpy(x_np) + 1.0)).numpy()

    for policy in (PartitionPolicy.AUTO_FALLBACK, PartitionPolicy.SPLIT_HALF, PartitionPolicy.SPLIT_HALF_REVERSE):
        runner = HybridRunner(model, config=HybridConfig(policy=policy))
        out = runner.run({"X": x_np})["Y"]
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)

