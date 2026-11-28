import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.compiler.passes.canonicalization.activation_canonicalizer import (
    ActivationCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.math_canonicalizer import (
    MathCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.norm_canonicalizer import (
    NormCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
    ShapeCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.static_folder import StaticFolder
from neuron_toolkit.compiler.passes.synthesis.attention_synthesizer import (
    AttentionSynthesizer,
)
from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
    MacroBlockSynthesizer,
)
from neuron_toolkit.runtime.registry import OpRegistry


# ==============================================================================
# BUG 19: Constant Node Illegal folded_expr Attribute
# ==============================================================================
def test_vuln_19_continuous_math_illegal_folded_expr_attribute():
    """Bug 19: MathCanonicalizer.apply_continuous_math_collapse adds non-standard

    folded_expr attribute to standard ONNX Constant node, violating ONNX schema.
    """
    c1 = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c1"],
        value=numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="c1"),
    )
    c2 = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c2"],
        value=numpy_helper.from_array(np.array([2.0], dtype=np.float32), name="c2"),
    )
    add = helper.make_node("Add", inputs=["c1", "c2"], outputs=["sum_out"])
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])
    mul = helper.make_node("Mul", inputs=["X", "sum_out"], outputs=["Y"])

    graph = helper.make_graph([c1, c2, add, mul], "test_graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = MathCanonicalizer()
    optimized = pass_obj.apply_continuous_math_collapse(model)

    # Must pass onnx.checker without unrecognized attribute error
    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 20: Linear Fusion Duplicate Initializer Name on Shared Weights
# ==============================================================================
def test_vuln_20_linear_fusion_shared_weight_duplicate_initializer():
    """Bug 20: MathCanonicalizer.apply_linear_fusion appends transposed initializers

    without checking for existing names, creating duplicate initializers on shared weights.
    """
    w_shared = np.random.randn(16, 32).astype(np.float32)
    w_init = numpy_helper.from_array(w_shared, name="W_shared")

    x1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 32])
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [1, 32])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 16])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [1, 16])

    gemm1 = helper.make_node(
        "Gemm", inputs=["X1", "W_shared"], outputs=["Y1"], transB=1
    )
    gemm2 = helper.make_node(
        "Gemm", inputs=["X2", "W_shared"], outputs=["Y2"], transB=1
    )

    graph = helper.make_graph(
        [gemm1, gemm2], "test_graph", [x1, x2], [y1, y2], initializer=[w_init]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = MathCanonicalizer()
    optimized = pass_obj.apply_linear_fusion(model)

    init_names = [init.name for init in optimized.graph.initializer]
    assert len(init_names) == len(set(init_names)), (
        f"Duplicate initializers found: {init_names}"
    )
    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 21: GroupNormalization Opset Version Guard Violation (Opset <= 17)
# ==============================================================================
def test_vuln_21_groupnorm_opset_version_guard_violation():
    """Bug 21: GroupNormalization was introduced in ONNX Opset 18. Emitting standard

    GroupNormalization on Opset <= 17 triggers onnx.checker.ValidationError.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8])

    sh_exp = numpy_helper.from_array(
        np.array([1, 2, 2, 8], dtype=np.int64), name="sh_exp"
    )
    sh_rest = numpy_helper.from_array(
        np.array([1, 4, 8], dtype=np.int64), name="sh_rest"
    )
    scale = numpy_helper.from_array(np.ones((4, 1), dtype=np.float32), name="scale")
    bias = numpy_helper.from_array(np.zeros((4, 1), dtype=np.float32), name="bias")

    r1 = helper.make_node("Reshape", inputs=["X", "sh_exp"], outputs=["r1_out"])
    inn = helper.make_node(
        "InstanceNormalization", inputs=["r1_out", "scale", "bias"], outputs=["inn_out"]
    )
    r2 = helper.make_node("Reshape", inputs=["inn_out", "sh_rest"], outputs=["r2_out"])
    mul = helper.make_node("Mul", inputs=["r2_out", "scale"], outputs=["mul_out"])
    add = helper.make_node("Add", inputs=["mul_out", "bias"], outputs=["Y"])

    graph = helper.make_graph(
        [r1, inn, r2, mul, add],
        "test_graph",
        [x],
        [y],
        initializer=[sh_exp, sh_rest, scale, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    pass_obj = NormCanonicalizer()
    optimized = pass_obj.apply_groupnorm_fusion(model)

    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 22: RMSNormalization Opset Version Guard Violation (Opset <= 19)
# ==============================================================================
def test_vuln_22_rmsnorm_opset_version_guard_violation():
    """Bug 22: RMSNormalization was introduced in ONNX Opset 20. Emitting standard

    RMSNormalization on Opset <= 19 triggers onnx.checker.ValidationError.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8])

    two = numpy_helper.from_array(np.array(2.0, dtype=np.float32), name="two")
    eps = numpy_helper.from_array(np.array(1e-5, dtype=np.float32), name="eps")
    gamma = numpy_helper.from_array(np.ones((8,), dtype=np.float32), name="gamma")

    pow_n = helper.make_node("Pow", inputs=["X", "two"], outputs=["p_out"], name="pow1")
    rm = helper.make_node(
        "ReduceMean",
        inputs=["p_out"],
        outputs=["rm_out"],
        axes=[-1],
        keepdims=1,
        name="rm1",
    )
    add = helper.make_node(
        "Add", inputs=["rm_out", "eps"], outputs=["add_out"], name="add1"
    )
    sqrt = helper.make_node(
        "Sqrt", inputs=["add_out"], outputs=["sqrt_out"], name="sqrt1"
    )
    recip = helper.make_node(
        "Reciprocal", inputs=["sqrt_out"], outputs=["recip_out"], name="recip1"
    )
    mul1 = helper.make_node(
        "Mul", inputs=["X", "recip_out"], outputs=["mul1_out"], name="mul1"
    )
    mul2 = helper.make_node(
        "Mul", inputs=["mul1_out", "gamma"], outputs=["Y"], name="mul2"
    )

    graph = helper.make_graph(
        [pow_n, rm, add, sqrt, recip, mul1, mul2],
        "test_graph",
        [x],
        [y],
        initializer=[two, eps, gamma],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    pass_obj = NormCanonicalizer()
    optimized = pass_obj.apply_rmsnorm_fusion(model)

    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 23: LayerNormalization Opset Version Guard Violation (Opset <= 16)
# ==============================================================================
def test_vuln_23_layernorm_opset_version_guard_violation():
    """Bug 23: LayerNormalization was introduced in ONNX Opset 17. Emitting standard

    LayerNormalization on Opset <= 16 triggers onnx.checker.ValidationError.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8])

    two = numpy_helper.from_array(np.array(2.0, dtype=np.float32), name="two")
    eps = numpy_helper.from_array(np.array(1e-5, dtype=np.float32), name="eps")
    scale = numpy_helper.from_array(np.ones((8,), dtype=np.float32), name="scale")
    bias = numpy_helper.from_array(np.zeros((8,), dtype=np.float32), name="bias")

    rm_m = helper.make_node(
        "ReduceMean",
        inputs=["X"],
        outputs=["mean_out"],
        axes=[-1],
        keepdims=1,
        name="rm_m",
    )
    sub = helper.make_node(
        "Sub", inputs=["X", "mean_out"], outputs=["sub_out"], name="sub"
    )
    pow_n = helper.make_node(
        "Pow", inputs=["sub_out", "two"], outputs=["pow_out"], name="pow"
    )
    rm_v = helper.make_node(
        "ReduceMean",
        inputs=["pow_out"],
        outputs=["var_out"],
        axes=[-1],
        keepdims=1,
        name="rm_v",
    )
    add1 = helper.make_node(
        "Add", inputs=["var_out", "eps"], outputs=["var_eps"], name="add1"
    )
    sqrt = helper.make_node(
        "Sqrt", inputs=["var_eps"], outputs=["std_out"], name="sqrt"
    )
    div = helper.make_node(
        "Div", inputs=["sub_out", "std_out"], outputs=["norm_out"], name="div"
    )
    mul = helper.make_node(
        "Mul", inputs=["norm_out", "scale"], outputs=["scaled_out"], name="mul"
    )
    add2 = helper.make_node(
        "Add", inputs=["scaled_out", "bias"], outputs=["Y"], name="add2"
    )

    graph = helper.make_graph(
        [rm_m, sub, pow_n, rm_v, add1, sqrt, div, mul, add2],
        "test_graph",
        [x],
        [y],
        initializer=[two, eps, scale, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = NormCanonicalizer()
    optimized = pass_obj.apply_layernorm_fusion(model)

    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 24: CSE Drops Constant Nodes That Are Graph Outputs
# ==============================================================================
def test_vuln_24_cse_drops_constant_graph_outputs():
    """Bug 24: CSE Step 1 deduplicates Constants and deletes nodes even when

    the constant's output is an exposed graph.output.
    """
    c1 = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c1_out"],
        value=numpy_helper.from_array(np.array([42.0], dtype=np.float32), name="c1"),
    )
    c2 = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c2_out"],
        value=numpy_helper.from_array(np.array([42.0], dtype=np.float32), name="c2"),
    )

    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])
    c2_out = helper.make_tensor_value_info("c2_out", TensorProto.FLOAT, [1])

    mul = helper.make_node("Mul", inputs=["X", "c1_out"], outputs=["Y"])

    graph = helper.make_graph([c1, c2, mul], "test_graph", [x], [y, c2_out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = ShapeCanonicalizer()
    optimized = pass_obj.apply_common_subexpression_elimination(model)

    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 25: Cast Folding Drops Initializers Consumed Inside Subgraphs
# ==============================================================================
def test_vuln_25_cast_folding_drops_control_flow_subgraph_initializers():
    """Bug 25: Cast-initializer folding prunes initializers not consumed in top-level

    graph.node inputs, wiping out initializers needed inside nested If/Loop subgraphs.
    """
    init_top = numpy_helper.from_array(
        np.array([1.0], dtype=np.float32), name="init_top"
    )
    init_sub = numpy_helper.from_array(
        np.array([10.0], dtype=np.float32), name="init_sub"
    )

    cast = helper.make_node(
        "Cast", inputs=["init_top"], outputs=["cast_out"], to=TensorProto.FLOAT
    )
    sub_node = helper.make_node(
        "Add", inputs=["sub_in", "init_sub"], outputs=["sub_out"]
    )
    sub_graph = helper.make_graph(
        [sub_node],
        "then_branch",
        [helper.make_tensor_value_info("sub_in", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("sub_out", TensorProto.FLOAT, [1])],
    )

    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])

    if_node = helper.make_node(
        "If",
        inputs=["cond"],
        outputs=["Y"],
        then_branch=sub_graph,
        else_branch=sub_graph,
    )

    graph = helper.make_graph(
        [cast, if_node], "test_graph", [cond, x], [y], initializer=[init_top, init_sub]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = ShapeCanonicalizer()
    optimized = pass_obj.apply_cast_initializer_folding(model)

    init_names = [i.name for i in optimized.graph.initializer]
    assert "init_sub" in init_names, (
        f"'init_sub' was erroneously pruned from graph initializers: {init_names}"
    )


# ==============================================================================
# BUG 26: Static Subgraph Folding Is Unimplemented Hollow No-Op
# ==============================================================================
def test_vuln_26_static_subgraph_folding_is_unimplemented_noop():
    """Bug 26: apply_static_subgraph_folding identifies foldable nodes but never

    evaluates them or replaces them with initializers, leaving static arithmetic uncollapsed.
    """
    arr_a = numpy_helper.from_array(
        np.array([2.0, 3.0], dtype=np.float32), name="static_a"
    )
    arr_b = numpy_helper.from_array(
        np.array([4.0, 5.0], dtype=np.float32), name="static_b"
    )

    add = helper.make_node("Add", inputs=["static_a", "static_b"], outputs=["static_c"])
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])
    mul = helper.make_node("Mul", inputs=["X", "static_c"], outputs=["Y"])

    graph = helper.make_graph(
        [add, mul], "test_graph", [x], [y], initializer=[arr_a, arr_b]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = StaticFolder()
    optimized = pass_obj.apply_static_subgraph_folding(model)

    remaining_ops = [n.op_type for n in optimized.graph.node]
    assert "Add" not in remaining_ops, (
        f"Static 'Add' node was not folded into an initializer: {remaining_ops}"
    )
    init_names = [i.name for i in optimized.graph.initializer]
    assert "static_c" in init_names, (
        f"Folded tensor 'static_c' not present in initializers: {init_names}"
    )


# ==============================================================================
# BUG 27: GatedAttention FunctionProto Formal Input Mismatch on Unbiased Linear
# ==============================================================================
def test_vuln_27_gated_attention_input_count_mismatch():
    """Bug 27: When output projection has no bias, apply_gated_attention_fusion pops

    trailing empty string creating 8 node inputs, while FunctionProto hardcodes 9 formal inputs.
    """
    model = onnx.ModelProto()
    model.ir_version = 8
    model.opset_import.append(helper.make_opsetid("", 14))
    model.opset_import.append(helper.make_opsetid("custom.pytorch", 1))

    # Synthetic block representing constituent nodes of GatedAttention
    norm = helper.make_node(
        "RMSNorm",
        inputs=["X", "gamma"],
        outputs=["x_norm"],
        name="norm1",
        domain="custom.pytorch",
    )
    to_qkv = helper.make_node(
        "Linear",
        inputs=["x_norm", "qkv_w"],
        outputs=["qkv"],
        name="to_qkv",
        domain="custom.pytorch",
    )
    to_gates = helper.make_node(
        "Linear",
        inputs=["x_norm", "gate_w"],
        outputs=["gates"],
        name="to_gates",
        domain="custom.pytorch",
    )
    split = helper.make_node(
        "SplitQKV",
        inputs=["qkv"],
        outputs=["q", "k", "v"],
        name="split",
        domain="custom.pytorch",
        num_heads=4,
    )
    rope_q = helper.make_node(
        "RotaryEmbedding",
        inputs=["q", "theta"],
        outputs=["q_rot"],
        name="rope_q",
        domain="custom.pytorch",
    )
    rope_k = helper.make_node(
        "RotaryEmbedding",
        inputs=["k", "theta"],
        outputs=["k_rot"],
        name="rope_k",
        domain="custom.pytorch",
    )
    sdpa = helper.make_node(
        "ScaledDotProductAttention",
        inputs=["q_rot", "k_rot", "v"],
        outputs=["attn_out"],
        name="sdpa",
        domain="custom.pytorch",
    )
    gate_unit = helper.make_node(
        "GatedUnit",
        inputs=["attn_out", "gates"],
        outputs=["gated_out"],
        name="gate_unit",
        domain="custom.pytorch",
        activation="silu",
    )
    merge = helper.make_node(
        "MergeHeads",
        inputs=["gated_out"],
        outputs=["merged"],
        name="merge",
        domain="custom.pytorch",
    )
    to_out = helper.make_node(
        "Linear",
        inputs=["merged", "out_w"],
        outputs=["Y"],
        name="to_out",
        domain="custom.pytorch",
    )  # NO out_b

    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 16])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 16])

    graph = helper.make_graph(
        [norm, to_qkv, to_gates, split, rope_q, rope_k, sdpa, gate_unit, merge, to_out],
        "test_graph",
        [x_info],
        [y_info],
    )
    model.graph.CopyFrom(graph)

    pass_obj = AttentionSynthesizer()
    optimized = pass_obj.apply_gated_attention_fusion(model, mode="function_proto")

    gated_node = [n for n in optimized.graph.node if "GatedAttention" in n.op_type][0]
    func_proto = [f for f in optimized.functions if f.name == gated_node.op_type][0]

    assert len(gated_node.input) == len(func_proto.input), (
        f"GatedAttention node input count ({len(gated_node.input)}) does not match "
        f"FunctionProto formal inputs ({len(func_proto.input)})."
    )


# ==============================================================================
# BUG 28: ScaledDotProductAttention Ignores 4th Input (attn_mask)
# ==============================================================================
def test_vuln_28_sdpa_ignores_causal_attention_mask():
    """Bug 28: OpRegistry._attention completely ignores 4th argument attn_mask,

    allowing future tokens to corrupt past token representations in causal masks.
    """
    registry = OpRegistry()
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)

    # Causal mask: upper triangle is -inf
    mask = torch.zeros(1, 1, 4, 4)
    mask[0, 0, 0, 1:] = -1e9  # Position 0 can only attend to position 0

    fn = registry.get("custom.pytorch", "ScaledDotProductAttention")
    out = fn([q, k, v, mask], {})

    # Calculate expected causal output for position 0
    expected_pos0 = v[:, :, :1, :]
    torch.testing.assert_close(out[:, :, :1, :], expected_pos0, atol=1e-3, rtol=1e-3)


# ==============================================================================
# BUG 29: RotaryEmbedding Crashes on Partial Head Dimension
# ==============================================================================
def test_vuln_29_rotary_embedding_crashes_on_partial_head_dim():
    """Bug 29: OpRegistry._rotary_embedding assumes cos.shape[-1] == x.shape[-1],

    crashing on partial rotary embeddings (e.g. ChatGLM, GPT-J with 50% rotary dim).
    """
    registry = OpRegistry()
    x = torch.randn(1, 2, 4, 64)  # 64 head dimension
    cos = torch.randn(1, 1, 4, 32)  # 32 partial rotary dimension
    sin = torch.randn(1, 1, 4, 32)

    fn = registry.get("custom.pytorch", "RotaryEmbedding")
    out = fn([x, cos, sin], {})
    assert out.shape == x.shape, (
        f"Rotary output shape mismatch: {out.shape} vs {x.shape}"
    )
    # Verify untouched channels are preserved
    torch.testing.assert_close(out[..., 32:], x[..., 32:])


# ==============================================================================
# BUG 30: GatedUnit Blindly Transposes Already Head-Aligned 3D Gate
# ==============================================================================
def test_vuln_30_gated_unit_crashes_on_head_aligned_3d_gate():
    """Bug 30: OpRegistry._gated_unit blindly transposes any 3D gate tensor with

    gate.transpose(1, 2), crashing when gate is already head-aligned (B, H, S).
    """
    registry = OpRegistry()
    x = torch.randn(2, 4, 8, 16)  # (B, H, S, D)
    gate = torch.randn(2, 4, 8)  # (B, H, S) - Already head-aligned!

    fn = registry.get("custom.pytorch", "GatedUnit")
    out = fn([x, gate], {"activation": "silu"})
    assert out.shape == x.shape, f"GatedUnit shape mismatch: {out.shape} vs {x.shape}"


# ==============================================================================
# BUG 31: DeepMLP_Norm_Act Executes Cleanly via FunctionProto on Unbiased Norm
# ==============================================================================
def test_vuln_31_deep_mlp_norm_act_crashes_on_unbiased_norm():
    """Bug 31: DeepMLP_Norm_Act executes via neuron.functions FunctionProto without dropping/misusing w."""
    from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
        MacroBlockSynthesizer,
    )
    from neuron_toolkit.runtime.runner import HybridRunner

    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 16, 64])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 16, 128])
    gamma = numpy_helper.from_array(np.ones(64, dtype=np.float32), name="gamma")
    w = numpy_helper.from_array(np.random.randn(64, 128).astype(np.float32), name="W")

    nodes = [
        helper.make_node("RMSNorm", ["X", "gamma"], ["x_norm"], name="n0", domain="custom.pytorch"),
        helper.make_node("Linear", ["x_norm", "W"], ["lin_out"], name="l0", domain="custom.pytorch"),
        helper.make_node("Gelu", ["lin_out"], ["Y"], name="g0", domain="custom.pytorch"),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "deep_mlp_test", [x_vi], [y_vi], initializer=[gamma, w]),
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.pytorch", 1)],
    )

    fused = MacroBlockSynthesizer().apply_deep_mlp_norm_act_fusion(model, mode="function_proto")
    assert fused.graph.node[0].domain == "neuron.functions"
    assert OpRegistry().get("neuron.functions", fused.graph.node[0].op_type) is None

    res = HybridRunner(fused).run({"X": np.random.randn(2, 16, 64).astype(np.float32)})
    assert res["Y"].shape == (2, 16, 128), f"DeepMLP output shape mismatch: {res['Y'].shape}"


# ==============================================================================
# BUG 32: SpatialGatingUnit Executes via FunctionProto Preserving Norm Gamma
# ==============================================================================
def test_vuln_32_spatial_gating_unit_crashes_on_norm_gamma():
    """Bug 32: SpatialGatingUnit executes via neuron.functions FunctionProto preserving norm gamma."""
    from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
        MacroBlockSynthesizer,
    )
    from neuron_toolkit.runtime.runner import HybridRunner

    u_vi = helper.make_tensor_value_info("in_U", TensorProto.FLOAT, [2, 8, 32])
    v_vi = helper.make_tensor_value_info("in_V", TensorProto.FLOAT, [2, 8, 32])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 8, 32])
    gamma = numpy_helper.from_array(np.ones(32, dtype=np.float32), name="gamma")
    w = numpy_helper.from_array(np.random.randn(32, 32).astype(np.float32), name="W")

    nodes = [
        helper.make_node("Identity", ["in_U"], ["U"], name="id_u"),
        helper.make_node("Identity", ["in_V"], ["V"], name="id_v"),
        helper.make_node("RMSNorm", ["U", "gamma"], ["u_norm"], name="n0", domain="custom.pytorch"),
        helper.make_node("Linear", ["u_norm", "W"], ["proj"], name="l0", domain="custom.pytorch"),
        helper.make_node("Mul", ["V", "proj"], ["Y"], name="m0"),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "sgu_test", [u_vi, v_vi], [y_vi], initializer=[gamma, w]),
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.pytorch", 1)],
    )

    fused = MacroBlockSynthesizer().apply_spatial_gating_unit_fusion(model, mode="function_proto")
    sgu_nodes = [n for n in fused.graph.node if n.op_type == "SpatialGatingUnit"]
    assert len(sgu_nodes) == 1
    assert sgu_nodes[0].domain == "neuron.functions"
    res = HybridRunner(fused).run(
        {
            "in_U": np.random.randn(2, 8, 32).astype(np.float32),
            "in_V": np.random.randn(2, 8, 32).astype(np.float32),
        }
    )
    assert res["Y"].shape == (2, 8, 32), f"SGU output shape mismatch: {res['Y'].shape}"


# ==============================================================================
# BUG 33: SqueezeExcitation Executes on 3D (B, S, C) Inputs via FunctionProto
# ==============================================================================
def test_vuln_33_squeeze_excitation_crashes_on_3d_input():
    """Bug 33: SqueezeExcitation on 3D (B, S, C) tensors executes via neuron.functions FunctionProto."""
    from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
        MacroBlockSynthesizer,
    )
    from neuron_toolkit.runtime.runner import HybridRunner

    x_vi = helper.make_tensor_value_info("in_X", TensorProto.FLOAT, [2, 16, 64])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 16, 64])
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes")
    w1 = numpy_helper.from_array(np.random.randn(64, 16).astype(np.float32), name="W1")
    b1 = numpy_helper.from_array(np.zeros(16, dtype=np.float32), name="B1")
    w2 = numpy_helper.from_array(np.random.randn(16, 64).astype(np.float32), name="W2")
    b2 = numpy_helper.from_array(np.zeros(64, dtype=np.float32), name="B2")

    nodes = [
        helper.make_node("Identity", ["in_X"], ["X"], name="id_x"),
        helper.make_node("ReduceMean", ["X", "axes"], ["pooled"], keepdims=1, name="rm0"),
        helper.make_node("Linear", ["pooled", "W1", "B1"], ["fc1"], domain="custom.pytorch", name="l1"),
        helper.make_node("Relu", ["fc1"], ["act"], name="r0"),
        helper.make_node("Linear", ["act", "W2", "B2"], ["fc2"], domain="custom.pytorch", name="l2"),
        helper.make_node("Sigmoid", ["fc2"], ["scale"], name="s0"),
        helper.make_node("Mul", ["X", "scale"], ["Y"], name="m0"),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "se_3d_test", [x_vi], [y_vi], initializer=[axes, w1, b1, w2, b2]),
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.pytorch", 1)],
    )

    fused = MacroBlockSynthesizer().apply_squeeze_excitation_fusion(model, mode="function_proto")
    se_nodes = [n for n in fused.graph.node if n.op_type == "SqueezeExcitation"]
    assert len(se_nodes) == 1
    assert se_nodes[0].domain == "neuron.functions"
    res = HybridRunner(fused).run({"in_X": np.random.randn(2, 16, 64).astype(np.float32)})
    assert res["Y"].shape == (2, 16, 64), f"SE output shape mismatch: {res['Y'].shape}"


# ==============================================================================
# BUG 34: MultiHeadAttention Composite Executes Full Attention via FunctionProto
# ==============================================================================
def test_vuln_34_mha_composite_ignores_multihead_attention():
    """Bug 34: MultiHeadAttention composite executes full SDPA -> MergeHeads -> Linear via FunctionProto."""
    from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
        MacroBlockSynthesizer,
    )
    from neuron_toolkit.runtime.runner import HybridRunner

    num_heads, head_dim = 2, 8
    q_vi = helper.make_tensor_value_info("Q", TensorProto.FLOAT, [1, num_heads, 4, head_dim])
    k_vi = helper.make_tensor_value_info("K", TensorProto.FLOAT, [1, num_heads, 4, head_dim])
    v_vi = helper.make_tensor_value_info("V", TensorProto.FLOAT, [1, num_heads, 4, head_dim])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, num_heads * head_dim])
    out_w = numpy_helper.from_array(
        np.random.randn(num_heads * head_dim, num_heads * head_dim).astype(np.float32),
        name="out_w",
    )

    nodes = [
        helper.make_node("ScaledDotProductAttention", ["Q", "K", "V"], ["sdpa_out"], domain="custom.pytorch", name="sdpa0"),
        helper.make_node("MergeHeads", ["sdpa_out"], ["mh_out"], domain="custom.pytorch", name="mh0"),
        helper.make_node("Linear", ["mh_out", "out_w"], ["Y"], domain="custom.pytorch", name="lin0"),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "mha_test", [q_vi, k_vi, v_vi], [y_vi], initializer=[out_w]),
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.pytorch", 1)],
    )

    fused = MacroBlockSynthesizer().apply_mha_composite_fusion(model, mode="function_proto")
    assert fused.graph.node[0].domain == "neuron.functions"
    res = HybridRunner(fused).run(
        {
            "Q": np.random.randn(1, num_heads, 4, head_dim).astype(np.float32),
            "K": np.random.randn(1, num_heads, 4, head_dim).astype(np.float32),
            "V": np.random.randn(1, num_heads, 4, head_dim).astype(np.float32),
        }
    )
    assert res["Y"].shape == (1, 4, num_heads * head_dim)


# ==============================================================================
# BUG 35: Activation Canonicalizer Emits custom.pytorch Ops Without FunctionProtos
# ==============================================================================
def test_vuln_35_activation_canonicalizer_missing_function_protos():
    """Bug 35: ActivationCanonicalizer creates SiLU, HardSwish, Relu6, and Mish in

    custom.pytorch without attaching corresponding FunctionProto definitions.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])

    sig = helper.make_node("Sigmoid", inputs=["X"], outputs=["s_out"])
    mul = helper.make_node("Mul", inputs=["X", "s_out"], outputs=["Y"])

    graph = helper.make_graph([sig, mul], "test_graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = ActivationCanonicalizer()
    optimized = pass_obj.apply_silu_fusion(model, mode="function_proto")

    silu_nodes = [n for n in optimized.graph.node if n.op_type in ("SiLU", "ScaledSiLU")]
    assert len(silu_nodes) == 1, f"Expected fused SiLU node, got {[n.op_type for n in optimized.graph.node]}"
    assert all(n.domain != "custom.pytorch" for n in optimized.graph.node)
    if silu_nodes[0].domain == "neuron.functions":
        func_names = [f.name for f in optimized.functions]
        assert "SiLU" in func_names, f"SiLU FunctionProto missing from model.functions: {func_names}"
    else:
        assert silu_nodes[0].domain == "com.microsoft"


# ==============================================================================
# BUG 36: SkipNorm Fusion Emits custom.pytorch Ops Without FunctionProtos
# ==============================================================================
def test_vuln_36_skip_norm_fusion_missing_function_protos():
    """Bug 36: NormCanonicalizer.apply_skip_norm_fusion creates SkipSimplifiedLayerNormalization

    and SkipLayerNormalization without attaching matching FunctionProto definitions.
    """
    x1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 4, 8])
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8])
    gamma = numpy_helper.from_array(np.ones((8,), dtype=np.float32), name="gamma")

    add = helper.make_node("Add", inputs=["X1", "X2"], outputs=["add_out"])
    norm = helper.make_node(
        "RMSNorm", inputs=["add_out", "gamma"], outputs=["Y"], domain="custom.pytorch"
    )

    graph = helper.make_graph(
        [add, norm], "test_graph", [x1, x2], [y], initializer=[gamma]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = NormCanonicalizer()
    optimized = pass_obj.apply_skip_norm_fusion(model, mode="function_proto")

    op_types = [n.op_type for n in optimized.graph.node]
    domains = [n.domain for n in optimized.graph.node]
    assert "SkipSimplifiedLayerNormalization" in op_types, (
        f"SkipSimplifiedLayerNormalization missing from graph nodes: {op_types}"
    )
    assert "com.microsoft" in domains, f"Expected com.microsoft domain, got: {domains}"


# ==============================================================================
# BUG 37: GroupNorm Duplicate Initializer Name on Shared Scale/Bias
# ==============================================================================
def test_vuln_37_groupnorm_shared_weight_duplicate_initializer():
    """Bug 37: NormCanonicalizer.apply_groupnorm_fusion flattens scale/bias into

    scale_1d without checking if initializer name exists, causing duplicate initializers.
    """
    x1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 4, 8])
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [1, 4, 8])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 4, 8])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [1, 4, 8])

    sh_exp = numpy_helper.from_array(
        np.array([1, 2, 2, 8], dtype=np.int64), name="sh_exp"
    )
    sh_rest = numpy_helper.from_array(
        np.array([1, 4, 8], dtype=np.int64), name="sh_rest"
    )
    scale = numpy_helper.from_array(
        np.ones((4, 1), dtype=np.float32), name="scale_shared"
    )
    bias = numpy_helper.from_array(
        np.zeros((4, 1), dtype=np.float32), name="bias_shared"
    )

    # Instance 1
    r1_1 = helper.make_node("Reshape", inputs=["X1", "sh_exp"], outputs=["r1_1_out"])
    inn1 = helper.make_node(
        "InstanceNormalization",
        inputs=["r1_1_out", "scale_shared", "bias_shared"],
        outputs=["inn1_out"],
    )
    r2_1 = helper.make_node(
        "Reshape", inputs=["inn1_out", "sh_rest"], outputs=["r2_1_out"]
    )
    mul1 = helper.make_node(
        "Mul", inputs=["r2_1_out", "scale_shared"], outputs=["mul1_out"]
    )
    add1 = helper.make_node("Add", inputs=["mul1_out", "bias_shared"], outputs=["Y1"])

    # Instance 2 (Sharing scale_shared and bias_shared)
    r1_2 = helper.make_node("Reshape", inputs=["X2", "sh_exp"], outputs=["r1_2_out"])
    inn2 = helper.make_node(
        "InstanceNormalization",
        inputs=["r1_2_out", "scale_shared", "bias_shared"],
        outputs=["inn2_out"],
    )
    r2_2 = helper.make_node(
        "Reshape", inputs=["inn2_out", "sh_rest"], outputs=["r2_2_out"]
    )
    mul2 = helper.make_node(
        "Mul", inputs=["r2_2_out", "scale_shared"], outputs=["mul2_out"]
    )
    add2 = helper.make_node("Add", inputs=["mul2_out", "bias_shared"], outputs=["Y2"])

    graph = helper.make_graph(
        [r1_1, inn1, r2_1, mul1, add1, r1_2, inn2, r2_2, mul2, add2],
        "test_graph",
        [x1, x2],
        [y1, y2],
        initializer=[sh_exp, sh_rest, scale, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = NormCanonicalizer()
    optimized = pass_obj.apply_groupnorm_fusion(model)

    init_names = [i.name for i in optimized.graph.initializer]
    assert len(init_names) == len(set(init_names)), (
        f"Duplicate initializers: {init_names}"
    )
    onnx.checker.check_model(optimized)


# ==============================================================================
# BUG 38: SGU FunctionProto Signature Parameter Mismatch
# ==============================================================================
def test_vuln_38_sgu_function_proto_param_mismatch():
    """Bug 38: MacroBlockSynthesizer._attach_sgu_function_def hardcodes 2 inputs (x, w)

    while fused SpatialGatingUnit node has inputs [x, gamma, w] or [x, gamma, beta, w, b].
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 8, 64])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 8, 32])
    gamma = numpy_helper.from_array(np.ones((32,), dtype=np.float32), name="sgu_gamma")
    w = numpy_helper.from_array(
        np.random.randn(32, 32).astype(np.float32), name="sgu_w"
    )

    split = helper.make_node(
        "Split", inputs=["X"], outputs=["u", "v"], axis=-1, name="split1"
    )
    norm = helper.make_node(
        "RMSNorm",
        inputs=["v", "sgu_gamma"],
        outputs=["v_norm"],
        name="norm1",
        domain="custom.pytorch",
    )
    lin = helper.make_node(
        "Linear",
        inputs=["v_norm", "sgu_w"],
        outputs=["gate"],
        name="lin1",
        domain="custom.pytorch",
    )
    mul = helper.make_node("Mul", inputs=["u", "gate"], outputs=["Y"], name="mul1")

    graph = helper.make_graph(
        [split, norm, lin, mul], "test_graph", [x], [y], initializer=[gamma, w]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])

    pass_obj = MacroBlockSynthesizer()
    optimized = pass_obj.apply_spatial_gating_unit_fusion(model, mode="function_proto")

    sgu_node = [n for n in optimized.graph.node if n.op_type == "SpatialGatingUnit"][0]
    func_proto = [f for f in optimized.functions if f.name == "SpatialGatingUnit"][0]

    assert len(sgu_node.input) == len(func_proto.input), (
        f"SpatialGatingUnit node input count ({len(sgu_node.input)}) does not match "
        f"FunctionProto formal inputs ({len(func_proto.input)})."
    )
