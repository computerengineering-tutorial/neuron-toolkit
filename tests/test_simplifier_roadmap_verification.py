"""End-to-End Verification Suites from MEMORY/BUGS.txt & MEMORY/IMPROVEMENT.txt."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, inliner, numpy_helper

from neuron_toolkit.compiler.architectures.signature_engine import SignatureEngine
from neuron_toolkit.compiler.base import CompilerContext, LATEST_OPSET
from neuron_toolkit.compiler.passes.canonicalization.activation_canonicalizer import (
    ActivationCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.egraph_canonicalizer import (
    EGraphCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.norm_canonicalizer import (
    NormCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
    ShapeCanonicalizer,
)
from neuron_toolkit.compiler.passes.canonicalization.static_folder import StaticFolder
from neuron_toolkit.compiler.passes.synthesis.axial_synthesizer import AxialSynthesizer
from neuron_toolkit.compiler.passes.synthesis.macro_block_synthesizer import (
    MacroBlockSynthesizer,
)
from neuron_toolkit.compiler.pipeline import NeuronCompiler, OptimizationPipeline
from neuron_toolkit.compiler.rewriter import SubgraphRewriter
from neuron_toolkit.pattern.detector import PatternDetector
from neuron_toolkit.pattern.dsl import Pattern
from neuron_toolkit.rules.engine import JSONRuleEngine
from neuron_toolkit.runtime.registry import global_registry
from neuron_toolkit.runtime.runner import HybridRunner, PyTorchRunner


def _run_ort(model: onnx.ModelProto, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    outs = [o.name for o in sess.get_outputs()]
    vals = sess.run(outs, inputs)
    return dict(zip(outs, vals, strict=True))


def _assert_3way_equivalence(
    raw_model: onnx.ModelProto,
    compiled_model: onnx.ModelProto,
    inputs: dict[str, np.ndarray],
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """Assert Raw ORT == HybridRunner(compiled) == HybridRunner(inlined FunctionProtos)."""
    raw_out = _run_ort(raw_model, inputs)
    hybrid_out = HybridRunner(compiled_model).run(inputs)

    inlined_model = inliner.inline_local_functions(copy.deepcopy(compiled_model))
    inlined_out = HybridRunner(inlined_model).run(inputs)

    for o in raw_model.graph.output:
        oname = o.name
        assert raw_out[oname].shape == hybrid_out[oname].shape
        assert raw_out[oname].dtype == hybrid_out[oname].dtype
        np.testing.assert_allclose(hybrid_out[oname], raw_out[oname], rtol=rtol, atol=atol)

        assert raw_out[oname].shape == inlined_out[oname].shape
        assert raw_out[oname].dtype == inlined_out[oname].dtype
        np.testing.assert_allclose(inlined_out[oname], raw_out[oname], rtol=rtol, atol=atol)


def _assert_domain_invariants(compiled_model: onnx.ModelProto) -> None:
    """Assert two-tier domain & schema invariants on any compiled model."""
    fn_index = {(f.domain or "", f.name): f for f in compiled_model.functions}
    used_fns: set[tuple[str, str]] = set()

    def _collect_called(nodes: list[onnx.NodeProto]) -> None:
        for n in nodes:
            key = (n.domain or "", n.op_type)
            if key in fn_index and key not in used_fns:
                used_fns.add(key)
                _collect_called(list(fn_index[key].node))

    _collect_called(list(compiled_model.graph.node))

    for n in compiled_model.graph.node:
        dom = n.domain or ""
        if dom == "custom.pytorch":
            assert global_registry.is_supported("custom.pytorch", n.op_type), (
                f"custom.pytorch op {n.op_type!r} is missing from OpRegistry"
            )
        elif dom == "neuron.functions":
            fn = fn_index.get(("neuron.functions", n.op_type))
            assert fn is not None, f"Missing FunctionProto for neuron.functions::{n.op_type}"
            assert len(fn.input) == len(n.input), (
                f"Input arity mismatch for {n.op_type}: {len(fn.input)} vs {len(n.input)}"
            )
            assert len(fn.output) == len(n.output), (
                f"Output arity mismatch for {n.op_type}: {len(fn.output)} vs {len(n.output)}"
            )

    # Zero unused orphan functions
    assert set(fn_index.keys()) == used_fns, (
        f"Unused FunctionProtos left in model: {set(fn_index.keys()) - used_fns}"
    )
    # Zero composite architecture FunctionProtos placed under custom.pytorch
    for dom, fname in fn_index:
        if dom == "custom.pytorch":
            assert global_registry.is_supported("custom.pytorch", fname), (
                f"Non-atomic FunctionProto {fname!r} emitted under custom.pytorch"
            )


# ==============================================================================
# Suite 1: Three-Way Equivalence Oracle + Global Domain & Schema Invariants
# ==============================================================================
def test_suite1_three_way_equivalence_and_domain_invariants():
    """Verify Raw ORT == HybridRunner == Inlined FunctionProtos across FFN + GroupNorm + ERF-GELU."""
    rng = np.random.default_rng(7)
    x_val = rng.standard_normal((1, 8, 16)).astype(np.float32)

    w1 = rng.standard_normal((16, 32)).astype(np.float32) * 0.1
    b1 = rng.standard_normal((32,)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((32, 16)).astype(np.float32) * 0.1
    b2 = rng.standard_normal((16,)).astype(np.float32) * 0.1

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 16])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 16])

    inits = [
        numpy_helper.from_array(w1, "W1"),
        numpy_helper.from_array(b1, "B1"),
        numpy_helper.from_array(w2, "W2"),
        numpy_helper.from_array(b2, "B2"),
        numpy_helper.from_array(np.array([1.41421356], dtype=np.float32), "sqrt2"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "one"),
        numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
    ]
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["mm1"]),
        helper.make_node("Add", ["mm1", "B1"], ["h1"]),
        helper.make_node("Div", ["h1", "sqrt2"], ["g_div"]),
        helper.make_node("Erf", ["g_div"], ["g_erf"]),
        helper.make_node("Add", ["g_erf", "one"], ["g_add"]),
        helper.make_node("Mul", ["h1", "g_add"], ["g_mul1"]),
        helper.make_node("Mul", ["g_mul1", "half"], ["h_act"]),
        helper.make_node("MatMul", ["h_act", "W2"], ["mm2"]),
        helper.make_node("Add", ["mm2", "B2"], ["ffn_out"]),
        helper.make_node("Add", ["X", "ffn_out"], ["Y"]),
    ]
    raw_model = helper.make_model(
        helper.make_graph(nodes, "ffn_erf_gelu", [X], [Y], initializer=inits),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )

    compiled = NeuronCompiler.compile(raw_model)
    _assert_3way_equivalence(raw_model, compiled, {"X": x_val})
    _assert_domain_invariants(compiled)


def test_suite1_groupnorm_exact_function_proto_3way():
    """Verify repaired GroupNorm FunctionProto preserves exact multi-group math (G=4, C=8)."""
    rng = np.random.default_rng(11)
    x_val = rng.standard_normal((2, 8, 4, 4)).astype(np.float32)
    scale_val = rng.uniform(0.5, 2.0, size=(8,)).astype(np.float32)
    bias_val = rng.standard_normal((8,)).astype(np.float32)

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 8, 4, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 8, 4, 4])

    inits = [
        numpy_helper.from_array(np.array([0, 4, -1], dtype=np.int64), "grp_shape"),
        numpy_helper.from_array(np.ones((4,), dtype=np.float32), "in_scale"),
        numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "in_bias"),
        numpy_helper.from_array(scale_val.reshape(1, 8, 1, 1), "gn_scale"),
        numpy_helper.from_array(bias_val.reshape(1, 8, 1, 1), "gn_bias"),
    ]
    nodes = [
        helper.make_node("Shape", ["X"], ["orig_sh"]),
        helper.make_node("Reshape", ["X", "grp_shape"], ["x_grp"]),
        helper.make_node("InstanceNormalization", ["x_grp", "in_scale", "in_bias"], ["in_out"], epsilon=1e-5),
        helper.make_node("Reshape", ["in_out", "orig_sh"], ["x_restored"]),
        helper.make_node("Mul", ["x_restored", "gn_scale"], ["scaled"]),
        helper.make_node("Add", ["scaled", "gn_bias"], ["Y"]),
    ]
    raw_model = helper.make_model(
        helper.make_graph(nodes, "gn_test", [X], [Y], initializer=inits),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    compiled = NormCanonicalizer().apply_groupnorm_fusion(copy.deepcopy(raw_model), mode="function_proto")
    assert any(n.op_type in ("GroupNormalization", "GroupNorm") for n in compiled.graph.node)
    _assert_3way_equivalence(raw_model, compiled, {"X": x_val})


def test_suite2_emit_primitive_functions_opt_out():
    """Verify emit_primitive_functions=False keeps only neuron.functions FunctionProtos."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])
    inits = [
        numpy_helper.from_array(np.eye(8, dtype=np.float32), "W"),
        numpy_helper.from_array(np.zeros((8,), dtype=np.float32), "B"),
        numpy_helper.from_array(np.ones((8,), dtype=np.float32), "gamma"),
        numpy_helper.from_array(np.zeros((8,), dtype=np.float32), "beta"),
    ]
    nodes = [
        helper.make_node("LayerNormalization", ["X", "gamma", "beta"], ["x_n"], axis=-1, epsilon=1e-5),
        helper.make_node("MatMul", ["x_n", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["lin"]),
        helper.make_node("Relu", ["lin"], ["Y"]),
    ]
    raw = helper.make_model(
        helper.make_graph(nodes, "deepmlp", [X], [Y], initializer=inits),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    compiled = NeuronCompiler.compile(raw, options={"emit_primitive_functions": False})
    for f in compiled.functions:
        assert f.domain != "custom.pytorch"
    _assert_domain_invariants(compiled)
    x_val = np.random.randn(1, 8).astype(np.float32)
    np.testing.assert_allclose(
        HybridRunner(compiled).run({"X": x_val})["Y"],
        _run_ort(raw, {"X": x_val})["Y"],
        rtol=1e-4,
        atol=1e-4,
    )


# ==============================================================================
# Suite 3: Anonymous-Node (`node.name == ""`) + Polymorphic Multi-Instance Stress
# ==============================================================================
def test_suite3_anonymous_nodes_rmsnorm_and_pattern_detector():
    """BUG-01 & BUG-02: Unnamed nodes must not delete siblings or collapse PatternDetector."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [1, 8])
    inits = [
        numpy_helper.from_array(np.array([2.0], dtype=np.float32), "two"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "ax_m1"),
        numpy_helper.from_array(np.array([1e-6], dtype=np.float32), "eps"),
        numpy_helper.from_array(np.ones((8,), dtype=np.float32), "gamma"),
        numpy_helper.from_array(np.ones((8,), dtype=np.float32), "tail_bias"),
    ]
    nodes = [
        # Unnamed Add sibling BEFORE RMSNorm that must survive!
        helper.make_node("Add", ["X", "tail_bias"], ["x_shifted"], name=""),
        helper.make_node("Pow", ["x_shifted", "two"], ["sq"], name=""),
        helper.make_node("ReduceMean", ["sq", "ax_m1"], ["msq"], keepdims=1, name=""),
        helper.make_node("Add", ["msq", "eps"], ["msqe"], name=""),
        helper.make_node("Sqrt", ["msqe"], ["rms"], name=""),
        helper.make_node("Div", ["x_shifted", "rms"], ["normed"], name=""),
        helper.make_node("Mul", ["normed", "gamma"], ["rms_out"], name=""),
        # Unnamed Mul AFTER RMSNorm that must survive!
        helper.make_node("Mul", ["rms_out", "gamma"], ["Z"], name=""),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "anon_rms", [X], [Z], initializer=inits),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    # PatternDetector._descendant_nodes with anonymous start node
    det = PatternDetector(model, start_node=model.graph.node[0])
    descs = det._descendant_nodes()
    assert len(descs) == len(model.graph.node), "Unnamed nodes collapsed in NetworkX graph!"

    fused = NormCanonicalizer().apply_rmsnorm_fusion(copy.deepcopy(model), mode="function_proto")
    ops = [n.op_type for n in fused.graph.node]
    assert ops == ["Add", "RMSNormalization", "Mul"], f"Unexpected surviving ops: {ops}"

    x_val = np.random.randn(1, 8).astype(np.float32)
    _assert_3way_equivalence(model, fused, {"X": x_val})


def test_suite3_polymorphic_heterogeneous_multi_instance():
    """BUG-03: Multiple heterogeneous RMSNorm eps, TensorRoute, and ERF+Tanh GELU in one model."""
    rng = np.random.default_rng(42)
    x_val = rng.standard_normal((1, 4, 8)).astype(np.float32)
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8])

    inits = [
        numpy_helper.from_array(np.array([2.0], dtype=np.float32), "two"),
        numpy_helper.from_array(np.array([3.0], dtype=np.float32), "three"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "ax_m1"),
        numpy_helper.from_array(np.array([1e-5], dtype=np.float32), "eps_a"),
        numpy_helper.from_array(np.array([1e-3], dtype=np.float32), "eps_b"),
        numpy_helper.from_array(np.ones((8,), dtype=np.float32), "g"),
        numpy_helper.from_array(np.array([1.41421356], dtype=np.float32), "sqrt2"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "one"),
        numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        numpy_helper.from_array(np.array([0.044715], dtype=np.float32), "coeff"),
        numpy_helper.from_array(np.array([0.79788456], dtype=np.float32), "sqrt2pi"),
    ]
    nodes = [
        # RMSNorm #1 (eps=1e-5) -> ERF GELU
        helper.make_node("Pow", ["X", "two"], ["sq1"]),
        helper.make_node("ReduceMean", ["sq1", "ax_m1"], ["msq1"], keepdims=1),
        helper.make_node("Add", ["msq1", "eps_a"], ["msqe1"]),
        helper.make_node("Sqrt", ["msqe1"], ["rms1"]),
        helper.make_node("Div", ["X", "rms1"], ["n1"]),
        helper.make_node("Mul", ["n1", "g"], ["r1"]),
        helper.make_node("Div", ["r1", "sqrt2"], ["gd1"]),
        helper.make_node("Erf", ["gd1"], ["ge1"]),
        helper.make_node("Add", ["ge1", "one"], ["ga1"]),
        helper.make_node("Mul", ["r1", "ga1"], ["gm1"]),
        helper.make_node("Mul", ["gm1", "half"], ["b1"]),
        # RMSNorm #2 (eps=1e-3) -> Tanh GELU
        helper.make_node("Pow", ["X", "two"], ["sq2"]),
        helper.make_node("ReduceMean", ["sq2", "ax_m1"], ["msq2"], keepdims=1),
        helper.make_node("Add", ["msq2", "eps_b"], ["msqe2"]),
        helper.make_node("Sqrt", ["msqe2"], ["rms2"]),
        helper.make_node("Div", ["X", "rms2"], ["n2"]),
        helper.make_node("Mul", ["n2", "g"], ["r2"]),
        helper.make_node("Pow", ["r2", "three"], ["p3"]),
        helper.make_node("Mul", ["p3", "coeff"], ["mc"]),
        helper.make_node("Add", ["r2", "mc"], ["ax"]),
        helper.make_node("Mul", ["ax", "sqrt2pi"], ["ms"]),
        helper.make_node("Tanh", ["ms"], ["th"]),
        helper.make_node("Add", ["th", "one"], ["at"]),
        helper.make_node("Mul", ["r2", "at"], ["mt"]),
        helper.make_node("Mul", ["mt", "half"], ["b2"]),
        helper.make_node("Add", ["b1", "b2"], ["Y"]),
    ]
    raw = helper.make_model(
        helper.make_graph(nodes, "poly_multi", [X], [Y], initializer=inits),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    m = NormCanonicalizer().apply_rmsnorm_fusion(copy.deepcopy(raw), mode="function_proto")
    m = ActivationCanonicalizer().apply_erf_gelu_fusion(m, mode="function_proto")
    m = ActivationCanonicalizer().apply_tanh_gelu_fusion(m, mode="function_proto")
    # Distinct eps RMSNorms and ERF+Tanh GELUs must produce exact 3-way parity!
    _assert_3way_equivalence(raw, m, {"X": x_val}, rtol=1e-4, atol=1e-4)

    # Also test 2 heterogeneous TensorRoute configs in AxialSynthesizer
    R_X = helper.make_tensor_value_info("RX", TensorProto.FLOAT, [1, 3, 6])
    R_Y = helper.make_tensor_value_info("RY", TensorProto.FLOAT, [1, 1, 4])
    r_inits = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "i0"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "i2"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "s0"),
        numpy_helper.from_array(np.array([5], dtype=np.int64), "e0"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "s1"),
        numpy_helper.from_array(np.array([4], dtype=np.int64), "e1"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "ax2"),
    ]
    r_nodes = [
        helper.make_node("Gather", ["RX", "i0"], ["g0"], axis=1),
        helper.make_node("Slice", ["g0", "s0", "e0", "ax2"], ["sl0"]),
        helper.make_node("Gather", ["RX", "i2"], ["g1"], axis=1),
        helper.make_node("Slice", ["g1", "s1", "e1", "ax2"], ["sl1"]),
        helper.make_node("Add", ["sl0", "sl1"], ["RY"]),
    ]
    r_raw = helper.make_model(
        helper.make_graph(r_nodes, "poly_route", [R_X], [R_Y], initializer=r_inits),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    r_fused = AxialSynthesizer().apply_index_tensor_routing(copy.deepcopy(r_raw), mode="function_proto")
    rx_val = np.random.randn(1, 3, 6).astype(np.float32)
    _assert_3way_equivalence(r_raw, r_fused, {"RX": rx_val})


# ==============================================================================
# Suite 4: Negative, Fan-Out & Boundary-Preservation Property Tests
# ==============================================================================
def test_suite4_negative_guards_rng_tolerance_pad_conv_and_mamba_bounds():
    """Verify BUG-05/08/09 negative guards and bounded subgraph extraction."""
    # 1. StaticFolder must NOT fold RandomUniformLike
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])
    seed_arr = np.zeros((2, 4), dtype=np.float32)
    rng_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("RandomUniformLike", ["X"], ["rnd"]),
                helper.make_node("Add", ["X", "rnd"], ["Y"]),
            ],
            "rng_guard",
            [X],
            [Y],
            initializer=[numpy_helper.from_array(seed_arr, "stat_dummy")],
        ),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    # Also build one whose input is purely static
    SY = helper.make_tensor_value_info("SY", TensorProto.FLOAT, [2, 4])
    stat_rng = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("RandomUniformLike", ["stat_dummy"], ["rnd"]),
                helper.make_node("Add", ["X", "rnd"], ["SY"]),
            ],
            "stat_rng_guard",
            [X],
            [SY],
            initializer=[numpy_helper.from_array(seed_arr, "stat_dummy")],
        ),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    folded_rng = StaticFolder().apply_static_subgraph_folding(copy.deepcopy(stat_rng))
    assert any(n.op_type == "RandomUniformLike" for n in folded_rng.graph.node)

    # 2. ActivationCanonicalizer must NOT falsely rewrite Div(x, 1.46) into Gelu (tol=1e-3)
    bad_gelu = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Div", ["X", "c146"], ["d"]),
                helper.make_node("Erf", ["d"], ["e"]),
                helper.make_node("Add", ["e", "c1"], ["a"]),
                helper.make_node("Mul", ["X", "a"], ["m1"]),
                helper.make_node("Mul", ["m1", "c05"], ["Y"]),
            ],
            "bad_gelu",
            [X],
            [Y],
            initializer=[
                numpy_helper.from_array(np.array([1.46], dtype=np.float32), "c146"),
                numpy_helper.from_array(np.array([1.0], dtype=np.float32), "c1"),
                numpy_helper.from_array(np.array([0.5], dtype=np.float32), "c05"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    not_gelu = ActivationCanonicalizer().apply_erf_gelu_fusion(bad_gelu)
    assert not any(n.op_type == "Gelu" for n in not_gelu.graph.node)

    # 3. Pad->Conv 1D with Constant node pads + Opset 18+ axes
    CX = helper.make_tensor_value_info("CX", TensorProto.FLOAT, [1, 2, 8])
    CY = helper.make_tensor_value_info("CY", TensorProto.FLOAT, [1, 2, 8])
    cw = numpy_helper.from_array(np.ones((2, 2, 3), dtype=np.float32) * 0.25, "CW")
    pad_conv_1d = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant", [], ["pvals"], value=helper.make_tensor("pv", TensorProto.INT64, [2], [1, 1])
                ),
                helper.make_node(
                    "Constant", [], ["pzero"], value=helper.make_tensor("pz", TensorProto.FLOAT, [], [0.0])
                ),
                helper.make_node(
                    "Constant", [], ["paxes"], value=helper.make_tensor("pa", TensorProto.INT64, [1], [2])
                ),
                helper.make_node("Pad", ["CX", "pvals", "pzero", "paxes"], ["cpad"]),
                helper.make_node("Conv", ["cpad", "CW"], ["CY"], kernel_shape=[3], pads=[0, 0]),
            ],
            "pad_conv_1d",
            [CX],
            [CY],
            initializer=[cw],
        ),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    pc_fused = ShapeCanonicalizer().apply_pad_conv_fusion(copy.deepcopy(pad_conv_1d))
    assert [n.op_type for n in pc_fused.graph.node] == ["Conv"]
    conv_pads = [list(a.ints) for a in pc_fused.graph.node[0].attribute if a.name == "pads"][0]
    assert conv_pads == [1, 1]
    cx_val = np.random.randn(1, 2, 8).astype(np.float32)
    np.testing.assert_allclose(
        HybridRunner(pc_fused).run({"CX": cx_val})["CY"],
        _run_ort(pad_conv_1d, {"CX": cx_val})["CY"],
        rtol=1e-5,
        atol=1e-5,
    )

    # 4. Bounded SubgraphRewriter must preserve pre-Mamba backbone RMSNorm without absorbing it
    MX = helper.make_tensor_value_info("MX", TensorProto.FLOAT, [1, 4, 8])
    MY = helper.make_tensor_value_info("MY", TensorProto.FLOAT, [1, 4, 8])
    m_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("RMSNorm", ["MX", "mg"], ["normed"], domain="custom.pytorch"),
                helper.make_node("Linear", ["normed", "mw"], ["proj"], domain="custom.pytorch"),
                helper.make_node("SelectiveScan", ["proj"], ["ssm"], domain="custom.pytorch"),
                helper.make_node("Linear", ["ssm", "mo"], ["MY"], domain="custom.pytorch"),
            ],
            "mamba_bounded",
            [MX],
            [MY],
            initializer=[
                numpy_helper.from_array(np.ones((8,), dtype=np.float32), "mg"),
                numpy_helper.from_array(np.eye(8, dtype=np.float32), "mw"),
                numpy_helper.from_array(np.eye(8, dtype=np.float32), "mo"),
            ],
        ),
        opset_imports=[
            helper.make_opsetid("", LATEST_OPSET),
            helper.make_opsetid("custom.pytorch", 1),
        ],
    )
    m_fused = MacroBlockSynthesizer().apply_mamba_ssm_fusion(copy.deepcopy(m_model), mode="function_proto")
    ops = [n.op_type for n in m_fused.graph.node]
    assert "RMSNorm" in ops, f"Pre-Mamba RMSNorm backbone was swallowed! Remaining ops: {ops}"


# ==============================================================================
# Suite 5: EGraph Stage-1 Saturation & Multi-Rank Dynamic Session Cache
# ==============================================================================
def test_suite5_egraph_stage1_and_dynamic_rank_ort_cache():
    """Verify EGraph collapses Mul+Reciprocal/Double-Neg/Add(0) and HybridRunner isolates rank cache."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None])
    D = helper.make_tensor_value_info("D", TensorProto.FLOAT, [None])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)
    raw = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Neg", ["X"], ["n1"]),
                helper.make_node("Neg", ["n1"], ["n2"]),
                helper.make_node("Reciprocal", ["D"], ["inv"]),
                helper.make_node("Mul", ["n2", "inv"], ["q"]),
                helper.make_node("Add", ["q", "z"], ["Y"]),
            ],
            "egraph_stage1",
            [X, D],
            [Y],
            initializer=[numpy_helper.from_array(np.array(0.0, dtype=np.float32), "z")],
        ),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )
    eg_model = EGraphCanonicalizer().apply_algebraic_saturation(copy.deepcopy(raw))
    assert [n.op_type for n in eg_model.graph.node] == ["Div"], (
        f"Expected EGraph to collapse Neg+Neg+Reciprocal+Mul+Add(0) to [Div], got {[n.op_type for n in eg_model.graph.node]}"
    )

    # Dynamic rank isolation on a single HybridRunner instance
    SX = helper.make_tensor_value_info("SX", TensorProto.FLOAT, None)
    SY = helper.make_tensor_value_info("SY", TensorProto.FLOAT, None)
    dyn_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Relu", ["SX"], ["r"]),
                helper.make_node("SiLU", ["r"], ["s"], domain="custom.pytorch"),
                helper.make_node("Neg", ["s"], ["SY"]),
            ],
            "dyn_rank",
            [SX],
            [SY],
        ),
        opset_imports=[
            helper.make_opsetid("", LATEST_OPSET),
            helper.make_opsetid("custom.pytorch", 1),
        ],
    )
    runner = HybridRunner(dyn_model)
    for arr in (
        np.random.randn(4).astype(np.float32),
        np.random.randn(2, 4).astype(np.float32),
        np.random.randn(1, 3, 4).astype(np.float32),
    ):
        out = runner.run({"SX": arr})["SY"]
        assert out.shape == arr.shape
        expected_r = np.maximum(0.0, arr)
        expected = -(expected_r / (1.0 + np.exp(-expected_r)))
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


# ==============================================================================
# Suite 6: End-to-End Custom JSON Rule Execution & SignatureEngine Topology
# ==============================================================================
def test_suite6_end_to_end_custom_declarative_json_rule_and_signature_engine():
    """BUG-07: Brand-new user JSON rule must execute without Python hardcoding + SignatureEngine uses DAG edges."""
    custom_rule = {
        "rule_id": "custom_residual_scale_block",
        "description": "Fuse Add(x, b) -> Mul(..., s) into neuron.functions::ScaleShiftBlock",
        "pattern": {
            "nodes": [
                {"id": "add_n", "op_type": "Add", "inputs": ["$x", "$b"], "outputs": ["$added"]},
                {"id": "mul_n", "op_type": "Mul", "inputs": ["$added", "$s"], "outputs": ["$y"]},
            ],
            "conditions": [],
        },
        "action": {
            "type": "fuse_to_function",
            "op_type": "ScaleShiftBlock",
            "domain": "neuron.functions",
            "inputs": ["$x", "$b", "$s"],
            "outputs": ["$y"],
        },
    }

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 6])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 6])
    inits = [
        numpy_helper.from_array(np.full((6,), 1.5, dtype=np.float32), "bias"),
        numpy_helper.from_array(np.full((6,), 2.0, dtype=np.float32), "scale"),
    ]
    raw = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["X", "bias"], ["added"]),
                helper.make_node("Mul", ["added", "scale"], ["Y"]),
            ],
            "custom_rule_graph",
            [X],
            [Y],
            initializer=inits,
        ),
        opset_imports=[helper.make_opsetid("", LATEST_OPSET)],
    )

    with tempfile.TemporaryDirectory() as td:
        rpath = Path(td) / "custom_scale_shift.json"
        rpath.write_text(json.dumps(custom_rule), encoding="utf-8")

        engine = JSONRuleEngine()
        engine.load_rule_from_file(rpath)
        opt = engine.apply(raw)

    assert len(opt.graph.node) == 1
    assert opt.graph.node[0].op_type == "ScaleShiftBlock"
    assert opt.graph.node[0].domain == "neuron.functions"
    assert any(f.name == "ScaleShiftBlock" and f.domain == "neuron.functions" for f in opt.functions)

    x_val = np.random.randn(2, 6).astype(np.float32)
    _assert_3way_equivalence(raw, opt, {"X": x_val})

    # SignatureEngine must NOT falsely report SqueezeExcitation on disconnected ops
    X1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 4, 2, 2])
    X2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [1, 4])
    Y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 4, 1, 1])
    Y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [1, 4])
    disconnected = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("GlobalAveragePool", ["X1"], ["Y1"]),
                helper.make_node("Linear", ["X2", "w"], ["l"], domain="custom.pytorch"),
                helper.make_node("Relu", ["l"], ["r"]),
                helper.make_node("Sigmoid", ["r"], ["s"]),
                helper.make_node("Mul", ["s", "X2"], ["Y2"]),
            ],
            "disconnected_se",
            [X1, X2],
            [Y1, Y2],
            initializer=[numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")],
        ),
        opset_imports=[
            helper.make_opsetid("", LATEST_OPSET),
            helper.make_opsetid("custom.pytorch", 1),
        ],
    )
    disc = SignatureEngine().discover_subgraphs(disconnected)
    assert "SqueezeExcitation" not in disc, "SignatureEngine falsely matched disconnected ops!"
