"""Regression tests for library, harness, MCP, and active-memory fixes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from neuron_toolkit import NeuronGraph
from neuron_toolkit.eval import (
    DynamicQuantizedLinear,
    RotaryEmbedding,
    SkipLayerNorm,
    bisect_with_hooks,
    convert_to_float_linears,
    test_from_onnx,
)
from neuron_toolkit.functions import ConvWeights
from neuron_toolkit.viz import compute_function_similarity, format_onnx_attributes

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SCRIPTS = REPO_ROOT / ".agents" / "plugins" / "onnx-to-pytorch" / "scripts"


def _load_script_module(name: str):
    if str(HARNESS_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(HARNESS_SCRIPTS))
    path = HARNESS_SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lazy_tensor_map_values_and_copy(tmp_path):
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["X_b", "W"], ["Y_z"]),
                helper.make_node("Identity", ["X_a"], ["Y_a"]),
            ],
            "lazy_vals",
            [
                helper.make_tensor_value_info("X_b", TensorProto.FLOAT, [1, 2]),
                helper.make_tensor_value_info("X_a", TensorProto.FLOAT, [1, 2]),
            ],
            [
                helper.make_tensor_value_info("Y_z", TensorProto.FLOAT, [1, 3]),
                helper.make_tensor_value_info("Y_a", TensorProto.FLOAT, [1, 2]),
            ],
            initializer=[numpy_helper.from_array(w, "W")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    p = tmp_path / "m.onnx"
    onnx.save(model, str(p))
    g = NeuronGraph.load(str(p))
    assert g.inputs == ["X_b", "X_a"]
    assert g.outputs == ["Y_z", "Y_a"]
    vals = list(g.tensor_map.values())
    assert len(vals) == 1
    assert np.allclose(vals[0], w)
    assert "W" in g.tensor_map.copy()


def test_parametric_ref_attr_extraction_and_cut(tmp_path):
    opset = [helper.make_opsetid("", 18), helper.make_opsetid("neuron.functions", 1)]
    conv_node = onnx.NodeProto()
    conv_node.op_type = "Conv"
    conv_node.input.extend(["x", "w", "b"])
    conv_node.output.extend(["y"])
    for aname, rname in [("pads", "c_pads"), ("strides", "c_strides"), ("dilations", "c_dil"), ("group", "c_grp")]:
        a = conv_node.attribute.add()
        a.name = aname
        a.ref_attr_name = rname
        a.type = onnx.AttributeProto.INT if aname == "group" else onnx.AttributeProto.INTS

    fn = helper.make_function(
        domain="neuron.functions",
        fname="ParamConv",
        inputs=["x", "w", "b"],
        outputs=["y"],
        nodes=[conv_node],
        opset_imports=opset,
        attributes=["c_pads", "c_strides", "c_dil", "c_grp"],
    )
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4, 3, 3, 1)).astype(np.float32)
    b = rng.standard_normal((4,)).astype(np.float32)
    call = helper.make_node(
        "ParamConv",
        ["X", "W", "B"],
        ["Y"],
        domain="neuron.functions",
        name="pconv_0",
        c_pads=[1, 0, 1, 0],
        c_strides=[1, 1],
        c_dil=[1, 1],
        c_grp=1,
    )
    model = helper.make_model(
        helper.make_graph(
            [call],
            "pconv_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 8, 8])],
            initializer=[numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
        ),
        opset_imports=opset,
        ir_version=9,
        functions=[fn],
    )
    p = tmp_path / "pconv.onnx"
    onnx.save(model, str(p))

    assert "pads=$c_pads" in format_onnx_attributes(conv_node)
    g = NeuronGraph.load(str(p))
    cs = g.call_sites("ParamConv")[0]
    convs = cs.extract_convs()
    assert len(convs) == 1
    assert convs[0].pads == (1, 0, 1, 0)

    @test_from_onnx(str(p), call_nodes=["pconv_0"], min_cosine=0.9999, atol=1e-5, rtol=1e-5, save_dir=None)
    def verify_pconv(call_site):
        return call_site.extract_convs()[0].to_module()

    rep = verify_pconv()
    assert rep.all_passed


def test_conv1d_and_asymmetric_padding():
    w1d = np.ones((2, 3, 3), dtype=np.float32)
    c1d = ConvWeights("c1d", w1d, strides=(1,), pads=(1, 1), dilations=(1,), groups=1).to_module()
    assert isinstance(c1d, nn.Conv1d)
    assert c1d(torch.ones(1, 3, 5)).shape == (1, 2, 5)

    w2d = np.ones((2, 2, 3, 3), dtype=np.float32)
    c2d_asym = ConvWeights("c2d_asym", w2d, strides=(1, 1), pads=(0, 1, 2, 1), dilations=(1, 1), groups=1).to_module()
    assert c2d_asym(torch.ones(1, 2, 4, 4)).shape == (1, 2, 4, 4)


def test_extract_top_level_linear_and_bias_gelu():
    opset = [helper.make_opsetid("", 20), helper.make_opsetid("neuron.functions", 1), helper.make_opsetid("com.microsoft", 1)]
    lin_fn = helper.make_function(
        domain="neuron.functions",
        fname="Linear",
        inputs=["x", "w", "b"],
        outputs=["y"],
        nodes=[helper.make_node("MatMul", ["x", "w"], ["mm"]), helper.make_node("Add", ["mm", "b"], ["y"])],
        opset_imports=opset,
    )
    blk_fn = helper.make_function(
        domain="neuron.functions",
        fname="FFBlock",
        inputs=["x", "w", "b1", "b2"],
        outputs=["y"],
        nodes=[
            helper.make_node("Linear", ["x", "w", "b1"], ["h"], domain="neuron.functions"),
            helper.make_node("BiasGelu", ["h", "b2"], ["y"], domain="com.microsoft"),
        ],
        opset_imports=opset,
    )
    w = np.ones((4, 8), dtype=np.float32)
    b1 = np.full((8,), 1.0, dtype=np.float32)
    b2 = np.full((8,), 2.0, dtype=np.float32)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("FFBlock", ["X", "W", "B1", "B2"], ["H"], domain="neuron.functions", name="ff0"),
                helper.make_node("Linear", ["H", "W2", "B3"], ["Y"], domain="neuron.functions", name="lin_top"),
            ],
            "lin_bg",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(w, "W"),
                numpy_helper.from_array(b1, "B1"),
                numpy_helper.from_array(b2, "B2"),
                numpy_helper.from_array(np.ones((8, 4), dtype=np.float32), "W2"),
                numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "B3"),
            ],
        ),
        opset_imports=opset,
        ir_version=10,
        functions=[lin_fn, blk_fn],
    )
    g = NeuronGraph(model)
    top_lins = g.extract_linears()
    assert len(top_lins) == 1
    assert top_lins[0].weight.shape == (8, 4)

    ff_site = g.call_sites("FFBlock")[0]
    ff_lins = ff_site.extract_linears(recursive=True)
    assert len(ff_lins) == 1
    assert ff_lins[0].bias is not None and np.allclose(ff_lins[0].bias, 3.0)


def test_similarity_distinguishes_merge_heads_and_axial():
    opset = [helper.make_opsetid("", 18), helper.make_opsetid("neuron.functions", 1)]
    fn_mh = helper.make_function(
        domain="neuron.functions",
        fname="MergeHeads",
        inputs=["x"],
        outputs=["y"],
        nodes=[
            helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 1, 3]),
            helper.make_node("Reshape", ["t", "s"], ["y"]),
        ],
        opset_imports=opset,
    )
    fn_ax = helper.make_function(
        domain="neuron.functions",
        fname="AxialRearrange_38063f87",
        inputs=["x"],
        outputs=["y"],
        nodes=[
            helper.make_node("Transpose", ["x"], ["t"], perm=[0, 3, 2, 1]),
            helper.make_node("Reshape", ["t", "s"], ["y"]),
        ],
        opset_imports=opset,
    )
    model = helper.make_model(
        helper.make_graph([], "g", [], []),
        opset_imports=opset,
        functions=[fn_mh, fn_ax],
    )
    sim = compute_function_similarity(model, similarity_threshold=0.70)
    assert len(sim["clusters"]) == 2


def test_bisector_shared_submodule_and_dynamic_quant_reload():
    # Test DynamicQuantizedLinear per-channel state_dict reload + convert_to_float_linears
    w_q = np.ones((4, 6), dtype=np.int8)
    scale = np.linspace(0.01, 0.06, 6, dtype=np.float32)
    zp = np.zeros((6,), dtype=np.int8)
    dq = DynamicQuantizedLinear.from_onnx_weights(w_q, scale, zp, bias=np.ones((6,), dtype=np.float32))
    sd = dq.state_dict()

    fresh = DynamicQuantizedLinear(4, 6, has_bias=True)
    fresh.load_state_dict(sd)
    assert tuple(fresh.weight_scale.shape) == (6,)
    converted = convert_to_float_linears(nn.Sequential(fresh))
    assert isinstance(converted[0], nn.Linear)

    # Test shared-submodule hook indexing (#0, #1) in bisect_with_hooks
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Relu", ["X"], ["e0"], name="r0"),
                helper.make_node("Relu", ["e0"], ["e1"], name="r1"),
            ],
            "shared_relu",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])],
            [helper.make_tensor_value_info("e1", TensorProto.FLOAT, [2, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )

    class TwoRelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.act(x))

    rep = bisect_with_hooks(
        model,
        TwoRelu(),
        {"X": np.array([[-1.0, 2.0, -3.0, 4.0], [0.5, -0.5, 1.5, -1.5]], dtype=np.float32)},
        {"e0": "act#0", "e1": "act#1"},
    )
    assert rep.all_passed is True


def test_non_float_function_output_and_all_zero_inf_comparison(tmp_path):
    opset = [helper.make_opsetid("", 18), helper.make_opsetid("neuron.functions", 1)]
    fn = helper.make_function(
        domain="neuron.functions",
        fname="MaskGen",
        inputs=["pad"],
        outputs=["mask"],
        nodes=[
            helper.make_node("Constant", [], ["zero"], value_float=0.0),
            helper.make_node("Greater", ["pad", "zero"], ["cond"]),
            helper.make_node("Constant", [], ["ninf"], value_float=float("-inf")),
            helper.make_node("Where", ["cond", "ninf", "zero"], ["mask"]),
        ],
        opset_imports=opset,
    )
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MaskGen", ["PAD"], ["MASK"], domain="neuron.functions", name="mg0")],
            "mask_g",
            [helper.make_tensor_value_info("PAD", TensorProto.FLOAT, [2, 4])],
            [helper.make_tensor_value_info("MASK", TensorProto.FLOAT, [2, 4])],
        ),
        opset_imports=opset,
        ir_version=9,
        functions=[fn],
    )
    p = tmp_path / "mask.onnx"
    onnx.save(model, str(p))

    class PyMask(nn.Module):
        def forward(self, pad: torch.Tensor) -> torch.Tensor:
            return torch.where(pad > 0.0, torch.tensor(float("-inf")), torch.tensor(0.0))

    @test_from_onnx(str(p), function_name="MaskGen", min_cosine=0.9999, atol=1e-5, rtol=1e-5, save_dir=None)
    def verify_mask():
        return PyMask()

    assert verify_mask().all_passed


def test_harness_and_memory_store_improvements(tmp_path):
    memory_store = _load_script_module("memory_store")
    onnx_harness = _load_script_module("onnx_harness")

    # 1. Verification gate + partial update preservation + global pitfalls
    store = memory_store.ActiveMemoryStore("unit_model", root_dir=tmp_path / ".mem")
    with pytest.raises(ValueError, match="without code_snippet"):
        store.save_block(block_name="Leaf", status="verified", metrics={"min_cosine": 1.0})

    store.save_block(
        block_name="Leaf",
        status="verified",
        code_snippet="class Leaf(nn.Module): pass\n",
        weight_map={"w": "linear.weight"},
        metrics={"min_cosine": 0.99999},
    )
    # Partial update with metrics=None / weight_map=None preserves existing data
    updated = store.save_block(block_name="Leaf", status="verified", notes="rechecked")
    assert updated["metrics"]["min_cosine"] == 0.99999
    assert updated["weight_map"] == {"w": "linear.weight"}

    q = store.query("skiplayernorm")
    assert any(item.get("scope") == "global" for item in q["leads"])

    # 2. Check harness functions on real model3_simplified if present
    m3 = REPO_ROOT / ".temp" / "diffrent_models" / "model3_simplified.onnx"
    if m3.exists():
        prof = onnx_harness.profile_summary_report(m3)
        assert "Total Init Elements: 0" not in prof
        assert "Dtype breakdown: {}" not in prof
        probe = onnx_harness.probe_shapes_report(m3, max_edges=10)
        assert "Captured Edge Telemetry:" in probe
        motifs = onnx_harness.discover_motifs_report(m3)
        assert "Synthesized Macro Function Calls" in motifs
        sc = onnx_harness.scaffold_pytorch_report(m3)
        assert "ResidualBlock.from_call_site" in sc

        dag = store.init_dag_from_model(m3)
        assert dag["total_blocks"] >= 3
        ready = store.next_unblocked_blocks()
        assert all(r["block_name"] != "<top_level>" for r in ready)

    # 3. Check SkipLayerNorm and RotaryEmbedding in pytorch_blocks
    sln = SkipLayerNorm(4, return_residual=True)
    y_norm, y_res = sln(torch.ones(1, 4), torch.ones(1, 4))
    assert y_norm.shape == (1, 4) and torch.allclose(y_res, torch.full((1, 4), 2.0))
    rope = RotaryEmbedding(freqs=torch.ones(4), half_rot_dim=4, interleaved=False)
    cos, sin = rope.cos_sin(3, torch.device("cpu"), torch.float32)
    assert rope(torch.randn(1, 2, 3, 8), cos, sin).shape == (1, 2, 3, 8)
