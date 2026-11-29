"""Phase 1 tests: unified input specs, FunctionProto/control-flow shape prop, static QDQ, KV-cache, >2GB lazy metadata."""

from __future__ import annotations

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from neuron_toolkit import NeuronGraph
from neuron_toolkit.compiler.symbolic_shape import SymbolicShapeEngine
from neuron_toolkit.eval import (
    QDQAct,
    convert_to_float_modules,
    dequantize_onnx_tensor,
    generate_numpy_inputs,
    infer_model_input_specs,
    test_from_onnx,
)
from neuron_toolkit.functions import (
    detect_kv_cache_pairs,
    extract_control_flow_subgraphs,
    extract_top_level_static_quantized_convs,
    extract_top_level_static_quantized_linears,
)


def test_unified_input_specs_and_fuzz_modes():
    w_conv = np.ones((4, 3, 5, 5), dtype=np.float32)
    emb = np.ones((12, 8), dtype=np.float32)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["img", "w_conv"], ["c_out"], kernel_shape=[5, 5]),
                helper.make_node("Gather", ["emb", "ids"], ["e_out"], axis=0),
                helper.make_node("Where", ["pad_mask", "zero_c", "c_out"], ["m_out"]),
                helper.make_node("Concat", ["past_key_0", "e_out"], ["present_key_0"], axis=1),
            ],
            "spec_test",
            [
                helper.make_tensor_value_info("img", TensorProto.FLOAT, ["B", 3, "H", "W"]),
                helper.make_tensor_value_info("ids", TensorProto.INT64, ["B", "T"]),
                helper.make_tensor_value_info("pad_mask", TensorProto.FLOAT, ["B", 1, 1, "H"]),
                helper.make_tensor_value_info("past_key_0", TensorProto.FLOAT, ["B", "T", 8]),
            ],
            [
                helper.make_tensor_value_info("m_out", TensorProto.FLOAT, None),
                helper.make_tensor_value_info("present_key_0", TensorProto.FLOAT, None),
            ],
            initializer=[
                numpy_helper.from_array(w_conv, "w_conv"),
                numpy_helper.from_array(emb, "emb"),
                numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero_c"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    specs = {s.name: s for s in infer_model_input_specs(model, batch_size=2, default_dynamic_dim=4)}
    assert specs["img"].shape == [2, 3, 5, 5]  # Conv min spatial raised 4 -> 5
    assert specs["ids"].high_bound == 12
    assert specs["pad_mask"].is_mask is True
    assert specs["past_key_0"].is_kv_cache is True

    asym = generate_numpy_inputs(list(specs.values()), seed=7, mode="asymmetric_mask")
    assert set(np.unique(asym["pad_mask"]).tolist()).issubset({0.0, 1.0})
    b_inps = generate_numpy_inputs(list(specs.values()), seed=7, mode="boundary_indices")
    assert set(np.unique(b_inps["ids"]).tolist()).issubset({0, 11})

    kv_pairs = detect_kv_cache_pairs(model)
    assert len(kv_pairs) == 1
    assert kv_pairs[0].past_input == "past_key_0"
    assert kv_pairs[0].present_output == "present_key_0"
    assert kv_pairs[0].axis == 1


def test_function_proto_and_control_flow_symbolic_shape_propagation():
    opset = [helper.make_opsetid("", 18), helper.make_opsetid("neuron.functions", 1)]
    fn = helper.make_function(
        domain="neuron.functions",
        fname="ProjFn",
        inputs=["fx", "fw"],
        outputs=["fy"],
        nodes=[
            helper.make_node("Constant", [], ["perm_c"], value_ints=[0, 2, 1]),
            helper.make_node("MatMul", ["fx", "fw"], ["mm"]),
            helper.make_node("Transpose", ["mm"], ["fy"], perm=[0, 2, 1]),
        ],
        opset_imports=opset,
    )
    then_g = helper.make_graph(
        [helper.make_node("Relu", ["X"], ["then_y"])],
        "then_b",
        [],
        [helper.make_tensor_value_info("then_y", TensorProto.FLOAT, None)],
    )
    else_g = helper.make_graph(
        [helper.make_node("Identity", ["X"], ["else_y"])],
        "else_b",
        [],
        [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, None)],
    )
    w = np.ones((4, 6), dtype=np.float32)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("ProjFn", ["X", "W"], ["P"], domain="neuron.functions", name="proj_0"),
                helper.make_node("If", ["COND"], ["CF"], then_branch=then_g, else_branch=else_g, name="if_0"),
            ],
            "cf_fn_g",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, ["B", "T", 4]),
                helper.make_tensor_value_info("COND", TensorProto.BOOL, []),
            ],
            [
                helper.make_tensor_value_info("P", TensorProto.FLOAT, None),
                helper.make_tensor_value_info("CF", TensorProto.FLOAT, None),
            ],
            initializer=[numpy_helper.from_array(w, "W")],
        ),
        opset_imports=opset,
        ir_version=9,
        functions=[fn],
    )
    engine = SymbolicShapeEngine(model, {"W": w})
    top_sh, _ = engine.propagate()
    assert top_sh["P"] == ["B", 6, "T"]
    assert top_sh["CF"] == ["B", "T", 4]

    graph = NeuronGraph(model)
    cs = graph.call_sites("ProjFn")[0]
    fn_sh = cs.shape_info
    assert fn_sh["mm"]["shape"] == ["B", "T", 6]
    assert fn_sh["fy"]["shape"] == ["B", 6, "T"]
    assert cs.query().shape_info["mm"]["shape"] == ["B", "T", 6]

    cfs = extract_control_flow_subgraphs(graph)
    assert len(cfs) == 1
    assert cfs[0].op_type == "If"
    assert set(cfs[0].branches.keys()) == {"then_branch", "else_branch"}


def test_static_qdq_linear_and_per_channel_conv(tmp_path):
    # Per-channel DequantizeLinear -> Conv & QDQ Linear parity against ORT
    rng = np.random.default_rng(11)
    w_q = rng.integers(-50, 50, size=(3, 2, 3, 3), dtype=np.int8)
    w_sc = np.array([0.05, 0.1, 0.02], dtype=np.float32)
    w_zp = np.array([0, 0, 0], dtype=np.int8)
    b = rng.standard_normal(3).astype(np.float32)

    lin_wq = rng.integers(-40, 40, size=(3, 4), dtype=np.int8)
    lin_sc = np.array(0.04, dtype=np.float32)
    lin_zp = np.array(0, dtype=np.int8)
    lin_b = rng.standard_normal(4).astype(np.float32)

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("DequantizeLinear", ["W_q", "W_sc", "W_zp"], ["W_f"], axis=0),
                helper.make_node("Conv", ["X", "W_f", "B"], ["C"], pads=[1, 1, 1, 1]),
                helper.make_node("GlobalAveragePool", ["C"], ["P"]),
                helper.make_node("Reshape", ["P", "RSH"], ["F"]),
                helper.make_node("DequantizeLinear", ["LW_q", "LW_sc", "LW_zp"], ["LW_f"]),
                helper.make_node("MatMul", ["F", "LW_f"], ["M"]),
                helper.make_node("Add", ["M", "LB"], ["Y"]),
            ],
            "qdq_net",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 6, 6])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(w_q, "W_q"),
                numpy_helper.from_array(w_sc, "W_sc"),
                numpy_helper.from_array(w_zp, "W_zp"),
                numpy_helper.from_array(b, "B"),
                numpy_helper.from_array(np.array([-1, 3], dtype=np.int64), "RSH"),
                numpy_helper.from_array(lin_wq, "LW_q"),
                numpy_helper.from_array(lin_sc, "LW_sc"),
                numpy_helper.from_array(lin_zp, "LW_zp"),
                numpy_helper.from_array(lin_b, "LB"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p = tmp_path / "qdq.onnx"
    onnx.save(model, str(p))

    g = NeuronGraph.load(str(p))
    qconvs = extract_top_level_static_quantized_convs(g)
    qlins = extract_top_level_static_quantized_linears(g)
    assert len(qconvs) == 1 and qconvs[0].axis == 0
    assert len(qlins) == 1

    class QDQNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = qconvs[0].to_module()
            self.fc = qlins[0].to_module()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x).mean(dim=(2, 3))
            return self.fc(h)

    @test_from_onnx(str(p), start_edges=["X"], end_edges=["Y"], min_cosine=0.9999, atol=1e-5, rtol=1e-5, save_dir=None)
    def verify_qdq():
        return QDQNet()

    rep = verify_qdq()
    assert rep.all_passed

    # .to_float() / convert_to_float_modules should produce standard nn.Conv2d & nn.Linear with same output
    net = QDQNet().eval()
    flt = convert_to_float_modules(net)
    assert isinstance(flt.conv, nn.Conv2d)
    assert isinstance(flt.fc, nn.Linear)
    x = torch.randn(2, 2, 6, 6)
    with torch.no_grad():
        assert torch.allclose(net(x), flt(x), atol=1e-5)

    # Check QDQAct + per-axis dequant helper directly
    act = QDQAct(scale=0.1, zero_point=0, signed=True)
    y_act = act(torch.tensor([0.24, -0.36]))
    assert torch.allclose(y_act, torch.tensor([0.2, -0.4]), atol=1e-5)
    deq = dequantize_onnx_tensor(w_q, w_sc, w_zp, axis=0)
    assert tuple(deq.shape) == (3, 2, 3, 3)


def test_lazy_tensor_map_non_materializing_metadata(tmp_path):
    w = np.ones((4, 5), dtype=np.float32)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["X", "W"], ["Y"])],
            "meta_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 5])],
            initializer=[numpy_helper.from_array(w, "W")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    p = tmp_path / "meta.onnx"
    onnx.save(model, str(p))
    g = NeuronGraph.load(str(p))
    tmap = g.tensor_map
    assert tmap.tensor_shape("W") == (4, 5)
    assert tmap.tensor_dtype("W") == "float32"
    assert tmap.total_initializer_elements() == 20
    assert tmap.is_external_initializer("W") is False
    # Verify query did NOT decode W into _cache
    assert "W" not in tmap._cache
    assert tmap.get_readonly("W").shape == (4, 5)
    assert "W" in tmap._cache
