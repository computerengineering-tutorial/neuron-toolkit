"""Unit tests for attribute-rich Mermaid, Lite-ML similarity, and git-style graph diff."""

from __future__ import annotations

import onnx
from onnx import TensorProto, helper

from neuron_toolkit.graph import NeuronGraph
from neuron_toolkit.viz import (
    compute_function_similarity,
    diff_functions,
    diff_graphs,
    find_similar_top_level_nodes,
    function_to_mermaid,
    inspect_functions_summary,
    node_window_to_mermaid,
    to_mermaid,
)


def _make_model_with_similar_functions() -> onnx.ModelProto:
    opset = [helper.make_opsetid("", 20), helper.make_opsetid("neuron.functions", 1)]

    # Block A: MatMul -> Add -> Relu -> LayerNorm(eps=1e-5)
    fn_a = helper.make_function(
        domain="neuron.functions",
        fname="EncoderBlock_A",
        inputs=["x", "w", "b", "scale", "bias"],
        outputs=["y"],
        nodes=[
            helper.make_node("MatMul", ["x", "w"], ["t0"], name="mm"),
            helper.make_node("Add", ["t0", "b"], ["t1"], name="add"),
            helper.make_node("Relu", ["t1"], ["t2"], name="act"),
            helper.make_node("LayerNormalization", ["t2", "scale", "bias"], ["y"], name="ln", epsilon=1e-5, axis=-1),
        ],
        opset_imports=opset,
    )

    # Block B: MatMul -> Add -> Gelu -> LayerNorm(eps=1e-6) (very similar!)
    fn_b = helper.make_function(
        domain="neuron.functions",
        fname="EncoderBlock_B",
        inputs=["x", "w", "b", "scale", "bias"],
        outputs=["y"],
        nodes=[
            helper.make_node("MatMul", ["x", "w"], ["u0"], name="mm"),
            helper.make_node("Add", ["u0", "b"], ["u1"], name="add"),
            helper.make_node("Gelu", ["u1"], ["u2"], name="act"),
            helper.make_node("LayerNormalization", ["u2", "scale", "bias"], ["y"], name="ln", epsilon=1e-6, axis=-1),
        ],
        opset_imports=opset,
    )

    # Block C: completely different tiny function (Transpose -> Softmax)
    fn_c = helper.make_function(
        domain="neuron.functions",
        fname="HeadTail_C",
        inputs=["x"],
        outputs=["y"],
        nodes=[
            helper.make_node("Transpose", ["x"], ["t0"], perm=[0, 2, 1]),
            helper.make_node("Softmax", ["t0"], ["y"], axis=-1),
        ],
        opset_imports=opset,
    )

    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8])
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 4])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [8, 8], [0.1] * 64)
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [8], [0.0] * 8)
    s_init = helper.make_tensor("S", TensorProto.FLOAT, [8], [1.0] * 8)
    z_init = helper.make_tensor("Z", TensorProto.FLOAT, [8], [0.0] * 8)

    n0 = helper.make_node(
        "EncoderBlock_A",
        ["X", "W", "B", "S", "Z"],
        ["h0"],
        domain="neuron.functions",
        name="enc_0",
    )
    n1 = helper.make_node(
        "EncoderBlock_A",
        ["h0", "W", "B", "S", "Z"],
        ["h1"],
        domain="neuron.functions",
        name="enc_1",
    )
    n2 = helper.make_node(
        "EncoderBlock_B",
        ["h1", "W", "B", "S", "Z"],
        ["h2"],
        domain="neuron.functions",
        name="enc_2",
    )
    n3 = helper.make_node(
        "HeadTail_C",
        ["h2"],
        ["Y"],
        domain="neuron.functions",
        name="tail_0",
    )
    graph = helper.make_graph(
        [n0, n1, n2, n3],
        "sim_test",
        [x_vi],
        [y_vi],
        initializer=[w_init, b_init, s_init, z_init],
    )
    return helper.make_model(graph, opset_imports=opset, ir_version=10, functions=[fn_a, fn_b, fn_c])


def test_mermaid_includes_attributes_and_function_markers():
    model = _make_model_with_similar_functions()
    graph = NeuronGraph(model)

    mmd = to_mermaid(graph, include_attrs=True, include_edge_labels=True, mark_functions=True)
    assert "flowchart TD" in mmd
    assert "neuron.functions::EncoderBlock_A (fn:4 inner)" in mmd
    assert "classDef customFunc" in mmd
    assert '-->|"h0"|' in mmd

    fn_mmd = function_to_mermaid(graph, "EncoderBlock_A", include_attrs=True)
    assert "LayerNormalization" in fn_mmd
    assert "epsilon=1e-05" in fn_mmd
    assert "axis=-1" in fn_mmd

    win_mmd = node_window_to_mermaid(graph, "enc_1", hops=1)
    assert "enc_0" in win_mmd
    assert "enc_1" in win_mmd
    assert "enc_2" in win_mmd


def test_inspect_functions_summary_counts():
    model = _make_model_with_similar_functions()
    graph = NeuronGraph(model)
    summary = {item["name"]: item for item in inspect_functions_summary(graph)}
    assert summary["EncoderBlock_A"]["inner_nodes"] == 4
    assert summary["EncoderBlock_A"]["call_count"] == 2
    assert summary["EncoderBlock_B"]["inner_nodes"] == 4
    assert summary["EncoderBlock_B"]["call_count"] == 1
    assert summary["HeadTail_C"]["inner_nodes"] == 2


def test_lite_ml_similarity_clusters_and_git_diff():
    model = _make_model_with_similar_functions()
    graph = NeuronGraph(model)

    sim = compute_function_similarity(graph, similarity_threshold=0.55)
    pairs = {(p.item_a, p.item_b): p for p in sim["pairs"]}
    ab_pair = pairs.get(("EncoderBlock_A", "EncoderBlock_B")) or pairs.get(("EncoderBlock_B", "EncoderBlock_A"))
    ac_pair = pairs.get(("EncoderBlock_A", "HeadTail_C")) or pairs.get(("HeadTail_C", "EncoderBlock_A"))
    assert ab_pair is not None and ac_pair is not None
    assert ab_pair.similarity > ac_pair.similarity

    clusters = sim["clusters"]
    enc_cluster = next(c for c in clusters if "EncoderBlock_A" in c.members)
    assert "EncoderBlock_B" in enc_cluster.members
    assert "HeadTail_C" not in enc_cluster.members
    assert enc_cluster.representative == "EncoderBlock_A"  # called twice vs once

    diff = diff_functions(graph, "EncoderBlock_A", "EncoderBlock_B")
    assert "--- a/EncoderBlock_A" in diff.unified_diff
    assert "+++ b/EncoderBlock_B" in diff.unified_diff
    assert "Relu" in diff.unified_diff and "Gelu" in diff.unified_diff
    assert len(diff.modified_nodes) >= 1

    top_groups = find_similar_top_level_nodes(graph, similarity_threshold=0.55)
    assert any(g["count"] >= 2 for g in top_groups)


def test_diff_graphs_between_two_models():
    m1 = _make_model_with_similar_functions()
    m2 = _make_model_with_similar_functions()
    m2.graph.node[2].op_type = "EncoderBlock_A"
    res = diff_graphs(m1, m2, name_a="v1", name_b="v2")
    assert "--- a/v1" in res.unified_diff
    assert "+++ b/v2" in res.unified_diff
    assert res.similarity > 0.60
