"""Phase 5 tests: eval-edge, diff-onnx-vs-pt, subgraph expansion, pagination, telemetry, and MCP tools."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SCRIPTS = REPO_ROOT / ".agents" / "plugins" / "onnx-to-pytorch" / "scripts"


def _load_script(name: str):
    if str(HARNESS_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(HARNESS_SCRIPTS))
    p = HARNESS_SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_edge_diff_pagination_and_subgraphs(tmp_path, monkeypatch):
    onnx_harness = _load_script("onnx_harness")
    w = np.ones((4, 6), dtype=np.float32) * 0.5
    b = np.full((6,), 0.25, dtype=np.float32)
    then_g = helper.make_graph(
        [helper.make_node("Relu", ["y_add"], ["then_y"])],
        "then_b",
        [],
        [helper.make_tensor_value_info("then_y", TensorProto.FLOAT, None)],
    )
    else_g = helper.make_graph(
        [helper.make_node("Identity", ["y_add"], ["else_y"])],
        "else_b",
        [],
        [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "w"], ["mm"]),
                helper.make_node("Add", ["mm", "b"], ["y_add"]),
                helper.make_node("If", ["cond"], ["y_cf"], then_branch=then_g, else_branch=else_g, name="branch0"),
                helper.make_node("Concat", ["past_kv", "y_cf"], ["present_kv"], axis=1),
            ],
            "p5_g",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 3, 4]),
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                helper.make_tensor_value_info("past_kv", TensorProto.FLOAT, ["B", 2, 6]),
            ],
            [
                helper.make_tensor_value_info("y_cf", TensorProto.FLOAT, None),
                helper.make_tensor_value_info("present_kv", TensorProto.FLOAT, None),
            ],
            initializer=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    p = tmp_path / "p5.onnx"
    onnx.save(model, str(p))

    # 1) Overview with KV-cache & subgraph expansion
    ov = onnx_harness.build_overview_report(p, expand_subgraphs=True)
    assert "Detected KV-Cache State Pairs" in ov
    assert "Control-Flow Subgraphs" in ov
    assert "branch `then_branch`" in ov

    # 2) Paginated inspect-top + subgraph expansion
    page0 = onnx_harness.build_top_level_ir(p, stage=0, page_size=2, expand_subgraphs=True)
    assert "Nodes: 0..2 of 4" in page0
    assert "paginated;" in page0
    page1 = onnx_harness.build_top_level_ir(p, stage=1, page_size=2, expand_subgraphs=True)
    assert "Expanded Control-Flow Subgraphs" in page1

    # 3) eval-edge on intermediate tensor mm
    edge_rep = onnx_harness.eval_edge_report(p, "mm")
    assert "# Eval Edge: mm" in edge_rep
    assert "shape=[1, 3, 6]" in edge_rep

    # 4) diff-onnx-vs-pt comparing intermediate edge mm against Python expression
    pt_file = tmp_path / "probe_mod.py"
    pt_file.write_text(
        "import torch\n"
        "W = torch.full((4, 6), 0.5)\n"
        "def bad_mm(x, *rest):\n"
        "    out = torch.matmul(x, W)\n"
        "    out[0, 1, 2] += 1.0\n"
        "    return out\n",
        encoding="utf-8",
    )
    diff_rep = onnx_harness.diff_onnx_vs_pt_report(p, pt_file, edge_name="mm", expr="bad_mm")
    assert "Top-5 worst coordinates:" in diff_rep
    assert "[0, 1, 2]" in diff_rep

    # 5) Telemetry logging + micro-resimplify + split scaffold
    tel_p = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("NEURON_TELEMETRY_PATH", str(tel_p))
    rec = onnx_harness.record_harness_telemetry("overview", str(p), ov)
    assert rec["bytes"] > 100 and tel_p.exists()
    lines = [json.loads(ln) for ln in tel_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[0]["command"] == "overview"

    mr = onnx_harness.micro_resimplify_report(p)
    assert "Micro-resimplify complete:" in mr

    split_dir = tmp_path / "split_out"
    sc_msg = onnx_harness.scaffold_pytorch_report(p, split_dir / "demo_p5.py", split=True, model_name="demo_p5")
    assert "3-file decoupled PyTorch project" in sc_msg
    assert (split_dir / "demo_p5.py").exists()
    assert (split_dir / "demo_p5_onnx_loader.py").exists()
    assert (split_dir / "test_demo_p5_parity.py").exists()


def test_mcp_server_registers_new_tools():
    mcp_server = _load_script("mcp_server")
    tool_names = set(mcp_server.mcp._tool_manager._tools.keys())
    for expected in (
        "eval_onnx_edge",
        "diff_onnx_vs_pytorch_edge",
        "micro_resimplify_onnx",
        "audit_pytorch_model",
    ):
        assert expected in tool_names
