"""Phase 4 tests: Zero-Trust Independent Auditor (AST purity, strict=True reload, 3-way fuzz, SHA-256 receipt gate)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.compiler.exporters import generate_decoupled_pytorch_project
from neuron_toolkit.eval import audit_ast_purity, run_independent_audit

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


def test_ast_purity_blocks_cheats(tmp_path):
    bad_file = tmp_path / "cheat.py"
    bad_file.write_text(
        "import onnxruntime as ort\n"
        "from neuron_toolkit import NeuronGraph\n"
        "PATH = 'secret.onnx'\n"
        "def forward(x):\n"
        "    _ = x.tolist()\n"
        "    return eval('x')\n",
        encoding="utf-8",
    )
    res = audit_ast_purity(bad_file, standalone=True)
    assert res.passed is False
    joined = "\n".join(res.errors)
    assert "onnxruntime" in joined
    assert "neuron_toolkit" in joined
    assert "secret.onnx" in joined
    assert ".tolist()" in joined
    assert "eval()" in joined


def test_independent_audit_and_memory_receipt_gate(tmp_path):
    rng = np.random.default_rng(123)
    w = (rng.standard_normal((16, 12)).astype(np.float32) * 0.1)
    b = (rng.standard_normal(12).astype(np.float32) * 0.05)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "w"], ["mm"]),
                helper.make_node("Add", ["mm", "b"], ["add"]),
                helper.make_node("Relu", ["add"], ["y"]),
            ],
            "mlp_audit",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 16])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 12])],
            initializer=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    raw_p = tmp_path / "raw.onnx"
    simp_p = tmp_path / "simp.onnx"
    onnx.save(model, str(raw_p))
    onnx.save(model, str(simp_p))

    pkg_dir = tmp_path / "pkg"
    paths, _ = generate_decoupled_pytorch_project(model, pkg_dir, model_name="audit_mlp", onnx_path_hint=simp_p)

    # Run loader script in clean sys.path to produce checkpoint
    sys.path.insert(0, str(pkg_dir))
    spec = importlib.util.spec_from_file_location("audit_mlp_onnx_loader", str(paths["loader_py"]))
    assert spec and spec.loader
    ldr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldr)
    ckpt_dir = tmp_path / "ckpt"
    ckpt = ldr.export_checkpoint(simp_p, ckpt_dir)

    receipt_p = tmp_path / "audit_receipt.json"
    receipt = run_independent_audit(
        py_path=paths["model_py"],
        weights_path=ckpt["weights_path"],
        simplified_onnx_path=simp_p,
        raw_onnx_path=raw_p,
        config_path=ckpt["config_path"],
        check_export=True,
        check_grad=True,
        check_determinism=True,
        receipt_out=receipt_p,
    )
    assert receipt["passed"] is True
    assert receipt["tier"]["tier_name"] == "TierA_float32"
    assert receipt["ast_purity"]["passed"] is True
    assert receipt["cold_start_load"]["passed"] is True
    assert receipt["fuzz_passed"] == receipt["fuzz_total"] == 7
    assert receipt["worst_min_cosine"] >= 0.9999
    assert receipt["worst_max_diff"] <= 1e-4

    # Memory gate tests
    memory_store = _load_script("memory_store")
    store = memory_store.ActiveMemoryStore("audit_mlp", root_dir=tmp_path / ".mem")

    # 1) Retry counter tracks failed attempts
    r1 = store.save_block(block_name="LeafBlock", status="failed", notes="try 1")
    assert r1["attempt_count"] == 1 and r1["retry_limit_reached"] is False
    r2 = store.save_block(block_name="LeafBlock", status="failed", notes="try 2")
    assert r2["attempt_count"] == 2 and r2["retry_limit_reached"] is True

    # 2) <top_level> without receipt must raise ValueError
    with pytest.raises(ValueError, match=r"audit_receipt\.json"):
        store.save_block(
            block_name="<top_level>",
            status="verified",
            code_snippet=paths["model_py"].read_text(encoding="utf-8"),
            metrics={"cosine": 1.0},
        )

    # 3) Valid receipt unlocks <top_level> verified status
    ok_rec = store.save_block(
        block_name="<top_level>",
        status="verified",
        code_snippet=paths["model_py"].read_text(encoding="utf-8"),
        metrics={"cosine": 1.0},
        receipt_path=receipt_p,
    )
    assert ok_rec["status"] == "verified"
    assert ok_rec["metrics"]["audit_tier"] == "TierA_float32"

    # 4) Tampering model.py invalidates receipt SHA-256 check!
    paths["model_py"].write_text(paths["model_py"].read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.save_block(
            block_name="<top_level>",
            status="verified",
            receipt_path=receipt_p,
        )
