"""Phase 3 tests: unified codegen, 3-file decoupled export, PyTorchExporter, micro_resimplify, and scaffold --split."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from neuron_toolkit import NeuronGraph
from neuron_toolkit.compiler.exporters import (
    PyTorchExporter,
    generate_decoupled_pytorch_project,
)
from neuron_toolkit.compiler.pipeline import NeuronCompiler


def _load_py_module(path: Path, name: str):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decoupled_3file_export_conv_bn_linear_end_to_end(tmp_path):
    rng = np.random.default_rng(77)
    conv_w = rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.2
    conv_b = rng.standard_normal(8).astype(np.float32) * 0.1
    bn_scale = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
    bn_bias = rng.standard_normal(8).astype(np.float32) * 0.1
    bn_mean = rng.standard_normal(8).astype(np.float32) * 0.1
    bn_var = rng.uniform(0.2, 2.0, size=(8,)).astype(np.float32)
    fc_w = rng.standard_normal((8, 4)).astype(np.float32) * 0.2
    fc_b = rng.standard_normal(4).astype(np.float32) * 0.1

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["images", "cw", "cb"], ["c"], name="stem/conv", pads=[1, 1, 1, 1]),
                helper.make_node("BatchNormalization", ["c", "bs", "bb", "bm", "bv"], ["bn"], name="stem/bn"),
                helper.make_node("Relu", ["bn"], ["act"]),
                helper.make_node("GlobalAveragePool", ["act"], ["pool"]),
                helper.make_node("Flatten", ["pool"], ["flat"], axis=1),
                helper.make_node("MatMul", ["flat", "fw"], ["mm"], name="head/fc"),
                helper.make_node("Add", ["mm", "fb"], ["logits"], name="head/bias"),
            ],
            "cnn_head",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["B", 3, 8, 8])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", 4])],
            initializer=[
                numpy_helper.from_array(conv_w, "cw"),
                numpy_helper.from_array(conv_b, "cb"),
                numpy_helper.from_array(bn_scale, "bs"),
                numpy_helper.from_array(bn_bias, "bb"),
                numpy_helper.from_array(bn_mean, "bm"),
                numpy_helper.from_array(bn_var, "bv"),
                numpy_helper.from_array(fc_w, "fw"),
                numpy_helper.from_array(fc_b, "fb"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx_p = tmp_path / "cnn_head.onnx"
    onnx.save(model, str(onnx_p))

    exp_dir = tmp_path / "out_pkg"
    paths, bundle = PyTorchExporter().export_source(model, exp_dir, model_name="demo_cnn", onnx_path_hint=onnx_p)
    assert bundle.auto_coverage_ratio == 1.0
    assert paths["model_py"].exists() and paths["loader_py"].exists() and paths["test_py"].exists()

    # Check zero forbidden imports or .tolist() in demo_cnn.py
    tree = ast.parse(paths["model_py"].read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not (imported & {"onnx", "onnxruntime", "neuron_toolkit", "subprocess", "pickle", "ctypes"})
    assert ".tolist(" not in paths["model_py"].read_text(encoding="utf-8")

    # Export checkpoint using generated _onnx_loader.py and reload cold via from_pretrained(strict=True)
    loader_mod = _load_py_module(paths["loader_py"], "demo_cnn_onnx_loader")
    ckpt_dir = tmp_path / "ckpt"
    ckpt = loader_mod.export_checkpoint(onnx_p, ckpt_dir)
    assert ckpt["weights_path"].exists() and ckpt["config_path"].exists()

    model_mod = _load_py_module(paths["model_py"], "demo_cnn")
    standalone = model_mod.DemoCnn.from_pretrained(ckpt_dir, strict=True)

    # Compare ORT vs standalone PyTorch at batch=3
    x_np = rng.standard_normal((3, 3, 8, 8)).astype(np.float32)
    ort_sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    y_ort = ort_sess.run(None, {"images": x_np})[0]
    with torch.no_grad():
        y_pt = standalone(torch.from_numpy(x_np)).numpy()
    assert np.allclose(y_ort, y_pt, atol=1e-5, rtol=1e-5)

    # Verify generated test_<model>_parity.py actually runs pytest cleanly
    rc = subprocess.run(
        [sys.executable, "-m", "pytest", "--no-cov", "-q", str(paths["test_py"])],
        check=False,
        capture_output=True,
        text=True,
    )
    assert rc.returncode == 0, rc.stdout + rc.stderr


def test_dynamic_quant_standalone_and_micro_resimplify(tmp_path):
    rng = np.random.default_rng(19)
    wq = rng.integers(-60, 60, size=(8, 4), dtype=np.int8)
    wsc = np.array(0.05, dtype=np.float32)
    wzp = np.array(0, dtype=np.int8)
    bias = rng.standard_normal(4).astype(np.float32)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("DynamicQuantizeMatMul", ["x", "wq", "wsc", "wzp", "b"], ["y"], domain="com.microsoft"),
            ],
            "dq_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 4])],
            initializer=[
                numpy_helper.from_array(wq, "wq"),
                numpy_helper.from_array(wsc, "wsc"),
                numpy_helper.from_array(wzp, "wzp"),
                numpy_helper.from_array(bias, "b"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=9,
    )
    p = tmp_path / "dq.onnx"
    onnx.save(model, str(p))
    paths, _ = generate_decoupled_pytorch_project(model, tmp_path / "dq_pkg", model_name="dq_net", onnx_path_hint=p)
    loader_mod = _load_py_module(paths["loader_py"], "dq_net_onnx_loader")
    ckpt_dir = tmp_path / "dq_ckpt"
    loader_mod.export_checkpoint(p, ckpt_dir)
    model_mod = _load_py_module(paths["model_py"], "dq_net")
    q_mod = model_mod.DqNet.from_pretrained(ckpt_dir, strict=True)
    f_mod = model_mod.DqNet.from_pretrained(ckpt_dir, dequantize=True, strict=True)
    assert isinstance(next(f_mod.children()), nn.Linear)
    x = torch.randn(2, 8)
    with torch.no_grad():
        assert q_mod(x).shape == (2, 4)
        assert f_mod(x).shape == (2, 4)

    # Check micro_resimplify hook runs cleanly on NeuronCompiler / NeuronGraph
    g = NeuronGraph.load(str(p))
    g2 = g.resimplify(max_fixed_point_iters=1)
    assert len(g2.nodes) >= 1
    opt = NeuronCompiler.micro_resimplify(model, max_fixed_point_iters=1)
    assert len(opt.graph.node) >= 1
