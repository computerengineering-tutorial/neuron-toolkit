"""Regression tests for onnx-to-pytorch harness, codegen, loader, and auditor fixes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.compiler.exporters.pytorch_codegen import generate_decoupled_pytorch_project
from neuron_toolkit.eval.auditor import run_independent_audit
from neuron_toolkit.eval.onnx_test import open_ort_session_safe, strip_undefined_value_info

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / ".agents" / "plugins" / "onnx-to-pytorch" / "scripts"


def _import_harness():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import onnx_harness  # type: ignore[import-not-found]

    return onnx_harness


def _make_glue_and_dequant_onnx(path: Path, *, with_undefined_vi: bool = True) -> Path:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "T", 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", "T", 4])

    q_init = numpy_helper.from_array(np.array([1, 2, 3, 4], dtype=np.int8), name="q_w")
    const_zero = helper.make_node("Constant", inputs=[], outputs=["c_starts"], value=numpy_helper.from_array(np.array([0], dtype=np.int64)))
    const_one = helper.make_node("Constant", inputs=[], outputs=["c_ends"], value=numpy_helper.from_array(np.array([1], dtype=np.int64)))
    const_inf = helper.make_node("Constant", inputs=[], outputs=["c_inf"], value=numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64)))
    const_ax = helper.make_node("Constant", inputs=[], outputs=["c_axes"], value=numpy_helper.from_array(np.array([0], dtype=np.int64)))
    const_scale = helper.make_node("Constant", inputs=[], outputs=["c_scale"], value=numpy_helper.from_array(np.array(0.25, dtype=np.float32)))
    const_zp = helper.make_node("Constant", inputs=[], outputs=["c_zp"], value=numpy_helper.from_array(np.array(0, dtype=np.int8)))

    n_shape = helper.make_node("Shape", inputs=["x"], outputs=["x_shape"])
    n_slice = helper.make_node("Slice", inputs=["x_shape", "c_starts", "c_ends", "c_axes"], outputs=["b_dim"])
    n_slice_inf = helper.make_node("Slice", inputs=["x_shape", "c_starts", "c_inf", "c_axes"], outputs=["full_dim"])
    n_deq = helper.make_node("DequantizeLinear", inputs=["q_w", "c_scale", "c_zp"], outputs=["w_f"])
    n_add = helper.make_node("Add", inputs=["x", "w_f"], outputs=["y"])

    graph = helper.make_graph(
        [const_zero, const_one, const_inf, const_ax, const_scale, const_zp, n_shape, n_slice, n_slice_inf, n_deq, n_add],
        "glue_dequant",
        [x_vi],
        [y_vi],
        initializer=[q_init],
    )
    if with_undefined_vi:
        graph.value_info.append(helper.make_tensor_value_info("x_shape", TensorProto.UNDEFINED, None))
        graph.value_info.append(helper.make_tensor_value_info("b_dim", TensorProto.UNDEFINED, None))

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_ort_sanitizer_probe_shapes_and_eval_edge(tmp_path: Path) -> None:
    onnx_p = _make_glue_and_dequant_onnx(tmp_path / "model.onnx", with_undefined_vi=True)
    cleaned = strip_undefined_value_info(onnx.load(str(onnx_p)))
    assert all(vi.type.tensor_type.elem_type != TensorProto.UNDEFINED for vi in cleaned.graph.value_info)

    sess = open_ort_session_safe(onnx_p)
    assert len(sess.get_inputs()) == 1

    harness = _import_harness()
    probe_txt = harness.probe_shapes_report(onnx_p)
    assert "x_shape" in probe_txt
    assert "dtype=int64" in probe_txt

    edge_txt = harness.eval_edge_report(onnx_p, "x_shape")
    assert "dtype=int64" in edge_txt


def test_scaffold_dequant_syntax_glue_ops_and_constant_loader(tmp_path: Path) -> None:
    onnx_p = _make_glue_and_dequant_onnx(tmp_path / "model.onnx", with_undefined_vi=True)
    out_py = tmp_path / "glue_model.py"
    res, _bundle = generate_decoupled_pytorch_project(onnx.load(str(onnx_p)), tmp_path, model_name="glue_model")

    py_src = Path(res["model_py"]).read_text(encoding="utf-8")
    assert "0.float()" not in py_src
    assert "TODO: Shape" not in py_src
    assert "TODO: Slice" not in py_src

    sys.path.insert(0, str(tmp_path))
    try:
        spec = importlib.util.spec_from_file_location("glue_model_onnx_loader", str(res["loader_py"]))
        assert spec is not None and spec.loader is not None
        ldr = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ldr
        spec.loader.exec_module(ldr)

        mod = ldr.build_and_load_from_onnx(onnx_p)
        ckpt = ldr.export_checkpoint(onnx_p, tmp_path / "ckpt")
        assert ckpt["weights_path"].exists()
        assert mod is not None
    finally:
        sys.path.remove(str(tmp_path))


def test_bisect_and_diff_on_dataclass_module(tmp_path: Path) -> None:
    onnx_p = _make_glue_and_dequant_onnx(tmp_path / "model.onnx", with_undefined_vi=True)
    out_py = tmp_path / "dc_model.py"
    out_py.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "import torch\n"
        "from torch import nn\n\n"
        "@dataclass\n"
        "class Cfg:\n"
        "    dim: int = 4\n\n"
        "class M(nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__()\n"
        "        self.cfg = Cfg()\n"
        "        self.id = nn.Identity()\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        return self.id(x)\n",
        encoding="utf-8",
    )
    harness = _import_harness()
    bisect_txt = harness.bisect_cli_report(onnx_p, out_py, "M()", '{"y": "id"}')
    assert "Numerical Bisection Report" in bisect_txt

    diff_txt = harness.diff_onnx_vs_pt_report(onnx_p, out_py, edge_name="y", expr="M()")
    assert "Diff ONNX (y) vs PyTorch" in diff_txt


def test_auditor_zero_fuzz_pass_reports_false_and_handles_undefined_vi(tmp_path: Path) -> None:
    onnx_p = _make_glue_and_dequant_onnx(tmp_path / "model.onnx", with_undefined_vi=True)
    py_p = tmp_path / "broken_m.py"
    py_p.write_text(
        "from __future__ import annotations\n"
        "import json\n"
        "from dataclasses import asdict, dataclass\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from torch import nn\n\n"
        "@dataclass\n"
        "class ModelConfig:\n"
        "    dim: int = 4\n"
        "    def to_json(self, p: str | Path) -> None:\n"
        "        Path(p).write_text(json.dumps(asdict(self)), encoding='utf-8')\n"
        "    @classmethod\n"
        "    def from_json(cls, p: str | Path) -> ModelConfig:\n"
        "        return cls(**json.loads(Path(p).read_text(encoding='utf-8')))\n\n"
        "class BrokenM(nn.Module):\n"
        "    def __init__(self, config: ModelConfig | None = None) -> None:\n"
        "        super().__init__()\n"
        "        self.config = config or ModelConfig()\n"
        "        self.register_buffer('w', torch.zeros(4))\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path: str | Path, *, config_path: str | Path | None = None, strict: bool = True, map_location: str = 'cpu') -> BrokenM:\n"
        "        m = cls()\n"
        "        m.load_state_dict(torch.load(str(path), map_location=map_location, weights_only=True), strict=strict)\n"
        "        return m\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        raise RuntimeError('intentional failure')\n",
        encoding="utf-8",
    )
    w_p = tmp_path / "broken.pt"
    cfg_p = tmp_path / "broken_config.json"
    import torch

    torch.save({"w": torch.zeros(4)}, str(w_p))
    cfg_p.write_text('{"dim": 4}', encoding="utf-8")

    receipt = run_independent_audit(
        py_path=py_p,
        weights_path=w_p,
        simplified_onnx_path=onnx_p,
        config_path=cfg_p,
        check_export=True,
        shape_overrides={"x": [2, 5, 4]},
    )
    assert receipt["passed"] is False
    assert receipt["fuzz_passed"] == 0
    assert receipt["worst_min_cosine"] == 0.0
    assert receipt["export_check"]["passed"] is False
    assert receipt["determinism_check"]["passed"] is False


def test_loader_constant_norm_dynamic_reshape_expand_batchnorm_and_dead_fn_dag(tmp_path: Path) -> None:
    """Verify Bugs 09-13: Constant-node LayerNorm, dynamic Concat Reshape, Expand broadcast, 1D BatchNorm, and dead fn filtering."""
    import torch

    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 4, 3, 2])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 12, 2])

    # Dynamic Shape -> Slice -> Concat([-1]) -> Reshape -> BatchNorm1d -> Expand
    c_0 = helper.make_node("Constant", inputs=[], outputs=["c0"], value=numpy_helper.from_array(np.array([0], dtype=np.int64)))
    c_1 = helper.make_node("Constant", inputs=[], outputs=["c1"], value=numpy_helper.from_array(np.array([1], dtype=np.int64)))
    c_3 = helper.make_node("Constant", inputs=[], outputs=["c3"], value=numpy_helper.from_array(np.array([3], dtype=np.int64)))
    c_4 = helper.make_node("Constant", inputs=[], outputs=["c4"], value=numpy_helper.from_array(np.array([4], dtype=np.int64)))
    c_neg1 = helper.make_node("Constant", inputs=[], outputs=["c_neg1"], value=numpy_helper.from_array(np.array([-1], dtype=np.int64)))
    c_exp_sh = helper.make_node("Constant", inputs=[], outputs=["c_exp_sh"], value=numpy_helper.from_array(np.array([1, 12, 1], dtype=np.int64)))
    c_ln_w = helper.make_node("Constant", inputs=[], outputs=["c_ln_w"], value=numpy_helper.from_array(np.ones((2,), dtype=np.float32)))
    c_ln_b = helper.make_node("Constant", inputs=[], outputs=["c_ln_b"], value=numpy_helper.from_array(np.zeros((2,), dtype=np.float32)))

    bn_w = numpy_helper.from_array(np.ones((12,), dtype=np.float32), name="bn_w")
    bn_b = numpy_helper.from_array(np.zeros((12,), dtype=np.float32), name="bn_b")
    bn_m = numpy_helper.from_array(np.zeros((12,), dtype=np.float32), name="bn_m")
    bn_v = numpy_helper.from_array(np.ones((12,), dtype=np.float32), name="bn_v")

    n_sh = helper.make_node("Shape", inputs=["x"], outputs=["x_sh"])
    n_sl0 = helper.make_node("Slice", inputs=["x_sh", "c0", "c1", "c0"], outputs=["d_b"])
    n_sl3 = helper.make_node("Slice", inputs=["x_sh", "c3", "c4", "c0"], outputs=["d_t"])
    n_cat = helper.make_node("Concat", inputs=["d_b", "c_neg1", "d_t"], outputs=["rsh_sh"], axis=0)
    n_rsh = helper.make_node("Reshape", inputs=["x", "rsh_sh"], outputs=["x_3d"])
    n_bn = helper.make_node("BatchNormalization", inputs=["x_3d", "bn_w", "bn_b", "bn_m", "bn_v"], outputs=["x_bn"])
    n_ln = helper.make_node("LayerNormalization", inputs=["x_bn", "c_ln_w", "c_ln_b"], outputs=["x_ln"], axis=-1, epsilon=1e-5)
    n_exp_src = helper.make_node("Constant", inputs=[], outputs=["exp_src"], value=numpy_helper.from_array(np.zeros((1, 1, 2), dtype=np.float32)))
    n_exp = helper.make_node("Expand", inputs=["exp_src", "c_exp_sh"], outputs=["exp_out"])
    n_add = helper.make_node("Add", inputs=["x_ln", "exp_out"], outputs=["y"])

    # Uncalled dead FunctionProto (should be filtered out by init_dag_from_model)
    dead_fn = helper.make_function(
        domain="neuron.functions",
        fname="DeadUnusedBlock",
        inputs=["a"],
        outputs=["b"],
        nodes=[helper.make_node("Relu", inputs=["a"], outputs=["b"], domain="")],
        opset_imports=[helper.make_opsetid("", 17)],
    )

    graph = helper.make_graph(
        [c_0, c_1, c_3, c_4, c_neg1, c_exp_sh, c_ln_w, c_ln_b, n_sh, n_sl0, n_sl3, n_cat, n_rsh, n_bn, n_ln, n_exp_src, n_exp, n_add],
        "bug_09_to_13",
        [x_vi],
        [y_vi],
        initializer=[bn_w, bn_b, bn_m, bn_v],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("neuron.functions", 1)],
        functions=[dead_fn],
    )
    model.ir_version = 8
    onnx_p = tmp_path / "b9_13.onnx"
    onnx.save(model, str(onnx_p))

    res, _ = generate_decoupled_pytorch_project(model, tmp_path, model_name="b9_13")
    py_src = Path(res["model_py"]).read_text(encoding="utf-8")
    assert "TODO: Reshape" not in py_src
    assert "nn.BatchNorm1d(12" in py_src
    assert "torch.broadcast_shapes" in py_src

    sys.path.insert(0, str(tmp_path))
    try:
        spec = importlib.util.spec_from_file_location("b9_13_onnx_loader", str(res["loader_py"]))
        assert spec is not None and spec.loader is not None
        ldr = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ldr
        spec.loader.exec_module(ldr)
        pt_mod = ldr.build_and_load_from_onnx(onnx_p)
        out = pt_mod(torch.randn(2, 4, 3, 2))
        assert tuple(out.shape) == (2, 12, 2)
    finally:
        sys.path.remove(str(tmp_path))

    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from memory_store import ActiveMemoryStore  # type: ignore[import-not-found]

    store = ActiveMemoryStore("b9_13", root_dir=tmp_path / "mem")
    dag = store.init_dag_from_model(onnx_p)
    assert "DeadUnusedBlock" not in dag["blocks"]
    assert "<top_level>" in dag["blocks"]

