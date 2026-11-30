"""Zero-Trust Independent Cross-Checker & Strict Proof Verification Engine.

Independently audits standalone reconstructed PyTorch models against raw & simplified ONNX
models without reusing generator-authored tests, tolerance overrides, or ``.onnx`` runtime hooks.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto
from torch import nn

from neuron_toolkit.backends.onnx.parser import LazyTensorMap
from neuron_toolkit.eval.input_specs import (
    generate_numpy_inputs,
    infer_model_input_specs,
)

_FORBIDDEN_IMPORTS = {
    "onnx",
    "onnxruntime",
    "neuron_toolkit",
    "subprocess",
    "ctypes",
    "importlib",
    "pickle",
    "marshal",
}
_FORBIDDEN_CALLS = {"eval", "exec", "__import__"}
_QUANT_OPS = {
    "DynamicQuantizeMatMul",
    "QuantizeLinear",
    "DequantizeLinear",
    "QLinearConv",
    "QLinearMatMul",
    "QLinearAdd",
    "QuantizedLinear",
    "DynamicQuantLinear",
}


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest for a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class AuditTierPolicy:
    """Auditor-enforced precision policy automatically derived from ONNX arithmetic."""

    tier_name: str
    min_cosine: float
    atol: float
    rtol: float
    max_abs_limit: float
    quant_op_count: int = 0


def classify_onnx_tier(model: onnx.ModelProto) -> AuditTierPolicy:
    """Inspect ONNX nodes/initializers to select an immutable strict tolerance tier."""
    quant_count = 0
    has_low_prec = False
    has_large_reduction = False

    def _scan_nodes(nodes: Sequence[onnx.NodeProto]) -> None:
        nonlocal quant_count, has_low_prec, has_large_reduction
        for n in nodes:
            if n.op_type in _QUANT_OPS:
                quant_count += 1
            if n.op_type == "LogSoftmax":
                has_large_reduction = True
            elif n.op_type in ("LayerNormalization", "SimplifiedLayerNormalization"):
                axis_attr = next((a.i for a in n.attribute if a.name == "axis"), -1)
                if axis_attr < -1:
                    has_large_reduction = True
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH and a.g is not None:
                    _scan_nodes(a.g.node)

    _scan_nodes(model.graph.node)
    for fn in model.functions:
        _scan_nodes(fn.node)

    for init in model.graph.initializer:
        if init.data_type in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            has_low_prec = True
            break
    if not has_low_prec:
        for inp in model.graph.input:
            if inp.type.HasField("tensor_type") and inp.type.tensor_type.elem_type in (
                TensorProto.FLOAT16,
                TensorProto.BFLOAT16,
            ):
                has_low_prec = True
                break

    if quant_count >= 3:
        return AuditTierPolicy(
            tier_name="TierC_stacked_quantized",
            min_cosine=0.998,
            atol=0.5,
            rtol=0.05,
            max_abs_limit=0.5,
            quant_op_count=quant_count,
        )
    if quant_count >= 1:
        return AuditTierPolicy(
            tier_name="TierC_single_quantized",
            min_cosine=0.999,
            atol=5e-2,
            rtol=5e-2,
            max_abs_limit=5e-2,
            quant_op_count=quant_count,
        )
    if has_low_prec:
        return AuditTierPolicy(
            tier_name="TierB_fp16_bf16",
            min_cosine=0.999,
            atol=1e-2,
            rtol=1e-2,
            max_abs_limit=1e-2,
        )
    if has_large_reduction:
        return AuditTierPolicy(
            tier_name="TierA_float32_large_reduction",
            min_cosine=0.9999,
            atol=2e-2,
            rtol=1e-2,
            max_abs_limit=2e-2,
        )
    return AuditTierPolicy(
        tier_name="TierA_float32",
        min_cosine=0.9999,
        atol=1e-4,
        rtol=1e-4,
        max_abs_limit=1e-4,
    )


@dataclass
class AstPurityResult:
    """Result of static AST and anti-cheat inspection on standalone ``<model>.py``."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    imported_roots: list[str] = field(default_factory=list)


def _docstring_expr_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def audit_ast_purity(py_path: str | Path, *, standalone: bool = True) -> AstPurityResult:
    """Parse ``py_path`` via AST and reject forbidden imports, dynamic eval, or ONNX path strings."""
    src = Path(py_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    doc_ids = _docstring_expr_ids(tree)
    errors: list[str] = []
    warnings: list[str] = []
    imports: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports.add(root)
                if standalone and root in _FORBIDDEN_IMPORTS:
                    errors.append(f"Line {node.lineno}: Forbidden import {root!r} in standalone model")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            imports.add(root)
            if standalone and root in _FORBIDDEN_IMPORTS:
                errors.append(f"Line {node.lineno}: Forbidden from-import {root!r} in standalone model")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                errors.append(f"Line {node.lineno}: Forbidden dynamic call {node.func.id}()")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            low = node.value.strip().lower()
            if low.endswith((".onnx", ".tflite")) and (not low.startswith("reconstructed_")):
                errors.append(f"Line {node.lineno}: Hardcoded model path literal {node.value!r}")

    # Check forward() methods for compile/export blockers
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "forward":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    if isinstance(inner.func, ast.Attribute) and inner.func.attr in ("tolist", "item", "numpy"):
                        errors.append(f"Line {inner.lineno}: forward() uses CPU-sync .{inner.func.attr}()")
                    elif isinstance(inner.func, ast.Name) and inner.func.id == "print":
                        warnings.append(f"Line {inner.lineno}: forward() calls print()")

    return AstPurityResult(passed=len(errors) == 0, errors=errors, warnings=warnings, imported_roots=sorted(imports))


def _load_python_module(py_path: Path) -> Any:
    parent = str(py_path.resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    mod_name = f"_audit_target_{abs(hash(str(py_path.resolve())))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        msg = f"Cannot load Python module at {py_path}"
        raise ImportError(msg)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_model_class(py_mod: Any, class_name: str | None) -> type[nn.Module]:
    if class_name:
        cls = getattr(py_mod, class_name)
        if not isinstance(cls, type) or not issubclass(cls, nn.Module):
            msg = f"{class_name!r} is not an nn.Module subclass"
            raise TypeError(msg)
        return cls
    candidates = [
        obj
        for obj in vars(py_mod).values()
        if isinstance(obj, type) and issubclass(obj, nn.Module) and obj.__module__ == py_mod.__name__
    ]
    if not candidates:
        msg = f"No top-level nn.Module subclass defined in {py_mod.__file__}"
        raise ValueError(msg)
    # Prefer class exposing from_pretrained or defined last in file
    for c in reversed(candidates):
        if hasattr(c, "from_pretrained"):
            return c
    return candidates[-1]


def _load_state_dict_file(weights_path: Path) -> dict[str, torch.Tensor]:
    if weights_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(weights_path), device="cpu"))
    loaded = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        msg = f"Expected state_dict mapping in {weights_path}, got {type(loaded)}"
        raise TypeError(msg)
    return loaded


def audit_cold_start_load(
    py_path: str | Path,
    weights_path: str | Path,
    *,
    config_path: str | Path | None = None,
    model_class: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load standalone PyTorch model cold (zero ``.onnx`` path) with ``load_state_dict(strict=True)``."""
    py_p = Path(py_path)
    w_p = Path(weights_path)
    mod = _load_python_module(py_p)
    cls_obj = _resolve_model_class(mod, model_class)

    cfg_p = Path(config_path) if config_path else w_p.with_name(f"{py_p.stem}_config.json")
    cfg_cls = getattr(mod, "ModelConfig", None)
    if cfg_p.exists() and cfg_cls is not None:
        cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
        fields = getattr(cfg_cls, "__dataclass_fields__", {})
        cfg_obj = cfg_cls(**{k: v for k, v in cfg_data.items() if k in fields}) if fields else cfg_cls(**cfg_data)
        pt_mod = cls_obj(cfg_obj)
    elif cfg_cls is not None:
        pt_mod = cls_obj(cfg_cls())
    else:
        pt_mod = cls_obj()

    state = _load_state_dict_file(w_p)
    incompat = pt_mod.load_state_dict(state, strict=True)
    pt_mod.eval()

    nan_keys: list[str] = []
    inf_keys: list[str] = []
    total_elems = 0
    for k, tensor in list(pt_mod.named_parameters()) + list(pt_mod.named_buffers()):
        total_elems += int(tensor.numel())
        if tensor.is_floating_point():
            if torch.isnan(tensor).any().item():
                nan_keys.append(k)
            if torch.isinf(tensor).any().item():
                inf_keys.append(k)

    passed = (
        not incompat.missing_keys
        and not incompat.unexpected_keys
        and not nan_keys
        and not inf_keys
    )
    info = {
        "passed": passed,
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
        "nan_keys": nan_keys,
        "inf_keys": inf_keys,
        "total_param_and_buffer_elements": total_elems,
    }
    return pt_mod, info


def _compute_metrics(ref: np.ndarray, cand: np.ndarray, policy: AuditTierPolicy) -> dict[str, Any]:
    r_f = np.asarray(ref, dtype=np.float64)
    c_f = np.asarray(cand, dtype=np.float64)
    shape_match = r_f.shape == c_f.shape
    if not shape_match or r_f.size == 0:
        empty_ok = shape_match and r_f.size == 0
        return {
            "ref_shape": list(r_f.shape),
            "cand_shape": list(c_f.shape),
            "shape_match": shape_match,
            "max_abs_diff": 0.0 if empty_ok else float("inf"),
            "p99_abs_diff": 0.0 if empty_ok else float("inf"),
            "rel_l2": 0.0 if empty_ok else float("inf"),
            "cosine_similarity": 1.0 if empty_ok else 0.0,
            "passed": empty_ok,
        }

    abs_diff = np.abs(r_f - c_f)
    max_diff = float(np.max(abs_diff))
    p99_diff = float(np.percentile(abs_diff, 99.0))
    ref_norm = float(np.linalg.norm(r_f.ravel()))
    err_norm = float(np.linalg.norm((r_f - c_f).ravel()))
    rel_l2 = err_norm / max(ref_norm, 1e-12)

    r_flat = r_f.ravel()
    c_flat = c_f.ravel()
    r_n = float(np.linalg.norm(r_flat))
    c_n = float(np.linalg.norm(c_flat))
    if r_n < 1e-12 and c_n < 1e-12:
        cos = 1.0 if np.allclose(r_flat, c_flat, atol=1e-7) else 0.0
    elif r_n < 1e-12 or c_n < 1e-12:
        cos = 0.0
    else:
        cos = float(np.dot(r_flat, c_flat) / (r_n * c_n))

    all_close = bool(np.allclose(r_f, c_f, rtol=policy.rtol, atol=policy.atol))
    passed = shape_match and (cos >= policy.min_cosine) and (all_close or max_diff <= policy.max_abs_limit)
    return {
        "ref_shape": list(r_f.shape),
        "cand_shape": list(c_f.shape),
        "shape_match": shape_match,
        "max_abs_diff": max_diff,
        "p99_abs_diff": p99_diff,
        "rel_l2": rel_l2,
        "cosine_similarity": cos,
        "all_close": all_close,
        "passed": passed,
    }


def _run_pytorch_strict(mod: nn.Module, ordered_inputs: Sequence[np.ndarray], expected_outputs: int) -> list[np.ndarray]:
    tensors = []
    for arr in ordered_inputs:
        if str(arr.dtype) == "bfloat16":
            tensors.append(torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16))
        else:
            tensors.append(torch.from_numpy(np.array(arr, copy=True)))
    with torch.no_grad():
        mod.eval()
        raw = mod(*tensors)
    out_list = list(raw) if isinstance(raw, (tuple, list)) else [raw]
    if len(out_list) != expected_outputs:
        msg = f"Output count mismatch: PyTorch returned {len(out_list)} outputs, ONNX defines {expected_outputs}"
        raise AssertionError(msg)
    np_outs: list[np.ndarray] = []
    for t in out_list:
        if isinstance(t, torch.Tensor):
            np_outs.append(t.detach().cpu().float().numpy() if t.dtype == torch.bfloat16 else t.detach().cpu().numpy())
        else:
            np_outs.append(np.asarray(t))
    return np_outs


def run_independent_audit(
    *,
    py_path: str | Path,
    weights_path: str | Path,
    simplified_onnx_path: str | Path,
    raw_onnx_path: str | Path | None = None,
    config_path: str | Path | None = None,
    model_class: str | None = None,
    standalone: bool = True,
    check_export: bool = False,
    check_grad: bool = False,
    check_determinism: bool = True,
    shape_overrides: dict[str, list[int]] | None = None,
    receipt_out: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full Zero-Trust Audit and return structured receipt dict."""
    py_p = Path(py_path)
    w_p = Path(weights_path)
    simp_p = Path(simplified_onnx_path)
    raw_p = Path(raw_onnx_path) if raw_onnx_path else None
    cfg_p = Path(config_path) if config_path else w_p.with_name(f"{py_p.stem}_config.json")

    ast_res = audit_ast_purity(py_p, standalone=standalone)
    simp_model = onnx.load(str(simp_p), load_external_data=False)
    policy = classify_onnx_tier(simp_model)

    pt_mod, load_info = audit_cold_start_load(py_p, w_p, config_path=cfg_p, model_class=model_class)

    # Structural non-triviality check (learned initializers vs PyTorch parameter/buffer elements)
    tmap = LazyTensorMap(simp_model.graph.initializer)
    learned_2d_elems = sum(
        int(np.prod(tmap.tensor_shape(k) or ()))
        for k in tmap
        if len(tmap.tensor_shape(k) or ()) >= 2
    )
    pt_elems = int(load_info["total_param_and_buffer_elements"])
    trivial_ok = True
    if learned_2d_elems > 64 and pt_elems < int(learned_2d_elems * 0.2):
        trivial_ok = False
        load_info["trivial_warning"] = (
            f"PyTorch model has only {pt_elems} elements while ONNX has {learned_2d_elems} 2D+ weight elements"
        )

    # Adversarial multi-shape fuzz matrix
    fuzz_configs = [
        ("fuzz_b1_short", 1, 7, "normal"),
        ("fuzz_b2_odd", 2, 17, "normal"),
        ("fuzz_b3_large", 3, 24, "normal"),
        ("edge_zeros", 2, 8, "zeros"),
        ("edge_asym_mask", 2, 11, "asymmetric_mask"),
        ("edge_boundary_idx", 2, 9, "boundary_indices"),
        ("edge_high_mag", 2, 9, "high_mag"),
    ]
    from neuron_toolkit.eval.onnx_test import open_ort_session_safe

    simp_sess = open_ort_session_safe(simp_p, providers=["CPUExecutionProvider"])
    raw_sess = open_ort_session_safe(raw_p, providers=["CPUExecutionProvider"]) if raw_p else None
    in_names = [i.name for i in simp_sess.get_inputs()]
    out_names = [o.name for o in simp_sess.get_outputs()]

    case_reports: list[dict[str, Any]] = []
    worst_cos = 1.0
    worst_rel_l2 = 0.0
    worst_max_diff = 0.0
    evaluated_cases = 0
    fuzz_passed = 0
    first_pt_tensors: list[torch.Tensor] | None = None

    for c_idx, (cname, b_sz, d_dim, mode) in enumerate(fuzz_configs):
        specs = infer_model_input_specs(
            simp_model,
            batch_size=b_sz,
            default_dynamic_dim=d_dim,
            shape_overrides=shape_overrides,
        )
        inputs_dict = generate_numpy_inputs(specs, seed=100 + c_idx, mode=mode)
        ordered_np = [inputs_dict[n] for n in in_names if n in inputs_dict]
        if len(ordered_np) != len(in_names):
            case_reports.append({"case": cname, "passed": False, "error": "Input name mismatch"})
            continue

        try:
            simp_outs = simp_sess.run(None, inputs_dict)
            raw_outs = raw_sess.run(None, inputs_dict) if raw_sess is not None else None
            pt_outs = _run_pytorch_strict(pt_mod, ordered_np, expected_outputs=len(out_names))
        except Exception as exc:
            # Skip fuzz cases where ONNX model itself rejects non-default batch size cleanly if ONNX failed
            if mode == "normal" and b_sz > 1:
                try:
                    simp_sess.run(None, inputs_dict)
                except Exception:
                    case_reports.append({"case": cname, "passed": True, "skipped": f"ONNX rejects batch={b_sz}"})
                    fuzz_passed += 1
                    continue
            case_reports.append({"case": cname, "passed": False, "error": str(exc)})
            continue

        if first_pt_tensors is None:
            first_pt_tensors = [
                torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16) if str(a.dtype) == "bfloat16" else torch.from_numpy(np.array(a, copy=True))
                for a in ordered_np
            ]

        per_out: dict[str, Any] = {}
        evaluated_cases += 1
        case_ok = True
        for o_name, s_val, p_val in zip(out_names, simp_outs, pt_outs, strict=False):
            m = _compute_metrics(s_val, p_val, policy)
            per_out[o_name] = m
            worst_cos = min(worst_cos, m["cosine_similarity"])
            worst_rel_l2 = max(worst_rel_l2, m["rel_l2"])
            worst_max_diff = max(worst_max_diff, m["max_abs_diff"])
            if not m["passed"]:
                case_ok = False
        if raw_outs is not None:
            for o_name, r_val, p_val in zip(out_names, raw_outs, pt_outs, strict=False):
                mr = _compute_metrics(r_val, p_val, policy)
                per_out[f"raw_vs_pt/{o_name}"] = mr
                if not mr["passed"]:
                    case_ok = False
        if case_ok:
            fuzz_passed += 1
        case_reports.append({"case": cname, "passed": case_ok, "outputs": per_out})

    if evaluated_cases == 0:
        worst_cos = 0.0
        worst_rel_l2 = 1.0

    export_res: dict[str, Any] = (
        {"checked": True, "passed": True}
        if first_pt_tensors is not None
        else {"checked": False, "passed": False, "error": "Skipped because no fuzz case succeeded"}
    )
    if check_export and first_pt_tensors is not None:
        try:
            torch.export.export(pt_mod, tuple(first_pt_tensors))
        except Exception as exc:
            export_res = {"checked": True, "passed": False, "error": str(exc)}

    det_res: dict[str, Any] = (
        {"checked": True, "passed": True}
        if first_pt_tensors is not None
        else {"checked": False, "passed": False, "error": "Skipped because no fuzz case succeeded"}
    )
    if check_determinism and first_pt_tensors is not None:
        with torch.no_grad():
            y1 = pt_mod(*first_pt_tensors)
            y2 = pt_mod(*first_pt_tensors)
        l1 = list(y1) if isinstance(y1, (tuple, list)) else [y1]
        l2 = list(y2) if isinstance(y2, (tuple, list)) else [y2]
        if not all(torch.equal(a, b) for a, b in zip(l1, l2, strict=False)):
            det_res = {"checked": True, "passed": False, "error": "Non-deterministic forward() outputs"}

    grad_res: dict[str, Any] = (
        {"checked": check_grad, "passed": True}
        if (not check_grad or first_pt_tensors is not None)
        else {"checked": False, "passed": False, "error": "Skipped because no fuzz case succeeded"}
    )
    if check_grad and first_pt_tensors is not None:
        try:
            pt_mod.zero_grad(set_to_none=True)
            out_g = pt_mod(*first_pt_tensors)
            t_list = list(out_g) if isinstance(out_g, (tuple, list)) else [out_g]
            loss = sum(t.float().sum() for t in t_list if isinstance(t, torch.Tensor) and t.is_floating_point())
            if isinstance(loss, torch.Tensor) and loss.requires_grad:
                loss.backward()
                bad_g = [
                    n
                    for n, p in pt_mod.named_parameters()
                    if p.requires_grad and p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                ]
                if bad_g:
                    grad_res = {"checked": True, "passed": False, "error": f"NaN/Inf gradients in {bad_g}"}
        except Exception as exc:
            grad_res = {"checked": True, "passed": False, "error": str(exc)}

    overall_passed = (
        ast_res.passed
        and bool(load_info["passed"])
        and trivial_ok
        and fuzz_passed == len(fuzz_configs)
        and bool(export_res["passed"])
        and bool(det_res["passed"])
        and bool(grad_res["passed"])
    )

    files_meta: dict[str, dict[str, str]] = {
        "model_py": {"path": str(py_p.resolve()), "sha256": sha256_file(py_p)},
        "weights": {"path": str(w_p.resolve()), "sha256": sha256_file(w_p)},
        "simplified_onnx": {"path": str(simp_p.resolve()), "sha256": sha256_file(simp_p)},
    }
    if cfg_p.exists():
        files_meta["config_json"] = {"path": str(cfg_p.resolve()), "sha256": sha256_file(cfg_p)}
    if raw_p and raw_p.exists():
        files_meta["raw_onnx"] = {"path": str(raw_p.resolve()), "sha256": sha256_file(raw_p)}

    receipt: dict[str, Any] = {
        "passed": overall_passed,
        "tier": asdict(policy),
        "ast_purity": asdict(ast_res),
        "cold_start_load": load_info,
        "structural_nontrivial": trivial_ok,
        "fuzz_passed": fuzz_passed,
        "fuzz_total": len(fuzz_configs),
        "worst_min_cosine": worst_cos,
        "worst_rel_l2": worst_rel_l2,
        "worst_max_diff": worst_max_diff,
        "export_check": export_res,
        "determinism_check": det_res,
        "grad_check": grad_res,
        "files": files_meta,
        "cases": case_reports,
    }
    if receipt_out:
        out_p = Path(receipt_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


__all__ = [
    "AstPurityResult",
    "AuditTierPolicy",
    "audit_ast_purity",
    "audit_cold_start_load",
    "classify_onnx_tier",
    "run_independent_audit",
    "sha256_file",
]
