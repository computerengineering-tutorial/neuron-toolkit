"""ONNX Serializer and Target Exporter for the 3-Stage Compiler."""

from __future__ import annotations

import logging
from pathlib import Path

import onnx
from onnx import helper

from neuron_toolkit.compiler.base import (
    CompilerContext,
    LATEST_OPSET,
    ensure_model_latest_opset,
    is_external_tensor,
)
from neuron_toolkit.runtime.runner import toposort_graph

log = logging.getLogger("neuron_toolkit.compiler.onnx_exporter")

_NP_TO_ONNX_DTYPE = {
    "float32": onnx.TensorProto.FLOAT,
    "float16": onnx.TensorProto.FLOAT16,
    "float64": onnx.TensorProto.DOUBLE,
    "int64": onnx.TensorProto.INT64,
    "int32": onnx.TensorProto.INT32,
    "int8": onnx.TensorProto.INT8,
    "uint8": onnx.TensorProto.UINT8,
    "bool": onnx.TensorProto.BOOL,
}


class OnnxExporter:
    """Serializes optimized models to standard ONNX or FunctionProto dual-mode representation."""

    def __init__(self, mode: str = "function_proto") -> None:
        self.mode = mode

    @staticmethod
    def _lower_ort_quantized(model: onnx.ModelProto) -> onnx.ModelProto:
        """Recursively lower QuantizedLinear/DynamicQuantLinear calls to com.microsoft::DynamicQuantizeMatMul."""
        fn_map = {(f.domain or "", f.name): f for f in model.functions}
        init_by_name: dict[str, onnx.TensorProto] = {i.name: i for i in model.graph.initializer}
        for gn in model.graph.node:
            if gn.op_type == "Constant" and gn.output:
                for a in gn.attribute:
                    if a.name == "value" and a.HasField("t"):
                        init_by_name[gn.output[0]] = a.t

        quant_types = {onnx.TensorProto.INT8, onnx.TensorProto.UINT8}
        modified = False

        # Collect call-site bindings for every FunctionProto so nested weights resolve cleanly
        fn_bindings: dict[tuple[str, str], list[dict[str, str]]] = {}

        def _collect_bindings(nodes: list[onnx.NodeProto], env: dict[str, str]) -> None:
            for nd in nodes:
                k = (nd.domain or "", nd.op_type)
                fn_def = fn_map.get(k)
                if fn_def is not None and len(fn_def.input) <= len(nd.input):
                    sub_env = {fi: env.get(ai, ai) for fi, ai in zip(fn_def.input, nd.input)}
                    fn_bindings.setdefault(k, []).append(sub_env)
                    _collect_bindings(list(fn_def.node), sub_env)

        _collect_bindings(list(model.graph.node), {})

        def _is_zero_bias_name(name: str, envs: list[dict[str, str]]) -> bool:
            if not envs:
                cand_names = [name]
            else:
                cand_names = [e.get(name, name) for e in envs]
            for cn in cand_names:
                t = init_by_name.get(cn)
                if t is None:
                    return False
                try:
                    import numpy as np
                    from onnx import numpy_helper

                    arr = numpy_helper.to_array(t)
                    if arr.size != 1 or float(arr.item()) != 0.0:
                        return False
                except Exception:
                    return False
            return bool(cand_names)

        def _extract_ql_mapping(
            fn: onnx.FunctionProto,
        ) -> tuple[str, str, str, str, str] | None:
            """Inspect direct or nested (QuantizedLinear -> DynamicQuantLinear) body and return formal input names."""
            dq_w = next(
                (
                    inner
                    for inner in fn.node
                    if inner.op_type == "DequantizeLinear"
                    and inner.input
                    and inner.input[0] in fn.input
                ),
                None,
            )
            if dq_w is None:
                return None

            dql_x = next(
                (
                    inner
                    for inner in fn.node
                    if inner.op_type == "DynamicQuantizeLinear" and inner.input and inner.input[0] in fn.input
                ),
                None,
            )
            mm_n = next((inner for inner in fn.node if inner.op_type == "MatMul"), None)
            x_formal = dql_x.input[0] if dql_x is not None else ""
            bias_formal = ""

            if dql_x is not None and mm_n is not None:
                add_n = next(
                    (
                        inner
                        for inner in fn.node
                        if inner.op_type == "Add" and mm_n.output and mm_n.output[0] in inner.input
                    ),
                    None,
                )
                if add_n is not None:
                    bias_formal = next((inp for inp in add_n.input if inp != mm_n.output[0]), "")
            else:
                # Nested wrapper case: QuantizedLinear calls DynamicQuantLinear(x, w_dq[, bias])
                nested_call = next(
                    (
                        inner
                        for inner in fn.node
                        if inner.op_type.startswith("DynamicQuantLinear")
                        and (inner.domain or "", inner.op_type) in fn_map
                        and dq_w.output
                        and dq_w.output[0] in inner.input
                    ),
                    None,
                )
                if nested_call is None or not nested_call.input:
                    return None
                inner_fn = fn_map[(nested_call.domain or "", nested_call.op_type)]
                inner_dql = next((i for i in inner_fn.node if i.op_type == "DynamicQuantizeLinear"), None)
                inner_mm = next((i for i in inner_fn.node if i.op_type == "MatMul"), None)
                if inner_dql is None or inner_mm is None:
                    return None
                sub_map = dict(zip(inner_fn.input, nested_call.input))
                x_formal = sub_map.get(inner_dql.input[0], nested_call.input[0])
                if len(nested_call.input) >= 3:
                    bias_formal = nested_call.input[2]

            w_q = dq_w.input[0]
            w_s = dq_w.input[1] if len(dq_w.input) > 1 else ""
            w_zp = dq_w.input[2] if len(dq_w.input) > 2 else ""
            if not x_formal or not w_q or not w_s:
                return None
            return x_formal, w_q, w_s, w_zp, bias_formal

        def _try_lower_nodes(
            nodes: list[onnx.NodeProto], envs: list[dict[str, str]]
        ) -> None:
            nonlocal modified
            for node in nodes:
                if not (
                    node.domain == "neuron.functions"
                    and (node.op_type.startswith("QuantizedLinear") or node.op_type.startswith("DynamicQuantLinear"))
                ):
                    continue
                fn = fn_map.get((node.domain, node.op_type))
                if fn is None or len(fn.input) > len(node.input):
                    continue
                mapping = _extract_ql_mapping(fn)
                if mapping is None:
                    continue
                x_f, wq_f, ws_f, wzp_f, b_f = mapping
                formal_to_arg = dict(zip(fn.input, node.input))
                x_arg = formal_to_arg.get(x_f, "")
                wq_arg = formal_to_arg.get(wq_f, "")
                ws_arg = formal_to_arg.get(ws_f, "")
                wzp_arg = formal_to_arg.get(wzp_f, "") if wzp_f else ""
                b_arg = formal_to_arg.get(b_f, "") if b_f else ""
                if not x_arg or not wq_arg or not ws_arg:
                    continue

                # Validate weight is 2D int8/uint8 across all concrete call bindings
                check_envs = envs if envs else [{}]
                valid_w = True
                for env in check_envs:
                    resolved_wq = env.get(wq_arg, wq_arg)
                    resolved_ws = env.get(ws_arg, ws_arg)
                    w_init = init_by_name.get(resolved_wq)
                    if w_init is None or w_init.data_type not in quant_types or len(w_init.dims) != 2 or not resolved_ws:
                        valid_w = False
                        break
                if not valid_w:
                    continue

                omit_bias = bool(b_arg) and _is_zero_bias_name(b_arg, check_envs)
                dqm_inputs = [x_arg, wq_arg, ws_arg]
                if wzp_arg:
                    dqm_inputs.append(wzp_arg)
                elif b_arg and not omit_bias:
                    dqm_inputs.append("")
                if b_arg and not omit_bias:
                    dqm_inputs.append(b_arg)

                node.op_type = "DynamicQuantizeMatMul"
                node.domain = "com.microsoft"
                del node.attribute[:]
                node.input[:] = dqm_inputs
                modified = True

        _try_lower_nodes(list(model.graph.node), [])
        for fn in model.functions:
            k = (fn.domain or "", fn.name)
            envs = fn_bindings.get(k, [])
            if envs:
                _try_lower_nodes(list(fn.node), envs)
                if not any(op.domain == "com.microsoft" for op in fn.opset_import) and any(
                    n.domain == "com.microsoft" for n in fn.node
                ):
                    fn.opset_import.append(helper.make_opsetid("com.microsoft", 1))

        if modified and not any(op.domain == "com.microsoft" for op in model.opset_import):
            model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
        return model

    def export(
        self,
        model: onnx.ModelProto,
        context: CompilerContext | None = None,
        output_path: str | Path | None = None,
    ) -> onnx.ModelProto:
        """Finalize and export the ONNX model."""
        if context is None:
            context = CompilerContext(mode=self.mode)

        # Lower 2D quantized linear blocks to ORT DynamicQuantizeMatMul when using ORT contrib ops
        if context.options.get("target") == "ort_quantized" or (
            context.options.get("target", "standard") == "standard"
            and context.options.get("lower_ort_quantized", True)
        ):
            model = self._lower_ort_quantized(model)

        # 1. Prune unused FunctionProtos & enforce strict topological sort invariant
        from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
            ShapeCanonicalizer,
        )

        if context.options.get("emit_primitive_functions", True) is False:
            kept_fns = [
                f for f in model.functions if f.domain != context.custom_domain
            ]
            del model.functions[:]
            model.functions.extend(kept_fns)

        model = ShapeCanonicalizer().prune_unused_functions(model)
        sorted_nodes = toposort_graph(model)
        del model.graph.node[:]
        model.graph.node.extend(sorted_nodes)

        # 2. Opset imports, IR version alignment, and domain preservation
        ensure_model_latest_opset(model)

        # Align function opset imports with model opset imports for clean checker validation
        model_opsets = {op.domain: op.version for op in model.opset_import}
        for f in model.functions:
            for op in f.opset_import:
                if op.domain in model_opsets:
                    op.version = model_opsets[op.domain]

        # Run final shape inference + SymbolicShapeEngine backfill for Netron value_info hygiene
        has_external = any(is_external_tensor(init) for init in model.graph.initializer)
        is_large = has_external or model.ByteSize() >= 1_800_000_000
        if not is_large and context.options.get("infer_final_shapes", True):
            try:
                model = onnx.shape_inference.infer_shapes(model)
            except Exception as exc:
                log.debug("Final onnx.shape_inference skipped: %s", exc)
            try:
                from neuron_toolkit.compiler.rewriter import get_analysis_context

                analysis = get_analysis_context(model, context, run_shape_inference=False)
                existing_vi = {vi.name: vi for vi in model.graph.value_info}
                skip_names = (
                    {i.name for i in model.graph.input}
                    | {o.name for o in model.graph.output}
                    | {init.name for init in model.graph.initializer}
                )
                for n in model.graph.node:
                    for out in n.output:
                        if not out or out in skip_names:
                            continue
                        sh = analysis.tensor_shapes.get(out)
                        dt = analysis.tensor_dtypes.get(out, onnx.TensorProto.UNDEFINED)
                        if sh or dt != onnx.TensorProto.UNDEFINED:
                            vi = helper.make_tensor_value_info(
                                out,
                                dt,
                                [d if isinstance(d, int) and d > 0 else (str(d) if isinstance(d, str) else None) for d in (sh or [])],
                            )
                            if out in existing_vi:
                                existing_vi[out].CopyFrom(vi)
                            else:
                                model.graph.value_info.append(vi)
            except Exception:
                pass

        # 3. Model metadata
        meta = {
            "Engine": "NeuronToolkit_OptimizationPipeline",
            "Applied_Rules": ",".join(context.applied_passes or ["all_builtin"]),
            "Engine_Mode": context.mode,
            "Total_Nodes": str(len(model.graph.node)),
        }
        if context.stats:
            meta["Total_Passes"] = str(len(context.stats))
        helper.set_model_props(model, meta)

        # 4. Check model integrity
        if not is_large:
            try:
                onnx.checker.check_model(model)
            except Exception as e:
                if "No Opset registered for domain" in str(e):
                    log.debug("onnx.checker custom domain note: %s", e)
                else:
                    log.warning("onnx.checker validation note: %s", e)

        # 5. Optional file output (supports >2GB external tensor serialization)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if is_large or context.options.get("save_as_external_data", False):
                onnx.save_model(
                    model,
                    str(out_p),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=f"{out_p.stem}.onnx.data",
                    size_threshold=1024,
                )
            else:
                onnx.save(model, str(out_p))
            log.info("Saved clean model to %s (%d nodes)", out_p, len(model.graph.node))

        return model
