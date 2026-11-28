"""Normalization Canonicalizer Pass.

Fuses decomposed normalization expansions directly into Core ONNX / Microsoft ORT
operators with zero ``custom.pytorch`` boilerplate:
- GroupNorm (Reshape -> InstanceNorm -> Reshape -> Mul -> Add) -> ``GroupNormalization`` (Core ONNX)
- RMSNorm (ReduceL2 or Pow(2)->ReduceMean->Sqrt->Div->Mul) -> ``RMSNormalization`` (Core ONNX)
- LayerNorm (Mean/Var expansion) -> ``LayerNormalization`` (Core ONNX)
- SkipNorms (Add + Norm) -> ``com.microsoft::SkipSimplifiedLayerNormalization`` / ``SkipLayerNormalization``
"""

from __future__ import annotations

import logging

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.base import CompilerContext, Pass, ensure_model_latest_opset
from neuron_toolkit.compiler.rewriter import SubgraphRewriter

log = logging.getLogger("neuron_toolkit.compiler.norm_canonicalizer")


class NormCanonicalizer(Pass):
    """Canonicalizes normalization layers into standard Core ONNX and Microsoft ORT ops."""

    @property
    def name(self) -> str:
        return "norm_canonicalizer"

    @property
    def category(self) -> str:
        return "canonicalization"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)

        if (
            context.should_run("conv_bn")
            or context.should_run("batchnorm")
            or context.should_run("bn")
        ) and context.options.get("fold_conv_bn", True):
            model = self.apply_conv_bn_folding(model)
        if context.should_run("groupnorm"):
            model = self.apply_groupnorm_fusion(model, mode=context.mode)
        if context.should_run("layernorm"):
            model = self.apply_layernorm_fusion(model, mode=context.mode)
        if context.should_run("rmsnorm"):
            model = self.apply_rmsnorm_fusion(model, mode=context.mode)
        if (
            context.should_run("skip_norm")
            or context.should_run("skip_rmsnorm")
            or context.should_run("skip_layernorm")
        ):
            model = self.apply_skip_norm_fusion(model, mode=context.mode)

        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    # -------------------------------------------------------------------------
    # Conv + BatchNormalization Inference Folding
    # -------------------------------------------------------------------------
    def apply_conv_bn_folding(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Fold inference Conv -> BatchNormalization scale/shift directly into Conv weights/bias."""
        graph = model.graph
        node_by_output, consumer_map, init_map, graph_outputs = (
            SubgraphRewriter.build_graph_maps(graph)
        )
        nodes_to_drop: set[int] = set()
        modified = False

        for bn in graph.node:
            if bn.op_type != "BatchNormalization" or len(bn.input) < 5 or len(bn.output) != 1:
                continue
            training_mode = next(
                (int(a.i) for a in bn.attribute if a.name == "training_mode"), 0
            )
            if training_mode != 0:
                continue

            conv = node_by_output.get(bn.input[0])
            if not conv or conv.op_type != "Conv" or len(conv.input) < 2:
                continue
            conv_out = conv.output[0]
            if conv_out in graph_outputs or len(consumer_map.get(conv_out, [])) != 1:
                continue

            w_name = conv.input[1]
            b_name = conv.input[2] if len(conv.input) >= 3 and conv.input[2] else ""
            scale_n, beta_n, mean_n, var_n = (
                bn.input[1],
                bn.input[2],
                bn.input[3],
                bn.input[4],
            )
            if any(
                n not in init_map
                for n in (w_name, scale_n, beta_n, mean_n, var_n)
            ):
                continue
            if b_name and b_name not in init_map:
                continue

            w_arr = init_map[w_name]
            scale = init_map[scale_n].astype(np.float64)
            beta = init_map[beta_n].astype(np.float64)
            mean = init_map[mean_n].astype(np.float64)
            var = init_map[var_n].astype(np.float64)
            if w_arr.ndim < 3 or scale.shape != (w_arr.shape[0],):
                continue

            eps = next(
                (float(a.f) for a in bn.attribute if a.name == "epsilon"), 1e-5
            )
            factor = scale / np.sqrt(var + eps)
            w_dtype = w_arr.dtype
            w_folded = (
                w_arr.astype(np.float64)
                * factor.reshape((-1,) + (1,) * (w_arr.ndim - 1))
            ).astype(w_dtype)

            b_arr = (
                init_map[b_name].astype(np.float64)
                if b_name
                else np.zeros(w_arr.shape[0], dtype=np.float64)
            )
            b_folded = ((b_arr - mean) * factor + beta).astype(w_dtype)

            base_tag = (bn.name or bn.output[0]).replace("/", "_")
            new_w_name = f"{base_tag}_folded_w"
            new_b_name = f"{base_tag}_folded_b"
            if new_w_name not in init_map:
                init_map[new_w_name] = w_folded
                graph.initializer.append(numpy_helper.from_array(w_folded, name=new_w_name))
            if new_b_name not in init_map:
                init_map[new_b_name] = b_folded
                graph.initializer.append(numpy_helper.from_array(b_folded, name=new_b_name))

            if len(conv.input) >= 3:
                conv.input[1] = new_w_name
                conv.input[2] = new_b_name
            else:
                conv.input[1] = new_w_name
                conv.input.append(new_b_name)
            conv.output[0] = bn.output[0]
            nodes_to_drop.add(id(bn))
            modified = True

        if not modified:
            return model

        kept = [n for n in graph.node if id(n) not in nodes_to_drop]
        del graph.node[:]
        graph.node.extend(kept)
        log.info("Conv+BN Inference Folding: Folded %d BatchNormalization nodes", len(nodes_to_drop))
        from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
            ShapeCanonicalizer,
        )

        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # GroupNorm Fusion -> Core ONNX GroupNormalization
    # -------------------------------------------------------------------------
    def apply_groupnorm_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse 9-node GroupNorm pattern into Core ONNX ``GroupNormalization``."""
        graph = model.graph
        node_by_output, consumer_map, inits_dict, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_remove: set[int] = set()
        new_gn_nodes: list[onnx.NodeProto] = []
        gn_count = 0

        def _ensure_1d(param_name: str) -> str:
            if param_name not in inits_dict:
                return param_name
            arr = inits_dict[param_name]
            if arr.ndim == 1:
                return param_name
            name_1d = f"{param_name}_1d"
            if name_1d not in inits_dict:
                flat = arr.flatten()
                inits_dict[name_1d] = flat
                graph.initializer.append(numpy_helper.from_array(flat, name=name_1d))
            return name_1d

        for inn in graph.node:
            if inn.op_type != "InstanceNormalization":
                continue
            reshape_expand = node_by_output.get(inn.input[0])
            if not (reshape_expand and reshape_expand.op_type == "Reshape"):
                continue
            in_cons = consumer_map.get(inn.output[0], [])
            if len(in_cons) != 1 or in_cons[0].op_type != "Reshape":
                continue
            reshape_restore = in_cons[0]
            r_cons = consumer_map.get(reshape_restore.output[0], [])
            if len(r_cons) != 1 or r_cons[0].op_type != "Mul":
                continue
            mul_node = r_cons[0]
            m_cons = consumer_map.get(mul_node.output[0], [])
            if len(m_cons) != 1 or m_cons[0].op_type != "Add":
                continue
            add_node = m_cons[0]

            x_3d = reshape_expand.input[0]
            final_out = add_node.output[0]
            scale_name = next(i for i in mul_node.input if i != reshape_restore.output[0])
            bias_name = next(i for i in add_node.input if i != mul_node.output[0])

            scale_1d_name = _ensure_1d(scale_name)
            bias_1d_name = _ensure_1d(bias_name)

            num_groups = 1
            shape_inp_name = reshape_expand.input[1]
            if shape_inp_name in inits_dict:
                sh_arr = inits_dict[shape_inp_name]
                if len(sh_arr) >= 2 and sh_arr[1] > 0:
                    num_groups = int(sh_arr[1])

            eps_val = next((float(a.f) for a in inn.attribute if a.name == "epsilon" and a.f > 0), 1e-5)

            new_gn_nodes.append(
                helper.make_node(
                    "GroupNormalization",
                    inputs=[x_3d, scale_1d_name, bias_1d_name],
                    outputs=[final_out],
                    name=f"groupnorm_{gn_count}",
                    num_groups=num_groups,
                    epsilon=eps_val,
                    doc_string="Standard ONNX GroupNormalization op",
                )
            )
            gn_count += 1

            for n in (reshape_expand, inn, reshape_restore, mul_node, add_node):
                nodes_to_remove.add(id(n))

            shape_in = reshape_restore.input[1]
            if shape_in in node_by_output and node_by_output[shape_in].op_type == "Shape":
                nodes_to_remove.add(id(node_by_output[shape_in]))
            SubgraphRewriter.drop_isolated_constants(
                list(inn.input[1:]) + [reshape_expand.input[1]],
                node_by_output,
                consumer_map,
                nodes_to_remove,
            )

        if not new_gn_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_remove, new_gn_nodes)
        log.info("GroupNorm Fusion: Fused %d instances into Core ONNX GroupNormalization", gn_count)
        return model

    # -------------------------------------------------------------------------
    # RMSNorm Fusion -> Core ONNX RMSNormalization
    # -------------------------------------------------------------------------
    def apply_rmsnorm_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse RMSNorm expansions (ReduceL2 or MeanSq) into Core ONNX ``RMSNormalization``."""
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        init_scalars = SubgraphRewriter.extract_scalar_constants(graph)

        def _extract_eps(node: onnx.NodeProto, default: float) -> float:
            if node.op_type == "Clip":
                for attr in node.attribute:
                    if attr.name == "min":
                        return float(attr.f)
                if len(node.input) >= 2 and node.input[1] in init_scalars:
                    return init_scalars[node.input[1]]
            elif node.op_type == "Add":
                for inp in node.input:
                    if inp in init_scalars:
                        return init_scalars[inp]
            return default

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        rms_count = 0

        # Pattern 1: ReduceL2 formulation
        for n in graph.node:
            if n.op_type != "ReduceL2" or id(n) in nodes_to_drop:
                continue
            x = n.input[0]
            clip = next((c for c in consumer_map.get(n.output[0], []) if c.op_type == "Clip"), None)
            if not clip:
                continue
            expand = next((c for c in consumer_map.get(clip.output[0], []) if c.op_type == "Expand"), None)
            div_input = expand.output[0] if expand is not None else clip.output[0]
            div = next((c for c in consumer_map.get(div_input, []) if c.op_type == "Div"), None)
            if not div:
                continue
            mul1 = next((c for c in consumer_map.get(div.output[0], []) if c.op_type == "Mul"), None)
            if not mul1:
                continue
            mul2 = next((c for c in consumer_map.get(mul1.output[0], []) if c.op_type == "Mul"), None)
            if not mul2:
                continue

            eps_val = _extract_eps(clip, 1e-12)
            gamma = mul2.input[1] if mul2.input[0] == mul1.output[0] else mul2.input[0]
            for dropped in (n, clip, div, mul1, mul2):
                nodes_to_drop.add(id(dropped))
            if expand is not None:
                nodes_to_drop.add(id(expand))
                if len(expand.input) > 1 and expand.input[1] in node_by_output:
                    sh_node = node_by_output[expand.input[1]]
                    if sh_node.op_type == "Shape" and len(consumer_map.get(sh_node.output[0], [])) == 1:
                        nodes_to_drop.add(id(sh_node))

            node_label = n.name or f"reducel2_{rms_count}"
            new_nodes.append(
                helper.make_node(
                    "RMSNormalization",
                    inputs=[x, gamma],
                    outputs=[mul2.output[0]],
                    name=f"{node_label}_fused_rmsnorm",
                    axis=-1,
                    epsilon=eps_val,
                    doc_string="Standard ONNX RMSNormalization op",
                )
            )
            rms_count += 1

        # Pattern 2: Pow(2) -> ReduceMean -> Add(eps) -> Sqrt -> Div(x, ...) -> Mul(..., gamma)
        for pow_node in graph.node:
            if pow_node.op_type != "Pow" or id(pow_node) in nodes_to_drop:
                continue
            x = pow_node.input[0]
            if x in node_by_output and node_by_output[x].op_type == "Sub":
                sub_node = node_by_output[x]
                if any(
                    inp in node_by_output and node_by_output[inp].op_type == "ReduceMean"
                    for inp in sub_node.input
                ):
                    continue

            rm_node = next((c for c in consumer_map.get(pow_node.output[0], []) if c.op_type == "ReduceMean"), None)
            if not rm_node:
                continue
            add_node = next((c for c in consumer_map.get(rm_node.output[0], []) if c.op_type == "Add"), None)
            if not add_node:
                continue
            sqrt_node = next((c for c in consumer_map.get(add_node.output[0], []) if c.op_type == "Sqrt"), None)
            if not sqrt_node:
                continue

            div_node = next(
                (
                    c
                    for c in consumer_map.get(sqrt_node.output[0], [])
                    if c.op_type == "Div" and c.input[0] == x
                ),
                None,
            )
            if div_node:
                mul_node = next((c for c in consumer_map.get(div_node.output[0], []) if c.op_type == "Mul"), None)
                if not mul_node:
                    continue
                gamma = mul_node.input[1] if mul_node.input[0] == div_node.output[0] else mul_node.input[0]
                nodes_to_drop.update(id(d) for d in (pow_node, rm_node, add_node, sqrt_node, div_node, mul_node))
            else:
                recip_node = next(
                    (c for c in consumer_map.get(sqrt_node.output[0], []) if c.op_type == "Reciprocal"),
                    None,
                )
                if not recip_node:
                    continue
                mul1_node = next(
                    (c for c in consumer_map.get(recip_node.output[0], []) if c.op_type == "Mul" and x in c.input),
                    None,
                )
                if not mul1_node:
                    continue
                mul_node = next((c for c in consumer_map.get(mul1_node.output[0], []) if c.op_type == "Mul"), None)
                if not mul_node:
                    continue
                gamma = mul_node.input[1] if mul_node.input[0] == mul1_node.output[0] else mul_node.input[0]
                nodes_to_drop.update(
                    id(d) for d in (pow_node, rm_node, add_node, sqrt_node, recip_node, mul1_node, mul_node)
                )

            eps_val = _extract_eps(add_node, 1e-5)
            new_nodes.append(
                helper.make_node(
                    "RMSNormalization",
                    inputs=[x, gamma],
                    outputs=[mul_node.output[0]],
                    name=f"rmsnorm_meansq_{rms_count}",
                    axis=-1,
                    epsilon=eps_val,
                )
            )
            rms_count += 1

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("RMSNorm Fusion: Fused %d instances into Core ONNX RMSNormalization", rms_count)
        return model

    # -------------------------------------------------------------------------
    # LayerNorm Mean/Var Fusion -> Core ONNX LayerNormalization
    # -------------------------------------------------------------------------
    def apply_layernorm_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ReduceMean -> Sub -> Pow(2) -> ReduceMean -> Sqrt -> Div -> Mul -> Add into ``LayerNormalization``."""
        graph = model.graph
        node_by_output, consumer_map, init_map, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        scalars = SubgraphRewriter.extract_scalar_constants(graph)
        nodes_to_remove: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for rm_mean in graph.node:
            if rm_mean.op_type != "ReduceMean":
                continue
            x = rm_mean.input[0]
            mean_out = rm_mean.output[0]

            sub_candidates = [
                c for c in consumer_map.get(mean_out, []) if c.op_type == "Sub" and c.input[0] == x
            ]
            if not sub_candidates:
                continue

            sub_for_var = None
            pow_node = None
            for sc in sub_candidates:
                pow_cands = [
                    c
                    for c in consumer_map.get(sc.output[0], [])
                    if c.op_type == "Pow"
                    or (c.op_type == "Mul" and len(c.input) == 2 and c.input[0] == sc.output[0] and c.input[1] == sc.output[0])
                ]
                if pow_cands:
                    sub_for_var, pow_node = sc, pow_cands[0]
                    break

            if not sub_for_var or not pow_node:
                continue

            rm_var_node = next((c for c in consumer_map.get(pow_node.output[0], []) if c.op_type == "ReduceMean"), None)
            if not rm_var_node:
                continue
            add_node = next((c for c in consumer_map.get(rm_var_node.output[0], []) if c.op_type == "Add"), None)
            if not add_node:
                continue
            sqrt_node = next((c for c in consumer_map.get(add_node.output[0], []) if c.op_type == "Sqrt"), None)
            if not sqrt_node:
                continue

            intermediate_nodes: list[onnx.NodeProto] = []
            norm_out_node: onnx.NodeProto | None = None
            sub_for_num: onnx.NodeProto | None = None

            div_node = next(
                (
                    c
                    for c in consumer_map.get(sqrt_node.output[0], [])
                    if c.op_type == "Div" and any(c.input[0] == sc.output[0] for sc in sub_candidates)
                ),
                None,
            )
            if div_node:
                sub_for_num = next(sc for sc in sub_candidates if sc.output[0] == div_node.input[0])
                norm_out_node = div_node
                intermediate_nodes.append(div_node)
            else:
                recip_node = next(
                    (c for c in consumer_map.get(sqrt_node.output[0], []) if c.op_type == "Reciprocal"),
                    None,
                )
                if recip_node:
                    mul_norm_node = next(
                        (
                            c
                            for c in consumer_map.get(recip_node.output[0], [])
                            if c.op_type == "Mul" and any(sc.output[0] in c.input for sc in sub_candidates)
                        ),
                        None,
                    )
                    if mul_norm_node:
                        sub_for_num = next(sc for sc in sub_candidates if sc.output[0] in mul_norm_node.input)
                        norm_out_node = mul_norm_node
                        intermediate_nodes.extend([recip_node, mul_norm_node])

            if not norm_out_node or not sub_for_num:
                continue

            curr_out = norm_out_node.output[0]
            res_cands = [c for c in consumer_map.get(curr_out, []) if c.op_type == "Reshape"]
            reshape_node: onnx.NodeProto | None = None
            if res_cands and len(consumer_map.get(curr_out, [])) == 1:
                reshape_node = res_cands[0]
                curr_out = reshape_node.output[0]

            mul_node = next((c for c in consumer_map.get(curr_out, []) if c.op_type == "Mul"), None)
            add_bias_node = None
            if mul_node:
                scale = mul_node.input[1] if mul_node.input[0] == curr_out else mul_node.input[0]
                add_bias_node = next(
                    (c for c in consumer_map.get(mul_node.output[0], []) if c.op_type == "Add"),
                    None,
                )
                if add_bias_node:
                    bias = add_bias_node.input[1] if add_bias_node.input[0] == mul_node.output[0] else add_bias_node.input[0]
                    final_out = add_bias_node.output[0]
                else:
                    bias, final_out = None, mul_node.output[0]
            else:
                scale, bias, final_out = None, None, curr_out

            eps_name = add_node.input[1] if add_node.input[0] == rm_var_node.output[0] else add_node.input[0]
            eps_val = scalars.get(eps_name, 1e-5)

            to_drop = [rm_mean, sub_for_var, sub_for_num, pow_node, rm_var_node, add_node, sqrt_node] + intermediate_nodes
            for opt_n in (reshape_node, mul_node, add_bias_node):
                if opt_n is not None:
                    to_drop.append(opt_n)

            to_drop_ids = {id(n) for n in to_drop}
            exit_node = add_bias_node or mul_node or reshape_node or norm_out_node
            for n in to_drop:
                if n is exit_node:
                    nodes_to_remove.add(id(n))
                    continue
                has_external = any(
                    out in graph_outputs or any(id(c) not in to_drop_ids for c in consumer_map.get(out, []))
                    for out in n.output
                )
                if not has_external:
                    nodes_to_remove.add(id(n))

            ln_inputs = [x, scale, bias] if (scale is not None and bias is not None) else ([x, scale] if scale is not None else [x])

            if reshape_node is not None:
                ln_out = f"layernorm_out_{count}"
                new_nodes.append(
                    helper.make_node(
                        "LayerNormalization",
                        inputs=ln_inputs,
                        outputs=[ln_out],
                        name=f"layernorm_{count}",
                        axis=-1,
                        epsilon=eps_val,
                    )
                )
                nodes_to_remove.add(id(reshape_node))
                new_nodes.append(
                    helper.make_node(
                        "Reshape",
                        inputs=[ln_out, reshape_node.input[1]],
                        outputs=[final_out],
                        name=f"layernorm_reshape_{count}",
                    )
                )
            else:
                new_nodes.append(
                    helper.make_node(
                        "LayerNormalization",
                        inputs=ln_inputs,
                        outputs=[final_out],
                        name=f"layernorm_{count}",
                        axis=-1,
                        epsilon=eps_val,
                    )
                )
            count += 1

        if not new_nodes:
            return model

        return SubgraphRewriter.replace_nodes_topologically(model, nodes_to_remove, new_nodes)

    # -------------------------------------------------------------------------
    # SkipNorms (Add + Norm) Fusion -> com.microsoft::Skip*
    # -------------------------------------------------------------------------
    def apply_skip_norm_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Add(x, residual) -> RMSNorm/LayerNorm`` into Microsoft ORT SkipNorm ops.

        Handles multi-consumer residual ``Add`` nodes cleanly using optional output[3]
        (``input_skip_bias_sum``) when both Add inputs represent equal-rank activations.
        """
        from neuron_toolkit.compiler.rewriter import get_analysis_context

        graph = model.graph
        analysis = get_analysis_context(model, run_shape_inference=False)
        node_by_output = analysis.node_by_output
        consumer_map = analysis.consumer_map
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs
        tensor_shapes = analysis.tensor_shapes
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        claimed_adds: set[int] = set()
        count = 0

        def _is_valid_skip_pair(a: str, b: str) -> bool:
            if not a or not b:
                return False
            for inp in (a, b):
                if inp in init_arrays and init_arrays[inp].ndim <= 1:
                    return False
                sh = tensor_shapes.get(inp)
                if sh is not None and len(sh) <= 1:
                    return False
            sh_a = tensor_shapes.get(a)
            sh_b = tensor_shapes.get(b)
            if sh_a and sh_b:
                if len(sh_a) != len(sh_b):
                    return False
                for da, db in zip(sh_a, sh_b):
                    if isinstance(da, int) and isinstance(db, int) and da > 0 and db > 0 and da != db:
                        return False
            # Guard against unfused Linear bias Add(MatMul(...), bias) -> Norm
            pa = node_by_output.get(a)
            pb = node_by_output.get(b)
            if ((pa and pa.op_type == "MatMul") or (pb and pb.op_type == "MatMul")) and not (
                sh_a and sh_b and len(sh_a) >= 2 and sh_a == sh_b
            ):
                return False
            return True

        for n in graph.node:
            if n.op_type not in ("RMSNorm", "RMSNormalization", "LayerNorm", "LayerNormalization"):
                continue
            axis = next((int(a.i) for a in n.attribute if a.name == "axis"), -1)
            if axis != -1:
                continue
            x_in = n.input[0] if n.input else ""
            add_node = node_by_output.get(x_in)
            if (
                not add_node
                or add_node.op_type != "Add"
                or id(add_node) in claimed_adds
                or len(add_node.input) < 2
                or not _is_valid_skip_pair(add_node.input[0], add_node.input[1])
            ):
                continue

            eps = next((float(a.f) for a in n.attribute if a.name == "epsilon" and a.f > 0), 1e-5)
            add_out = add_node.output[0]
            other_consumers = [c for c in consumer_map.get(add_out, []) if id(c) != id(n)]
            need_skip_sum = bool(other_consumers) or (add_out in graph_outputs)

            if n.op_type in ("RMSNorm", "RMSNormalization"):
                gamma = n.input[1] if len(n.input) > 1 else ""
                if not gamma:
                    continue
                outputs = [n.output[0], "", "", add_out] if need_skip_sum else [n.output[0]]
                claimed_adds.add(id(add_node))
                nodes_to_drop.update({id(add_node), id(n)})
                new_nodes.append(
                    helper.make_node(
                        "SkipSimplifiedLayerNormalization",
                        inputs=[add_node.input[0], add_node.input[1], gamma],
                        outputs=outputs,
                        name=f"skip_rmsnorm_{count}",
                        domain="com.microsoft",
                        epsilon=eps,
                    )
                )
                count += 1
            else:
                scale = n.input[1] if len(n.input) > 1 else ""
                if not scale:
                    continue
                bias = n.input[2] if len(n.input) > 2 else ""
                outputs = [n.output[0], "", "", add_out] if need_skip_sum else [n.output[0]]
                claimed_adds.add(id(add_node))
                nodes_to_drop.update({id(add_node), id(n)})
                skip_inputs = [add_node.input[0], add_node.input[1], scale]
                if bias:
                    skip_inputs.append(bias)
                new_nodes.append(
                    helper.make_node(
                        "SkipLayerNormalization",
                        inputs=skip_inputs,
                        outputs=outputs,
                        name=f"skip_layernorm_{count}",
                        domain="com.microsoft",
                        epsilon=eps,
                    )
                )
                count += 1

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        ensure_model_latest_opset(model)
        return model
