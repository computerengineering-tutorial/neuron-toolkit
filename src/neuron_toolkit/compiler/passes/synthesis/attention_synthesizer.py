"""Attention & RoPE Macro-Block Synthesizer Pass.

Synthesizes attention mechanisms using Core ONNX ``Attention`` (opset 25+) where
applicable and PyTorch-exported ``neuron.functions`` ``FunctionProto``s for all
specialized primitives (zero ``custom.pytorch`` boilerplate):
- ``RotaryEmbedding`` (RoPE)
- ``LogitsSoftCap`` (Gemma-2 soft-capping)
- ``MultiHeadLatentAttention_KVProjection`` (DeepSeek MLA)
- ``GatedUnit``
- ``SoftmaxMatMul``
- ``Attention`` (Core ONNX 4D) / ``ScaledDotProductAttention``
- ``SplitQKV`` & ``MergeHeads``
- ``GatedAttention``
"""

from __future__ import annotations

import collections
import logging
import math
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    build_monomorphized_op_type,
    compute_subgraph_fingerprint,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.base import CompilerContext, Pass, ensure_model_latest_opset
from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import ShapeCanonicalizer
from neuron_toolkit.compiler.rewriter import (
    SubgraphRewriter,
    canonicalize_subgraph_nodes,
    get_analysis_context,
)

log = logging.getLogger("neuron_toolkit.compiler.attention_synthesizer")


class AttentionSynthesizer(Pass):
    """Synthesizes attention and rotary position embedding blocks."""

    @property
    def name(self) -> str:
        return "attention_synthesizer"

    @property
    def category(self) -> str:
        return "synthesis"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)
        if context.should_run("rope"):
            model = self.apply_rope_fusion(model, mode=context.mode)
        if context.should_run("gemma2_softcap") or context.should_run("softcap"):
            model = self.apply_gemma2_softcapping_fusion(model, mode=context.mode)
        if context.should_run("deepseek_mla") or context.should_run("mla"):
            model = self.apply_deepseek_mla_fusion(model, mode=context.mode)
        if context.should_run("gated_unit"):
            model = self.apply_gated_unit_fusion(model, mode=context.mode)
        if context.should_run("softmax_matmul"):
            model = self.apply_softmax_matmul_fusion(model, mode=context.mode)
        if context.should_run("sdpa") or context.should_run("attention"):
            model = self.apply_scaled_dot_product_attention_fusion(model, mode=context.mode)
        if context.should_run("merge_heads"):
            model = self.apply_merge_heads_fusion(model, mode=context.mode)
        if context.should_run("split_qkv"):
            model = self.apply_split_qkv_fusion(model, mode=context.mode)
        if context.should_run("gated_attention") or context.should_run("attention"):
            model = self.apply_gated_attention_fusion(model, mode=context.mode)
        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    # -------------------------------------------------------------------------
    # RoPE Fusion
    # -------------------------------------------------------------------------
    def apply_rope_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse 12-node Rotary Position Embedding expansions into ``neuron.functions::RotaryEmbedding``."""
        graph = model.graph
        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_remove: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        rope_count = 0

        for n in graph.node:
            if n.op_type != "Add" or len(n.input) != 2:
                continue
            in0, in1 = node_by_output.get(n.input[0]), node_by_output.get(n.input[1])
            if not (in0 and in1 and in0.op_type == "Mul" and in1.op_type == "Mul"):
                continue

            m_cos, m_sin = None, None
            for mul_node in (in0, in1):
                for inp in mul_node.input:
                    p = node_by_output.get(inp)
                    if p and p.op_type == "Cos":
                        m_cos = (mul_node, inp)
                    elif p and p.op_type == "Sin":
                        m_sin = (mul_node, inp)

            if m_cos and m_sin:
                mul_c, cos_tensor = m_cos
                mul_s, sin_tensor = m_sin
                x_slice = mul_c.input[0] if mul_c.input[1] == cos_tensor else mul_c.input[1]
                rot_tensor = mul_s.input[0] if mul_s.input[1] == sin_tensor else mul_s.input[1]

                subgraph_nodes = {id(n), id(mul_c), id(mul_s)}
                curr = node_by_output.get(rot_tensor)
                is_interleaved = bool(curr and curr.op_type == "Reshape")
                if curr and curr.op_type == "Reshape":
                    subgraph_nodes.add(id(curr))
                    concat_n = node_by_output.get(curr.input[0])
                    if concat_n and concat_n.op_type == "Concat":
                        subgraph_nodes.add(id(concat_n))
                        for u_inp in concat_n.input:
                            u_n = node_by_output.get(u_inp)
                            if u_n and u_n.op_type == "Unsqueeze":
                                subgraph_nodes.add(id(u_n))
                                p_n = node_by_output.get(u_n.input[0])
                                if p_n:
                                    subgraph_nodes.add(id(p_n))
                                    if p_n.op_type == "Neg":
                                        sq = node_by_output.get(p_n.input[0])
                                        if sq and sq.op_type == "Squeeze":
                                            subgraph_nodes.add(id(sq))
                                            sp = node_by_output.get(sq.input[0])
                                            if sp and sp.op_type == "Split":
                                                subgraph_nodes.add(id(sp))
                                    elif p_n.op_type == "Squeeze":
                                        sp = node_by_output.get(p_n.input[0])
                                        if sp and sp.op_type == "Split":
                                            subgraph_nodes.add(id(sp))

                nodes_to_remove.update(subgraph_nodes)
                cos_n, sin_n = node_by_output.get(cos_tensor), node_by_output.get(sin_tensor)
                if cos_n and sin_n and cos_n.op_type == "Cos" and sin_n.op_type == "Sin" and cos_n.input == sin_n.input:
                    theta_tensor = cos_n.input[0]
                    theta_prod = node_by_output.get(theta_tensor)
                    base_theta = (
                        None
                        if (theta_prod and theta_prod.op_type == "Slice")
                        else self._find_base_frequency_tensor(theta_tensor, node_by_output)
                    )
                    if base_theta is not None:
                        rope_inputs = [x_slice, base_theta]
                        nodes_to_remove.update({id(cos_n), id(sin_n)})
                    else:
                        rope_inputs = [x_slice, cos_tensor, sin_tensor]
                else:
                    rope_inputs = [x_slice, cos_tensor, sin_tensor]

                rope_attrs = {"interleaved": 1} if is_interleaved else {}
                new_nodes.append(
                    helper.make_node(
                        "RotaryEmbedding",
                        inputs=rope_inputs,
                        outputs=[n.output[0]],
                        name=f"{n.name}_fused_rope",
                        domain=FUNCTION_DOMAIN,
                        **rope_attrs,
                    )
                )
                rope_count += 1
            else:
                rot_n, mul_rx, mul_x, sin_t, cos_t = None, None, None, None, None
                for m_cand, m_other in ((in0, in1), (in1, in0)):
                    for inp in m_cand.input:
                        cand_rot = node_by_output.get(inp)
                        if cand_rot and cand_rot.op_type == "Concat" and len(cand_rot.input) == 2:
                            p_neg = node_by_output.get(cand_rot.input[0])
                            if p_neg and p_neg.op_type == "Neg":
                                rot_n, mul_rx, mul_x = cand_rot, m_cand, m_other
                                sin_t = m_cand.input[1] if m_cand.input[0] == inp else m_cand.input[0]
                                break
                    if rot_n:
                        break

                if rot_n and mul_x and mul_rx:
                    neg_n = node_by_output.get(rot_n.input[0])
                    x2_cand = node_by_output.get(neg_n.input[0]) if neg_n else None
                    x1_cand = node_by_output.get(rot_n.input[1])
                    x_orig = None
                    if x2_cand and x1_cand and x2_cand.input and x1_cand.input and x2_cand.input[0] == x1_cand.input[0]:
                        x_orig = x2_cand.input[0]
                    if not x_orig and x2_cand and x2_cand.op_type == "Split":
                        x_orig = x2_cand.input[0]

                    cos_t = (
                        mul_x.input[1]
                        if (x_orig and mul_x.input[0] == x_orig)
                        else (mul_x.input[0] if (x_orig and mul_x.input[1] == x_orig) else mul_x.input[1])
                    )
                    x_in = x_orig or (mul_x.input[0] if mul_x.input[1] == cos_t else mul_x.input[1])
                    nodes_to_remove.update({id(n), id(mul_rx), id(mul_x), id(rot_n)})
                    for opt in (neg_n, x1_cand, x2_cand):
                        if opt:
                            nodes_to_remove.add(id(opt))

                    new_nodes.append(
                        helper.make_node(
                            "RotaryEmbedding",
                            inputs=[x_in, cos_t, sin_t],
                            outputs=[n.output[0]],
                            name=f"{n.name}_fused_rope",
                            domain=FUNCTION_DOMAIN,
                            interleaved=0,
                        )
                    )
                    rope_count += 1

        if not new_nodes:
            return model

        ensure_model_latest_opset(model)
        analysis = get_analysis_context(model, run_shape_inference=True)

        rewrites: dict[str, str] = {}
        for r_node in new_nodes:
            r_out = r_node.output[0]
            concats = [c for c in graph.node if c.op_type == "Concat" and len(c.input) == 2 and c.input[0] == r_out]
            if concats:
                concat = concats[0]
                p = node_by_output.get(r_node.input[0])
                p2 = node_by_output.get(concat.input[1])
                p_in_sh = analysis.tensor_shapes.get(p.input[0], []) if p and p.input else []
                cos_in_sh = analysis.tensor_shapes.get(r_node.input[1], []) if len(r_node.input) >= 2 else []

                # Determine rot_dim either from Slice bounds (starts=0, ends=rot_dim) or dynamic matching Unsqueeze(Gather(Shape(cos)))
                rot_dim_slice: int | None = None
                dyn_partial_match = False
                if (
                    p is not None
                    and p.op_type == "Slice"
                    and len(p.input) >= 3
                    and p2 is not None
                    and p2.op_type == "Slice"
                    and len(p2.input) >= 3
                    and p2.input[0] == p.input[0]
                ):
                    st1 = analysis.init_arrays.get(p.input[1])
                    en1 = analysis.init_arrays.get(p.input[2])
                    st2 = analysis.init_arrays.get(p2.input[1])
                    en2 = analysis.init_arrays.get(p2.input[2])
                    if (
                        st1 is not None
                        and st1.size == 1
                        and int(st1.item()) == 0
                        and en2 is not None
                        and en2.size == 1
                        and int(en2.item()) >= 2147483647
                    ):
                        if (
                            en1 is not None
                            and st2 is not None
                            and en1.size == 1
                            and st2.size == 1
                            and int(en1.item()) == int(st2.item())
                            and int(en1.item()) > 0
                        ):
                            rot_dim_slice = int(en1.item())
                        elif p.input[2] == p2.input[1]:
                            dyn_partial_match = True
                        else:
                            # Check if p.ends and p2.starts trace to Unsqueeze of identical tensor (e.g. Gather(Shape(cos), -1))
                            u1 = node_by_output.get(p.input[2])
                            u2 = node_by_output.get(p2.input[1])
                            if (
                                u1 is not None
                                and u2 is not None
                                and u1.op_type == "Unsqueeze"
                                and u2.op_type == "Unsqueeze"
                                and u1.input
                                and u2.input
                                and u1.input[0] == u2.input[0]
                            ):
                                dyn_partial_match = True

                can_unwrap_partial = (
                    p is not None
                    and p.op_type == "Slice"
                    and (
                        rot_dim_slice is not None
                        or dyn_partial_match
                        or (
                            bool(p_in_sh)
                            and bool(cos_in_sh)
                            and isinstance(p_in_sh[-1], int)
                            and isinstance(cos_in_sh[-1], int)
                            and 0 < cos_in_sh[-1] <= p_in_sh[-1]
                        )
                    )
                )
                if can_unwrap_partial and p is not None:
                    eff_rot = rot_dim_slice if rot_dim_slice is not None else (
                        int(cos_in_sh[-1]) if (cos_in_sh and isinstance(cos_in_sh[-1], int) and cos_in_sh[-1] > 0) else -1
                    )
                    r_node.input[0] = p.input[0]
                    if eff_rot > 0 and not any(a.name == "rotary_embedding_dim" for a in r_node.attribute):
                        r_node.attribute.append(helper.make_attribute("rotary_embedding_dim", eff_rot))
                    elif eff_rot == -1 and not any(a.name == "partial_dynamic_rope" for a in r_node.attribute):
                        r_node.attribute.append(helper.make_attribute("partial_dynamic_rope", 1))
                    nodes_to_remove.add(id(p))
                    if p2 is not None and (rot_dim_slice is not None or dyn_partial_match):
                        nodes_to_remove.add(id(p2))
                    rewrites[concat.output[0]] = r_out
                    nodes_to_remove.add(id(concat))

        def _canon(name: str) -> str:
            while name in rewrites:
                name = rewrites[name]
            return name

        for n in graph.node:
            if id(n) not in nodes_to_remove:
                for idx, inp in enumerate(n.input):
                    n.input[idx] = _canon(inp)

        for rn in new_nodes:
            arity = len(rn.input)
            interleaved = next((int(a.i) for a in rn.attribute if a.name == "interleaved"), 0)
            x_sh = analysis.tensor_shapes.get(rn.input[0], [])
            cos_sh = analysis.tensor_shapes.get(rn.input[1], []) if arity >= 2 else []

            # Item 7: Adapt static repeated full/partial cos/sin caches -> Core ONNX RotaryEmbedding (opset 23+)
            if arity == 3 and len(x_sh) == 4 and isinstance(x_sh[-1], int) and x_sh[-1] > 0 and not interleaved:
                c_arr = analysis.init_arrays.get(rn.input[1])
                s_arr = analysis.init_arrays.get(rn.input[2])
                if c_arr is not None and s_arr is not None and c_arr.shape == s_arr.shape and c_arr.ndim >= 2:
                    rot_dim = int(c_arr.shape[-1])
                    if rot_dim >= 2 and rot_dim % 2 == 0 and rot_dim <= x_sh[-1]:
                        half = rot_dim // 2
                        if np.allclose(c_arr[..., :half], c_arr[..., half:], atol=1e-5) and np.allclose(
                            s_arr[..., :half], s_arr[..., half:], atol=1e-5
                        ):
                            c_half = np.ascontiguousarray(c_arr[..., :half])
                            s_half = np.ascontiguousarray(s_arr[..., :half])
                            if c_half.ndim == 4 and c_half.shape[1] == 1:
                                c_half = np.squeeze(c_half, axis=1)
                                s_half = np.squeeze(s_half, axis=1)
                            if c_half.ndim == 3 and (c_half.shape[0] == x_sh[0] or (c_half.shape[0] == 1 and x_sh[0] == 1)):
                                c_h_name = f"{rn.input[1]}_half_rope"
                                s_h_name = f"{rn.input[2]}_half_rope"
                                if c_h_name not in analysis.init_arrays:
                                    analysis.init_arrays[c_h_name] = c_half
                                    graph.initializer.append(numpy_helper.from_array(c_half, name=c_h_name))
                                if s_h_name not in analysis.init_arrays:
                                    analysis.init_arrays[s_h_name] = s_half
                                    graph.initializer.append(numpy_helper.from_array(s_half, name=s_h_name))
                                rn.input[1] = c_h_name
                                rn.input[2] = s_h_name
                                cos_sh = list(c_half.shape)
                                if rot_dim < x_sh[-1]:
                                    rn.attribute.append(helper.make_attribute("rotary_embedding_dim", rot_dim))

            # Use Core ONNX RotaryEmbedding (opset 23+) directly when 4D X & 3D half-dim cos/sin
            can_core_rope = (
                arity == 3
                and len(x_sh) == 4
                and len(cos_sh) == 3
                and isinstance(x_sh[-1], int)
                and isinstance(cos_sh[-1], int)
                and (cos_sh[-1] == x_sh[-1] // 2 or any(a.name == "rotary_embedding_dim" and a.i == cos_sh[-1] * 2 for a in rn.attribute))
                and (cos_sh[0] == x_sh[0] or (cos_sh[0] == 1 and x_sh[0] == 1))
            )
            if can_core_rope:
                rn.domain = ""
                continue

            if mode == "function_proto":
                def _build_rope_core_ops(x_var: str, cos_var: str, sin_var: str, out_var: str, x_rank_v: int, inter: int) -> list[onnx.NodeProto]:
                    nodes: list[onnx.NodeProto] = []
                    if inter:
                        sh_pairs_arr = numpy_helper.from_array(np.array([0] * (x_rank_v - 1) + [-1, 2], dtype=np.int64), name="sh_pairs")
                        sh_flat_arr = numpy_helper.from_array(np.array([0] * (x_rank_v - 1) + [-1], dtype=np.int64), name="sh_flat")
                        nodes.extend([
                            helper.make_node("Constant", [], ["sh_pairs"], value=sh_pairs_arr),
                            helper.make_node("Constant", [], ["sh_flat"], value=sh_flat_arr),
                            helper.make_node("Reshape", [x_var, "sh_pairs"], [f"{x_var}_xr"]),
                            helper.make_node("Split", [f"{x_var}_xr"], [f"{x_var}_xr0", f"{x_var}_xr1"], axis=-1, num_outputs=2),
                            helper.make_node("Neg", [f"{x_var}_xr1"], [f"{x_var}_nxr1"]),
                            helper.make_node("Concat", [f"{x_var}_nxr1", f"{x_var}_xr0"], [f"{x_var}_rotp"], axis=-1),
                            helper.make_node("Reshape", [f"{x_var}_rotp", "sh_flat"], [f"{x_var}_rot"]),
                        ])
                    else:
                        nodes.extend([
                            helper.make_node("Split", [x_var], [f"{x_var}_x0", f"{x_var}_x1"], axis=-1, num_outputs=2),
                            helper.make_node("Neg", [f"{x_var}_x1"], [f"{x_var}_nx1"]),
                            helper.make_node("Concat", [f"{x_var}_nx1", f"{x_var}_x0"], [f"{x_var}_rot"], axis=-1),
                        ])
                    nodes.extend([
                        helper.make_node("Mul", [x_var, cos_var], [f"{x_var}_cos"]),
                        helper.make_node("Mul", [f"{x_var}_rot", sin_var], [f"{x_var}_sin"]),
                        helper.make_node("Add", [f"{x_var}_cos", f"{x_var}_sin"], [out_var]),
                    ])
                    return nodes

                x_rank = len(x_sh) if x_sh else 4
                if arity == 3:
                    rot_dim: int | None = next(
                        (int(a.i) for a in rn.attribute if a.name == "rotary_embedding_dim" and a.i > 0),
                        None,
                    )
                    if (
                        rot_dim is None
                        and x_sh
                        and cos_sh
                        and isinstance(x_sh[-1], int)
                        and isinstance(cos_sh[-1], int)
                        and 0 < cos_sh[-1] < x_sh[-1]
                    ):
                        rot_dim = int(cos_sh[-1])
                    if rot_dim is not None and x_sh and isinstance(x_sh[-1], int) and rot_dim >= x_sh[-1]:
                        rot_dim = None

                    is_dyn_partial = any(a.name == "partial_dynamic_rope" and a.i == 1 for a in rn.attribute)
                    if rot_dim is None and is_dyn_partial:
                        c0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0")
                        cm1 = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="cm1")
                        cinf = numpy_helper.from_array(np.array([9223372036854775807], dtype=np.int64), name="cinf")
                        rope_body = [
                            helper.make_node("Constant", [], ["c0"], value=c0),
                            helper.make_node("Constant", [], ["cm1"], value=cm1),
                            helper.make_node("Constant", [], ["cinf"], value=cinf),
                            helper.make_node("Shape", ["cos"], ["c_sh"]),
                            helper.make_node("Gather", ["c_sh", "cm1"], ["crd"], axis=0),
                            helper.make_node("Slice", ["x", "c0", "crd", "cm1"], ["x_rot"]),
                            helper.make_node("Slice", ["x", "crd", "cinf", "cm1"], ["x_pass"]),
                        ]
                        rope_body.extend(_build_rope_core_ops("x_rot", "cos", "sin", "out_rot", max(2, x_rank), interleaved))
                        rope_body.append(helper.make_node("Concat", ["out_rot", "x_pass"], ["y"], axis=-1))
                    elif rot_dim is None:
                        rope_body = _build_rope_core_ops("x", "cos", "sin", "y", max(2, x_rank), interleaved)
                    else:
                        c0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0")
                        crd = numpy_helper.from_array(np.array([rot_dim], dtype=np.int64), name="crd")
                        cinf = numpy_helper.from_array(np.array([9223372036854775807], dtype=np.int64), name="cinf")
                        clast = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="clast")
                        rope_body = [
                            helper.make_node("Constant", [], ["c0"], value=c0),
                            helper.make_node("Constant", [], ["crd"], value=crd),
                            helper.make_node("Constant", [], ["cinf"], value=cinf),
                            helper.make_node("Constant", [], ["clast"], value=clast),
                            helper.make_node("Slice", ["x", "c0", "crd", "clast"], ["x_rot"]),
                            helper.make_node("Slice", ["x", "crd", "cinf", "clast"], ["x_pass"]),
                        ]
                        rope_body.extend(_build_rope_core_ops("x_rot", "cos", "sin", "out_rot", max(2, x_rank), interleaved))
                        rope_body.append(helper.make_node("Concat", ["out_rot", "x_pass"], ["y"], axis=-1))

                    fn = ensure_specialized_function_proto(
                        model=model,
                        domain=FUNCTION_DOMAIN,
                        fname="RotaryEmbedding",
                        formal_inputs=["x", "cos", "sin"],
                        formal_outputs=["y"],
                        body_nodes=rope_body,
                        doc_string=f"Canonical ONNX RotaryEmbedding (interleaved={interleaved}, rot_dim={rot_dim})",
                    )
                else:
                    rope_body = [
                        helper.make_node("Cos", ["theta"], ["cos"]),
                        helper.make_node("Sin", ["theta"], ["sin"]),
                    ]
                    rope_body.extend(_build_rope_core_ops("x", "cos", "sin", "y", max(2, x_rank), interleaved))
                    fn = ensure_specialized_function_proto(
                        model=model,
                        domain=FUNCTION_DOMAIN,
                        fname="RotaryEmbedding",
                        formal_inputs=["x", "theta"],
                        formal_outputs=["y"],
                        body_nodes=rope_body,
                        doc_string=f"Canonical ONNX RotaryEmbedding (theta, interleaved={interleaved})",
                    )
                rn.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_remove, new_nodes)
        log.info("RoPE Fusion: Fused %d RotaryEmbedding instances", rope_count)
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    def _find_base_frequency_tensor(
        self, tensor_name: str, node_by_output: dict[str, onnx.NodeProto]
    ) -> str | None:
        curr = tensor_name
        visited = set()
        while curr in node_by_output and curr not in visited:
            visited.add(curr)
            n = node_by_output[curr]
            if n.op_type == "ScatterND":
                return None
            if n.op_type in ("Slice", "Reshape", "Expand", "Unsqueeze", "Cast"):
                curr = n.input[0]
            elif n.op_type in ("Einsum", "Mul", "MatMul"):
                return curr
            else:
                break
        return curr

    # -------------------------------------------------------------------------
    # GatedUnit Fusion
    # -------------------------------------------------------------------------
    def apply_gated_unit_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Act(gate) * x`` into PyTorch-exported ``neuron.functions::GatedUnit``."""
        graph = model.graph
        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        gate_acts = ("Sigmoid", "SiLU", "Swish", "ScaledSiLU", "Gelu", "Tanh", "Relu")

        nodes_to_remove: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        gate_count = 0

        for n in graph.node:
            if n.op_type != "Mul" or len(n.input) != 2:
                continue
            sig_in = [
                inp for inp in n.input
                if inp in node_by_output and node_by_output[inp].op_type in gate_acts
            ]
            if not sig_in:
                continue
            sig_node = node_by_output[sig_in[0]]
            act_name = "SiLU" if sig_node.op_type in ("Swish", "ScaledSiLU") else sig_node.op_type
            other_inps = [inp for inp in n.input if inp != sig_node.output[0]]
            if not other_inps:
                continue
            other_inp = other_inps[0]
            gate_in = sig_node.input[0]
            if other_inp == gate_in:
                continue

            nodes_to_remove.add(id(n))
            if len(consumer_map.get(sig_node.output[0], [])) <= 1 and sig_node.output[0] not in graph_outputs:
                nodes_to_remove.add(id(sig_node))

            fp = compute_subgraph_fingerprint([sig_node, n])
            specialized_op = build_monomorphized_op_type("GatedUnit", act_name, fp)
            new_nodes.append(
                helper.make_node(
                    specialized_op,
                    inputs=[other_inp, gate_in],
                    outputs=[n.output[0]],
                    name=f"{n.name or f'gated_unit_{gate_count}'}_fused_gated",
                    domain=FUNCTION_DOMAIN,
                    activation=act_name.lower(),
                )
            )
            gate_count += 1

            if mode == "function_proto":
                act_l = act_name.lower()
                if act_l in ("silu", "swish", "scaledsilu"):
                    gu_body = [
                        helper.make_node("Sigmoid", ["gate"], ["sig"]),
                        helper.make_node("Mul", ["gate", "sig"], ["g"]),
                        helper.make_node("Mul", ["x", "g"], ["y"]),
                    ]
                elif act_l == "gelu":
                    gu_body = [
                        helper.make_node("Gelu", ["gate"], ["g"]),
                        helper.make_node("Mul", ["x", "g"], ["y"]),
                    ]
                elif act_l in ("relu", "tanh", "sigmoid"):
                    gu_body = [
                        helper.make_node(act_l.capitalize(), ["gate"], ["g"]),
                        helper.make_node("Mul", ["x", "g"], ["y"]),
                    ]
                else:
                    gu_body = [
                        helper.make_node("Sigmoid", ["gate"], ["g"]),
                        helper.make_node("Mul", ["x", "g"], ["y"]),
                    ]
                ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname=specialized_op,
                    formal_inputs=["x", "gate"],
                    formal_outputs=["y"],
                    body_nodes=gu_body,
                    doc_string=f"Canonical ONNX GatedUnit ({act_name}) [{fp}]",
                )

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_remove, new_nodes)
        log.info("GatedUnit Fusion: Fused %d GatedUnit instances", gate_count)
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # SoftmaxMatMul Fusion
    # -------------------------------------------------------------------------
    def apply_softmax_matmul_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Softmax -> MatMul`` into PyTorch-exported ``neuron.functions::SoftmaxMatMul``."""
        graph = model.graph
        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_remove: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        sm_count = 0

        for n in graph.node:
            if n.op_type != "MatMul" or len(n.input) != 2:
                continue
            curr_inp = n.input[0]
            intermediate_nodes: list[onnx.NodeProto] = []
            while curr_inp in node_by_output:
                cand = node_by_output[curr_inp]
                if cand.op_type in ("Dropout", "Identity", "Cast"):
                    intermediate_nodes.append(cand)
                    curr_inp = cand.input[0]
                else:
                    break
            in0 = node_by_output.get(curr_inp)
            if not (in0 and in0.op_type == "Softmax"):
                continue

            axis = next((int(a.i) for a in in0.attribute if a.name == "axis"), -1)
            nodes_to_remove.add(id(n))
            if len(consumer_map.get(in0.output[0], [])) <= 1 and in0.output[0] not in graph_outputs:
                nodes_to_remove.add(id(in0))
            for inode in intermediate_nodes:
                if len(consumer_map.get(inode.output[0], [])) <= 1 and inode.output[0] not in graph_outputs:
                    nodes_to_remove.add(id(inode))

            new_nodes.append(
                helper.make_node(
                    "SoftmaxMatMul",
                    inputs=[in0.input[0], n.input[1]],
                    outputs=[n.output[0]],
                    name=f"{n.name or f'sm_matmul_{sm_count}'}_fused_sm_matmul",
                    domain=FUNCTION_DOMAIN,
                    axis=axis,
                )
            )
            sm_count += 1

        if not new_nodes:
            return model

        if mode == "function_proto":
            for sn in new_nodes:
                ax = next((int(a.i) for a in sn.attribute if a.name == "axis"), -1)
                sm_body = [
                    helper.make_node("Softmax", ["scores"], ["probs"], axis=ax),
                    helper.make_node("MatMul", ["probs", "v"], ["y"]),
                ]
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="SoftmaxMatMul",
                    formal_inputs=["scores", "v"],
                    formal_outputs=["y"],
                    body_nodes=sm_body,
                    doc_string=f"Canonical ONNX SoftmaxMatMul (axis={ax})",
                )
                sn.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_remove, new_nodes)
        log.info("SoftmaxMatMul Fusion: Fused %d instances", sm_count)
        return model

    @staticmethod
    def _handle_k_transpose(
        tr_node: onnx.NodeProto,
        k_raw_input: str,
        nodes_to_drop: set[int],
        consumer_map: dict[str, list[onnx.NodeProto]] | None = None,
        extra_nodes: list[onnx.NodeProto] | None = None,
    ) -> str:
        """Handle transposition on K input, retaining head-permutation if not identity."""
        perm_attrs = [a for a in tr_node.attribute if a.name == "perm"]
        if perm_attrs and len(perm_attrs[0].ints) >= 2:
            p = list(perm_attrs[0].ints)
            new_perm = p[:-2] + [p[-1], p[-2]]
            is_shared = consumer_map is not None and len(consumer_map.get(tr_node.output[0], [])) > 1
            if new_perm == list(range(len(p))):
                if not is_shared:
                    nodes_to_drop.add(id(tr_node))
                return k_raw_input
            if is_shared:
                if extra_nodes is not None:
                    new_out = f"{tr_node.output[0]}_k_perm"
                    extra_nodes.append(
                        helper.make_node(
                            "Transpose",
                            inputs=[k_raw_input],
                            outputs=[new_out],
                            perm=new_perm,
                            name=f"{tr_node.name}_k_perm" if tr_node.name else "",
                        )
                    )
                    return new_out
                return tr_node.output[0]
            perm_attrs[0].ints[:] = new_perm
            if tr_node.input[0] != k_raw_input:
                tr_node.input[0] = k_raw_input
            return tr_node.output[0]
        if consumer_map is None or len(consumer_map.get(tr_node.output[0], [])) <= 1:
            nodes_to_drop.add(id(tr_node))
        return k_raw_input

    # -------------------------------------------------------------------------
    # ScaledDotProductAttention Fusion -> Core ONNX Attention (4D) or neuron.functions::SDPA
    # -------------------------------------------------------------------------
    def apply_scaled_dot_product_attention_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse QK^T + scale + mask + Softmax + V into Core ONNX ``Attention`` (4D) or PyTorch-exported ``ScaledDotProductAttention``."""
        graph = model.graph
        sm_nodes = [n for n in graph.node if n.op_type == "SoftmaxMatMul"]
        if not sm_nodes:
            model = self.apply_softmax_matmul_fusion(model, mode=mode)
            graph = model.graph
            sm_nodes = [n for n in graph.node if n.op_type == "SoftmaxMatMul"]

        if not sm_nodes:
            return model

        node_by_output, consumer_map, init_map, _ = SubgraphRewriter.build_graph_maps(graph)
        inits = set(init_map.keys())
        vi_rank: dict[str, int] = {}
        vi_shapes: dict[str, list[int | str | None]] = {}
        for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                dims = vi.type.tensor_type.shape.dim
                vi_rank[vi.name] = len(dims)
                vi_shapes[vi.name] = [
                    int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else None
                    for d in dims
                ]
        if not any(s.input[0] in vi_rank for s in sm_nodes):
            analysis = get_analysis_context(model, run_shape_inference=True)
            for tname, sh in analysis.tensor_shapes.items():
                vi_rank.setdefault(tname, len(sh))
                vi_shapes.setdefault(tname, sh)

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        sdpa_nodes: list[onnx.NodeProto] = []

        for sm in sm_nodes:
            scores_inp, v_inp = sm.input[0], sm.input[1]
            mm = node_by_output.get(scores_inp)
            scale_node_after_mm = None
            extra_attn_inputs: list[str] = []

            unwrapped = True
            while mm and unwrapped:
                unwrapped = False
                if mm.op_type == "Where" and len(mm.input) >= 2:
                    cand_scores = node_by_output.get(mm.input[1])
                    if cand_scores and cand_scores.op_type in ("MatMul", "Div", "Mul", "Add"):
                        extra_attn_inputs.append(mm.input[0])
                        nodes_to_drop.add(id(mm))
                        mm = cand_scores
                        unwrapped = True
                        continue
                if mm.op_type == "Add" and len(mm.input) == 2:
                    cand0, cand1 = node_by_output.get(mm.input[0]), node_by_output.get(mm.input[1])
                    if cand0 and cand0.op_type in ("MatMul", "Div", "Mul"):
                        extra_attn_inputs.append(mm.input[1])
                        nodes_to_drop.add(id(mm))
                        mm = cand0
                        unwrapped = True
                        continue
                    if cand1 and cand1.op_type in ("MatMul", "Div", "Mul"):
                        extra_attn_inputs.append(mm.input[0])
                        nodes_to_drop.add(id(mm))
                        mm = cand1
                        unwrapped = True
                        continue
                if mm.op_type in ("Div", "Mul") and len(mm.input) >= 2:
                    parent_mm = node_by_output.get(mm.input[0])
                    if parent_mm and parent_mm.op_type == "MatMul":
                        scale_op_name = mm.input[1]
                        if not (scale_op_name in init_map and init_map[scale_op_name].size > 1):
                            scale_node_after_mm = mm
                            mm = parent_mm
                            unwrapped = True
                            continue

            if not mm or mm.op_type != "MatMul":
                continue
            if scale_node_after_mm is not None:
                nodes_to_drop.add(id(scale_node_after_mm))

            q_cand, k_cand = node_by_output.get(mm.input[0]), node_by_output.get(mm.input[1])
            if q_cand and q_cand.op_type in ("Mul", "Div"):
                nodes_to_drop.add(id(q_cand))
                if q_cand.op_type == "Div":
                    q_inp = q_cand.input[0]
                else:
                    in0_node = node_by_output.get(q_cand.input[0])
                    q_inp = (
                        q_cand.input[1]
                        if (q_cand.input[0] in inits or (in0_node and in0_node.op_type in ("Pow", "Constant")))
                        else q_cand.input[0]
                    )
            else:
                q_inp = mm.input[0]
                curr = q_cand
                while curr and curr.op_type in ("Transpose", "Reshape") and curr.input:
                    parent = node_by_output.get(curr.input[0])
                    if parent and parent.op_type in ("Mul", "Div"):
                        if parent.op_type == "Div":
                            curr.input[0] = parent.input[0]
                        else:
                            in0_p = node_by_output.get(parent.input[0])
                            is_s0 = parent.input[0] in inits or (in0_p and in0_p.op_type in ("Pow", "Constant"))
                            curr.input[0] = parent.input[1] if is_s0 else parent.input[0]
                        nodes_to_drop.add(id(parent))
                        break
                    curr = parent

            if k_cand and k_cand.op_type == "Transpose":
                k_sub = node_by_output.get(k_cand.input[0])
                if k_sub and k_sub.op_type in ("Mul", "Div"):
                    nodes_to_drop.add(id(k_sub))
                    if k_sub.op_type == "Div":
                        k_raw = k_sub.input[0]
                    else:
                        in0_k = node_by_output.get(k_sub.input[0])
                        k_raw = (
                            k_sub.input[1]
                            if (k_sub.input[0] in inits or (in0_k and in0_k.op_type in ("Pow", "Constant")))
                            else k_sub.input[0]
                        )
                    k_inp = self._handle_k_transpose(k_cand, k_raw, nodes_to_drop, consumer_map=consumer_map, extra_nodes=new_nodes)
                else:
                    k_inp = self._handle_k_transpose(k_cand, k_cand.input[0], nodes_to_drop, consumer_map=consumer_map, extra_nodes=new_nodes)
            elif k_cand and k_cand.op_type in ("Mul", "Div"):
                nodes_to_drop.add(id(k_cand))
                if k_cand.op_type == "Div":
                    k_inp_cand = k_cand.input[0]
                else:
                    in0_k = node_by_output.get(k_cand.input[0])
                    k_inp_cand = (
                        k_cand.input[1]
                        if (k_cand.input[0] in inits or (in0_k and in0_k.op_type in ("Pow", "Constant")))
                        else k_cand.input[0]
                    )
                k_sub = node_by_output.get(k_inp_cand)
                k_inp = (
                    self._handle_k_transpose(k_sub, k_sub.input[0], nodes_to_drop, consumer_map=consumer_map, extra_nodes=new_nodes)
                    if (k_sub and k_sub.op_type == "Transpose")
                    else k_inp_cand
                )
            else:
                k_inp = mm.input[1]

            for tname_attr, tname in (("q", q_inp), ("k", k_inp), ("v", v_inp)):
                cast_n = node_by_output.get(tname)
                if cast_n and cast_n.op_type == "Cast":
                    if tname_attr == "q":
                        q_inp = cast_n.input[0]
                    elif tname_attr == "k":
                        k_inp = cast_n.input[0]
                    else:
                        v_inp = cast_n.input[0]

            # Use Core ONNX Attention (opset 25+) directly for 4D Q/K/V with <=1 mask
            is_4d = vi_rank.get(q_inp) == 4 and vi_rank.get(k_inp) == 4 and vi_rank.get(v_inp) == 4
            if is_4d and len(extra_attn_inputs) <= 1:
                q_sh = vi_shapes.get(q_inp, [])
                k_sh = vi_shapes.get(k_inp, [])
                attn_attrs: dict[str, Any] = {}
                if (
                    len(q_sh) == 4
                    and len(k_sh) == 4
                    and isinstance(q_sh[1], int)
                    and isinstance(k_sh[1], int)
                    and q_sh[1] != k_sh[1]
                ):
                    attn_attrs["q_num_heads"] = q_sh[1]
                    attn_attrs["kv_num_heads"] = k_sh[1]
                attn_node = helper.make_node(
                    "Attention",
                    inputs=[q_inp, k_inp, v_inp] + extra_attn_inputs,
                    outputs=list(sm.output),
                    name=f"{sm.name}_attn",
                    **attn_attrs,
                )
            else:
                attn_node = helper.make_node(
                    "ScaledDotProductAttention",
                    inputs=[q_inp, k_inp, v_inp] + extra_attn_inputs,
                    outputs=list(sm.output),
                    name=f"{sm.name}_sdpa",
                    domain=FUNCTION_DOMAIN,
                )
                sdpa_nodes.append(attn_node)

            new_nodes.append(attn_node)
            nodes_to_drop.update({id(sm), id(mm)})

        if not new_nodes:
            return model

        ensure_model_latest_opset(model)

        if mode == "function_proto" and sdpa_nodes:
            for sn in sdpa_nodes:
                has_mask = len(sn.input) >= 4
                q_sh = vi_shapes.get(sn.input[0], [])
                rank = len(q_sh) if q_sh else 4
                perm = list(range(max(0, rank - 2))) + [rank - 1, rank - 2] if rank >= 2 else [1, 0]
                d_k = q_sh[-1] if q_sh and isinstance(q_sh[-1], int) and q_sh[-1] > 0 else None
                q_dt = analysis.tensor_dtypes.get(sn.input[0], int(onnx.TensorProto.FLOAT))
                np_dt = helper.tensor_dtype_to_np_dtype(q_dt) if hasattr(helper, "tensor_dtype_to_np_dtype") else np.float32
                sdpa_body: list[onnx.NodeProto] = [
                    helper.make_node("Transpose", ["K"], ["k_t"], perm=perm),
                    helper.make_node("MatMul", ["Q", "k_t"], ["qk"]),
                ]
                if d_k is not None:
                    sc_arr = np.array(1.0 / math.sqrt(d_k), dtype=np_dt)
                    sdpa_body.append(helper.make_node("Constant", [], ["scale"], value=numpy_helper.from_array(sc_arr, name="scale")))
                else:
                    idx_arr = np.array(-1, dtype=np.int64)
                    sdpa_body.extend([
                        helper.make_node("Shape", ["Q"], ["q_sh"]),
                        helper.make_node("Constant", [], ["idx_last"], value=numpy_helper.from_array(idx_arr, name="idx_last")),
                        helper.make_node("Gather", ["q_sh", "idx_last"], ["dk_i"], axis=0),
                        helper.make_node("Cast", ["dk_i"], ["dk_f"], to=int(q_dt)),
                        helper.make_node("Sqrt", ["dk_f"], ["sq"]),
                        helper.make_node("Reciprocal", ["sq"], ["scale"]),
                    ])
                sdpa_body.append(helper.make_node("Mul", ["qk", "scale"], ["scores"]))
                sm_in = "scores"
                if has_mask:
                    sdpa_body.append(helper.make_node("Add", ["scores", "Mask"], ["masked"]))
                    sm_in = "masked"
                sdpa_body.extend([
                    helper.make_node("Softmax", [sm_in], ["probs"], axis=-1),
                    helper.make_node("MatMul", ["probs", "V"], ["Y"]),
                ])
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="ScaledDotProductAttention",
                    formal_inputs=["Q", "K", "V", "Mask"] if has_mask else ["Q", "K", "V"],
                    formal_outputs=["Y"],
                    body_nodes=sdpa_body,
                    doc_string="Canonical ONNX Scaled Dot-Product Attention",
                )
                sn.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("SDPA Fusion: Fused %d attention blocks", len(sdpa_nodes) or len(new_nodes))
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # SplitQKV Fusion
    # -------------------------------------------------------------------------
    def apply_split_qkv_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Reshape -> Transpose(perm=[2,0,3,1,4]) -> Unbind`` into PyTorch-exported ``SplitQKV``."""
        graph = model.graph
        node_by_output, consumer_map, init_map, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for unbind in graph.node:
            if unbind.op_type != "Unbind":
                continue
            trans = node_by_output.get(unbind.input[0])
            if not trans or trans.op_type != "Transpose":
                continue
            perm = next((list(a.ints) for a in trans.attribute if a.name == "perm"), [])
            if perm != [2, 0, 3, 1, 4]:
                continue
            reshape = node_by_output.get(trans.input[0])
            if not reshape or reshape.op_type != "Reshape":
                continue

            num_heads = 4
            concat = node_by_output.get(reshape.input[1])
            if concat and concat.op_type == "Concat" and len(concat.input) >= 4 and concat.input[3] in init_map:
                try:
                    num_heads = int(init_map[concat.input[3]].item())
                except Exception:
                    pass

            new_nodes.append(
                helper.make_node(
                    "SplitQKV",
                    inputs=[reshape.input[0]],
                    outputs=list(unbind.output),
                    name=f"{unbind.name}_split_qkv",
                    domain=FUNCTION_DOMAIN,
                    num_heads=num_heads,
                )
            )
            nodes_to_drop.add(id(unbind))
            if (
                trans.output[0] not in graph_outputs
                and all(id(c) in nodes_to_drop for c in consumer_map.get(trans.output[0], []))
            ):
                nodes_to_drop.add(id(trans))
                if (
                    reshape.output[0] not in graph_outputs
                    and all(id(c) in nodes_to_drop for c in consumer_map.get(reshape.output[0], []))
                ):
                    nodes_to_drop.add(id(reshape))

        if not new_nodes:
            return model

        if mode == "function_proto":
            for sq in new_nodes:
                nh = next((int(a.i) for a in sq.attribute if a.name == "num_heads"), 4)
                sh_5d_t = numpy_helper.from_array(np.array([0, 0, 3, nh, -1], dtype=np.int64), name="sh_5d")
                sq_ax_t = numpy_helper.from_array(np.array([0], dtype=np.int64), name="sq_ax")
                sqkv_body = [
                    helper.make_node("Constant", [], ["sh_5d"], value=sh_5d_t),
                    helper.make_node("Constant", [], ["sq_ax"], value=sq_ax_t),
                    helper.make_node("Reshape", ["QKV", "sh_5d"], ["r5d"]),
                    helper.make_node("Transpose", ["r5d"], ["tr"], perm=[2, 0, 3, 1, 4]),
                    helper.make_node("Split", ["tr"], ["q0", "k0", "v0"], axis=0, num_outputs=3),
                    helper.make_node("Squeeze", ["q0", "sq_ax"], ["Q"]),
                    helper.make_node("Squeeze", ["k0", "sq_ax"], ["K"]),
                    helper.make_node("Squeeze", ["v0", "sq_ax"], ["V"]),
                ]
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="SplitQKV",
                    formal_inputs=["QKV"],
                    formal_outputs=["Q", "K", "V"],
                    body_nodes=sqkv_body,
                    doc_string=f"Canonical SplitQKV (num_heads={nh})",
                )
                sq.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("SplitQKV Fusion: Fused %d instances", len(new_nodes))
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # MergeHeads Fusion
    # -------------------------------------------------------------------------
    def apply_merge_heads_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``Transpose(perm=[0,2,1,3]) -> Reshape`` after attention into ``MergeHeads``."""
        graph = model.graph
        _, consumer_map, init_map, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        vi_rank = {
            vi.name: len(vi.type.tensor_type.shape.dim)
            for vi in list(graph.value_info) + list(graph.output)
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape")
        }
        shape_len = {k: int(arr.size) for k, arr in init_map.items() if arr.ndim == 1}

        for gu in graph.node:
            if not (
                gu.op_type.startswith("GatedUnit")
                or gu.op_type.startswith("ScaledDotProductAttention")
                or gu.op_type == "Attention"
            ):
                continue
            t_node = next((u for u in consumer_map.get(gu.output[0], []) if u.op_type == "Transpose"), None)
            if not t_node:
                continue
            perm = next((list(a.ints) for a in t_node.attribute if a.name == "perm"), [])
            if perm != [0, 2, 1, 3]:
                continue
            r_node = next((u for u in consumer_map.get(t_node.output[0], []) if u.op_type == "Reshape"), None)
            if not r_node:
                continue

            target_rank = vi_rank.get(r_node.output[0])
            if target_rank is None and len(r_node.input) > 1:
                target_rank = shape_len.get(r_node.input[1])
            if target_rank is not None and target_rank not in (2, 3):
                continue

            mh_kwargs: dict[str, Any] = {"output_rank": 2} if target_rank == 2 else {}
            new_nodes.append(
                helper.make_node(
                    "MergeHeads",
                    inputs=[gu.output[0]],
                    outputs=list(r_node.output),
                    name=f"{r_node.name}_merge_heads",
                    domain=FUNCTION_DOMAIN,
                    **mh_kwargs,
                )
            )
            nodes_to_drop.update({id(t_node), id(r_node)})

        if not new_nodes:
            return model

        if mode == "function_proto":
            for mh in new_nodes:
                rank = next((int(a.i) for a in mh.attribute if a.name == "output_rank"), 3)
                if rank == 2:
                    mh_body = [
                        helper.make_node("Transpose", ["X"], ["tr"], perm=[0, 2, 1, 3]),
                        helper.make_node("Flatten", ["tr"], ["Y"], axis=2),
                    ]
                else:
                    sh_3d_t = numpy_helper.from_array(np.array([0, 0, -1], dtype=np.int64), name="sh_3d")
                    mh_body = [
                        helper.make_node("Constant", [], ["sh_3d"], value=sh_3d_t),
                        helper.make_node("Transpose", ["X"], ["tr"], perm=[0, 2, 1, 3]),
                        helper.make_node("Reshape", ["tr", "sh_3d"], ["Y"]),
                    ]
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="MergeHeads",
                    formal_inputs=["X"],
                    formal_outputs=["Y"],
                    body_nodes=mh_body,
                    doc_string=f"Canonical MergeHeads (rank={rank})",
                )
                mh.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("MergeHeads Fusion: Fused %d instances", len(new_nodes))
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Gated Multi-Head Attention Fusion
    # -------------------------------------------------------------------------
    def apply_gated_attention_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse full gated attention subgraphs into ``neuron.functions::GatedAttention_*``."""
        graph = model.graph
        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        new_nodes: list[onnx.NodeProto] = []
        nodes_to_drop: set[int] = set()

        for sdpa in graph.node:
            if not (
                sdpa.op_type.startswith("ScaledDotProductAttention") or sdpa.op_type == "Attention"
            ) or len(sdpa.input) < 3:
                continue
            q_node, k_node = node_by_output.get(sdpa.input[0]), node_by_output.get(sdpa.input[1])
            v_tensor = sdpa.input[2]
            if not q_node or not q_node.op_type.startswith("RotaryEmbedding"):
                continue
            if not k_node or not k_node.op_type.startswith("RotaryEmbedding"):
                continue

            q_in, k_in, theta_name = q_node.input[0], k_node.input[0], q_node.input[1]
            split_qkv = node_by_output.get(q_in)
            if not split_qkv or not split_qkv.op_type.startswith("SplitQKV") or len(split_qkv.output) < 3:
                continue
            if split_qkv.output[0] != q_in or split_qkv.output[1] != k_in or split_qkv.output[2] != v_tensor:
                continue

            to_qkv = node_by_output.get(split_qkv.input[0])
            if not to_qkv or to_qkv.op_type not in ("Linear", "MatMul"):
                continue
            norm = node_by_output.get(to_qkv.input[0])
            if not norm or norm.op_type not in ("RMSNorm", "RMSNormalization", "LayerNormalization"):
                continue

            sdpa_users = consumer_map.get(sdpa.output[0], [])
            if len(sdpa_users) != 1 or not sdpa_users[0].op_type.startswith("GatedUnit"):
                continue
            gated_unit = sdpa_users[0]
            gate_act = gated_unit.op_type.split("_")[1] if "_" in gated_unit.op_type else "Sigmoid"

            curr = node_by_output.get(gated_unit.input[1])
            inter_gates: list[onnx.NodeProto] = []
            while curr and curr.op_type not in ("Linear", "MatMul") and curr.op_type in (
                "Reshape", "Transpose", "AxialRearrange", "Unsqueeze", "Squeeze",
            ):
                inter_gates.append(curr)
                curr = node_by_output.get(curr.input[0]) if curr.input else None
            to_gates = curr
            if not to_gates or to_gates.op_type not in ("Linear", "MatMul") or to_gates.input[0] != norm.output[0]:
                continue

            gu_users = consumer_map.get(gated_unit.output[0], [])
            if len(gu_users) != 1 or not gu_users[0].op_type.startswith("MergeHeads"):
                continue
            merge_heads = gu_users[0]

            mh_users = consumer_map.get(merge_heads.output[0], [])
            if len(mh_users) != 1 or mh_users[0].op_type not in ("Linear", "MatMul"):
                continue
            to_out = mh_users[0]

            constituent = [
                norm, to_qkv, split_qkv, q_node, k_node, sdpa, to_gates, *inter_gates, gated_unit, merge_heads, to_out
            ]
            internal_ids = {id(cn) for cn in constituent}
            if any(
                (out in graph_outputs) or any(id(c) not in internal_ids for c in consumer_map.get(out, []))
                for cn in constituent if cn is not to_out
                for out in cn.output if out
            ):
                continue

            attn_inputs = [
                norm.input[0],
                norm.input[1] if len(norm.input) > 1 else "",
                to_qkv.input[1],
                to_qkv.input[2] if len(to_qkv.input) > 2 else "",
                to_gates.input[1],
                to_gates.input[2] if len(to_gates.input) > 2 else "",
                theta_name,
                to_out.input[1],
                to_out.input[2] if len(to_out.input) > 2 else "",
            ]
            dedup_inputs = list(dict.fromkeys(inp for inp in attn_inputs if inp))

            fp = compute_subgraph_fingerprint(constituent, dedup_inputs, [to_out.output[0]])
            specialized_op = build_monomorphized_op_type("GatedAttention", gate_act, fp)

            if mode == "function_proto":
                canon_nodes, f_in, f_out = canonicalize_subgraph_nodes(
                    constituent, dedup_inputs, [to_out.output[0]]
                )
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname=specialized_op,
                    formal_inputs=f_in,
                    formal_outputs=f_out,
                    body_nodes=canon_nodes,
                    doc_string=f"Polymorphic GatedAttention block ({gate_act}) [{fp}]",
                )
                specialized_op = fn.name

            ga_node = helper.make_node(
                specialized_op,
                inputs=dedup_inputs,
                outputs=[to_out.output[0]],
                name=f"{norm.name}_fused_gated_attention",
                domain=FUNCTION_DOMAIN,
                doc_string=f"Fused polymorphic Gated Multi-Head Attention ({gate_act}) block",
            )
            for a in norm.attribute:
                if a.name == "epsilon":
                    ga_node.attribute.append(a)
            for a in split_qkv.attribute:
                if a.name == "num_heads":
                    ga_node.attribute.append(a)
            new_nodes.append(ga_node)
            nodes_to_drop.update(internal_ids)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("GatedAttention Fusion: Fused %d instances", len(new_nodes))
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # Gemma-2 Logits Soft-Capping Fusion
    # -------------------------------------------------------------------------
    def apply_gemma2_softcapping_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse ``cap * tanh(scores / cap)`` into PyTorch-exported ``neuron.functions::LogitsSoftCap``."""
        graph = model.graph
        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        scalars = SubgraphRewriter.extract_scalar_constants(graph)

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for n in graph.node:
            if n.op_type != "Mul" or len(n.input) < 2:
                continue
            tanh_cand, cap_val = None, None
            for i in (0, 1):
                parent = node_by_output.get(n.input[i])
                other = n.input[1 - i]
                if parent and parent.op_type == "Tanh" and parent.input and other in scalars:
                    tanh_cand, cap_val = parent, scalars[other]
                    break
            if tanh_cand is None or cap_val is None:
                continue

            div_cand = node_by_output.get(tanh_cand.input[0])
            if not div_cand or len(div_cand.input) < 2:
                continue

            scores_input = None
            if div_cand.op_type == "Div" and div_cand.input[1] in scalars and abs(scalars[div_cand.input[1]] - cap_val) < 1e-3:
                scores_input = div_cand.input[0]
            elif div_cand.op_type == "Mul":
                for j in (0, 1):
                    sother = div_cand.input[1 - j]
                    if sother in scalars and abs(scalars[sother] - (1.0 / cap_val)) < 1e-3:
                        scores_input = div_cand.input[j]
                        break
            if scores_input is None:
                continue

            new_nodes.append(
                helper.make_node(
                    "LogitsSoftCap",
                    inputs=[scores_input],
                    outputs=[n.output[0]],
                    name=f"{n.name or n.output[0]}_softcap",
                    domain=FUNCTION_DOMAIN,
                    softcap=float(cap_val),
                )
            )
            nodes_to_drop.update({id(n), id(tanh_cand), id(div_cand)})

        if not new_nodes:
            return model

        if mode == "function_proto":
            for sn in new_nodes:
                cap_val = next((float(a.f) for a in sn.attribute if a.name == "softcap"), 50.0)
                cap_t = numpy_helper.from_array(np.array(cap_val, dtype=np.float32), name="cap")
                sc_body = [
                    helper.make_node("Constant", [], ["cap"], value=cap_t),
                    helper.make_node("Div", ["x", "cap"], ["scaled"]),
                    helper.make_node("Tanh", ["scaled"], ["th"]),
                    helper.make_node("Mul", ["th", "cap"], ["y"]),
                ]
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="LogitsSoftCap",
                    formal_inputs=["x"],
                    formal_outputs=["y"],
                    body_nodes=sc_body,
                    doc_string=f"Canonical ONNX LogitsSoftCap (cap={cap_val})",
                )
                sn.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("Gemma-2 SoftCapping Fusion: Fused %d blocks", len(new_nodes))
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    # -------------------------------------------------------------------------
    # DeepSeek MLA (Multi-Head Latent Attention) Fusion
    # -------------------------------------------------------------------------
    def apply_deepseek_mla_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Synthesize DeepSeek MLA low-rank KV latent projection into ``neuron.functions::MultiHeadLatentAttention_KVProjection``."""
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        linear_ops = ("Gemm", "MatMul", "Linear")
        new_nodes: list[onnx.NodeProto] = []
        nodes_to_drop: set[int] = set()

        def _reaches_softmax(start_tensor: str, max_depth: int = 15) -> bool:
            queue, visited, depth = [start_tensor], set(), 0
            while queue and depth < max_depth:
                curr = queue.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                for user in consumer_map.get(curr, []):
                    if user.op_type in ("Softmax", "Attention", "ScaledDotProductAttention"):
                        return True
                    queue.extend(user.output)
                depth += 1
            return False

        def _is_v_consumer(out_t: str) -> bool:
            for user in consumer_map.get(out_t, []):
                if user.op_type in ("MatMul", "SoftmaxMatMul"):
                    for other_inp in user.input:
                        if other_inp != out_t:
                            p = node_by_output.get(other_inp)
                            if p and p.op_type in ("Softmax", "SoftmaxMatMul"):
                                return True
            return False

        for n in graph.node:
            if n.op_type not in linear_ops or len(n.output) != 1:
                continue
            c_kv = n.output[0]
            up_projs = [c for c in consumer_map.get(c_kv, []) if c.op_type in linear_ops]
            if len(up_projs) != 2:
                continue
            c0, c1 = up_projs
            if _reaches_softmax(c0.output[0]) and not _reaches_softmax(c1.output[0]):
                up_k, up_v = c0, c1
            elif _reaches_softmax(c1.output[0]) and not _reaches_softmax(c0.output[0]):
                up_k, up_v = c1, c0
            elif _is_v_consumer(c1.output[0]) and not _is_v_consumer(c0.output[0]):
                up_k, up_v = c0, c1
            elif _is_v_consumer(c0.output[0]) and not _is_v_consumer(c1.output[0]):
                up_k, up_v = c1, c0
            else:
                up_k, up_v = c0, c1

            new_nodes.append(
                helper.make_node(
                    "MultiHeadLatentAttention_KVProjection",
                    inputs=[n.input[0], n.input[1], up_k.input[1], up_v.input[1]],
                    outputs=[up_k.output[0], up_v.output[0]],
                    name=f"{n.name or c_kv}_mla_kv",
                    domain=FUNCTION_DOMAIN,
                )
            )
            nodes_to_drop.update({id(n), id(up_k), id(up_v)})

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        if mode == "function_proto":
            ensure_specialized_function_proto(
                model=model,
                domain=FUNCTION_DOMAIN,
                fname="MultiHeadLatentAttention_KVProjection",
                formal_inputs=["x", "w_down", "w_up_k", "w_up_v"],
                formal_outputs=["k", "v"],
                body_nodes=[
                    helper.make_node("MatMul", ["x", "w_down"], ["c_kv"]),
                    helper.make_node("MatMul", ["c_kv", "w_up_k"], ["k"]),
                    helper.make_node("MatMul", ["c_kv", "w_up_v"], ["v"]),
                ],
                doc_string="Canonical ONNX DeepSeek MLA KV projection",
            )

        log.info("DeepSeek MLA Fusion: Synthesized %d blocks", len(new_nodes))
        return ShapeCanonicalizer().apply_dead_code_elimination(model)

    def apply_packed_mha_to_ms_attention(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Collapse PyTorch nn.MHA QKV-split/reshape boilerplate around ``ai.onnx::Attention`` into ``com.microsoft::Attention``."""
        from neuron_toolkit.compiler.rewriter import get_analysis_context

        graph = model.graph
        analysis = get_analysis_context(model, run_shape_inference=False)
        node_by_out = analysis.node_by_output
        consumer_map = analysis.consumer_map
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        count = 0

        for attn in graph.node:
            if attn.domain not in ("", "ai.onnx") or attn.op_type != "Attention" or len(attn.input) < 3:
                continue
            if id(attn) in nodes_to_drop:
                continue

            # Backtrack Q, K, V: Reshape(4D) <- Transpose([1,0,2]) <- Reshape(3D) <- Gather(0/1/2)
            gather_nodes: list[onnx.NodeProto] = []
            branch_nodes: list[onnx.NodeProto] = []
            qkv_roots: set[str] = set()
            num_heads: int | None = None
            ok = True

            for branch_idx, t_in in enumerate(attn.input[:3]):
                r4 = node_by_out.get(t_in)
                if r4 is None or r4.op_type != "Reshape" or len(r4.input) < 2:
                    ok = False
                    break
                sh4 = init_arrays.get(r4.input[1])
                if branch_idx == 0 and sh4 is not None and sh4.size == 4 and int(sh4.flat[1]) > 0:
                    num_heads = int(sh4.flat[1])
                tr = node_by_out.get(r4.input[0])
                if tr is None or tr.op_type != "Transpose" or not tr.input:
                    ok = False
                    break
                perm_tr = next((list(a.ints) for a in tr.attribute if a.name == "perm"), None)
                if perm_tr != [1, 0, 2]:
                    ok = False
                    break
                r3 = node_by_out.get(tr.input[0])
                if r3 is None or r3.op_type != "Reshape" or not r3.input:
                    ok = False
                    break
                gat = node_by_out.get(r3.input[0])
                if gat is None or gat.op_type != "Gather" or len(gat.input) < 2:
                    ok = False
                    break
                g_idx = init_arrays.get(gat.input[1])
                if g_idx is None or g_idx.size != 1 or int(g_idx.item()) != branch_idx:
                    ok = False
                    break
                gather_nodes.append(gat)
                branch_nodes.extend([r4, tr, r3, gat])
                qkv_roots.add(gat.input[0])

            if not ok or len(qkv_roots) != 1 or num_heads is None:
                continue

            # Backtrack common split prefix: Squeeze <- Transpose <- Unsqueeze <- Reshape <- Concat(Shape) <- Linear(QKV) <- Transpose([1,0,2])
            qkv_split_t = next(iter(qkv_roots))
            sq_n = node_by_out.get(qkv_split_t)
            tr_split = node_by_out.get(sq_n.input[0]) if sq_n and sq_n.op_type == "Squeeze" and sq_n.input else None
            un_split = node_by_out.get(tr_split.input[0]) if tr_split and tr_split.op_type == "Transpose" and tr_split.input else None
            r_unflat = node_by_out.get(un_split.input[0]) if un_split and un_split.op_type == "Unsqueeze" and un_split.input else None
            lin_qkv = node_by_out.get(r_unflat.input[0]) if r_unflat and r_unflat.op_type == "Reshape" and len(r_unflat.input) >= 2 else None
            if not (sq_n and tr_split and un_split and r_unflat and lin_qkv and lin_qkv.op_type == "Linear" and lin_qkv.input):
                continue

            tr_in = node_by_out.get(lin_qkv.input[0])
            if tr_in is None or tr_in.op_type != "Transpose" or not tr_in.input:
                continue
            if next((list(a.ints) for a in tr_in.attribute if a.name == "perm"), None) != [1, 0, 2]:
                continue
            x_bsd = tr_in.input[0]

            # Capture optional shape plumbing for r_unflat
            split_shape_nodes: list[onnx.NodeProto] = []
            if len(r_unflat.input) >= 2 and r_unflat.input[1] in node_by_out:
                cat_sh = node_by_out[r_unflat.input[1]]
                if cat_sh.op_type == "Concat":
                    split_shape_nodes.append(cat_sh)
                    for ci in cat_sh.input:
                        if ci in node_by_out and node_by_out[ci].op_type == "Slice":
                            sl_n = node_by_out[ci]
                            split_shape_nodes.append(sl_n)
                            if sl_n.input and sl_n.input[0] in node_by_out and node_by_out[sl_n.input[0]].op_type == "Shape":
                                split_shape_nodes.append(node_by_out[sl_n.input[0]])

            # Forward trace from Attention: Transpose([2,0,1,3]) -> Reshape -> Linear(Out) -> Reshape -> Transpose([1,0,2]) -> y_bsd
            a_cons = consumer_map.get(attn.output[0], [])
            a_tr = a_cons[0] if len(a_cons) == 1 and a_cons[0].op_type == "Transpose" else None
            if a_tr is None or next((list(a.ints) for a in a_tr.attribute if a.name == "perm"), None) != [2, 0, 1, 3]:
                continue
            f_cons = consumer_map.get(a_tr.output[0], [])
            a_flat = f_cons[0] if len(f_cons) == 1 and f_cons[0].op_type == "Reshape" else None
            lo_cons = consumer_map.get(a_flat.output[0], []) if a_flat else []
            lin_out = lo_cons[0] if len(lo_cons) == 1 and lo_cons[0].op_type == "Linear" else None
            r_out_cons = consumer_map.get(lin_out.output[0], []) if lin_out else []
            r_out = r_out_cons[0] if len(r_out_cons) == 1 and r_out_cons[0].op_type == "Reshape" else None
            tr_out_cons = consumer_map.get(r_out.output[0], []) if r_out else []
            tr_out = tr_out_cons[0] if len(tr_out_cons) == 1 and tr_out_cons[0].op_type == "Transpose" else None
            if tr_out is None or next((list(a.ints) for a in tr_out.attribute if a.name == "perm"), None) != [1, 0, 2]:
                continue

            sub_nodes = [
                tr_in, lin_qkv, r_unflat, un_split, tr_split, sq_n,
                attn, a_tr, a_flat, lin_out, r_out, tr_out,
            ] + branch_nodes + split_shape_nodes
            sub_ids = {id(sn) for sn in sub_nodes}
            final_out = tr_out.output[0]
            # Verify closed interior
            escaped = False
            for sn in sub_nodes:
                if sn is tr_out:
                    continue
                for o in sn.output:
                    if not o:
                        continue
                    if o in graph_outputs or any(id(c) not in sub_ids for c in consumer_map.get(o, [])):
                        escaped = True
                        break
                if escaped:
                    break
            if escaped:
                continue

            w_qkv = lin_qkv.input[1]
            b_qkv = lin_qkv.input[2] if len(lin_qkv.input) > 2 else ""
            w_out = lin_out.input[1]
            b_out = lin_out.input[2] if len(lin_out.input) > 2 else ""
            mask_in = attn.input[3] if len(attn.input) > 3 else ""

            # com.microsoft::Attention requires 4D attention_bias with non-broadcast dim[2] == seq_len
            extra_ms_nodes: list[onnx.NodeProto] = []
            eff_mask = mask_in
            if mask_in:
                m_sh = analysis.tensor_shapes.get(mask_in, [])
                x_sh = analysis.tensor_shapes.get(x_bsd, [])
                if not m_sh or len(m_sh) != 4 or (m_sh[2] == 1 and m_sh[3] != 1):
                    # Build Expand(mask_in, [B_or_1, H_or_1, S, S]) where S matches x_bsd[1] / mask[3]
                    if m_sh and len(m_sh) == 4 and all(isinstance(d, int) and d > 0 for d in m_sh) and m_sh[3] > 1:
                        exp_arr = np.array([m_sh[0], m_sh[1], m_sh[3], m_sh[3]], dtype=np.int64)
                        sh_c_name = f"const_ms_mask_sh_{m_sh[0]}_{m_sh[1]}_{m_sh[3]}"
                        if not any(i.name == sh_c_name for i in graph.initializer):
                            graph.initializer.append(numpy_helper.from_array(exp_arr, name=sh_c_name))
                        exp_out = f"{mask_in}_exp2d_{count}"
                        extra_ms_nodes.append(helper.make_node("Expand", [mask_in, sh_c_name], [exp_out], name=f"ms_mask_exp_{count}"))
                        eff_mask = exp_out
                    elif x_sh and len(x_sh) == 3 and isinstance(x_sh[1], int) and x_sh[1] > 1:
                        mh = int(m_sh[1]) if (m_sh and len(m_sh) == 4 and isinstance(m_sh[1], int) and m_sh[1] > 0) else 1
                        mb = int(x_sh[0]) if isinstance(x_sh[0], int) and x_sh[0] > 0 else 1
                        ms_val = int(x_sh[1])
                        exp_arr = np.array([mb, mh, ms_val, ms_val], dtype=np.int64)
                        sh_c_name = f"const_ms_mask_sh_{mb}_{mh}_{ms_val}"
                        if not any(i.name == sh_c_name for i in graph.initializer):
                            graph.initializer.append(numpy_helper.from_array(exp_arr, name=sh_c_name))
                        exp_out = f"{mask_in}_exp2d_{count}"
                        extra_ms_nodes.append(helper.make_node("Expand", [mask_in, sh_c_name], [exp_out], name=f"ms_mask_exp_{count}"))
                        eff_mask = exp_out
                    else:
                        # Skip lowering cleanly if mask cannot be promoted to [B, H|1, S, S]
                        continue

            ms_inputs = [x_bsd, w_qkv, b_qkv]
            if eff_mask:
                ms_inputs.extend(["", "", eff_mask])
            ms_out = f"{attn.output[0]}_ms_attn"
            ms_node = helper.make_node(
                "Attention",
                inputs=ms_inputs,
                outputs=[ms_out],
                name=f"{attn.name or f'ms_attn_{count}'}_packed",
                domain="com.microsoft",
                num_heads=num_heads,
            )
            out_lin_inputs = [ms_out, w_out] + ([b_out] if b_out else [])
            out_lin = helper.make_node(
                "Linear",
                inputs=out_lin_inputs,
                outputs=[final_out],
                name=lin_out.name or f"mha_out_lin_{count}",
                domain=FUNCTION_DOMAIN,
            )
            nodes_to_drop.update(sub_ids)
            new_nodes.extend(extra_ms_nodes + [ms_node, out_lin])
            count += 1

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        ensure_model_latest_opset(model)
        log.info("Packed MHA -> com.microsoft::Attention: Collapsed %d blocks", count)
        return ShapeCanonicalizer().apply_dead_code_elimination(model)
