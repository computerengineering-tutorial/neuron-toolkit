"""Transformer & Attention Composite Macro-Synthesis Mixin."""

from __future__ import annotations

import collections
import logging
from typing import Any

import onnx
from onnx import helper, numpy_helper
import numpy as np

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    build_monomorphized_op_type,
    compute_subgraph_fingerprint,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.rewriter import (
    SubgraphRewriter,
    canonicalize_subgraph_nodes,
)
from neuron_toolkit.pattern.detector import PatternDetector
from neuron_toolkit.pattern.dsl import Pattern

log = logging.getLogger(__name__)


class _TransformerMacroMixin:
    """Mixin implementing Transformer, Attention, GQA, MoE, and MLA macro passes."""

    # Provided by MacroBlockSynthesizer
    def load_rule(self, rule_id: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    def _finalize_dce(self, model: onnx.ModelProto) -> onnx.ModelProto:  # pragma: no cover
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Multi-Head Attention (MHA) Composite Fusion
    # -------------------------------------------------------------------------
    def apply_mha_composite_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse SDPA -> MergeHeads -> Linear(Out) into MultiHeadAttention / CrossAttention."""
        rule = self.load_rule("mha_composite_fusion")
        graph = model.graph

        sdpa_pat = Pattern.any_of(
            Pattern.op("SDPA"),
            Pattern.op("ScaledDotProductAttention"),
            Pattern.op("Attention"),
        ).capture("sdpa")
        merge_pat = Pattern.op("MergeHeads", sdpa_pat).capture("merge")
        out_proj_pat = Pattern.any_of(
            Pattern.op("Linear", merge_pat),
            Pattern.op("MatMul", merge_pat),
            Pattern.op("Gemm", merge_pat),
        ).capture("out_proj")

        matches = PatternDetector(model, infer_shapes=False).find_all(out_proj_pat)
        if not matches:
            return model

        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        def _find_root(t_name: str) -> str:
            curr = t_name
            visited: set[str] = set()
            while curr in node_by_output and curr not in visited:
                visited.add(curr)
                p = node_by_output[curr]
                if not p.input:
                    break
                curr = p.input[0]
            return curr

        for match in matches:
            out_node = match.bindings.get("out_proj")
            merge_node = match.bindings.get("merge")
            sdpa_node = match.bindings.get("sdpa")
            if not out_node or not merge_node or not sdpa_node:
                continue
            if id(out_node) in nodes_to_drop or id(sdpa_node) in nodes_to_drop:
                continue

            mha_inputs = list(sdpa_node.input) + list(out_node.input[1:])
            target_op = rule.action.op_type
            if len(sdpa_node.input) >= 2:
                q_root = _find_root(sdpa_node.input[0])
                k_root = _find_root(sdpa_node.input[1])
                is_stateful = False
                for k_or_v_inp in sdpa_node.input[1:3]:
                    p = node_by_output.get(k_or_v_inp)
                    while (
                        p
                        and p.op_type in ("Transpose", "Reshape", "Identity", "Unsqueeze", "Squeeze")
                        and p.input
                    ):
                        p = node_by_output.get(p.input[0])
                    if p and p.op_type == "Concat":
                        is_stateful = True
                        break
                if is_stateful:
                    target_op = "StatefulAttention"
                elif q_root != k_root:
                    target_op = "CrossAttention"

            sub_nodes = [sdpa_node, merge_node, out_node]
            nodes_to_drop.update(id(n_m) for n_m in sub_nodes)
            mha_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [out_node.output[0]],
                base_op_type=target_op,
                node_name=f"{out_node.name}_fused_{rule.rule_id}",
                mode=mode,
                external_inputs=mha_inputs,
                monomorphize=False,
                doc_string="Formal Multi-Head Attention unit with MergeHeads and Linear projection",
                node_doc_string=rule.description,
            )
            new_nodes.append(mha_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("MultiHeadAttention Composite Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Gated Multi-Head Attention (GAU) Fusion
    # -------------------------------------------------------------------------
    def apply_gated_mha_composite_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse RMSNorm -> Linear(QKV) -> GAU -> MergeHeads -> Linear(Out) into GatedMultiHeadAttention."""
        rule = self.load_rule("gated_mha_composite_fusion")
        graph = model.graph
        gau_nodes = [
            n
            for n in graph.node
            if n.op_type.startswith("GatedUnit") or n.op_type.startswith("GatedAttention")
        ]
        if not gau_nodes:
            return model

        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for gau in gau_nodes:
            merge_cands = [
                c for c in consumer_map.get(gau.output[0], []) if c.op_type == "MergeHeads"
            ]
            if not merge_cands:
                continue
            merge_node = merge_cands[0]

            out_cands = [
                c
                for c in consumer_map.get(merge_node.output[0], [])
                if c.op_type in ("Linear", "MatMul", "Gemm")
            ]
            if not out_cands:
                continue
            out_node = out_cands[0]

            q_node = node_by_output.get(gau.input[0])
            gate_node = node_by_output.get(gau.input[1]) if len(gau.input) > 1 else None
            gate_chain_nodes: list[onnx.NodeProto] = []
            while gate_node and gate_node.op_type in ("Reshape", "Transpose", "Unsqueeze", "Squeeze"):
                gate_chain_nodes.append(gate_node)
                gate_node = node_by_output.get(gate_node.input[0]) if gate_node.input else None

            sdpa_node = None
            if q_node and q_node.op_type.startswith("ScaledDotProductAttention"):
                sdpa_node = q_node
                q_node = node_by_output.get(sdpa_node.input[0])

            rope_nodes: list[onnx.NodeProto] = []
            split_node = None
            while q_node and q_node.op_type in ("RotaryEmbedding", "SplitQKV"):
                if q_node.op_type == "SplitQKV":
                    split_node = q_node
                else:
                    rope_nodes.append(q_node)
                q_node = node_by_output.get(q_node.input[0])

            norm_node = node_by_output.get(q_node.input[0]) if (q_node and q_node.input) else None
            if not norm_node or not norm_node.op_type.startswith("RMSNorm"):
                continue

            sub_nodes = [norm_node, q_node, gau, merge_node, out_node]
            if sdpa_node:
                sub_nodes.append(sdpa_node)
            if gate_node:
                sub_nodes.append(gate_node)
            sub_nodes.extend(gate_chain_nodes)
            if split_node:
                sub_nodes.append(split_node)
            sub_nodes.extend(rope_nodes)

            nodes_to_drop.update(id(sn) for sn in sub_nodes)
            gmha_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [out_node.output[0]],
                base_op_type=rule.action.op_type,
                node_name=f"{gau.name}_fused_{rule.rule_id}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal Gated Multi-Head Attention unit with RMSNorm and RoPE",
                node_doc_string=rule.description,
            )
            new_nodes.append(gmha_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("GatedMHA Composite Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Full Transformer Block Composite Fusion
    # -------------------------------------------------------------------------
    def apply_transformer_block_composite_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Attention -> Residual Add -> FeedForward -> Residual Add into TransformerBlock."""
        rule = self.load_rule("transformer_block_composite_fusion")

        x = Pattern.any().capture("x")
        attn = Pattern.any_of(
            Pattern.op("GatedMultiHeadAttention", x),
            Pattern.op("MultiHeadAttention", x),
            Pattern.op("Attention", x),
            Pattern.op("SDPA", x),
        ).capture("attn")
        add1 = (attn + x).capture("add1")
        ffn = Pattern.any_of(
            Pattern.op("FeedForward", add1),
            Pattern.op("FeedForwardSwiGLU", add1),
        ).capture("ffn")
        add2 = (ffn + add1).capture("add2")

        matches = PatternDetector(model, infer_shapes=False).find_all(add2)
        if not matches:
            return model

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for match in matches:
            add2_node = match.bindings.get("add2")
            ffn_node = match.bindings.get("ffn")
            add1_node = match.bindings.get("add1")
            attn_node = match.bindings.get("attn")
            x_val = match.bindings.get("x")
            if not add2_node or not ffn_node or not add1_node or not attn_node:
                continue

            sub_nodes = [attn_node, add1_node, ffn_node, add2_node]
            nodes_to_drop.update(id(n_m) for n_m in sub_nodes)
            residual_x = x_val.output[0] if hasattr(x_val, "output") else str(x_val)
            tb_inputs = [residual_x] + [
                inp_w
                for n_w in (attn_node, ffn_node)
                for inp_w in n_w.input[1:]
                if inp_w
            ]

            tb_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                list(add2_node.output),
                base_op_type=rule.action.op_type,
                node_name=f"{add2_node.name}_fused_{rule.rule_id}",
                mode=mode,
                external_inputs=tb_inputs,
                monomorphize=True,
                doc_string="Formal Transformer Layer Block (Attention + Residual + FFN + Residual)",
                node_doc_string=rule.description,
            )
            new_nodes.append(tb_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("TransformerBlock Composite Fusion: Fused %d layers", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Standard PyTorch TransformerEncoderLayer Fusion
    # -------------------------------------------------------------------------
    def apply_transformer_encoder_layer_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse TransformerEncoderLayer subgraphs into TransformerBlock universally across frameworks."""
        rule = self.load_rule("transformer_encoder_layer_fusion")
        graph = model.graph

        producer_map, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        node_order = {id(n): i for i, n in enumerate(graph.node)}
        norm_ops = ("LayerNormalization", "RMSNorm", "RMSNormalization")
        merge_ops = ("Add", "SkipLayerNormalization", "SkipSimplifiedLayerNormalization")

        def can_reach(start_tensor: str, target_tensor: str, max_depth: int = 25) -> bool:
            if not start_tensor or not target_tensor or target_tensor not in producer_map:
                return False
            visited: set[str] = set()
            queue: collections.deque[tuple[str, int]] = collections.deque([(target_tensor, 0)])
            while queue:
                curr, depth = queue.popleft()
                if curr == start_tensor:
                    return True
                if depth >= max_depth or curr in visited:
                    continue
                visited.add(curr)
                p = producer_map.get(curr)
                if p:
                    for inp in p.input:
                        if inp == start_tensor:
                            return True
                        if inp:
                            queue.append((inp, depth + 1))
            return False

        merge_nodes = [n for n in graph.node if n.op_type in merge_ops and len(n.input) >= 2]
        detected_blocks: list[dict[str, Any]] = []
        used_merges: set[int] = set()

        for m2 in merge_nodes:
            if id(m2) in used_merges:
                continue
            in_a, in_b = m2.input[0], m2.input[1]
            m1, x_in, r1 = None, None, None

            for cand_r1 in (in_a, in_b):
                curr = cand_r1
                if curr in producer_map and producer_map[curr].op_type in norm_ops:
                    curr = producer_map[curr].input[0]
                potential_m1 = producer_map.get(curr)
                if (
                    potential_m1 is not None
                    and potential_m1.op_type in merge_ops
                    and id(potential_m1) not in used_merges
                    and len(potential_m1.input) >= 2
                ):
                    p_a, p_b = potential_m1.input[0], potential_m1.input[1]
                    if can_reach(p_a, p_b):
                        m1, x_in, r1 = potential_m1, p_a, cand_r1
                        break
                    if can_reach(p_b, p_a):
                        m1, x_in, r1 = potential_m1, p_b, cand_r1
                        break

            if m1 is None:
                if can_reach(in_a, in_b):
                    r1 = in_a
                elif can_reach(in_b, in_a):
                    r1 = in_b
                else:
                    continue
                curr = r1
                if curr in producer_map and producer_map[curr].op_type in norm_ops:
                    curr = producer_map[curr].input[0]
                potential_m1 = producer_map.get(curr)
                if (
                    potential_m1 is None
                    or id(potential_m1) in used_merges
                    or potential_m1.op_type not in merge_ops
                    or len(potential_m1.input) < 2
                ):
                    continue
                p_a, p_b = potential_m1.input[0], potential_m1.input[1]
                if can_reach(p_a, p_b):
                    m1, x_in = potential_m1, p_a
                elif can_reach(p_b, p_a):
                    m1, x_in = potential_m1, p_b
                else:
                    continue

            # Guard against MLP stacks where Sub-block 1 is Linear -> Act -> Linear
            is_ffn_1 = False
            q_chk: collections.deque[str] = collections.deque([x_in])
            visited_chk: set[str] = set()
            while q_chk and not is_ffn_1:
                cur_t = q_chk.popleft()
                if cur_t in visited_chk or cur_t == m1.output[0]:
                    continue
                visited_chk.add(cur_t)
                for consumer in consumer_map.get(cur_t, []):
                    if consumer.op_type in (
                        "Gelu", "FastGelu", "Relu", "SiLU", "Swish", "ScaledSiLU", "Tanh", "Mish", "HardSwish"
                    ):
                        inp_c = producer_map.get(consumer.input[0])
                        out_c = consumer_map.get(consumer.output[0], [])
                        if (
                            inp_c
                            and inp_c.op_type in ("Linear", "MatMul", "Gemm")
                            and any(oc.op_type in ("Linear", "MatMul", "Gemm") for oc in out_c)
                        ):
                            is_ffn_1 = True
                            break
                    for out in consumer.output:
                        if out and out not in visited_chk:
                            q_chk.append(out)
            if is_ffn_1:
                continue

            used_merges.update({id(m1), id(m2)})
            final_out = m2.output[0]
            c_m2 = consumer_map.get(final_out, [])
            if len(c_m2) == 1 and c_m2[0].op_type in norm_ops:
                final_out = c_m2[0].output[0]

            forward_reachable: set[str] = set()
            q_fwd: collections.deque[str] = collections.deque([x_in])
            while q_fwd:
                c = q_fwd.popleft()
                if c in forward_reachable:
                    continue
                forward_reachable.add(c)
                if c == final_out:
                    continue
                for consumer in consumer_map.get(c, []):
                    for out in consumer.output:
                        if out and out not in forward_reachable:
                            q_fwd.append(out)

            backward_reachable: set[str] = set()
            q_bwd: collections.deque[str] = collections.deque([final_out])
            while q_bwd:
                c = q_bwd.popleft()
                if c in backward_reachable:
                    continue
                backward_reachable.add(c)
                if c == x_in:
                    continue
                p = producer_map.get(c)
                if p:
                    for inp in p.input:
                        if inp and inp not in backward_reachable:
                            q_bwd.append(inp)

            internal_tensors = forward_reachable & backward_reachable
            block_nodes = [
                n
                for n in graph.node
                if any(out in internal_tensors and out != x_in for out in n.output)
            ]
            if len(block_nodes) < 3:
                continue

            ffn_ops = [n for n in block_nodes if "FeedForward" in n.op_type]
            gated_ops = [n for n in block_nodes if "GatedUnit" in n.op_type]
            conv_ops = [n for n in block_nodes if n.op_type in ("Conv", "ConvTranspose")]
            has_attention_op = any(
                "Attention" in n.op_type or "Softmax" in n.op_type or "sdpa" in n.op_type.lower()
                for n in block_nodes
            )
            if (len(ffn_ops) >= 2 or len(gated_ops) >= 2 or conv_ops) and not has_attention_op:
                continue

            block_nodes.sort(key=lambda n: node_order.get(id(n), 0))
            detected_blocks.append({"output": final_out, "block_nodes": block_nodes})

        if not detected_blocks:
            return model

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        for idx, block in enumerate(detected_blocks):
            l_nodes = block["block_nodes"]
            out_y = block["output"]
            l_nodes_ids = {id(n) for n in l_nodes}
            ext_outs = [out_y]
            for sn in l_nodes:
                for out in sn.output:
                    if out and out != out_y and out not in ext_outs:
                        if out in graph_outputs or any(
                            id(c) not in l_nodes_ids for c in consumer_map.get(out, [])
                        ):
                            ext_outs.append(out)

            nodes_to_drop.update(l_nodes_ids)
            tb = SubgraphRewriter.lift_subgraph_to_node(
                model,
                l_nodes,
                ext_outs,
                base_op_type=rule.action.op_type,
                node_name=f"transformer_encoder_layer_{idx}",
                mode=mode,
                monomorphize=True,
                doc_string="Formal Transformer Encoder Block",
                node_doc_string=rule.description,
            )
            new_nodes.append(tb)

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("TransformerEncoderLayer Fusion: Fused %d layers", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Attention Key Padding Mask Generator Fusion
    # -------------------------------------------------------------------------
    def apply_attention_key_padding_mask_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse key padding mask Cast and Where into AttentionKeyPaddingMask."""
        rule = self.load_rule("attention_key_padding_mask_fusion")
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        input_names = {inp.name for inp in graph.input}
        new_nodes: list[onnx.NodeProto] = []
        nodes_to_drop: set[int] = set()

        for where_node in [n for n in graph.node if n.op_type == "Where"]:
            cond = where_node.input[0]
            producer = node_by_output.get(cond)
            source_input: str | None = None
            mask_sub: list[onnx.NodeProto] = []
            if producer and producer.op_type == "Cast" and producer.input[0] in input_names:
                source_input = producer.input[0]
                mask_sub = [producer]
            elif cond in input_names:
                source_input = cond
            if not source_input:
                continue

            where_consts = [
                c_n
                for inp in where_node.input[1:]
                if (c_n := node_by_output.get(inp)) is not None and c_n.op_type == "Constant"
            ]
            sub_nodes = mask_sub + where_consts + [where_node]
            sub_ids = {id(n) for n in sub_nodes}
            ext_outs = [where_node.output[0]]

            nodes_to_drop.update(
                id(n)
                for n in sub_nodes
                if any(out in ext_outs for out in n.output)
                or all(id(user) in sub_ids for out in n.output for user in consumer_map.get(out, []))
            )
            mask_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                ext_outs,
                base_op_type=rule.action.op_type,
                node_name=f"fused_attention_key_padding_mask_{len(new_nodes)}",
                mode=mode,
                external_inputs=[source_input],
                monomorphize=True,
                doc_string="Formal Attention Key Padding Mask Generator",
                node_doc_string=rule.description,
            )
            new_nodes.append(mask_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("AttentionKeyPaddingMask Fusion: Fused %d mask generators", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Grouped Query Attention (GQA) Head Broadcast Elimination
    # -------------------------------------------------------------------------
    def apply_grouped_query_attention_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Eliminate redundant KV head Expand/Reshape ops and fuse to GroupedQueryAttention."""
        graph = model.graph
        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        attn_nodes = [
            n
            for n in graph.node
            if n.op_type in ("MultiHeadAttention", "ScaledDotProductAttention", "SDPA", "Attention")
        ]
        nodes_to_drop: set[int] = set()

        def _unwrap_expand(n: onnx.NodeProto) -> tuple[str | None, list[onnx.NodeProto]]:
            if n.op_type == "Reshape":
                parent = node_by_output.get(n.input[0])
                if parent and parent.op_type == "Expand":
                    unsq = node_by_output.get(parent.input[0])
                    if unsq and unsq.op_type == "Unsqueeze":
                        return unsq.input[0], [n, parent, unsq]
            elif n.op_type == "Expand":
                unsq = node_by_output.get(n.input[0])
                if unsq and unsq.op_type == "Unsqueeze":
                    return unsq.input[0], [n, unsq]
            return None, []

        for attn in attn_nodes:
            if len(attn.input) < 3:
                continue
            k_cand, v_cand = node_by_output.get(attn.input[1]), node_by_output.get(attn.input[2])
            if not k_cand or not v_cand:
                continue
            k_raw, k_drop = _unwrap_expand(k_cand)
            v_raw, v_drop = _unwrap_expand(v_cand)
            if not (k_raw and v_raw):
                continue

            attn.input[1], attn.input[2] = k_raw, v_raw
            orig_op, orig_domain = attn.op_type, attn.domain
            was_mha = orig_op.startswith("MultiHeadAttention")
            if not any(op.domain == FUNCTION_DOMAIN for op in model.opset_import):
                model.opset_import.append(helper.make_opsetid(FUNCTION_DOMAIN, 1))

            if mode == "function_proto":
                if was_mha:
                    src_fn = next(
                        (f for f in model.functions if f.name == orig_op and f.domain == orig_domain),
                        None,
                    )
                    if src_fn is not None:
                        f_in, f_out, body = list(src_fn.input), list(src_fn.output), list(src_fn.node)
                        existing = next(
                            (
                                f
                                for f in model.functions
                                if f.name == "GroupedQueryAttention" and f.domain == FUNCTION_DOMAIN
                            ),
                            None,
                        )
                        fname = "GroupedQueryAttention"
                        if existing is not None and (
                            list(existing.input) != f_in
                            or list(existing.output) != f_out
                            or [n.op_type for n in existing.node] != [n.op_type for n in body]
                        ):
                            fp = compute_subgraph_fingerprint(body)
                            fname = build_monomorphized_op_type(
                                "GroupedQueryAttention", f"arity{len(f_in)}", fp
                            )
                        gqa_op = ensure_specialized_function_proto(
                            model=model,
                            domain=FUNCTION_DOMAIN,
                            fname=fname,
                            formal_inputs=f_in,
                            formal_outputs=f_out,
                            body_nodes=body,
                            doc_string="Formal Grouped Query Attention (GQA) Module",
                        ).name
                    else:
                        gqa_op = "GroupedQueryAttention"
                else:
                    from neuron_toolkit.compiler.rewriter import get_analysis_context

                    analysis = get_analysis_context(model, run_shape_inference=True)
                    q_sh = analysis.tensor_shapes.get(attn.input[0], [])
                    k_sh = analysis.tensor_shapes.get(k_raw, [])
                    num_kv_groups = 1
                    if (
                        len(q_sh) >= 2
                        and len(k_sh) >= 2
                        and isinstance(q_sh[1], int)
                        and isinstance(k_sh[1], int)
                        and k_sh[1] > 0
                        and q_sh[1] % k_sh[1] == 0
                    ):
                        num_kv_groups = q_sh[1] // k_sh[1]

                    has_mask = len(attn.input) >= 4
                    q_dtype_id = analysis.tensor_dtypes.get(attn.input[0], int(onnx.TensorProto.FLOAT))
                    np_dt = helper.tensor_dtype_to_np_dtype(q_dtype_id) if hasattr(helper, "tensor_dtype_to_np_dtype") else np.float32
                    body_nodes: list[onnx.NodeProto] = []
                    k_eff, v_eff = "K", "V"
                    if num_kv_groups > 1:
                        reps_arr = np.array([1, 1, num_kv_groups, 1, 1], dtype=np.int64)
                        ax_arr = np.array([2], dtype=np.int64)
                        target4_arr = np.array([0, int(q_sh[1]) if len(q_sh) >= 2 and isinstance(q_sh[1], int) else 0, -1, int(k_sh[-1]) if k_sh and isinstance(k_sh[-1], int) else -1], dtype=np.int64)
                        body_nodes.extend([
                            helper.make_node("Constant", [], ["gqa_ax"], value=numpy_helper.from_array(ax_arr, name="gqa_ax")),
                            helper.make_node("Constant", [], ["gqa_reps"], value=numpy_helper.from_array(reps_arr, name="gqa_reps")),
                            helper.make_node("Constant", [], ["gqa_sh4"], value=numpy_helper.from_array(target4_arr, name="gqa_sh4")),
                            helper.make_node("Unsqueeze", ["K", "gqa_ax"], ["k_u"]),
                            helper.make_node("Tile", ["k_u", "gqa_reps"], ["k_t"]),
                            helper.make_node("Reshape", ["k_t", "gqa_sh4"], ["k_exp"]),
                            helper.make_node("Unsqueeze", ["V", "gqa_ax"], ["v_u"]),
                            helper.make_node("Tile", ["v_u", "gqa_reps"], ["v_t"]),
                            helper.make_node("Reshape", ["v_t", "gqa_sh4"], ["v_exp"]),
                        ])
                        k_eff, v_eff = "k_exp", "v_exp"

                    body_nodes.append(helper.make_node("Transpose", [k_eff], ["k_tr"], perm=[0, 1, 3, 2]))
                    body_nodes.append(helper.make_node("MatMul", ["Q", "k_tr"], ["raw_scores"]))
                    d_k = q_sh[-1] if q_sh and isinstance(q_sh[-1], int) and q_sh[-1] > 0 else None
                    if d_k is not None:
                        scale_arr = np.array(1.0 / float(np.sqrt(d_k)), dtype=np_dt)
                        body_nodes.append(helper.make_node("Constant", [], ["scale"], value=numpy_helper.from_array(scale_arr, name="scale")))
                    else:
                        idx_arr = np.array(-1, dtype=np.int64)
                        body_nodes.extend([
                            helper.make_node("Shape", ["Q"], ["q_sh"]),
                            helper.make_node("Constant", [], ["idx_last"], value=numpy_helper.from_array(idx_arr, name="idx_last")),
                            helper.make_node("Gather", ["q_sh", "idx_last"], ["d_k_i64"], axis=0),
                            helper.make_node("Cast", ["d_k_i64"], ["d_k_f"], to=int(q_dtype_id)),
                            helper.make_node("Sqrt", ["d_k_f"], ["sqrt_dk"]),
                            helper.make_node("Reciprocal", ["sqrt_dk"], ["scale"]),
                        ])
                    body_nodes.append(helper.make_node("Mul", ["raw_scores", "scale"], ["scaled_scores"]))
                    sm_in = "scaled_scores"
                    if has_mask:
                        body_nodes.append(helper.make_node("Add", ["scaled_scores", "Mask"], ["masked_scores"]))
                        sm_in = "masked_scores"
                    body_nodes.append(helper.make_node("Softmax", [sm_in], ["probs"], axis=-1))
                    body_nodes.append(helper.make_node("MatMul", ["probs", v_eff], ["Y"]))

                    fn = ensure_specialized_function_proto(
                        model=model,
                        domain=FUNCTION_DOMAIN,
                        fname="GroupedQueryAttention",
                        formal_inputs=["Q", "K", "V", "Mask"] if has_mask else ["Q", "K", "V"],
                        formal_outputs=["Y"],
                        body_nodes=body_nodes,
                        doc_string="Canonical ONNX Grouped Query Attention",
                    )
                    del attn.attribute[:]
                    gqa_op = fn.name
                attn.op_type = gqa_op
                attn.domain = FUNCTION_DOMAIN
            else:
                attn.op_type = "GroupedQueryAttention"
                attn.domain = FUNCTION_DOMAIN
            nodes_to_drop.update(id(d) for d in k_drop + v_drop)

        if nodes_to_drop:
            surviving = [n for n in graph.node if id(n) not in nodes_to_drop]
            del graph.node[:]
            graph.node.extend(surviving)
            return self._finalize_dce(model)
        return model

    # -------------------------------------------------------------------------
    # Parallel Attention + MLP Block Fusion (Falcon / PaLM)
    # -------------------------------------------------------------------------
    def apply_parallel_transformer_block_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse parallel Attention and MLP branches sharing input/norm into ParallelTransformerBlock."""
        graph = model.graph
        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        def _get_branch_source(node: onnx.NodeProto) -> str | None:
            curr: onnx.NodeProto | None = node
            for _ in range(12):
                if not curr or not curr.input:
                    break
                p = node_by_output.get(curr.input[0])
                if not p:
                    return curr.input[0]
                if "Norm" in p.op_type:
                    return p.output[0]
                curr = p
            return curr.output[0] if curr else None

        for add2 in list(graph.node):
            if add2.op_type != "Add" or len(add2.input) != 2:
                continue
            cand0, cand1 = node_by_output.get(add2.input[0]), node_by_output.get(add2.input[1])
            if cand0 and cand0.op_type == "Add":
                add1, branch2 = cand0, add2.input[1]
            elif cand1 and cand1.op_type == "Add":
                add1, branch2 = cand1, add2.input[0]
            else:
                continue

            for res_cand, branch1 in ((add1.input[0], add1.input[1]), (add1.input[1], add1.input[0])):
                n_b1, n_b2 = node_by_output.get(branch1), node_by_output.get(branch2)
                if not n_b1 or not n_b2:
                    continue
                if "Attention" in n_b1.op_type or "SDPA" in n_b1.op_type:
                    attn_node, mlp_node = n_b1, n_b2
                elif "Attention" in n_b2.op_type or "SDPA" in n_b2.op_type:
                    attn_node, mlp_node = n_b2, n_b1
                else:
                    continue

                src_attn, src_mlp = _get_branch_source(attn_node), _get_branch_source(mlp_node)
                if not src_attn or src_attn != src_mlp:
                    continue

                mlp_ancestors: set[int] = set()
                q = [mlp_node]
                while q:
                    curr = q.pop()
                    mlp_ancestors.add(id(curr))
                    for inp in curr.input:
                        if (p := node_by_output.get(inp)) is not None and id(p) not in mlp_ancestors:
                            q.append(p)
                if id(add1) in mlp_ancestors:
                    continue

                sub_nodes: list[onnx.NodeProto] = []
                q_drop = [add2]
                visited_drop: set[int] = set()
                while q_drop:
                    curr = q_drop.pop()
                    if id(curr) in visited_drop:
                        continue
                    visited_drop.add(id(curr))
                    sub_nodes.append(curr)
                    for inp in curr.input:
                        if inp == res_cand:
                            continue
                        p = node_by_output.get(inp)
                        if p and p.op_type not in ("RMSNorm", "LayerNormalization", "RMSNormalization"):
                            q_drop.append(p)

                fused_block = SubgraphRewriter.lift_subgraph_to_node(
                    model,
                    sub_nodes,
                    [add2.output[0]],
                    base_op_type="ParallelTransformerBlock",
                    node_name=f"{add2.name or 'parallel'}_fused_parallel_block",
                    mode=mode,
                    monomorphize=False,
                    doc_string="Formal Falcon/PaLM Parallel Transformer Block",
                )
                new_nodes.append(fused_block)
                nodes_to_drop.update(visited_drop)
                break

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Mixture of Experts (MoE) Top-K Router & Dispatch Fusion
    # -------------------------------------------------------------------------
    def apply_moe_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Top-K router and parallel expert SwiGLU branches into unified MoEBlock."""
        graph = model.graph
        topk_nodes = [n for n in graph.node if n.op_type == "TopK"]
        if not topk_nodes:
            return model

        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        new_nodes: list[onnx.NodeProto] = []
        all_nodes_to_drop: set[int] = set()

        for topk in topk_nodes:
            if id(topk) in all_nodes_to_drop:
                continue
            frontier: collections.deque[str] = collections.deque(topk.output)
            visited_tensors = set(frontier)
            combine_cand = None
            downstream_nodes: list[onnx.NodeProto] = []
            while frontier:
                curr_t = frontier.popleft()
                for c_node in consumer_map.get(curr_t, []):
                    if c_node not in downstream_nodes:
                        downstream_nodes.append(c_node)
                        for c_out in c_node.output:
                            if c_out and c_out not in visited_tensors:
                                visited_tensors.add(c_out)
                                frontier.append(c_out)
                    if c_node.op_type in ("Add", "ReduceSum") and len(downstream_nodes) >= 2:
                        combine_cand = c_node
            if not combine_cand:
                continue

            stop_tensors = {inp for inp in topk.input if inp}
            downstream_ids = {id(dn) for dn in downstream_nodes} | {id(topk)}
            sub_nodes: list[onnx.NodeProto] = []
            b_visited: set[int] = set()
            b_queue: collections.deque[onnx.NodeProto] = collections.deque([combine_cand])
            while b_queue:
                cn = b_queue.popleft()
                if id(cn) in b_visited:
                    continue
                b_visited.add(id(cn))
                sub_nodes.append(cn)
                for inp in cn.input:
                    if not inp or inp in stop_tensors:
                        continue
                    parent = node_by_output.get(inp)
                    if parent and id(parent) not in b_visited and id(parent) in downstream_ids:
                        b_queue.append(parent)
            if id(topk) not in b_visited:
                sub_nodes.append(topk)
                b_visited.add(id(topk))

            out_name = combine_cand.output[0]
            if any(
                out in graph_outputs or any(id(c) not in b_visited for c in consumer_map.get(out, []))
                for sn in sub_nodes
                for out in sn.output
                if out and out != out_name
            ):
                continue
            if len(sub_nodes) >= len(graph.node) or len(sub_nodes) <= 1:
                continue

            moe_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [out_name],
                base_op_type="MoEBlock",
                node_name=f"moe_block_{out_name}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal Mixture of Experts (MoE) Block",
            )
            new_nodes.append(moe_node)
            all_nodes_to_drop.update(b_visited)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, all_nodes_to_drop, new_nodes)
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Differential Transformer Dual-Softmax Subtraction Fusion
    # -------------------------------------------------------------------------
    def apply_differential_attention_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse dual attention softmax subtraction (A1 - lambda * A2) * V into DifferentialAttention."""
        graph = model.graph
        node_by_output, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for sub_n in graph.node:
            if sub_n.op_type != "Sub" or len(sub_n.input) != 2:
                continue
            in0, in1 = node_by_output.get(sub_n.input[0]), node_by_output.get(sub_n.input[1])
            if not in0 or not in1:
                continue
            sm1 = in0 if in0.op_type == "Softmax" else None
            sm2 = in1 if in1.op_type == "Softmax" else None
            if sm2 is None and in1.op_type == "Mul":
                sm2 = next(
                    (node_by_output.get(mi) for mi in in1.input if (p := node_by_output.get(mi)) and p.op_type == "Softmax"),
                    None,
                )
            if not (sm1 and sm2):
                continue

            v_matmuls = [c for c in consumer_map.get(sub_n.output[0], []) if c.op_type == "MatMul"]
            if not v_matmuls:
                continue
            mm_v = v_matmuls[0]
            diff_inputs = [sm1.input[0], sm2.input[0], mm_v.input[1]]
            if in1.op_type == "Mul":
                for mul_in in in1.input:
                    p = node_by_output.get(mul_in)
                    if not (p and p.op_type == "Softmax"):
                        diff_inputs.append(mul_in)
                        break
            new_nodes.append(
                helper.make_node(
                    "DifferentialAttention",
                    inputs=diff_inputs,
                    outputs=[mm_v.output[0]],
                    name=f"{mm_v.name}_diff_attn",
                    domain=FUNCTION_DOMAIN,
                )
            )
            nodes_to_drop.update({id(sub_n), id(mm_v), id(sm1), id(sm2)})

        if not new_nodes:
            return model

        if mode == "function_proto":
            for dn in new_nodes:
                has_lam = len(dn.input) > 3
                diff_body: list[onnx.NodeProto] = [
                    helper.make_node("Softmax", ["s1"], ["p1"], axis=-1),
                    helper.make_node("Softmax", ["s2"], ["p2"], axis=-1),
                ]
                if has_lam:
                    diff_body.append(helper.make_node("Mul", ["p2", "lam"], ["p2_scaled"]))
                else:
                    lam_arr = np.array(0.8, dtype=np.float32)
                    diff_body.append(helper.make_node("Constant", [], ["lam_c"], value=numpy_helper.from_array(lam_arr, name="lam_c")))
                    diff_body.append(helper.make_node("Mul", ["p2", "lam_c"], ["p2_scaled"]))
                diff_body.extend([
                    helper.make_node("Sub", ["p1", "p2_scaled"], ["diff"]),
                    helper.make_node("MatMul", ["diff", "v"], ["y"]),
                ])
                fn = ensure_specialized_function_proto(
                    model=model,
                    domain=FUNCTION_DOMAIN,
                    fname="DifferentialAttention",
                    formal_inputs=["s1", "s2", "v", "lam"] if has_lam else ["s1", "s2", "v"],
                    formal_outputs=["y"],
                    body_nodes=diff_body,
                    doc_string="Canonical ONNX Differential Attention",
                )
                dn.op_type = fn.name

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # DeepSeek Multi-Head Latent Attention (MLA) Full Macro Fusion
    # -------------------------------------------------------------------------
    def apply_deepseek_mla_macro_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse DeepSeek MLA low-rank projections and downstream attention into MultiHeadLatentAttention."""
        graph = model.graph
        mla_kv = [n for n in graph.node if n.op_type == "MultiHeadLatentAttention_KVProjection"]
        mha = [
            n
            for n in graph.node
            if n.op_type in ("MultiHeadAttention", "ScaledDotProductAttention", "Attention")
        ]
        if not mla_kv or not mha:
            return model

        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        mha_ids = {id(n) for n in mha}
        new_nodes: list[onnx.NodeProto] = []
        all_nodes_to_drop: set[int] = set()

        for kv in mla_kv:
            if id(kv) in all_nodes_to_drop:
                continue
            attn_node = None
            queue: collections.deque[str] = collections.deque(kv.output)
            visited_tensors = set(queue)
            while queue and attn_node is None:
                t = queue.popleft()
                for c in consumer_map.get(t, []):
                    if id(c) in mha_ids:
                        attn_node = c
                        break
                    for c_out in c.output:
                        if c_out not in visited_tensors:
                            visited_tensors.add(c_out)
                            queue.append(c_out)
            if not attn_node or id(attn_node) in all_nodes_to_drop:
                continue

            out_proj = next(
                (
                    c
                    for out in attn_node.output
                    for c in consumer_map.get(out, [])
                    if c.op_type in ("Linear", "Gemm", "MatMul")
                ),
                None,
            )
            terminal_node = out_proj or attn_node
            out_name = terminal_node.output[0]

            sub_nodes, is_closed = SubgraphRewriter.extract_closed_subgraph(
                [terminal_node],
                stop_tensors=set(kv.input),
                node_by_output=node_by_output,
                consumer_map=consumer_map,
                graph_outputs=graph_outputs,
                allowed_exit_tensors={out_name},
                max_nodes=256,
            )
            if not sub_nodes or not is_closed or any(id(sn) in all_nodes_to_drop for sn in sub_nodes):
                continue

            mla_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [out_name],
                base_op_type="MultiHeadLatentAttention",
                node_name=f"fused_mla_{out_name}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal DeepSeek Multi-Head Latent Attention",
            )
            new_nodes.append(mla_node)
            all_nodes_to_drop.update(id(sn) for sn in sub_nodes)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, all_nodes_to_drop, new_nodes)
        return self._finalize_dce(model)


# Guard alias for unused import linters if needed
_ = canonicalize_subgraph_nodes
