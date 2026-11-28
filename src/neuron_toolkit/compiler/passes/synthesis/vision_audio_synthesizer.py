"""Vision, Audio & SSM Composite Macro-Synthesis Mixin."""

from __future__ import annotations

import collections
import logging
from typing import Any

import onnx
from onnx import helper

from neuron_toolkit.compiler.architectures.fingerprint import (
    FUNCTION_DOMAIN,
    ensure_specialized_function_proto,
)
from neuron_toolkit.compiler.rewriter import SubgraphRewriter
from neuron_toolkit.pattern.detector import PatternDetector
from neuron_toolkit.pattern.dsl import Pattern

log = logging.getLogger(__name__)


class _VisionAudioMacroMixin:
    """Mixin implementing ResNet, SqueezeExcitation, Swin, ViT, Mamba SSM, and Audio macro passes."""

    def load_rule(self, rule_id: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    def _finalize_dce(self, model: onnx.ModelProto) -> onnx.ModelProto:  # pragma: no cover
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Squeeze-and-Excitation (SE) Block Fusion
    # -------------------------------------------------------------------------
    def apply_squeeze_excitation_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse GAP -> FC1 -> Relu -> FC2 -> Sigmoid -> Mul into SqueezeExcitation."""
        rule = self.load_rule("squeeze_excitation_fusion")
        graph = model.graph
        node_by_output, _, _, _ = SubgraphRewriter.build_graph_maps(graph)
        fc_ops = ("Conv", "Linear", "Gemm", "MatMul")

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []

        for mul_node in graph.node:
            if mul_node.op_type != "Mul" or len(mul_node.input) != 2 or id(mul_node) in nodes_to_drop:
                continue
            in0, in1 = mul_node.input[0], mul_node.input[1]
            p0, p1 = node_by_output.get(in0), node_by_output.get(in1)
            if p0 and p0.op_type == "Sigmoid":
                sig_node, x_in = p0, in1
            elif p1 and p1.op_type == "Sigmoid":
                sig_node, x_in = p1, in0
            else:
                continue

            fc2_node = node_by_output.get(sig_node.input[0]) if sig_node.input else None
            if not fc2_node or fc2_node.op_type not in fc_ops or not fc2_node.input:
                continue
            act_node = node_by_output.get(fc2_node.input[0])
            if not act_node or act_node.op_type != "Relu" or not act_node.input:
                continue
            fc1_node = node_by_output.get(act_node.input[0])
            if not fc1_node or fc1_node.op_type not in fc_ops or not fc1_node.input:
                continue
            gap_node = node_by_output.get(fc1_node.input[0])
            if not gap_node or gap_node.op_type not in ("GlobalAveragePool", "ReduceMean") or not gap_node.input:
                continue
            if gap_node.input[0] != x_in:
                continue

            matched_sub = [gap_node, fc1_node, act_node, fc2_node, sig_node, mul_node]
            nodes_to_drop.update(id(n_m) for n_m in matched_sub)

            se_inputs = [x_in]
            if gap_node.op_type == "ReduceMean" and len(gap_node.input) > 1 and gap_node.input[1]:
                se_inputs.append(gap_node.input[1])
            for fc in (fc1_node, fc2_node):
                se_inputs.extend(inp for inp in fc.input[1:] if inp)

            se_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                matched_sub,
                [mul_node.output[0]],
                base_op_type=rule.action.op_type,
                node_name=f"{mul_node.name}_fused_{rule.rule_id}",
                mode=mode,
                external_inputs=se_inputs,
                monomorphize=False,
                doc_string="Formal Squeeze-and-Excitation Channel Attention Block",
                node_doc_string=rule.description,
            )
            new_nodes.append(se_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("SqueezeExcitation Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Pre-Activation ResNet Residual Block Fusion
    # -------------------------------------------------------------------------
    def apply_preactivation_resnet_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto", *, parametric: bool = True
    ) -> onnx.ModelProto:
        """Fuse Pre-Activation ResNet blocks: BN -> Conv -> ReLU -> BN -> Conv + Add [-> Relu]."""
        rule = self.load_rule("preactivation_resnet_fusion")
        graph = model.graph
        producer_map, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)

        matched_blocks: list[tuple[onnx.NodeProto, ...]] = []
        used_ids: set[int] = set()

        for add_node in graph.node:
            if add_node.op_type != "Add" or len(add_node.input) < 2 or id(add_node) in used_ids:
                continue
            in_a, in_b = add_node.input[0], add_node.input[1]
            for f_out, x_in in ((in_a, in_b), (in_b, in_a)):
                conv2 = producer_map.get(f_out)
                if not conv2 or conv2.op_type != "Conv" or not conv2.input:
                    continue
                bn2 = producer_map.get(conv2.input[0])
                if not bn2 or bn2.op_type != "BatchNormalization" or not bn2.input:
                    continue
                relu1 = producer_map.get(bn2.input[0])
                if not relu1 or relu1.op_type != "Relu" or not relu1.input:
                    continue
                conv1 = producer_map.get(relu1.input[0])
                if not conv1 or conv1.op_type != "Conv" or not conv1.input:
                    continue
                bn1 = producer_map.get(conv1.input[0])
                if not bn1 or bn1.op_type != "BatchNormalization" or not bn1.input or bn1.input[0] != x_in:
                    continue
                if any(t in graph_outputs for t in (conv1.output[0], relu1.output[0], bn2.output[0], conv2.output[0])):
                    continue

                block = (bn1, conv1, relu1, bn2, conv2, add_node)
                matched_blocks.append(block)
                used_ids.update(id(sn) for sn in block)
                break

        if not matched_blocks:
            return model

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        for bn1_n, conv1_n, relu1_n, bn2_n, conv2_n, add_n in matched_blocks:
            add_consumers = consumer_map.get(add_n.output[0], [])
            relu2_n = (
                add_consumers[0]
                if len(add_consumers) == 1
                and add_consumers[0].op_type == "Relu"
                and add_n.output[0] not in graph_outputs
                else None
            )
            sub_nodes = [bn1_n, conv1_n, relu1_n, bn2_n, conv2_n, add_n] + ([relu2_n] if relu2_n else [])
            exit_node = relu2_n or add_n
            nodes_to_drop.update(id(sn) for sn in sub_nodes)
            res_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [exit_node.output[0]],
                base_op_type=rule.action.op_type,
                node_name=f"{exit_node.name}_fused_{rule.rule_id}",
                mode=mode,
                monomorphize=True,
                parametric=parametric,
                doc_string="Formal Pre-Activation ResNet Residual Block",
                node_doc_string=rule.description,
            )
            new_nodes.append(res_node)

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("PreActivation ResNet Fusion: Fused %d ResidualBlock instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Audio LogMel Dynamic Range Compressor Fusion
    # -------------------------------------------------------------------------
    def apply_audio_logmel_compressor_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse Clip -> Div -> Log -> Div -> Mul -> Add -> Clip into AudioLogMelCompressor."""
        rule = self.load_rule("audio_logmel_compressor_fusion")
        c1 = Pattern.op("Clip").capture("c1")
        d1 = Pattern.op("Div", c1).capture("d1")
        l1 = Pattern.op("Log", d1).capture("l1")
        d2 = Pattern.op("Div", l1).capture("d2")
        m1 = Pattern.op("Mul", d2).capture("m1")
        a1 = Pattern.op("Add", m1).capture("a1")
        c2 = Pattern.op("Clip", a1).capture("c2")

        matches = PatternDetector(model, infer_shapes=False).find_all(c2)
        if not matches:
            return model

        nodes_to_drop: set[int] = set()
        new_nodes: list[onnx.NodeProto] = []
        for match in matches:
            sub_nodes = [
                match.bindings.get(k) for k in ("c1", "d1", "l1", "d2", "m1", "a1", "c2")
            ]
            if any(sn is None for sn in sub_nodes):
                continue
            typed_sub: list[onnx.NodeProto] = [sn for sn in sub_nodes if sn is not None]
            c2_node = typed_sub[-1]
            nodes_to_drop.update(id(sn) for sn in typed_sub)
            comp_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                typed_sub,
                [c2_node.output[0]],
                base_op_type=rule.action.op_type,
                node_name=f"{c2_node.name}_fused_{rule.rule_id}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal Audio Log-Mel Dynamic Range Compression Pipeline",
                node_doc_string=rule.description,
            )
            new_nodes.append(comp_node)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, new_nodes)
        log.info("Audio LogMel Compressor Fusion: Fused %d instances", len(new_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Multi-Task Audio Decoder Head Fusion
    # -------------------------------------------------------------------------
    def apply_multi_task_audio_head_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse post-body multi-branch feature extractor and prediction heads into MultiTaskDecoderHead."""
        graph = model.graph
        if len(graph.output) < 2:
            return model

        rule = self.load_rule("multi_task_audio_head_fusion")
        _, consumer_map, _, _ = SubgraphRewriter.build_graph_maps(graph)
        extractor_ops = {
            "Conv", "BatchNormalization", "Linear", "Gemm", "MatMul",
            "InstanceNormalization", "LayerNormalization", "Relu", "Gelu",
        }

        candidate_entry_tensors: list[tuple[str, list[str]]] = []
        for out_t, consumers in consumer_map.items():
            if sum(1 for c in consumers if c.op_type in extractor_ops) < 2:
                continue
            visited = {out_t}
            q: collections.deque[str] = collections.deque([out_t])
            while q:
                curr = q.popleft()
                for c in consumer_map.get(curr, []):
                    for co in c.output:
                        if co not in visited:
                            visited.add(co)
                            q.append(co)
            reached_outs = [o.name for o in graph.output if o.name in visited]
            if len(reached_outs) >= 2:
                candidate_entry_tensors.append((out_t, reached_outs))

        if not candidate_entry_tensors:
            return model

        node_order = {out: idx for idx, n in enumerate(graph.node) for out in n.output}
        candidate_entry_tensors.sort(key=lambda item: (-len(item[1]), node_order.get(item[0], 999999)))
        entry_tensor, target_outputs = candidate_entry_tensors[0]

        visited = {entry_tensor}
        post_nodes: list[onnx.NodeProto] = []
        nodes_to_drop: set[int] = set()
        for n in graph.node:
            if any(inp in visited for inp in n.input):
                post_nodes.append(n)
                nodes_to_drop.add(id(n))
                visited.update(out for out in n.output if out)
        if not post_nodes:
            return model

        consumed_inputs = {inp for n in post_nodes for inp in n.input}
        const_nodes = [
            n
            for n in graph.node
            if n.op_type == "Constant" and n.output and n.output[0] in consumed_inputs
        ]
        nodes_to_drop.update(id(cn) for cn in const_nodes)
        all_fn_nodes = const_nodes + post_nodes
        external_inputs = SubgraphRewriter.collect_external_inputs(all_fn_nodes)

        if not any(op.domain == FUNCTION_DOMAIN for op in model.opset_import):
            model.opset_import.append(helper.make_opsetid(FUNCTION_DOMAIN, 1))

        op_type = rule.action.op_type
        if mode == "function_proto":
            op_type = ensure_specialized_function_proto(
                model=model,
                domain=FUNCTION_DOMAIN,
                fname=op_type,
                formal_inputs=external_inputs,
                formal_outputs=target_outputs,
                body_nodes=all_fn_nodes,
                doc_string="Formal Multi-Task Decoder Head Composite",
            ).name

        fused_node = helper.make_node(
            op_type,
            inputs=external_inputs,
            outputs=target_outputs,
            name="multi_task_decoder_head",
            domain=FUNCTION_DOMAIN,
            doc_string=rule.description,
        )
        model = SubgraphRewriter.replace_nodes_topologically(model, nodes_to_drop, [fused_node])
        log.info("Multi-Task Audio Decoder Head Fusion: Fused %d post-body nodes", len(all_fn_nodes))
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Mamba Selective SSM Recurrent Scan Fusion
    # -------------------------------------------------------------------------
    def apply_mamba_ssm_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse selective state space model recurrent loop into MambaSSM."""
        graph = model.graph
        ssm_nodes = [n for n in graph.node if n.op_type in ("SelectiveScan", "Mamba", "SSMScan")]
        exp_nodes = [n for n in graph.node if n.op_type == "Exp"]
        softplus_nodes = [n for n in graph.node if n.op_type == "Softplus"]
        concat_nodes = [n for n in graph.node if n.op_type == "Concat"]

        if not ssm_nodes:
            if not (softplus_nodes and len(exp_nodes) >= 2 and concat_nodes):
                return model
            targets = concat_nodes
        else:
            targets = ssm_nodes

        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        norm_bounds = {
            "RMSNorm", "RMSNormalization", "LayerNorm", "LayerNormalization",
            "SkipLayerNormalization", "SkipSimplifiedLayerNormalization", "MambaSSM",
        }
        new_nodes: list[onnx.NodeProto] = []
        all_nodes_to_drop: set[int] = set()

        for target in targets:
            if id(target) in all_nodes_to_drop:
                continue
            out_proj = next(
                (
                    c
                    for out in target.output
                    for c in consumer_map.get(out, [])
                    if c.op_type in ("Linear", "Gemm", "MatMul")
                ),
                None,
            )
            terminal_node = out_proj or target
            out_name = terminal_node.output[0]

            stop_tensors: set[str] = set()
            probe_q: collections.deque[str] = collections.deque(terminal_node.input)
            probe_seen = set(probe_q)
            probe_steps = 0
            while probe_q and probe_steps < 200:
                probe_steps += 1
                t = probe_q.popleft()
                p = node_by_output.get(t)
                if p is None:
                    continue
                if p.op_type in norm_bounds or t in graph_outputs:
                    stop_tensors.add(t)
                    continue
                for pinp in p.input:
                    if pinp and pinp not in probe_seen:
                        probe_seen.add(pinp)
                        probe_q.append(pinp)

            sub_nodes, is_closed = SubgraphRewriter.extract_closed_subgraph(
                [terminal_node],
                stop_tensors=stop_tensors,
                node_by_output=node_by_output,
                consumer_map=consumer_map,
                graph_outputs=graph_outputs,
                allowed_exit_tensors={out_name},
                max_nodes=256,
            )
            if not sub_nodes or not is_closed or any(id(sn) in all_nodes_to_drop for sn in sub_nodes):
                continue

            mamba_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [out_name],
                base_op_type="MambaSSM",
                node_name=f"fused_mamba_ssm_{out_name}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal Mamba Selective State Space Model (SSM)",
            )
            new_nodes.append(mamba_node)
            all_nodes_to_drop.update(id(sn) for sn in sub_nodes)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, all_nodes_to_drop, new_nodes)
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Swin Shifted Window Attention & Cyclic Roll Fusion
    # -------------------------------------------------------------------------
    def apply_shifted_window_attention_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse 2D cyclic roll shift and window self-attention into ShiftedWindowAttention."""
        graph = model.graph
        sdpa_nodes = [n for n in graph.node if "Attention" in n.op_type or "SDPA" in n.op_type]
        slice_nodes = [n for n in graph.node if n.op_type == "Slice"]
        concat_nodes = [n for n in graph.node if n.op_type == "Concat"]
        if not sdpa_nodes or len(slice_nodes) < 4 or len(concat_nodes) < 2:
            return model

        slice_outs = {out for sn in slice_nodes for out in sn.output if out}
        roll_concats = [
            cn for cn in concat_nodes if sum(1 for inp in cn.input if inp in slice_outs) >= 2
        ]
        roll_concat_ids = {id(cn) for cn in roll_concats}
        if len(roll_concats) < 2:
            return model

        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        new_nodes: list[onnx.NodeProto] = []
        all_nodes_to_drop: set[int] = set()

        for sdpa in sdpa_nodes:
            if id(sdpa) in all_nodes_to_drop:
                continue
            b_queue: collections.deque[str] = collections.deque(sdpa.input)
            visited_b = set(b_queue)
            found_pre_rolls: list[onnx.NodeProto] = []
            while b_queue:
                t = b_queue.popleft()
                p = node_by_output.get(t)
                if p:
                    if id(p) in roll_concat_ids:
                        found_pre_rolls.append(p)
                        continue
                    for inp in p.input:
                        if inp not in visited_b:
                            visited_b.add(inp)
                            b_queue.append(inp)

            f_queue: collections.deque[str] = collections.deque(sdpa.output)
            visited_f = set(f_queue)
            found_post_rolls: list[onnx.NodeProto] = []
            while f_queue:
                t = f_queue.popleft()
                for c in consumer_map.get(t, []):
                    if id(c) in roll_concat_ids:
                        found_post_rolls.append(c)
                    for c_out in c.output:
                        if c_out not in visited_f:
                            visited_f.add(c_out)
                            f_queue.append(c_out)

            if not found_pre_rolls or not found_post_rolls:
                continue

            post_roll = found_post_rolls[-1]
            out_proj = next(
                (
                    c
                    for out in post_roll.output
                    for c in consumer_map.get(out, [])
                    if c.op_type in ("Linear", "Gemm", "MatMul")
                ),
                None,
            )
            terminal_node = out_proj or post_roll
            out_name = terminal_node.output[0]

            stop_tensors: set[str] = set()
            for pr in found_pre_rolls:
                for inp in pr.input:
                    p_slice = node_by_output.get(inp)
                    if p_slice and p_slice.op_type == "Slice" and p_slice.input:
                        stop_tensors.add(p_slice.input[0])
                    elif inp:
                        stop_tensors.add(inp)

            sub_nodes, is_closed = SubgraphRewriter.extract_closed_subgraph(
                [terminal_node],
                stop_tensors=stop_tensors,
                node_by_output=node_by_output,
                consumer_map=consumer_map,
                graph_outputs=graph_outputs,
                allowed_exit_tensors={out_name},
                max_nodes=256,
            )
            if not sub_nodes or not is_closed or any(id(sn) in all_nodes_to_drop for sn in sub_nodes):
                continue

            swin_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [out_name],
                base_op_type="ShiftedWindowAttention",
                node_name=f"fused_swin_window_attn_{out_name}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal Swin Shifted Window Attention",
            )
            new_nodes.append(swin_node)
            all_nodes_to_drop.update(id(sn) for sn in sub_nodes)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, all_nodes_to_drop, new_nodes)
        return self._finalize_dce(model)

    # -------------------------------------------------------------------------
    # Vision Transformer (ViT) Patch Embedding & CLS Token Fusion
    # -------------------------------------------------------------------------
    def apply_vit_patch_embedding_fusion(
        self, model: onnx.ModelProto, mode: str = "function_proto"
    ) -> onnx.ModelProto:
        """Fuse patch conv, [CLS] token prepend, and positional embedding into ViTPatchEmbedding."""
        graph = model.graph
        conv_nodes = [n for n in graph.node if n.op_type == "Conv"]
        add_nodes = [n for n in graph.node if n.op_type in ("Add", "SkipLayerNormalization")]
        if not conv_nodes or not add_nodes:
            return model

        vit_convs = []
        for c in conv_nodes:
            strides = [a for a in c.attribute if a.name == "strides"]
            kernels = [a for a in c.attribute if a.name == "kernel_shape"]
            if strides and kernels and len(strides[0].ints) >= 2:
                if strides[0].ints[0] >= 2 and strides[0].ints == kernels[0].ints:
                    vit_convs.append(c)
        if not vit_convs:
            return model

        node_by_output, consumer_map, _, graph_outputs = SubgraphRewriter.build_graph_maps(graph)
        new_nodes: list[onnx.NodeProto] = []
        all_nodes_to_drop: set[int] = set()

        for vit_conv in vit_convs:
            if id(vit_conv) in all_nodes_to_drop:
                continue
            vit_add = None
            frontier = {vit_conv.output[0]}
            visited_tensors = set(frontier)
            for _ in range(6):
                next_frontier: set[str] = set()
                for t_name in frontier:
                    for c in consumer_map.get(t_name, []):
                        if c.op_type in ("Add", "SkipLayerNormalization"):
                            vit_add = c
                            break
                        if c.op_type in ("Reshape", "Transpose", "Flatten", "Unsqueeze", "Squeeze", "Identity", "Concat"):
                            for out in c.output:
                                if out not in visited_tensors:
                                    visited_tensors.add(out)
                                    next_frontier.add(out)
                    if vit_add:
                        break
                if vit_add or not next_frontier:
                    break
                frontier = next_frontier

            if not vit_add or id(vit_add) in all_nodes_to_drop:
                continue

            sub_nodes, is_closed = SubgraphRewriter.extract_closed_subgraph(
                [vit_add],
                stop_tensors=set(vit_conv.input),
                node_by_output=node_by_output,
                consumer_map=consumer_map,
                graph_outputs=graph_outputs,
                allowed_exit_tensors={vit_add.output[0]},
                max_nodes=128,
            )
            if not sub_nodes or not is_closed:
                continue

            vit_node = SubgraphRewriter.lift_subgraph_to_node(
                model,
                sub_nodes,
                [vit_add.output[0]],
                base_op_type="ViTPatchEmbedding",
                node_name=f"fused_vit_patch_embed_{len(new_nodes)}",
                mode=mode,
                monomorphize=False,
                doc_string="Formal Vision Transformer (ViT) Patch Embedding",
            )
            new_nodes.append(vit_node)
            all_nodes_to_drop.update(id(sn) for sn in sub_nodes)

        if not new_nodes:
            return model

        model = SubgraphRewriter.replace_nodes_topologically(model, all_nodes_to_drop, new_nodes)
        return self._finalize_dce(model)
