"""Stage 1 Algebraic E-Graph Canonicalization Pass."""

from __future__ import annotations

import logging

import onnx
from onnx import helper

from neuron_toolkit.compiler.base import CompilerContext, Pass
from neuron_toolkit.compiler.rewriter import SubgraphRewriter, get_analysis_context
from neuron_toolkit.egraph.core import EClassId, EGraph, ENode
from neuron_toolkit.egraph.cost import NodeCountCostModel
from neuron_toolkit.egraph.extractor import Extractor
from neuron_toolkit.egraph.rules import (
    DivReciprocalRule,
    DoubleUnaryRule,
    IdentityRule,
    saturate,
)

log = logging.getLogger("neuron_toolkit.compiler.egraph_canonicalizer")

_ALGEBRAIC_OPS = frozenset({"Add", "Sub", "Mul", "Div", "Reciprocal", "Neg", "Identity"})


class EGraphCanonicalizer(Pass):
    """Apply safe E-Graph equality saturation to algebraic Stage 1 ONNX subgraphs."""

    @property
    def name(self) -> str:
        return "egraph_canonicalization"

    @property
    def category(self) -> str:
        return "canonicalization"

    def run(self, model: onnx.ModelProto, context: CompilerContext) -> onnx.ModelProto:
        nodes_before = len(model.graph.node)
        model = self.apply_algebraic_saturation(model, context)
        context.record_pass(self.name, nodes_before, len(model.graph.node))
        return model

    def apply_algebraic_saturation(
        self, model: onnx.ModelProto, context: CompilerContext | None = None
    ) -> onnx.ModelProto:
        """Canonicalize scalar identities, involutions, and Reciprocal*Mul via EGraph."""
        graph = model.graph
        if not any(n.op_type in _ALGEBRAIC_OPS and n.domain in ("", "ai.onnx") for n in graph.node):
            return model

        analysis = get_analysis_context(model, context, run_shape_inference=False)
        init_arrays = analysis.init_arrays
        graph_outputs = analysis.graph_outputs

        eg = EGraph()
        tensor_to_class: dict[str, EClassId] = {}
        class_to_tensor: dict[EClassId, str] = {}
        var_tensor_by_cid: dict[EClassId, str] = {}

        def _get_or_add_var(t_name: str) -> EClassId:
            if t_name in tensor_to_class:
                return eg.find(tensor_to_class[t_name])
            if t_name in init_arrays:
                arr = init_arrays[t_name]
                # Only treat true scalars / 1-element constants as algebraic identity scalars
                # so rank/shape broadcasting is strictly preserved.
                if arr.ndim == 0 or arr.shape == (1,):
                    attrs: list[tuple[str, object]] = [
                        ("name", t_name),
                        ("value", float(arr.item())),
                    ]
                    cid = eg.add(ENode(op="Const", children=(), attrs=tuple(attrs)))
                    tensor_to_class[t_name] = cid
                    var_tensor_by_cid[eg.find(cid)] = t_name
                    return cid
            cid = eg.add(ENode(op="Var", children=(), attrs=(("name", t_name),)))
            tensor_to_class[t_name] = cid
            var_tensor_by_cid[eg.find(cid)] = t_name
            return cid

        algebraic_nodes_by_out: dict[str, onnx.NodeProto] = {}
        for n in graph.node:
            if n.op_type in _ALGEBRAIC_OPS and n.domain in ("", "ai.onnx") and n.output:
                child_ids = tuple(_get_or_add_var(inp) for inp in n.input if inp)
                if len(child_ids) != len(n.input):
                    continue
                if n.op_type == "Identity" and len(child_ids) == 1:
                    tensor_to_class[n.output[0]] = child_ids[0]
                    continue
                cid = eg.add(ENode(op=n.op_type, children=child_ids))
                tensor_to_class[n.output[0]] = cid
                class_to_tensor[eg.find(cid)] = n.output[0]
                algebraic_nodes_by_out[n.output[0]] = n

        if not algebraic_nodes_by_out:
            return model

        has_dyn_quant = any(n.op_type == "DynamicQuantizeLinear" for n in graph.node)
        rules = [
            IdentityRule("Add", 0.0),
            IdentityRule("Mul", 1.0),
            IdentityRule("Sub", 0.0),
            IdentityRule("Div", 1.0),
            DoubleUnaryRule("Neg"),
            DoubleUnaryRule("Reciprocal"),
        ]
        if not has_dyn_quant:
            rules.append(DivReciprocalRule())
        stats = saturate(
            eg,
            rules=rules,
            max_iterations=4,
            node_limit=8000,
        )
        if stats["total_unions"] == 0:
            return model

        extractor = Extractor(eg, NodeCountCostModel())
        class_outputs: dict[EClassId, list[str]] = {}
        for out_name in algebraic_nodes_by_out:
            can_cid = eg.find(tensor_to_class[out_name])
            class_outputs.setdefault(can_cid, []).append(out_name)

        class_canonical_out: dict[EClassId, str] = {}
        for can_cid, outs in class_outputs.items():
            _c_cost, c_best = extractor.find_best(can_cid)
            if c_best.op == "Div":
                # Div is re-synthesized from smaller sub-expressions (safe to target graph_outputs)
                class_canonical_out[can_cid] = next(
                    (o for o in outs if o in graph_outputs), outs[0]
                )
            else:
                # Non-synthesized equivalence classes MUST pick topological earliest producer outs[0]
                # so downstream consumers never form a self-loop back-edge.
                class_canonical_out[can_cid] = outs[0]

        rewrites: dict[str, str] = {}
        replaced_nodes: list[onnx.NodeProto] = []
        new_nodes: list[onnx.NodeProto] = []
        materialized_classes: set[EClassId] = set()

        for out_name, orig_node in algebraic_nodes_by_out.items():
            cid = eg.find(tensor_to_class[out_name])
            _cost, best = extractor.find_best(cid)
            if best.op == "Var":
                src_tensor = dict(best.attrs).get("name")
                if (
                    isinstance(src_tensor, str)
                    and src_tensor
                    and src_tensor != out_name
                    and out_name not in graph_outputs
                ):
                    src_dtype = analysis.tensor_dtypes.get(src_tensor)
                    out_dtype = analysis.tensor_dtypes.get(out_name)
                    src_shape = analysis.tensor_shapes.get(src_tensor)
                    out_shape = analysis.tensor_shapes.get(out_name)
                    shape_ok = (
                        src_shape is None
                        or out_shape is None
                        or len(src_shape) == len(out_shape)
                    )
                    if shape_ok and (
                        src_dtype is None or out_dtype is None or src_dtype == out_dtype
                    ):
                        rewrites[out_name] = src_tensor
                        replaced_nodes.append(orig_node)
                continue

            canonical_out = class_canonical_out[cid]
            if best.op == "Div" and len(best.children) == 2:
                num_c = eg.find(best.children[0])
                den_c = eg.find(best.children[1])
                num_t = (
                    var_tensor_by_cid.get(num_c)
                    or class_canonical_out.get(num_c)
                    or class_to_tensor.get(num_c)
                )
                den_t = (
                    var_tensor_by_cid.get(den_c)
                    or class_canonical_out.get(den_c)
                    or class_to_tensor.get(den_c)
                )
                if num_t and den_t:
                    if cid not in materialized_classes:
                        materialized_classes.add(cid)
                        div_node = helper.make_node(
                            "Div",
                            inputs=[num_t, den_t],
                            outputs=[canonical_out],
                            name=f"{orig_node.name or 'egraph'}_div",
                        )
                        new_nodes.append(div_node)
                    replaced_nodes.append(orig_node)
                    if out_name != canonical_out:
                        rewrites[out_name] = canonical_out
            elif out_name != canonical_out and out_name not in graph_outputs:
                rewrites[out_name] = canonical_out
                replaced_nodes.append(orig_node)

        if not rewrites and not new_nodes:
            return model

        # Apply transitive rewrites to downstream consumers
        for n in graph.node:
            for idx, inp in enumerate(n.input):
                curr = inp
                seen_r: set[str] = set()
                while curr in rewrites and curr not in seen_r:
                    seen_r.add(curr)
                    curr = rewrites[curr]
                if curr != inp:
                    n.input[idx] = curr

        if replaced_nodes or new_nodes:
            model = SubgraphRewriter.replace_nodes_topologically(
                model, replaced_nodes, new_nodes
            )
            from neuron_toolkit.compiler.passes.canonicalization.shape_canonicalizer import (
                ShapeCanonicalizer,
            )

            model = ShapeCanonicalizer().apply_dead_code_elimination(model)
            log.info(
                "EGraph Canonicalizer: %d rewire(s), %d algebraic collapse(s)",
                len(rewrites),
                len(new_nodes),
            )
        return model
