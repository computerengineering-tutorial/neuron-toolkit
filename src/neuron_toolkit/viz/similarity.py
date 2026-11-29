"""Lite-ML structural graph similarity and clustering for ONNX FunctionProtos and subgraphs."""

from __future__ import annotations

import collections
import difflib
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_toolkit.viz.mermaid import _resolve_model_proto, format_onnx_attributes

if TYPE_CHECKING:
    import onnx

    from neuron_toolkit.graph import NeuronGraph


@dataclass
class SimilarityPair:
    """Pairwise similarity metrics between two functions or subgraphs."""

    item_a: str
    item_b: str
    similarity: float
    wl_cosine: float
    sequence_ratio: float
    io_similarity: float
    node_count_a: int
    node_count_b: int
    input_count_a: int
    input_count_b: int
    op_delta_summary: str


@dataclass
class SimilarityCluster:
    """Group of structurally similar FunctionProtos or subgraphs."""

    cluster_id: int
    representative: str
    members: list[str]
    avg_similarity: float
    diffs_vs_representative: list[SimilarityPair] = field(default_factory=list)


def _node_sig_tokens(node: object) -> tuple[str, str]:
    """Return canonical op tag and compact attribute signature for a node."""
    domain = getattr(node, "domain", "") or ""
    op_type = getattr(node, "op_type", "Unknown")
    op_tag = f"{domain}::{op_type}" if domain else op_type
    attrs = format_onnx_attributes(node, max_attrs=4, max_val_len=24)
    attr_sig = ",".join(attrs)
    return op_tag, attr_sig


def _canonical_nodes_for_ml(nodes: list[object]) -> list[object]:
    """Toposort nodes deterministically when possible."""
    if len(nodes) <= 1:
        return list(nodes)
    try:
        from neuron_toolkit.compiler.architectures.fingerprint import (
            canonical_toposort_nodes,
        )

        # canonical_toposort_nodes expects ONNX NodeProtos
        if all(hasattr(n, "attribute") and hasattr(n, "SerializeToString") for n in nodes):
            return canonical_toposort_nodes(nodes)  # type: ignore[arg-type]
    except Exception:
        return list(nodes)
    return list(nodes)


def _function_base_family(name: str) -> str:
    """Strip monomorphized hash suffixes (_Op_<hex> or _<8-hex>) to get semantic function family."""
    import re

    stripped = re.sub(r"(?:_Op)?_[0-9a-fA-F]{6,12}$", "", name)
    return stripped or name


def extract_wl_tokens(
    nodes: list[object],
    *,
    wl_depth: int = 2,
    fn_name: str | None = None,
) -> tuple[list[str], list[str]]:
    """Extract Weisfeiler-Lehman (WL) neighborhood tokens and canonical op sequence.

    Returns:
        ``(wl_bag_tokens, op_sequence)`` where ``wl_bag_tokens`` encodes multi-hop
        operator + attribute + wiring neighborhoods for TF-IDF vectorization.
    """
    ordered = _canonical_nodes_for_ml(nodes)
    if not ordered:
        return ["EMPTY"], []

    producer_of: dict[str, int] = {}
    consumers_of: dict[str, list[int]] = collections.defaultdict(list)
    for idx, node in enumerate(ordered):
        for out in getattr(node, "output", []):
            if out:
                producer_of[out] = idx
        for inp in getattr(node, "input", []):
            if inp:
                consumers_of[inp].append(idx)

    # Depth 0 labels: op_tag + coarse family + attr_sig
    labels: list[str] = []
    op_seq: list[str] = []
    bag: list[str] = []

    if fn_name:
        fn_fam = _function_base_family(fn_name)
        bag.extend([f"FNFAM:{fn_fam}"] * 3)

    for node in ordered:
        op_tag, attr_sig = _node_sig_tokens(node)
        base_family = op_tag.split("_Op_")[0].rsplit("_", 1)[0] if "_Op_" in op_tag else op_tag
        lbl0 = f"{op_tag}|{attr_sig}" if attr_sig else op_tag
        labels.append(op_tag)
        # Include distinguishing layout/axis attributes in sequence alignment for small/rearrange ops
        seq_tok = lbl0 if op_tag in ("Transpose", "Split", "Concat", "Gather", "Reshape") and attr_sig else op_tag
        op_seq.append(seq_tok)
        # Weight node ops and op-families higher than deep WL hashes so small blocks cluster reliably
        bag.extend([f"WL0:{op_tag}", f"WL0:{op_tag}"])
        if base_family != op_tag:
            bag.extend([f"FAM:{base_family}", f"FAM:{base_family}"])
        if attr_sig:
            bag.extend([f"ATTR:{lbl0}", f"ATTR:{lbl0}"])

    # Undirected / directed neighborhood edges for WL refinement
    in_neighbors: list[list[int]] = [[] for _ in ordered]
    out_neighbors: list[list[int]] = [[] for _ in ordered]
    for idx, node in enumerate(ordered):
        for inp in getattr(node, "input", []):
            p = producer_of.get(inp)
            if p is not None and p != idx:
                in_neighbors[idx].append(p)
        for out in getattr(node, "output", []):
            for c in consumers_of.get(out, []):
                if c != idx:
                    out_neighbors[idx].append(c)

    curr_labels = labels
    for depth in range(1, wl_depth + 1):
        next_labels: list[str] = []
        for idx in range(len(ordered)):
            in_lbls = sorted(curr_labels[p] for p in in_neighbors[idx])
            out_lbls = sorted(curr_labels[c] for c in out_neighbors[idx])
            raw = f"{curr_labels[idx]}|IN[{','.join(in_lbls)}]|OUT[{','.join(out_lbls)}]"
            digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).hexdigest()
            next_lbl = f"WL{depth}:{digest}"
            next_labels.append(next_lbl)
            bag.append(next_lbl)
            # Also add directed edge bigrams at depth 1
            if depth == 1:
                bag.extend(
                    f"EDGE:{labels[p]}->{labels[idx]}"
                    for p in in_neighbors[idx]
                )
        curr_labels = next_labels

    return bag, op_seq


def _tfidf_cosine_matrix(docs: list[list[str]]) -> np.ndarray:
    """Compute pairwise TF-IDF cosine similarity matrix over WL token bags."""
    n = len(docs)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(
            tokenizer=lambda tokens: tokens,
            preprocessor=lambda tokens: tokens,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
        )
        mat = vec.fit_transform(docs)
        return np.asarray(cosine_similarity(mat), dtype=np.float64)
    except Exception:
        # Pure-NumPy TF-IDF fallback
        vocab: dict[str, int] = {}
        for doc in docs:
            for tok in doc:
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        if not vocab:
            return np.ones((n, n), dtype=np.float64)
        tf = np.zeros((n, len(vocab)), dtype=np.float64)
        df = np.zeros(len(vocab), dtype=np.float64)
        for i, doc in enumerate(docs):
            counts = collections.Counter(doc)
            for tok, cnt in counts.items():
                j = vocab[tok]
                tf[i, j] = 1.0 + np.log(cnt)
                df[j] += 1.0
        idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
        tfidf = tf * idf
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        normed = tfidf / norms
        return normed @ normed.T


def _op_delta_summary(nodes_a: list[object], nodes_b: list[object]) -> str:
    """Summarize operator count differences between two node lists."""
    ca = collections.Counter(_node_sig_tokens(n)[0] for n in nodes_a)
    cb = collections.Counter(_node_sig_tokens(n)[0] for n in nodes_b)
    parts: list[str] = []
    for op in sorted(set(ca) | set(cb)):
        da = ca.get(op, 0)
        db = cb.get(op, 0)
        if da != db:
            parts.append(f"{op}: {da}->{db}")
    return ", ".join(parts) if parts else "identical op multiset (wire/attr diff)"


def compute_function_similarity(
    source: NeuronGraph | onnx.ModelProto | str | Path,
    *,
    similarity_threshold: float = 0.70,
    wl_depth: int = 2,
) -> dict[str, Any]:
    """Compute lite-ML structural similarities and clusters across all FunctionProtos.

    Combines Weisfeiler-Lehman (WL) neighborhood TF-IDF cosine similarity,
    topological operator sequence alignment, and I/O arity similarity.
    """
    model = _resolve_model_proto(source)
    if model is None or not getattr(model, "functions", None):
        return {"functions": [], "pairs": [], "clusters": []}

    funcs = list(model.functions)
    names = [f.name for f in funcs]
    call_counts: dict[str, int] = collections.Counter(
        n.op_type for n in model.graph.node
    )
    for fn in funcs:
        for n in fn.node:
            call_counts[n.op_type] += 1

    docs: list[list[str]] = []
    op_seqs: list[list[str]] = []
    for fn in funcs:
        bag, seq = extract_wl_tokens(list(fn.node), wl_depth=wl_depth, fn_name=fn.name)
        docs.append(bag)
        op_seqs.append(seq)

    wl_mat = _tfidf_cosine_matrix(docs)

    n = len(funcs)
    sim_matrix = np.ones((n, n), dtype=np.float64)
    pairs: list[SimilarityPair] = []

    for i in range(n):
        for j in range(i + 1, n):
            wl_cos = float(np.clip(wl_mat[i, j], 0.0, 1.0))
            seq_ratio = difflib.SequenceMatcher(None, op_seqs[i], op_seqs[j]).ratio()
            in_a, in_b = len(funcs[i].input), len(funcs[j].input)
            out_a, out_b = len(funcs[i].output), len(funcs[j].output)
            in_sim = min(in_a, in_b) / max(1, in_a, in_b)
            out_sim = min(out_a, out_b) / max(1, out_a, out_b)
            io_sim = 0.7 * in_sim + 0.3 * out_sim

            blended = 0.45 * wl_cos + 0.40 * seq_ratio + 0.15 * io_sim
            sim_matrix[i, j] = sim_matrix[j, i] = blended

            pairs.append(
                SimilarityPair(
                    item_a=names[i],
                    item_b=names[j],
                    similarity=round(blended, 4),
                    wl_cosine=round(wl_cos, 4),
                    sequence_ratio=round(seq_ratio, 4),
                    io_similarity=round(io_sim, 4),
                    node_count_a=len(funcs[i].node),
                    node_count_b=len(funcs[j].node),
                    input_count_a=in_a,
                    input_count_b=in_b,
                    op_delta_summary=_op_delta_summary(
                        list(funcs[i].node), list(funcs[j].node)
                    ),
                )
            )

    pairs.sort(key=lambda p: (-p.similarity, p.item_a, p.item_b))

    # Connected-component / agglomerative clustering at threshold
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] >= similarity_threshold:
                adj[i].add(j)
                adj[j].add(i)

    visited: set[int] = set()
    clusters: list[SimilarityCluster] = []
    cid = 0
    for i in range(n):
        if i in visited:
            continue
        comp: list[int] = []
        stack = [i]
        visited.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comp.sort()
        # Representative = highest call count, then shortest name
        rep_idx = max(comp, key=lambda idx: (call_counts.get(names[idx], 0), -len(names[idx])))
        rep_name = names[rep_idx]
        member_names = [names[idx] for idx in comp]

        if len(comp) > 1:
            sims = [
                sim_matrix[comp[a], comp[b]]
                for a in range(len(comp))
                for b in range(a + 1, len(comp))
            ]
            avg_sim = float(np.mean(sims))
        else:
            avg_sim = 1.0

        rep_diffs = [
            p
            for p in pairs
            if (p.item_a == rep_name and p.item_b in member_names)
            or (p.item_b == rep_name and p.item_a in member_names)
        ]
        clusters.append(
            SimilarityCluster(
                cluster_id=cid,
                representative=rep_name,
                members=member_names,
                avg_similarity=round(avg_sim, 4),
                diffs_vs_representative=rep_diffs,
            )
        )
        cid += 1

    clusters.sort(key=lambda c: (-len(c.members), -c.avg_similarity, c.representative))
    return {
        "functions": names,
        "pairs": pairs,
        "clusters": clusters,
    }


def find_similar_top_level_nodes(
    source: NeuronGraph | onnx.ModelProto | str | Path,
    *,
    similarity_threshold: float = 0.70,
    ignore_constants: bool = True,
) -> list[dict[str, Any]]:
    """Group and score top-level graph nodes by 1-hop neighborhood and op-family similarity."""
    model = _resolve_model_proto(source)
    if model is None:
        return []

    nodes = [
        (idx, n)
        for idx, n in enumerate(model.graph.node)
        if not (ignore_constants and n.op_type == "Constant")
    ]
    if len(nodes) < 2:
        return []

    producer_op: dict[str, str] = {}
    for _, n in nodes:
        for out in n.output:
            if out:
                producer_op[out] = f"{n.domain}::{n.op_type}" if n.domain else n.op_type

    docs: list[list[str]] = []
    meta: list[dict[str, Any]] = []
    for idx, n in nodes:
        op_tag, attr_sig = _node_sig_tokens(n)
        family = op_tag.split("_Op_")[0].rsplit("_", 1)[0] if "_Op_" in op_tag else op_tag
        in_ops = sorted(producer_op.get(inp, "INPUT_OR_INIT") for inp in n.input if inp)
        toks = [f"OP:{op_tag}", f"FAM:{family}", f"IN_LEN:{len(n.input)}", f"OUT_LEN:{len(n.output)}"]
        if attr_sig:
            toks.append(f"ATTR:{attr_sig}")
        toks.extend(f"PREV:{p}" for p in in_ops[:8])
        docs.append(toks)
        meta.append(
            {
                "index": idx,
                "name": n.name or f"node_{idx}",
                "op_type": n.op_type,
                "domain": n.domain or "ai.onnx",
                "family": family,
            }
        )

    sim_mat = _tfidf_cosine_matrix(docs)

    # Group by connected components >= threshold
    n_items = len(nodes)
    visited: set[int] = set()
    groups: list[dict[str, Any]] = []
    for i in range(n_items):
        if i in visited:
            continue
        comp = [i]
        visited.add(i)
        for j in range(i + 1, n_items):
            if j not in visited and sim_mat[i, j] >= similarity_threshold:
                visited.add(j)
                comp.append(j)
        if len(comp) < 2:
            continue
        sims = [
            float(sim_mat[comp[a], comp[b]])
            for a in range(len(comp))
            for b in range(a + 1, len(comp))
        ]
        variants = collections.Counter(meta[k]["op_type"] for k in comp)
        groups.append(
            {
                "family": meta[comp[0]]["family"],
                "count": len(comp),
                "avg_similarity": round(float(np.mean(sims)), 4),
                "min_similarity": round(float(np.min(sims)), 4),
                "op_variants": dict(variants.most_common()),
                "nodes": [meta[k] for k in comp],
            }
        )

    groups.sort(key=lambda g: (-g["count"], -g["avg_similarity"], g["family"]))
    return groups
