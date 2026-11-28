"""Declarative signature engine for discovering and synthesizing architecture blocks from JSON."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import onnx

log = logging.getLogger(__name__)


@dataclass
class BlockSignature:
    """Specification of an architectural macro block."""

    name: str
    category: str
    domain: str
    description: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    sub_ops: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BlockSignature:
        return cls(
            name=data["name"],
            category=data.get("category", "general"),
            domain=data.get("domain", "neuron.functions"),
            description=data.get("description", ""),
            inputs=list(data.get("inputs", [])),
            outputs=list(data.get("outputs", [])),
            sub_ops=list(data.get("sub_ops", [])),
            attributes=dict(data.get("attributes", {})),
        )


class ArchitectureCatalog:
    """Manages loaded architecture block signatures."""

    def __init__(self, catalog_path: str | Path | None = None) -> None:
        if catalog_path is None:
            catalog_path = Path(__file__).parent / "block_signatures.json"
        self.catalog_path = Path(catalog_path)
        self.signatures: dict[str, BlockSignature] = {}
        self.load()

    def load(self) -> None:
        if not self.catalog_path.exists():
            log.warning("Architecture catalog file not found: %s", self.catalog_path)
            return
        with open(self.catalog_path, encoding="utf-8") as f:
            data = json.load(f)
        for sig_dict in data.get("signatures", []):
            sig = BlockSignature.from_dict(sig_dict)
            self.signatures[sig.name] = sig
        log.info(
            "Loaded %d architectural block signatures from %s",
            len(self.signatures),
            self.catalog_path.name,
        )

    def register_signature(self, signature: BlockSignature) -> None:
        self.signatures[signature.name] = signature

    def get_signature(self, name: str) -> BlockSignature | None:
        return self.signatures.get(name)

    def list_signatures(self) -> list[str]:
        return sorted(self.signatures.keys())


class SignatureEngine:
    """Discovers motifs and synthesizes high-level architecture blocks into custom ops or FunctionProtos."""

    def __init__(self, catalog: ArchitectureCatalog | None = None) -> None:
        self.catalog = catalog or ArchitectureCatalog()

    def discover_subgraphs(
        self, model: onnx.ModelProto
    ) -> dict[str, list[dict[str, Any]]]:
        """Detect connected topological occurrences of architectural motifs across the DAG."""
        import collections

        graph = model.graph
        consumer_map: dict[str, list[onnx.NodeProto]] = collections.defaultdict(list)
        nodes_by_op: dict[str, list[onnx.NodeProto]] = collections.defaultdict(list)
        for n in graph.node:
            nodes_by_op[n.op_type].append(n)
            for inp in n.input:
                if inp:
                    consumer_map[inp].append(n)

        discovered: dict[str, list[dict[str, Any]]] = {}

        for name, sig in self.catalog.signatures.items():
            if not sig.sub_ops:
                continue

            req_counts = collections.Counter(sig.sub_ops)
            # Cheap necessary pre-check: graph has enough ops globally
            if any(len(nodes_by_op.get(op, [])) < cnt for op, cnt in req_counts.items()):
                continue

            # Topological connected-neighborhood match anchored at sig.sub_ops[0]
            anchor_op = sig.sub_ops[0]
            anchors = nodes_by_op.get(anchor_op, [])
            sig_matches: list[dict[str, Any]] = []
            used_anchors: set[int] = set()

            for anchor in anchors:
                if id(anchor) in used_anchors:
                    continue

                # Bounded downstream BFS (depth <= 10) from anchor to collect a single connected motif
                visited_ids: set[int] = {id(anchor)}
                neighborhood: list[onnx.NodeProto] = [anchor]
                frontier: collections.deque[tuple[onnx.NodeProto, int]] = collections.deque(
                    [(anchor, 0)]
                )
                while frontier and len(neighborhood) < 64:
                    curr, depth = frontier.popleft()
                    if depth >= 10:
                        continue
                    for out in curr.output:
                        if not out:
                            continue
                        for cons in consumer_map.get(out, []):
                            if id(cons) not in visited_ids:
                                visited_ids.add(id(cons))
                                neighborhood.append(cons)
                                frontier.append((cons, depth + 1))

                local_counts = collections.Counter(n.op_type for n in neighborhood)
                if all(local_counts.get(op, 0) >= cnt for op, cnt in req_counts.items()):
                    for n in neighborhood:
                        if n.op_type == anchor_op:
                            used_anchors.add(id(n))
                    matched_local = sum(
                        min(local_counts[op], cnt) for op, cnt in req_counts.items()
                    )
                    total_req = sum(req_counts.values())
                    sig_matches.append(
                        {
                            "signature": sig.name,
                            "category": sig.category,
                            "domain": sig.domain,
                            "matched_ops": list(sig.sub_ops),
                            "matched_nodes": len(neighborhood),
                            "root_node": anchor.name or (anchor.output[0] if anchor.output else ""),
                            "confidence": round(
                                min(1.0, matched_local / max(1, total_req)), 4
                            ),
                        }
                    )

            if sig_matches:
                discovered[name] = sig_matches

        return discovered
