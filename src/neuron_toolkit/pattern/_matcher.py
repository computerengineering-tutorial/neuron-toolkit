"""State management and matching logic for PatternDetector."""

from __future__ import annotations

import contextlib
import itertools
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

try:
    import networkx as nx
except ImportError:
    nx = None
import numpy as np

from neuron_toolkit._utils import ShapeInfo
from neuron_toolkit.pattern.dsl import _ANY_OF, _CONST_PAT, _WILDCARD

COMMUTATIVE_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Mul",
        "And",
        "Or",
        "Xor",
        "Equal",
        "Min",
        "Max",
        "BitwiseAnd",
        "BitwiseOr",
        "BitwiseXor",
    }
)

if TYPE_CHECKING:
    from neuron_toolkit.pattern.detector import PatternDetector
    from neuron_toolkit.pattern.dsl import Pattern

log = logging.getLogger("neuron_toolkit.detect")


@dataclass
class MatchContext:
    """State management for a single pattern matching attempt."""

    detector: PatternDetector
    bindings: dict[str, object] = field(default_factory=dict)
    trail: list[object] = field(default_factory=list)
    trail_ids: set[int] = field(default_factory=set)
    # Maps id(Pattern) -> id(Node) to enforce referential consistency
    memo: dict[int, int] = field(default_factory=dict)
    visited: set[str] = field(default_factory=set)

    def snapshot(
        self,
    ) -> tuple[dict[str, object], list[object], set[int], dict[int, int], set[str]]:
        """Take a snapshot of the current state for backtracking."""
        return (
            dict(self.bindings),
            list(self.trail),
            set(self.trail_ids),
            dict(self.memo),
            set(self.visited),
        )

    def restore(
        self,
        snap: tuple[
            dict[str, object], list[object], set[int], dict[int, int], set[str]
        ],
    ) -> None:
        """Restore state from a snapshot."""
        self.bindings, self.trail, self.trail_ids, self.memo, self.visited = snap


class MatchingMixin:
    """Mixin for matching logic in PatternDetector."""

    _nodes: Sequence[object]
    _tensor_map: Mapping[str, object]
    _shape_info: ShapeInfo
    _nx_graph: nx.DiGraph | None
    output_to_node: dict[str, object]
    start: object | None
    end: object | None

    @property
    def backend(self) -> object | None:
        """Return the backend parser."""
        return self._get_backend()

    def _get_backend(self) -> object | None:
        """Access the underlying backend parser."""
        if hasattr(self, "detector"):
            return cast(object | None, cast(Any, self).detector.backend)
        return getattr(self, "_backend", None)

    def _build_nx_graph(self) -> nx.DiGraph:
        """Lazily build a NetworkX representation of the graph using non-colliding node keys."""
        if self._nx_graph is None:
            g = nx.DiGraph()
            for n in self._nodes:
                name = getattr(n, "name", None) or f"node_{id(n)}"
                if name in g:
                    name = f"{name}_{id(n)}"
                g.add_node(name, proto=n)
            # Build key map by object id so parent/child edges never collide on empty names
            key_by_id = {id(data["proto"]): node_key for node_key, data in g.nodes(data=True)}
            for n in self._nodes:
                n_key = key_by_id[id(n)]
                for inp in getattr(n, "input", []):
                    parent = self.output_to_node.get(inp)
                    if parent is not None and id(parent) in key_by_id:
                        g.add_edge(key_by_id[id(parent)], n_key)
            self._nx_graph = g
        return self._nx_graph

    def _resolve(self, node: str | object | None) -> object | None:
        """Resolve a node name or proto to a Node instance in O(1)."""
        if node is None or not isinstance(node, str):
            return node
        if not hasattr(self, "_node_name_map"):
            name_map: dict[str, object] = {}
            for n in self._nodes:
                raw_name = getattr(n, "name", None)
                if raw_name and raw_name not in name_map:
                    name_map[raw_name] = n
                name_map[f"node_{id(n)}"] = n
            self._node_name_map = name_map
        if node in self._node_name_map:
            return self._node_name_map[node]
        msg = f"Node not found in graph: '{node}'"
        raise ValueError(msg)

    def _descendant_nodes(self) -> list[object]:
        """Collect all descendants of self.start (inclusive)."""
        if self.start is None:
            msg = "start_node must be set to collect descendants"
            raise ValueError(msg)
        g = self._build_nx_graph()
        start_key = None
        for node_key, data in g.nodes(data=True):
            if data.get("proto") is self.start:
                start_key = node_key
                break
        if start_key is None:
            start_key = getattr(self.start, "name", None) or f"node_{id(self.start)}"
        desc_names = nx.descendants(g, start_key) | {start_key}
        return [g.nodes[dn]["proto"] for dn in desc_names]

    def _get_consumer_counts(self) -> dict[str, int]:
        """Lazily count consumers per tensor name across the graph."""
        if not hasattr(self, "_consumer_counts"):
            counts: dict[str, int] = {}
            for n in self._nodes:
                for inp in getattr(n, "input", []):
                    if inp:
                        counts[inp] = counts.get(inp, 0) + 1
            self._consumer_counts = counts
        return self._consumer_counts

    def _match_recursive(  # noqa: PLR0911
        self,
        node: object,
        pattern: Pattern,
        ctx: MatchContext,
    ) -> bool:
        """Core recursive matching logic."""
        # 1. Fast Referential Consistency Check using integer id
        pat_id = id(pattern)
        if pat_id in ctx.memo:
            return ctx.memo[pat_id] == id(node)

        # 2. Boundary Check
        if self.end is not None and node is self.end:
            return True

        # 3. Handle Special Pattern Types
        if pattern.op_type == _ANY_OF:
            return self._match_any_of(node, pattern, ctx)
        if pattern.op_type == _CONST_PAT:
            return self._match_const_pattern(node, pattern, ctx)
        if pattern.op_type == _WILDCARD:
            return self._match_wildcard(node, pattern, ctx)

        # 4. Op Type, Domain, Fan-Out & Constraint Checks
        node_op_type = getattr(node, "op_type", None)
        if pattern.op_type is not None and node_op_type != pattern.op_type:
            return False

        expected_domain = getattr(pattern, "domain", None)
        if expected_domain is not None:
            actual_domain = getattr(node, "domain", "") or ""
            if expected_domain in ("", "ai.onnx"):
                if actual_domain not in ("", "ai.onnx"):
                    return False
            elif actual_domain != expected_domain:
                return False

        if getattr(pattern, "require_single_consumer", False):
            counts = self._get_consumer_counts()
            for out in getattr(node, "output", []):
                if out and counts.get(out, 0) > 1:
                    return False

        if not self._check_attrs(node, pattern) or not self._check_shape_dtype(
            node, pattern
        ):
            return False

        # Capture requested attribute values
        capture_attrs = getattr(pattern, "capture_attrs_map", None)
        if capture_attrs:
            node_attrs = self._extract_node_attrs(node)
            for attr_name, bind_key in capture_attrs.items():
                if attr_name in node_attrs:
                    ctx.bindings[bind_key] = node_attrs[attr_name]

        # 5. Input Matching
        if not pattern.inputs:
            return self._finalize_match(node, pattern, ctx)

        parents = self._get_parent_nodes(node, ctx)
        is_commutative = (
            getattr(pattern, "is_commutative", False) or node_op_type in COMMUTATIVE_OPS
        )
        if is_commutative:
            ok = self._match_commutative(node, parents, pattern, ctx)
        else:
            ok = self._match_ordered(node, parents, pattern, ctx)

        if ok:
            return self._finalize_match(node, pattern, ctx)
        return False

    def _match_any_of(self, node: object, pattern: Pattern, ctx: MatchContext) -> bool:
        """Match if any of the alternatives match."""
        for alt in pattern.alternatives:
            snap = ctx.snapshot()
            if self._match_recursive(node, alt, ctx):
                if pattern.capture_name:
                    if pattern.capture_name in ctx.bindings and id(
                        ctx.bindings[pattern.capture_name]
                    ) != id(node):
                        ctx.restore(snap)
                        continue
                    ctx.bindings[pattern.capture_name] = node
                ctx.memo[id(pattern)] = id(node)
                return True
            ctx.restore(snap)
        return False

    def _match_const_pattern(
        self, node: object, pattern: Pattern, ctx: MatchContext
    ) -> bool:
        """Match against a constant value."""
        if self._match_init_const_node(node, pattern.value):
            ctx.memo[id(pattern)] = id(node)
            return True
        return False

    def _match_wildcard(
        self, node: object, pattern: Pattern, ctx: MatchContext
    ) -> bool:
        """Match any node, subject to shape/dtype constraints."""
        if not self._check_shape_dtype(node, pattern):
            return False
        return self._finalize_match(node, pattern, ctx)

    def _match_ordered(
        self,
        node: object,
        parents: list[object | None],
        pattern: Pattern,
        ctx: MatchContext,
    ) -> bool:
        """Match inputs in the exact order specified."""
        allow_opt = getattr(pattern, "allow_optional_inputs", False)
        if not allow_opt and len(parents) < len(pattern.inputs):
            return False

        snap = ctx.snapshot()
        name = getattr(node, "name", None) or f"node_{id(node)}"
        ctx.visited.add(name)
        used_inits: set[str] = set()

        for i, pat in enumerate(pattern.inputs):
            if i >= len(parents):
                if allow_opt:
                    continue
                ctx.restore(snap)
                return False
            if pat.op_type == _CONST_PAT:
                if not self._match_init_const_at_pos(node, i, pat.value, used_inits):
                    ctx.restore(snap)
                    return False
            else:
                parent = parents[i]
                if parent is None:
                    if allow_opt and pat.op_type == _WILDCARD:
                        continue
                    ctx.restore(snap)
                    return False
                if not self._match_recursive(parent, pat, ctx):
                    ctx.restore(snap)
                    return False
        return True

    def _match_commutative(  # noqa: PLR0911
        self,
        node: object,
        parents: list[object | None],
        pattern: Pattern,
        ctx: MatchContext,
    ) -> bool:
        """Match inputs for commutative operations (Add, Mul)."""
        non_const_pats: list[Pattern] = []
        used_inits: set[str] = set()

        # First, match all constants
        for pat in pattern.inputs:
            if pat.op_type == _CONST_PAT:
                if not self._match_init_const_node(node, pat.value, used_inits):
                    return False
            else:
                non_const_pats.append(pat)

        # Match remaining patterns against actual node parents
        actual_parents = [p for p in parents if p is not None]
        if len(actual_parents) < len(non_const_pats):
            return False

        # Fast path for standard 1 or 2 parent commutative inputs (avoids SciPy overhead)
        if len(actual_parents) <= 2 and len(non_const_pats) <= 2:
            name = getattr(node, "name", None) or f"node_{id(node)}"
            for perm in itertools.permutations(actual_parents, len(non_const_pats)):
                mismatch = False
                for p, pat in zip(perm, non_const_pats, strict=False):
                    if (
                        pat.op_type not in (_WILDCARD, _ANY_OF, _CONST_PAT)
                        and getattr(p, "op_type", None) != pat.op_type
                    ):
                        mismatch = True
                        break
                if mismatch:
                    continue

                snap = ctx.snapshot()
                ctx.visited.add(name)
                if all(
                    self._match_recursive(p, pat, ctx)
                    for p, pat in zip(perm, non_const_pats, strict=False)
                ):
                    return True
                ctx.restore(snap)
            return False

        # Limit permutations to avoid explosion
        if len(actual_parents) > 8:
            log.warning("Too many parents for commutative match, limiting search")
            actual_parents = actual_parents[:8]

        name = getattr(node, "name", None) or f"node_{id(node)}"

        # High-performance SciPy C-backed Maximum Bipartite Matching for 3+ parents
        with contextlib.suppress(Exception):
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import maximum_bipartite_matching

            u_len = len(actual_parents)
            v_len = len(non_const_pats)
            adj = np.zeros((u_len, v_len), dtype=int)

            for i, p in enumerate(actual_parents):
                for j, pat in enumerate(non_const_pats):
                    if (
                        pat.op_type not in (_WILDCARD, _ANY_OF, _CONST_PAT)
                        and getattr(p, "op_type", None) != pat.op_type
                    ):
                        continue
                    snap = ctx.snapshot()
                    if self._match_recursive(p, pat, ctx):
                        adj[i, j] = 1
                    ctx.restore(snap)

            if adj.sum() >= v_len:
                match_indices = maximum_bipartite_matching(
                    csr_matrix(adj), perm_type="column"
                )
                if np.count_nonzero(match_indices != -1) >= v_len:
                    ctx.visited.add(name)
                    for parent_idx, pat_idx in enumerate(match_indices):
                        if pat_idx != -1 and not self._match_recursive(
                            actual_parents[parent_idx], non_const_pats[pat_idx], ctx
                        ):
                            return False
                    return True

        # Fallback permutation search
        for perm in itertools.permutations(actual_parents, len(non_const_pats)):
            # Cheap op_type pre-filter guard before taking snapshots
            mismatch = False
            for p, pat in zip(perm, non_const_pats, strict=False):
                if (
                    pat.op_type not in (_WILDCARD, _ANY_OF, _CONST_PAT)
                    and getattr(p, "op_type", None) != pat.op_type
                ):
                    mismatch = True
                    break
            if mismatch:
                continue

            snap = ctx.snapshot()
            ctx.visited.add(name)
            if all(
                self._match_recursive(p, pat, ctx)
                for p, pat in zip(perm, non_const_pats, strict=False)
            ):
                return True
            ctx.restore(snap)
        return False

    def _finalize_match(
        self, node: object, pattern: Pattern, ctx: MatchContext
    ) -> bool:
        """Record the successful match and update bindings/trail in O(1)."""
        node_id = id(node)
        if pattern.capture_name:
            if pattern.capture_name in ctx.bindings:
                if ctx.bindings[pattern.capture_name] is not node:
                    return False
            else:
                ctx.bindings[pattern.capture_name] = node
        if node_id not in ctx.trail_ids:
            ctx.trail_ids.add(node_id)
            ctx.trail.append(node)
        ctx.memo[id(pattern)] = node_id
        return True

    def _get_parent_nodes(self, node: object, ctx: MatchContext) -> list[object | None]:
        """Get the parent nodes for a given node."""
        parents: list[object | None] = []
        node_inputs = getattr(node, "input", [])
        for inp in node_inputs:
            if not inp or inp in self._tensor_map:
                parents.append(None)
                continue
            parents.append(self.output_to_node.get(inp))
        return parents

    def _match_init_const_node(
        self,
        node: object,
        value: object,
        used: set[str] | None = None,
    ) -> bool:
        """Match if any input to the node is an initializer/constant."""
        try:
            node_inputs = getattr(node, "input", [])
            for i in range(len(node_inputs)):
                if self._match_init_const_at_pos(node, i, value, used or set()):
                    return True

            # Backend-specific constant node check
            backend = self._get_backend()
            if (
                backend
                and hasattr(backend, "is_constant_node")
                and hasattr(backend, "get_constant_value")
                and cast(Any, backend).is_constant_node(node)
            ):
                val = cast(Any, backend).get_constant_value(node)
                if val is not None:
                    return bool(np.allclose(val, cast(Any, value), atol=1e-3))
        except (ValueError, TypeError, AttributeError):
            pass
        return False

    def _match_init_const_at_pos(
        self,
        node: object,
        pos: int,
        value: object,
        used: set[str],
    ) -> bool:
        """Match a constant/initializer at a specific input position."""
        node_inputs = getattr(node, "input", [])
        if pos >= len(node_inputs):
            return False
        inp = node_inputs[pos]
        if not inp or inp in used:
            return False

        try:
            # Case 1: Initializer/Tensor map
            if inp in self._tensor_map and np.allclose(
                cast(Any, self._tensor_map[inp]), cast(Any, value), atol=1e-3
            ):
                used.add(inp)
                return True
            # Case 2: Constant node output
            parent = self.output_to_node.get(inp)
            backend = self._get_backend()
            if (
                parent
                and backend
                and hasattr(backend, "is_constant_node")
                and hasattr(backend, "get_constant_value")
            ) and cast(Any, backend).is_constant_node(parent):
                val = cast(Any, backend).get_constant_value(parent)
                if val is not None and np.allclose(val, cast(Any, value), atol=1e-3):
                    used.add(inp)
                    return True
        except (ValueError, TypeError, AttributeError):
            pass
        return False

    def _extract_node_attrs(self, node: object) -> dict[str, Any]:
        """Extract attributes dict using backend parser or fallback extractor."""
        backend = self._get_backend()
        if backend and hasattr(backend, "get_node_attrs"):
            return cast(dict[str, Any], cast(Any, backend).get_node_attrs(node))
        from neuron_toolkit.query.core import _get_node_attrs

        return _get_node_attrs(node)

    def _check_attrs(self, node: object, pattern: Pattern) -> bool:
        """Check if node attributes satisfy pattern constraints."""
        if not pattern.constraints:
            return True

        attrs = self._extract_node_attrs(node)

        for attr_name, expected in pattern.constraints.items():
            if attr_name not in attrs:
                return False
            actual = attrs[attr_name]
            if callable(expected):
                if not cast("Callable[[Any], bool]", expected)(actual):
                    return False
            elif isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
                if not np.array_equal(cast(Any, actual), cast(Any, expected)):
                    return False
            elif actual != expected:
                return False
        return True

    def _check_shape_dtype(self, node: object, pattern: Pattern) -> bool:
        """Check if node output shape and dtype satisfy constraints."""
        if pattern.rank is None and pattern.dtype_str is None:
            return True
        node_outputs = getattr(node, "output", [])
        if not node_outputs:
            return False
        rank, dtype = self._shape_info.get(node_outputs[0], (None, None))
        if pattern.rank is not None and rank != pattern.rank:
            return False
        return pattern.dtype_str is None or dtype == pattern.dtype_str
