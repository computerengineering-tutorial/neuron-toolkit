from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph
    from neuron_toolkit.pattern.models import MatchResult
    from neuron_toolkit.query import NeuronQuery

# Sentinel op strings
_WILDCARD = "__any__"
_ANY_OF = "__any_of__"
_CONST_PAT = "__const__"

MIN_ALTERNATIVES = 2


from neuron_toolkit.pattern._activations import ActivationMixin  # noqa: E402


class Pattern(ActivationMixin):
    """DSL for describing subgraph structures.

    A Pattern represents a symbolic subgraph that can be matched against an
    actual model. It supports wildcards, constant matching, attribute
    constraints, and output shape/dtype requirements.

    Example:
        >>> from neuron_toolkit.pattern.dsl import Pattern
        >>> p = Pattern.op("Add", Pattern.any(), Pattern.const(1.0))
        >>> p = p.capture("my_add").where(axis=1)
    """

    def __init__(
        self,
        op_type: str | None = None,
        inputs: list[Pattern] | None = None,
        value: object = None,
        *,
        _alternatives: list[Pattern] | None = None,
        _capture: str | None = None,
        _constraints: dict[str, object] | None = None,
        _rank: int | None = None,
        _dtype: str | None = None,
        _commutative: bool = False,
        _domain: str | None = None,
        _no_external_consumers: bool = False,
        _optional_inputs: bool = False,
        _capture_attrs: dict[str, str] | None = None,
    ) -> None:
        """Initialize a Pattern node."""
        self.op_type = op_type
        self.inputs = inputs or []
        self.value = value
        self._alternatives = _alternatives or []
        self._capture = _capture
        self._constraints = _constraints or {}
        self._rank = _rank
        self._dtype = _dtype
        self._commutative = _commutative
        self._domain = _domain
        self._no_external_consumers = _no_external_consumers
        self._optional_inputs = _optional_inputs
        self._capture_attrs = _capture_attrs or {}

    def _clone(self, **overrides: object) -> Pattern:
        """Clone this Pattern with explicit attribute overrides."""
        kwargs = {
            "op_type": self.op_type,
            "inputs": list(self.inputs),
            "value": self.value,
            "_alternatives": list(self._alternatives),
            "_capture": self._capture,
            "_constraints": dict(self._constraints),
            "_rank": self._rank,
            "_dtype": self._dtype,
            "_commutative": self._commutative,
            "_domain": self._domain,
            "_no_external_consumers": self._no_external_consumers,
            "_optional_inputs": self._optional_inputs,
            "_capture_attrs": dict(self._capture_attrs),
        }
        kwargs.update(overrides)
        return Pattern(**kwargs)  # type: ignore[arg-type]

    @property
    def domain(self) -> str | None:
        """Return optional ONNX domain constraint."""
        return self._domain

    @property
    def require_single_consumer(self) -> bool:
        """Whether matched node outputs must have at most one internal consumer."""
        return self._no_external_consumers

    @property
    def allow_optional_inputs(self) -> bool:
        """Whether trailing input patterns may be absent on matched nodes."""
        return self._optional_inputs

    @property
    def capture_attrs_map(self) -> dict[str, str]:
        """Mapping from node attribute name to MatchContext binding key."""
        return self._capture_attrs

    def with_domain(self, domain: str) -> Pattern:
        """Constrain this pattern node to match only a specific ONNX domain."""
        return self._clone(_domain=domain)

    def no_external_consumers(self, enabled: bool = True) -> Pattern:
        """Require matched node outputs not to escape to multiple/external consumers."""
        return self._clone(_no_external_consumers=enabled)

    def optional_inputs(self, enabled: bool = True) -> Pattern:
        """Allow trailing inputs in this pattern to be omitted if absent on target node."""
        return self._clone(_optional_inputs=enabled)

    def capture_attr(self, attr_name: str, bind_as: str | None = None) -> Pattern:
        """Capture an attribute value into MatchContext.bindings during matching."""
        merged = dict(self._capture_attrs)
        merged[attr_name] = bind_as or attr_name
        return self._clone(_capture_attrs=merged)

    @property
    def is_commutative(self) -> bool:
        """Whether this pattern node treats its inputs as commutative."""
        return self._commutative

    def commutative(self, is_comm: bool = True) -> Pattern:
        """Mark this pattern node as commutative."""
        return self._clone(_commutative=is_comm)

    @property
    def alternatives(self) -> list[Pattern]:
        """Return the alternatives patterns list."""
        return self._alternatives

    @property
    def capture_name(self) -> str | None:
        """Return the capture name of the pattern."""
        return self._capture

    @property
    def constraints(self) -> dict[str, object]:
        """Return the constraints dict."""
        return self._constraints

    @property
    def rank(self) -> int | None:
        """Return the rank constraint."""
        return self._rank

    @property
    def dtype_str(self) -> str | None:
        """Return the dtype constraint."""
        return self._dtype

    @classmethod
    def any(cls) -> Pattern:
        """Create a wildcard pattern that matches any node."""
        return cls(op_type=_WILDCARD)

    @classmethod
    def const(cls, value: object) -> Pattern:
        """Create a pattern that matches a constant with specific value."""
        return cls(op_type=_CONST_PAT, value=value)

    @classmethod
    def op(cls, op_type: str, *input_patterns: Pattern | object) -> Pattern:
        """Create a pattern for a specific operator and its inputs.

        Args:
            op_type: The operator type.
            *input_patterns: Input patterns or raw values.
        """
        return cls(op_type=op_type, inputs=[_coerce(p) for p in input_patterns])

    @classmethod
    def any_of(cls, *alternatives: Pattern) -> Pattern:
        """Create a pattern that matches any of the given alternatives."""
        if len(alternatives) < MIN_ALTERNATIVES:
            msg = "any_of() requires at least 2 alternatives"
            raise ValueError(msg)
        return cls(op_type=_ANY_OF, _alternatives=list(alternatives))

    def capture(self, name: str) -> Pattern:
        """Assign a capture name to this pattern node."""
        return self._clone(_capture=name)

    def where(self, **constraints: object) -> Pattern:
        """Add attribute constraints to this pattern node."""
        merged = {**self._constraints, **constraints}
        return self._clone(_constraints=merged)

    def with_output_rank(self, rank: int) -> Pattern:
        """Constrain the output tensor to have a specific rank."""
        return self._clone(_rank=rank)

    def with_dtype(self, dtype: str) -> Pattern:
        """Constrain the output tensor to have a specific data type."""
        return self._clone(_dtype=dtype)

    # --- Fusion Engine Integration ---

    def find(self, target: NeuronGraph | NeuronQuery) -> MatchResult | None:
        """Find the first match of this pattern in the target graph."""
        from neuron_toolkit.graph import NeuronGraph

        if isinstance(target, NeuronGraph):
            return target.match(self)
        results = target.match_results(self)
        return results[0] if results else None

    def findall(self, target: NeuronGraph | NeuronQuery) -> list[MatchResult]:
        """Find all matches of this pattern in the target."""
        from neuron_toolkit.graph import NeuronGraph

        if isinstance(target, NeuronGraph):
            return target.findall(self)
        return target.match_results(self)

    def filter(self, target: NeuronGraph | NeuronQuery) -> NeuronQuery:
        """Filter the target graph/query to nodes that match this pattern."""
        from neuron_toolkit.graph import NeuronGraph

        if isinstance(target, NeuronGraph):
            return target.query().where(self)
        return target.where(self)

    # Arithmetic DSL
    def __add__(self, other: object) -> Pattern:
        """Return a pattern for Addition."""
        return Pattern("Add", [self, _coerce(other)])

    def __radd__(self, other: object) -> Pattern:
        """Return a pattern for Addition (right-hand side)."""
        return Pattern("Add", [_coerce(other), self])

    def __mul__(self, other: object) -> Pattern:
        """Return a pattern for Multiplication."""
        return Pattern("Mul", [self, _coerce(other)])

    def __rmul__(self, other: object) -> Pattern:
        """Return a pattern for Multiplication (right-hand side)."""
        return Pattern("Mul", [_coerce(other), self])

    def __pow__(self, power: object) -> Pattern:
        """Return a pattern for Power."""
        return Pattern("Pow", [self, _coerce(power)])

    def __sub__(self, other: object) -> Pattern:
        """Return a pattern for Subtraction."""
        return Pattern("Sub", [self, _coerce(other)])

    def __rsub__(self, other: object) -> Pattern:
        """Return a pattern for Subtraction (right-hand side)."""
        return Pattern("Sub", [_coerce(other), self])

    def __truediv__(self, other: object) -> Pattern:
        """Return a pattern for Division."""
        return Pattern("Div", [self, _coerce(other)])

    def __rtruediv__(self, other: object) -> Pattern:
        """Return a pattern for Division (right-hand side)."""
        return Pattern("Div", [_coerce(other), self])

    def __neg__(self) -> Pattern:
        """Return a pattern for Negation."""
        return Pattern("Neg", [self])

    def then(self, op_type: str | Pattern) -> Pattern:
        """Create a new pattern that consumes this pattern as input."""
        if isinstance(op_type, str):
            return Pattern(op_type, [self])
        # If it's a pattern, it must be an 'unbound' pattern (no inputs)
        if op_type.inputs:
            msg = (
                f"Cannot call .then() with a pattern that already has inputs: "
                f"{op_type.op_type}"
            )
            raise ValueError(msg)
        return Pattern(
            op_type.op_type,
            [self],
            op_type.value,
            _alternatives=list(op_type.alternatives),
            _capture=op_type.capture_name,
            _constraints=dict(op_type.constraints),
            _rank=op_type.rank,
            _dtype=op_type.dtype_str,
            _commutative=op_type.is_commutative,
            _domain=op_type.domain,
            _no_external_consumers=op_type.require_single_consumer,
            _optional_inputs=op_type.allow_optional_inputs,
            _capture_attrs=dict(op_type.capture_attrs_map),
        )

    # --- Traversal API ---

    def nodes(self) -> list[Pattern]:
        """Return all unique pattern nodes in this pattern tree."""
        seen = set()
        result = []

        def _visit(p: Pattern) -> None:
            if id(p) not in seen:
                seen.add(id(p))
                result.append(p)
                for inp in p.inputs:
                    _visit(inp)
                for alt in p._alternatives:
                    _visit(alt)

        _visit(self)
        return result

    def walk(self) -> list[Pattern]:
        """Alias for nodes()."""
        return self.nodes()

    @property
    def parents(self) -> list[Pattern]:
        """Return the inputs of this pattern node."""
        return list(self.inputs)

    @property
    def children(self) -> list[Pattern]:
        """Patterns are defined backwards, so children is empty."""
        return []

    def __call__(self, *args: object) -> Pattern:
        """Use the pattern as a callable to specify its inputs."""
        if self.inputs:
            msg = f"Pattern '{self.op_type}' already has inputs"
            raise ValueError(msg)
        return Pattern(
            self.op_type,
            [_coerce(x) for x in args],
            self.value,
            _alternatives=list(self._alternatives),
            _capture=self._capture,
            _constraints=dict(self._constraints),
            _rank=self._rank,
            _dtype=self._dtype,
        )


def _coerce(x: object) -> Pattern:
    """Coerce a value into a constant Pattern."""
    return x if isinstance(x, Pattern) else Pattern(op_type=_CONST_PAT, value=x)
