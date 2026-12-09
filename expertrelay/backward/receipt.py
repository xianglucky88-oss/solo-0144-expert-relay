"""Per-token upstream-gradient receipts for the backward relay.

A gradient receipt is the backward counterpart of a rank ``Reply``: the
trainer submits one receipt per token carrying the upstream gradient
``dL / d(y_token)``.  Every receipt is bound to the coordinator batch key and
to the frozen plan/topology signatures, so interleaved batches that reuse
token or expert names can never be confused.
"""

from dataclasses import dataclass, field

from expertrelay.canonical import fingerprint
from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier
from expertrelay.model.vectors import Vector, vector


@dataclass(frozen=True, slots=True)
class GradientReceipt:
    """One token's upstream gradient for one delivered batch."""

    batch: str
    plan: str
    topology: str
    token: str
    gradient: Vector
    signature: str = field(init=False)

    def __post_init__(self) -> None:
        identifier(self.batch)
        identifier(self.plan)
        identifier(self.topology)
        identifier(self.token)
        object.__setattr__(self, "gradient", vector(self.gradient))
        object.__setattr__(self, "signature", fingerprint(
            ("expert-relay/gradient-receipt/1", self.batch, self.plan,
             self.topology, self.token, self.gradient)))

    @property
    def key(self) -> tuple[str, str]:
        """The ``(batch key, token name)`` identity within the coordinator."""
        return self.batch, self.token


TokenGradientReceipt = GradientReceipt
GradientSubmission = GradientReceipt
UpstreamReceipt = GradientReceipt
GradientReply = GradientReceipt
TokenUpstream = GradientReceipt
UpstreamGradient = GradientReceipt


@dataclass(frozen=True, slots=True)
class UpstreamSubmission:
    """A whole-batch payload of per-token upstream gradients.

    ``rows`` may list tokens in any order; the collector aligns them to the
    stable batch order.
    """

    batch: str
    plan: str
    topology: str
    rows: tuple[tuple[str, Vector], ...]
    signature: str = field(init=False)

    def __post_init__(self) -> None:
        identifier(self.batch)
        identifier(self.plan)
        identifier(self.topology)
        rows = tuple((identifier(name), vector(gradient)) for name, gradient in self.rows)
        names = tuple(name for name, _ in rows)
        if len(set(names)) != len(names):
            raise ContractError("duplicate token in upstream submission")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "signature", fingerprint(
            ("expert-relay/upstream-submission/1", self.batch, self.plan,
             self.topology, rows)))

    def as_receipts(self) -> tuple[GradientReceipt, ...]:
        return tuple(GradientReceipt(self.batch, self.plan, self.topology,
                                     name, gradient)
                     for name, gradient in self.rows)


UpstreamGradients = UpstreamSubmission
GradientBatch = UpstreamSubmission
