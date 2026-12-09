from dataclasses import dataclass

from expertrelay.errors import ContractError
from expertrelay.model.affine import Affine
from expertrelay.model.identity import identifier, rank_number
from expertrelay.model.vectors import Vector


@dataclass(frozen=True, slots=True)
class Expert:
    name: str
    rank: int
    expand: Affine
    project: Affine
    enabled: bool = True
    capacity: int | None = None

    def __post_init__(self) -> None:
        identifier(self.name)
        rank_number(self.rank)
        if not isinstance(self.expand, Affine) or not isinstance(self.project, Affine):
            raise ContractError("expert requires two affine layers")
        if self.expand.output_width != self.project.input_width:
            raise ContractError("expert expansion and projection dimensions disagree")
        if self.expand.input_width != self.project.output_width:
            raise ContractError("expert must return to the residual width")
        if type(self.enabled) is not bool:
            raise ContractError("enabled must be a boolean")
        if self.capacity is not None and (type(self.capacity) is not int or self.capacity < 0):
            raise ContractError("expert capacity must be a nonnegative integer")

    def run(self, values: Vector) -> Vector:
        activated = tuple(max(0.0, value) for value in self.expand.apply(values))
        return self.project.apply(activated)

    def backward(self, values: Vector, grad_output: Vector):
        """Analytic one-job backward through expand -> ReLU -> project.

        Uses the contracted ReLU convention ``ReLU'(0) = 0`` and returns an
        :class:`~expertrelay.backward.core.ExpertJobGradients` with the input
        gradient and both layers' weight/bias gradients.  The batch engine in
        :mod:`expertrelay.backward` multiplies the upstream by the fixed mixture
        weight and aggregates these per-job gradients per expert.
        """
        from expertrelay.backward.core import expert_backward

        return expert_backward(self, values, grad_output)
