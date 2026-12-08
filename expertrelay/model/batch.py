from dataclasses import dataclass

from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier
from expertrelay.model.token import Token
from expertrelay.model.topology import Topology


@dataclass(frozen=True, slots=True)
class Batch:
    name: str
    tokens: tuple[Token, ...]

    def __post_init__(self) -> None:
        identifier(self.name)
        tokens = tuple(self.tokens)
        if any(not isinstance(token, Token) for token in tokens):
            raise ContractError("batch inputs must be tokens")
        if len({token.name for token in tokens}) != len(tokens):
            raise ContractError("duplicate token in batch")
        object.__setattr__(self, "tokens", tokens)

    def validate_for(self, topology: Topology) -> None:
        for token in self.tokens:
            if token.rank not in topology.ranks or len(token.hidden) != topology.width:
                raise ContractError(f"invalid source rank or hidden width for token {token.name!r}")
            for name, _ in token.scores:
                topology.expert(name)
