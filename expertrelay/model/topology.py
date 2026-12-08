from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Mapping

from expertrelay.canonical import fingerprint
from expertrelay.errors import ContractError
from expertrelay.model.expert import Expert
from expertrelay.model.identity import identifier, rank_number


@dataclass(frozen=True, slots=True)
class Topology:
    revision: str
    ranks: tuple[int, ...]
    experts: tuple[Expert, ...]
    width: int = field(init=False)
    signature: str = field(init=False)
    by_name: Mapping[str, Expert] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        identifier(self.revision)
        ranks = tuple(sorted(map(rank_number, self.ranks)))
        if not ranks or len(set(ranks)) != len(ranks):
            raise ContractError("topology requires unique ranks")
        experts = tuple(self.experts)
        if not experts or any(not isinstance(expert, Expert) for expert in experts):
            raise ContractError("topology requires experts")
        experts = tuple(sorted(experts, key=lambda expert: expert.name))
        directory = {expert.name: expert for expert in experts}
        width = experts[0].expand.input_width
        if len(directory) != len(experts):
            raise ContractError("duplicate expert identity")
        if any(expert.rank not in ranks or expert.expand.input_width != width for expert in experts):
            raise ContractError("expert rank or residual width disagrees with topology")
        object.__setattr__(self, "ranks", ranks)
        object.__setattr__(self, "experts", experts)
        object.__setattr__(self, "by_name", MappingProxyType(directory))
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "signature", fingerprint(
            (self.revision, ranks, [asdict(expert) for expert in experts])))

    def expert(self, name: str) -> Expert:
        try:
            return self.by_name[name]
        except KeyError as error:
            raise ContractError(f"unknown expert {name!r}") from error
