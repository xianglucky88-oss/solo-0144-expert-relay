from dataclasses import dataclass, field

from expertrelay.canonical import fingerprint
from expertrelay.dispatch.job import Job
from expertrelay.errors import ContractError
from expertrelay.model.identity import identifier, rank_number


@dataclass(frozen=True, slots=True)
class Packet:
    plan: str
    topology: str
    destination: int
    jobs: tuple[Job, ...]
    signature: str = field(init=False)

    def __post_init__(self) -> None:
        identifier(self.plan)
        identifier(self.topology)
        rank_number(self.destination)
        jobs = tuple(self.jobs)
        if not jobs or any(not isinstance(job, Job) for job in jobs):
            raise ContractError("work packet requires at least one job")
        if len({job.key for job in jobs}) != len(jobs):
            raise ContractError("duplicate job in work packet")
        object.__setattr__(self, "jobs", jobs)
        rows = [(job.token, job.position, job.expert, job.origin, job.hidden) for job in jobs]
        object.__setattr__(self, "signature", fingerprint(
            ("expert-relay/packet/1", self.plan, self.topology, self.destination, rows)))
