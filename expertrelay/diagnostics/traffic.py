from collections import Counter
from dataclasses import dataclass

from expertrelay.dispatch.packet import Packet


@dataclass(frozen=True, slots=True)
class LinkTraffic:
    origin: int
    destination: int
    jobs: int
    activation_bytes: int

    @property
    def remote(self) -> bool:
        return self.origin != self.destination


def link_traffic(packets: tuple[Packet, ...]) -> tuple[LinkTraffic, ...]:
    counts: Counter[tuple[int, int]] = Counter()
    sizes: Counter[tuple[int, int]] = Counter()
    for packet in packets:
        for job in packet.jobs:
            link = (job.origin, packet.destination)
            counts[link] += 1
            sizes[link] += 8 * len(job.hidden)
    return tuple(LinkTraffic(*link, counts[link], sizes[link]) for link in sorted(counts))
