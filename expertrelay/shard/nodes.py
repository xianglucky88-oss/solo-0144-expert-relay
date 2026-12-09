from dataclasses import dataclass

from expertrelay.model.topology import Topology
from expertrelay.shard.holdings import ShardNode, build_nodes
from expertrelay.shard.manifest import Deployment, validate_deployment


@dataclass(frozen=True, slots=True)
class NodeDirectory:
    """The materialized shard nodes plus the identity they are bound to."""

    deployment: Deployment
    topology_signature: str
    deployment_signature: str
    nodes: dict[int, ShardNode]

    def get(self, rank: int) -> ShardNode | None:
        return self.nodes.get(rank)


def build_directory(topology: Topology, deployment: Deployment) -> NodeDirectory:
    validate_deployment(deployment, topology)
    return NodeDirectory(deployment, topology.signature, deployment.signature,
                         build_nodes(topology, deployment))
