from expertrelay.errors import ContractError
from expertrelay.model.vectors import vector
from expertrelay.shard.holdings import ExpandHolding, ProjectHolding, ShardNode
from expertrelay.shard.messages import EXPAND, ShardContribution, ShardJob, ShardReply, ShardRequest
from expertrelay.shard.nodes import NodeDirectory


def _verify(request: ShardRequest, nodes: NodeDirectory) -> ShardNode:
    node = nodes.get(request.destination)
    if node is None:
        raise ContractError(f"rank {request.destination} holds no shards in this deployment")
    if request.deployment != nodes.deployment_signature:
        raise ContractError("request targets a different shard deployment")
    if request.topology != nodes.topology_signature:
        raise ContractError("request targets a different model version")
    return node


def _expand_job(job: ShardJob, holding: ExpandHolding) -> ShardContribution:
    if holding.span != job.span or holding.revision != job.revision:
        raise ContractError("node does not own the requested expand coordinate shard")
    payload = holding.products(job.values)
    return ShardContribution(job.token, job.position, job.expert, job.origin, job.span, payload)


def _project_job(job: ShardJob, holding: ProjectHolding) -> ShardContribution:
    if holding.span != job.span or holding.revision != job.revision:
        raise ContractError("node does not own the requested project coordinate shard")
    activated = vector(job.values, holding.affine.input_width)
    output = holding.affine.apply(activated)
    if len(output) != job.span.length:
        raise ContractError("project shard produced the wrong output coordinate width")
    return ShardContribution(job.token, job.position, job.expert, job.origin, job.span,
                             tuple((value,) for value in output))


def shard_execute(nodes: NodeDirectory, request: ShardRequest) -> ShardReply:
    """Execute one shard request using only the slices the destination node holds."""
    node = _verify(request, nodes)
    if request.stage == EXPAND:
        holdings = {(item.expert, item.span): item for item in node.expand}
        run = _expand_job
    else:
        holdings = {(item.expert, item.span): item for item in node.project}
        run = _project_job
    contributions = []
    for job in request.jobs:
        holding = holdings.get((job.expert, job.span))
        if holding is None:
            raise ContractError(
                f"rank {request.destination} does not own {request.stage} shard "
                f"{job.span.start}:{job.span.end} of expert {job.expert!r}")
        contributions.append(run(job, holding))
    return ShardReply(request.stage, request.plan, request.topology, request.deployment,
                      request.destination, request.signature, tuple(contributions))
