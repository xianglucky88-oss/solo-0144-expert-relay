"""Deterministic sparse mixture-of-experts forward execution."""

from expertrelay.diagnostics.sweep import capacity_sweep
from expertrelay.dispatch.worker import execute
from expertrelay.errors import ContractError, IncompleteBatch
from expertrelay.forward import ForwardResult, forward
from expertrelay.model.affine import Affine
from expertrelay.model.batch import Batch
from expertrelay.model.expert import Expert
from expertrelay.model.token import Token
from expertrelay.model.topology import Topology
from expertrelay.routing.policy import Policy
from expertrelay.session import Session
from expertrelay.shard import (
    Deployment,
    ShardForwardResult,
    ShardSession,
    ShardState,
    Slice,
    WeightShard,
    ExpertShards,
    NodeDirectory,
    build_directory,
    full_deployment,
    shard_exchange,
    shard_execute,
    sharded_forward,
    validate_deployment,
)

__all__ = [
    "Affine", "Batch", "ContractError", "Deployment", "Expert", "ExpertShards",
    "ForwardResult", "IncompleteBatch", "NodeDirectory", "Policy", "Session",
    "ShardForwardResult", "ShardSession", "ShardState", "Slice", "Token", "Topology",
    "WeightShard", "build_directory", "capacity_sweep", "execute", "forward",
    "full_deployment", "shard_exchange", "shard_execute", "sharded_forward",
    "validate_deployment",
]
