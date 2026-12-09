"""Expected-loss training support for stochastic single-expert gating.

The deterministic forward in :mod:`expertrelay.forward` materializes one routing
plan, so the trainer cannot see how a token changing its gate probability would
ripple through the batch-wide seat competition.  This package instead evaluates
the *expected* batch loss under "each token independently draws one eligible
expert from its gate distribution", with oversubscribed experts honoring a fixed
per-round seat priority order and rejected tokens priced at their input vector.

All arithmetic is finite Python ``float`` and the package depends only on the
standard library, matching the rest of Expert Relay.  Centralized processing and
sharded processing of the same batch produce bit-identical results.
"""

from expertrelay.training.expectation import (
    ExpectedLoss,
    expected_loss,
    shard_expectation,
    Shard,
)
from expertrelay.training.pricing import linear_prices
from expertrelay.training.priority import priority_order

__all__ = [
    "ExpectedLoss",
    "Shard",
    "expected_loss",
    "linear_prices",
    "priority_order",
    "shard_expectation",
]
