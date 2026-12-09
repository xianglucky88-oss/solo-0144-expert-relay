"""JSON byte codec for backward gradient receipts and submissions.

Mirrors :mod:`expertrelay.dispatch.wire`: messages are canonical, sorted-key
JSON with a version/kind envelope and are fully validated on decode.  The
codec is used by examples and by any logical transport simulating the
trainer/coordinator link.
"""

import json

from expertrelay.canonical import encode
from expertrelay.backward.receipt import GradientReceipt, UpstreamSubmission
from expertrelay.errors import ContractError

VERSION = "expert-relay-gradient/1"


def pack_gradient(receipt: GradientReceipt) -> bytes:
    return encode((VERSION, "gradient", receipt.batch, receipt.plan,
                   receipt.topology, receipt.token, receipt.gradient))


def unpack_gradient(data: bytes) -> GradientReceipt:
    value = _decode_envelope(data, "gradient", 7)
    _, _, batch, plan, topology, token, gradient = value
    if not isinstance(token, str) or not isinstance(gradient, list) \
            or any(not isinstance(component, (int, float)) or isinstance(component, bool)
                   for component in gradient):
        raise ContractError("invalid gradient receipt layout")
    return GradientReceipt(batch, plan, topology, token, tuple(gradient))


def pack_upstream(submission: UpstreamSubmission) -> bytes:
    rows = [(name, gradient) for name, gradient in submission.rows]
    return encode((VERSION, "upstream", submission.batch, submission.plan,
                   submission.topology, rows))


def unpack_upstream(data: bytes) -> UpstreamSubmission:
    value = _decode_envelope(data, "upstream", 6)
    _, _, batch, plan, topology, rows = value
    if not isinstance(rows, list) or any(
            not isinstance(row, list) or len(row) != 2
            or not isinstance(row[0], str) or not isinstance(row[1], list)
            for row in rows):
        raise ContractError("invalid upstream submission layout")
    return UpstreamSubmission(
        batch, plan, topology,
        tuple((name, tuple(gradient)) for name, gradient in rows))


# Descriptive aliases matching the dispatch wire naming.
pack_gradient_receipt = pack_gradient
unpack_gradient_receipt = unpack_gradient
pack_gradients = pack_upstream
unpack_gradients = unpack_upstream


def _decode_envelope(data: bytes, kind: str, length: int) -> list:
    if not isinstance(data, bytes):
        raise ContractError("wire message must be bytes")
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ContractError("invalid UTF-8 JSON gradient message") from error
    if not isinstance(value, list) or len(value) != length \
            or value[:2] != [VERSION, kind]:
        raise ContractError(f"expected {kind!r} gradient message in {VERSION}")
    return value
