"""Read the concatenated ``expert-relay/1`` byte stream in arbitrary chunks.

The historical :func:`expertrelay.dispatch.wire.unpack_request` and
:func:`~expertrelay.dispatch.wire.unpack_reply` entry points still decode one
complete message.  This module adds a streaming reader over the *same* wire
format: callers feed bytes as they arrive, one chunk at a time, and may

* review the entries (jobs or contributions) that have already arrived while
  the rest of a message is still in flight;
* keep the byte offset and original bytes of every message and every problem
  stable regardless of chunk boundaries;
* spool messages larger than a caller chosen memory budget into a local
  directory supplied by the caller, so a single oversized message never has to
  fit in memory.

Complete messages are handed to the unchanged single message decoders, which
guarantees that chunking the input never changes the decoded
:class:`~expertrelay.dispatch.packet.Packet` or
:class:`~expertrelay.dispatch.reply.Reply`, the entry ownership, or the
reported byte range.
"""

import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass

from expertrelay.dispatch.framing import Event, FrameScanner
from expertrelay.dispatch.job import Job
from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Contribution, Reply
from expertrelay.dispatch.wire import VERSION, unpack_reply, unpack_request
from expertrelay.errors import ContractError, WireError

# Depth 1 positions of the fixed envelope elements, per
# ``expertrelay.dispatch.wire.pack_request`` / ``pack_reply``.
_VERSION_POS = 0
_KIND_POS = 1
_PLAN_POS = 2
_TOPOLOGY_POS = 3
_RANK_POS = 4
_BODY_POS = 5
_REQUEST_KIND = "jobs"
_REPLY_KIND = "result"
_REQUEST_FIELDS = 5
_REPLY_FIELDS = 4


@dataclass(frozen=True, slots=True)
class StreamMessage:
    """One fully framed wire message and its location in the byte stream."""

    kind: str
    start: int
    end: int
    request: Packet | None = None
    reply: Reply | None = None
    spool_path: str | None = None

    @property
    def message(self) -> Packet | Reply:
        """The decoded domain object (request packet or rank reply).

        Spooled messages are decoded lazily from their archive bytes, so a
        caller that only wants framing never pays the decoding cost, while a
        caller that needs the object is not forced to keep it in memory.
        """
        if self.kind == _REQUEST_KIND:
            if self.request is None:
                return unpack_request(self.read_bytes())
            return self.request
        if self.reply is None:
            return unpack_reply(self.read_bytes())
        return self.reply

    @property
    def spooled(self) -> bool:
        """Whether the original bytes were spilled to local archive space."""
        return self.spool_path is not None

    def read_bytes(self) -> bytes:
        """Return the original message bytes (reads spooled messages back)."""
        if self.spool_path is None:
            raise WireError("message was not spooled", self.start)
        with open(self.spool_path, "rb") as handle:
            return handle.read()

    def write_to(self, target) -> int:
        """Copy the original message bytes into an open binary file object."""
        if self.spool_path is None:
            raise WireError("message was not spooled", self.start)
        total = 0
        with open(self.spool_path, "rb") as handle:
            while True:
                block = handle.read(1 << 20)
                if not block:
                    break
                target.write(block)
                total += len(block)
        return total


@dataclass(frozen=True, slots=True)
class PartialMessage:
    """A view of the entries that have arrived for one unfinished message."""

    kind: str
    start: int
    end: int
    plan: str | None
    topology: str | None
    rank: int | None
    entries: tuple[Job | Contribution, ...]
    spooled: bool
    spool_path: str | None

    @property
    def complete_envelope(self) -> bool:
        """Whether the fixed header fields have all been framed."""
        return self.plan is not None and self.topology is not None and self.rank is not None


def _decode_request_row(raw: object) -> Job:
    if not isinstance(raw, list) or len(raw) != _REQUEST_FIELDS:
        raise ContractError("invalid wire row layout")
    return Job(*raw)


def _decode_reply_row(raw: object) -> Contribution:
    if not isinstance(raw, list) or len(raw) != _REPLY_FIELDS:
        raise ContractError("invalid wire row layout")
    return Contribution(*raw)


class _MessageStore:
    """Byte exact storage for one message, spilling past the memory budget.

    The store owns only the bytes of a single message.  Bytes from earlier
    chunks are buffered or spooled; the chunk currently being scanned is held
    by the assembler and consulted directly for slices that close in flight.
    """

    def __init__(self, start: int, memory_limit: int, spool_dir: str | None) -> None:
        self.start = start
        self.memory_limit = memory_limit
        self.spool_dir = spool_dir
        self._buffer = bytearray()
        self._handle = None
        self.path: str | None = None
        self.spilled = False
        self.held = 0  # number of message bytes already stored

    def append(self, data: bytes) -> None:
        if not data:
            return
        if not self.spilled and len(self._buffer) + len(data) > self.memory_limit:
            self._spill()
        if self.spilled:
            assert self._handle is not None
            self._handle.write(data)
        else:
            self._buffer.extend(data)
        self.held += len(data)

    def stored_slice(self, relative_lo: int, relative_hi: int) -> bytes:
        """Return stored message bytes for a half open relative range."""
        if self.spilled:
            assert self.path is not None
            assert self._handle is not None
            self._handle.flush()
            with open(self.path, "rb") as handle:
                handle.seek(relative_lo)
                return handle.read(relative_hi - relative_lo)
        return bytes(self._buffer[relative_lo:relative_hi])

    def slice(self, absolute_lo: int, absolute_hi: int,
              current: bytes, current_base: int) -> bytes:
        """Slice a range that may straddle stored bytes and the current chunk."""
        lo = absolute_lo - self.start
        hi = absolute_hi - self.start
        if hi <= self.held:
            return self.stored_slice(lo, hi)
        result = bytearray()
        if lo < self.held:
            result.extend(self.stored_slice(lo, self.held))
        cur_lo = max(0, self.start + lo - current_base)
        cur_hi = self.start + hi - current_base
        result.extend(current[cur_lo:cur_hi])
        return bytes(result)

    def materialize(self, current: bytes, current_base: int,
                    message_end: int) -> tuple[bytes, str | None]:
        """Return all message bytes, or the spool path once fully flushed."""
        hi = message_end - self.start
        if self.spilled:
            assert self._handle is not None
            pending = current[max(0, self.start + self.held - current_base):
                              self.start + hi - current_base]
            self._handle.write(pending)
            self._handle.flush()
            self._handle.truncate(hi)
            return b"", self.path
        return self.slice(self.start, message_end, current, current_base), None

    def close(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()

    def _spill(self) -> None:
        if self.spool_dir is None:
            raise WireError(
                "message exceeds the memory budget and no spool directory was provided",
                self.start)
        os.makedirs(self.spool_dir, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(prefix="wire-", suffix=".msg",
                                             dir=self.spool_dir, delete=False)
        self._handle = handle
        self.path = handle.name
        handle.write(self._buffer)
        self._buffer = bytearray()
        self.spilled = True


class _Assembler:
    """Drive one :class:`FrameScanner` and build one message at a time.

    Envelope layout, with the outermost list at bracket depth 1::

        [version, kind, plan, topology, rank, body]

    A request body is the rows array directly (depth 2); a reply body is a two
    element array at depth 2 whose rows array sits at depth 3.  The assembler
    walks the five fixed header fields by index, then locates the rows
    container and tracks whether a row is open.  Rows contain nested arrays
    (the hidden vectors), so a row boundary is recognised by the bracket depth
    returning to the rows container depth while a row is open.  Every row is
    decoded from an exact slice of the original bytes as soon as its closing
    bracket is framed, which makes partial entries available before the whole
    message arrives without re-encoding anything.
    """

    def __init__(self, memory_limit: int, spool_dir: str | None) -> None:
        self.scanner = FrameScanner()
        self.memory_limit = memory_limit
        self.spool_dir = spool_dir
        self._store: _MessageStore | None = None
        self._field = -1
        self._kind: str | None = None
        self._plan: str | None = None
        self._topology: str | None = None
        self._rank: int | None = None
        self._body_depth = -1          # depth at which the body container opened
        self._rows_depth = -1          # bracket depth of the rows container
        self._row_open = False
        self._row_start = -1
        self._entries: list[Job | Contribution] = []
        self.messages: list[StreamMessage] = []
        self._current = b""
        self._current_base = 0

    # -- public surface ----------------------------------------------------

    def feed(self, chunk: bytes) -> None:
        self._current = chunk
        self._current_base = self.scanner.offset
        chunk_start = self._current_base
        for event, position in self.scanner.scan(chunk):
            if event is Event.VALUE_START and self.scanner.depth == 1:
                # A new message begins; route the leading bytes of this chunk
                # (whitespace only) nowhere and start its dedicated store.
                self._begin_message(position)
            self._handle(event, position)
        # Persist the bytes that belong to the still-open message.  Completed
        # messages already captured their exact range at close time.
        if self._store is not None:
            keep_from = max(0, self._store.start - chunk_start)
            self._store.append(chunk[keep_from:])
        self._current = b""

    def partial(self) -> PartialMessage | None:
        if self._store is None:
            return None
        return PartialMessage(
            self._kind or "", self._store.start, self.scanner.offset,
            self._plan, self._topology, self._rank, tuple(self._entries),
            self._store.spilled, self._store.path)

    def finish(self) -> None:
        self.scanner.finish_stream()
        if self._store is not None:
            raise WireError("stream ended in the middle of a message", self._store.start)

    # -- event handling ----------------------------------------------------

    def _handle(self, event: Event, position: int) -> None:
        depth = self.scanner.depth
        if event is Event.VALUE_START:
            self._on_value_start(depth, position)
        elif event is Event.VALUE_END:
            self._on_value_end(depth, position)
        elif event is Event.STRING_END:
            if depth == 1 and self._store is not None:
                start, _end, text = self.scanner.last_string
                self._advance_string_field(text, start)
        elif event is Event.LITERAL_END:
            if depth == 1 and self._store is not None:
                start, _end, text = self.scanner.last_literal
                self._advance_literal_field(text, start)

    def _on_value_start(self, depth: int, position: int) -> None:
        if depth == 1:
            if self._store is None:
                self._begin_message(position)
            return
        if self._store is None:
            raise WireError("structural value outside a message", position)
        if depth == 2 and self._field + 1 == _BODY_POS and self._body_depth < 0:
            self._body_depth = depth
            if self._kind == _REQUEST_KIND:
                self._rows_depth = depth          # body *is* the rows array
            return
        if self._kind == _REPLY_KIND and depth == 3 and self._rows_depth < 0:
            self._rows_depth = depth              # reply rows array
            return
        if self._rows_depth > 0 and depth == self._rows_depth + 1 and not self._row_open:
            self._row_open = True
            self._row_start = position

    def _on_value_end(self, depth: int, position: int) -> None:
        if self._row_open and depth == self._rows_depth:
            # A row closes back at the rows container depth.
            self._row_open = False
            self._finish_row(position)
            return
        if depth == 1 and self._field + 1 == _BODY_POS:
            # The body/rows container closed; it occupies field index five.
            self._field = _BODY_POS
            self._rows_depth = -1
            return
        if depth == 0:
            if self._field != _BODY_POS:
                store = self._store
                start = store.start if store is not None else position
                raise WireError("message does not carry all six envelope fields", start)
            self._finish_message(position)

    def _advance_string_field(self, text: str, position: int) -> None:
        self._field += 1
        if self._field in (_VERSION_POS, _KIND_POS, _PLAN_POS, _TOPOLOGY_POS):
            self._assign_header_string(self._field, text, position)
        else:
            raise WireError("string found where a numeric field was expected", position)

    def _advance_literal_field(self, text: str, position: int) -> None:
        self._field += 1
        if self._field != _RANK_POS:
            raise WireError("numeric or null value outside the rank field", position)
        if text == "null":
            raise WireError("rank must be a nonnegative integer", position)
        try:
            rank = int(text)
        except ValueError:
            raise WireError("rank must be a nonnegative integer", position) from None
        if rank < 0 or str(rank) != text:
            raise WireError("rank must be a nonnegative integer", position)
        self._rank = rank

    def _assign_header_string(self, field: int, text: str, position: int) -> None:
        if field == _VERSION_POS:
            if text != VERSION:
                raise WireError(f"expected {VERSION!r} message", position)
        elif field == _KIND_POS:
            if text not in (_REQUEST_KIND, _REPLY_KIND):
                raise WireError(f"unknown message kind {text!r}", position)
            self._kind = text
        elif field == _PLAN_POS:
            self._plan = text
        else:
            self._topology = text

    def _finish_row(self, position: int) -> None:
        assert self._store is not None
        data = self._store.slice(self._row_start, position + 1,
                                 self._current, self._current_base)
        try:
            raw = json.loads(data)
        except ValueError as error:
            raise WireError("invalid wire row layout", self._row_start) from error
        if self._kind == _REQUEST_KIND:
            try:
                entry: Job | Contribution = _decode_request_row(raw)
            except ContractError as error:
                raise WireError(str(error), self._row_start) from error
        else:
            try:
                entry = _decode_reply_row(raw)
            except ContractError as error:
                raise WireError(str(error), self._row_start) from error
        self._entries.append(entry)
        self._row_start = -1

    def _begin_message(self, position: int) -> None:
        self._store = _MessageStore(position, self.memory_limit, self.spool_dir)
        self._field = -1
        self._kind = self._plan = self._topology = None
        self._rank = None
        self._body_depth = -1
        self._rows_depth = -1
        self._row_open = False
        self._row_start = -1
        self._entries = []

    def _finish_message(self, position: int) -> None:
        store = self._store
        assert store is not None
        if self._field != _BODY_POS:
            raise WireError("message does not carry all six envelope fields", store.start)
        if self._rank is None:
            raise WireError("message is missing its rank field", store.start)
        end = position + 1
        data, spool_path = store.materialize(self._current, self._current_base, end)
        store.close()
        if spool_path is None:
            if self._kind == _REQUEST_KIND:
                request: Packet | None = unpack_request(data)
                reply: Reply | None = None
            else:
                request = None
                reply = unpack_reply(data)
        else:
            request = reply = None
        self.messages.append(StreamMessage(
            self._kind, store.start, end, request, reply, spool_path))
        self._store = None


class WireStream:
    """Incremental reader over a continuous stream of wire messages.

    Parameters
    ----------
    memory_limit:
        Maximum original bytes buffered in memory for a single message.  When a
        message grows past the budget it is spooled into ``spool_dir``.
    spool_dir:
        Caller provided local archive space.  Required only when a message can
        exceed ``memory_limit``; the directory is created on demand.
    """

    def __init__(self, memory_limit: int = 1 << 24, spool_dir: str | None = None) -> None:
        if memory_limit <= 0:
            raise ValueError("memory_limit must be positive")
        self._assembler = _Assembler(memory_limit, spool_dir)

    @property
    def offset(self) -> int:
        """Total number of stream bytes consumed so far."""
        return self._assembler.scanner.offset

    def feed(self, chunk: bytes) -> tuple[StreamMessage, ...]:
        """Consume one chunk and return every message completed by it.

        Chunk boundaries are irrelevant: splitting one byte stream into any
        sequence of chunks yields identical messages, entries and offsets.
        """
        self._assembler.feed(chunk)
        ready = tuple(self._assembler.messages)
        self._assembler.messages.clear()
        return ready

    def inspect(self) -> PartialMessage | None:
        """Return the entries already framed for the in-flight message."""
        return self._assembler.partial()

    def drain(self) -> tuple[StreamMessage, ...]:
        """Return completed messages without feeding new bytes."""
        ready = tuple(self._assembler.messages)
        self._assembler.messages.clear()
        return ready

    def finish(self) -> tuple[StreamMessage, ...]:
        """Assert the stream ends on a message boundary and return the rest."""
        tail = self.drain()
        self._assembler.finish()
        return tail

    def iter_chunks(self, chunks: Iterator[bytes]) -> Iterator[StreamMessage]:
        """Yield completed messages from an iterator of byte chunks."""
        for chunk in chunks:
            yield from self.feed(chunk)
        yield from self.finish()
