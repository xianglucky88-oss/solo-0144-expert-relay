"""Incremental framing for the concatenated ``expert-relay/1`` byte stream.

The wire format is unchanged: each message is one self delimiting JSON value
produced by :func:`expertrelay.canonical.encode`, and several messages may be
concatenated back to back.  This module turns a byte stream that may arrive in
arbitrary chunks into framing events without ever holding a complete message in
memory.

Only enough structure is tracked to delimit values and strings:

* bracket depth tells when a top level value starts and finishes;
* string state (including escapes) tells which bytes are textual content;
* literal state recognises the bare tokens ``true``, ``false`` and ``null``.

Multibyte UTF-8 sequences are validated lazily against the bytes of a string,
so splitting a code point across two chunks cannot produce a false rejection.
Every error carries the absolute offset of the offending byte in the *original*
stream, independent of how the caller chose to split the chunks.
"""

from collections.abc import Iterator
from enum import Enum

from expertrelay.errors import WireError


class Event(str, Enum):
    """Structural events emitted while scanning a byte stream."""

    VALUE_START = "value_start"
    VALUE_END = "value_end"
    STRING_START = "string_start"
    STRING_END = "string_end"
    LITERAL_END = "literal_end"


# Bytes that are JSON whitespace (RFC 8259).
_WHITESPACE = frozenset(b" \t\n\r")
_CLOSE = frozenset(b"]}")
_LITERAL_START = frozenset(b"tfn0123456789-")
_KEYWORDS = frozenset(("true", "false", "null"))
_NUMBER_BODY = frozenset(b"0123456789eE+-.")
_LITERAL_DELIMITER = _WHITESPACE | _CLOSE | frozenset(b",")


def _is_json_number(text: str) -> bool:
    """Strict RFC 8259 number check (``float`` alone accepts ``1.``/``nan``)."""
    index = 0
    length = len(text)
    if index < length and text[index] == "-":
        index += 1
    if index >= length:
        return False
    if text[index] == "0":
        index += 1
    elif text[index].isdigit():
        while index < length and text[index].isdigit():
            index += 1
    else:
        return False
    if index < length and text[index] == ".":
        index += 1
        if index >= length or not text[index].isdigit():
            return False
        while index < length and text[index].isdigit():
            index += 1
    if index < length and text[index] in "eE":
        index += 1
        if index < length and text[index] in "+-":
            index += 1
        if index >= length or not text[index].isdigit():
            return False
        while index < length and text[index].isdigit():
            index += 1
    return index == length


class FrameScanner:
    """Scan incremental chunks into framing events for one logical stream.

    The scanner is deliberately format agnostic about message contents.  It
    reports :class:`Event` objects paired with the absolute stream offset at
    which they occur.  When a string closes, its decoded text and the offsets
    of its opening and closing quote bytes are available until the next string
    starts.  A scanner instance keeps only the state needed to resume inside a
    string or a bare literal, so the working set is bounded by the longest
    individual token rather than the stream length.
    """

    def __init__(self) -> None:
        self._depth = 0
        self._in_string = False
        self._escaped = False
        self._in_literal = False
        self._literal: list[int] = []
        self._literal_start = -1
        self._string_start = -1
        self._string_bytes = bytearray()
        self._last_string: tuple[int, int, str] | None = None
        self._last_literal: tuple[int, int, str] | None = None
        # Incremental UTF-8 state for the string currently being read.
        self._utf8_need = 0          # continuation bytes still expected
        self._utf8_seen = bytearray()  # bytes of the in-flight code point
        self.offset = 0

    @property
    def depth(self) -> int:
        """Current bracket depth (zero between top level values)."""
        return self._depth

    @property
    def inside_value(self) -> bool:
        """Whether the scanner is currently inside an unfinished value."""
        return self._depth > 0 or self._in_string or self._in_literal

    @property
    def last_string(self) -> tuple[int, int, str]:
        """Offsets of the quote bytes and decoded text of the last string."""
        if self._last_string is None:
            raise WireError("no string has been completed", self.offset)
        return self._last_string

    @property
    def last_literal(self) -> tuple[int, int, str]:
        """Start/end offsets and text of the last bare literal."""
        if self._last_literal is None:
            raise WireError("no literal has been completed", self.offset)
        return self._last_literal

    def scan(self, chunk: bytes) -> Iterator[tuple[Event, int]]:
        """Yield framing events found in ``chunk``.

        Raises :class:`WireError` on the first byte that cannot occur at the
        current structural position; the exception offset is absolute.
        """
        if not isinstance(chunk, bytes):
            raise WireError("stream chunks must be bytes", self.offset)
        base = self.offset
        for index, byte in enumerate(chunk):
            yield from self._step(byte, base + index)
        self.offset = base + len(chunk)

    def _step(self, byte: int, position: int) -> Iterator[tuple[Event, int]]:
        if self._in_string:
            yield from self._step_string(byte, position)
            return
        if self._in_literal:
            yield from self._step_literal(byte, position)
            return
        if byte in _WHITESPACE or byte in b",:":
            return
        if self._depth == 0 and byte not in b"[{" and byte not in _LITERAL_START \
                and byte != ord('"'):
            raise WireError("expected a JSON value at the top level of the stream", position)
        if byte == ord("{") and self._depth == 0:
            raise WireError("wire messages are JSON arrays, not objects", position)
        if byte in b"[{":
            self._depth += 1
            yield Event.VALUE_START, position
        elif byte in _CLOSE:
            self._depth -= 1
            if self._depth < 0:
                raise WireError("unmatched closing bracket", position)
            yield Event.VALUE_END, position
        elif byte == ord('"'):
            self._in_string = True
            self._escaped = False
            self._string_start = position
            self._string_bytes = bytearray()
            self._utf8_need = 0
            self._utf8_seen = bytearray()
            yield Event.STRING_START, position
        else:  # byte in _LITERAL_START, guaranteed by the top level check above
            self._in_literal = True
            self._literal = [byte]
            self._literal_start = position

    def _step_string(self, byte: int, position: int) -> Iterator[tuple[Event, int]]:
        self._string_bytes.append(byte)
        if self._escaped:
            self._escaped = False
            return
        if byte == ord("\\"):
            self._escaped = True
            return
        if byte != ord('"'):
            self._check_utf8(byte, position)
            return
        if self._utf8_need:
            raise WireError("string is not valid UTF-8", position)
        raw = bytes(self._string_bytes[:-1])  # drop the closing quote byte
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:  # pragma: no cover - caught incrementally
            raise WireError("string is not valid UTF-8",
                            self._string_start + 1 + error.start) from error
        self._in_string = False
        self._string_bytes = bytearray()
        self._utf8_need = 0
        self._utf8_seen = bytearray()
        self._last_string = (self._string_start, position, text)
        self._string_start = -1
        yield Event.STRING_END, position

    def _check_utf8(self, byte: int, position: int) -> None:
        """Validate one byte of a string against the UTF-8 state machine.

        Tracking the continuation expectation across chunks means a code point
        split between two chunks is accepted, while the first invalid byte is
        reported at its own absolute stream offset.
        """
        if self._utf8_need:
            if 0x80 <= byte <= 0xBF:
                self._utf8_seen.append(byte)
                self._utf8_need -= 1
                if self._utf8_need == 0:
                    try:
                        bytes(self._utf8_seen).decode("utf-8")
                    except UnicodeDecodeError:
                        raise WireError("string is not valid UTF-8",
                                        position - len(self._utf8_seen) + 1)
                    self._utf8_seen = bytearray()
                return
            raise WireError("string is not valid UTF-8", position)
        if byte < 0x80:
            return
        if 0xC2 <= byte <= 0xDF:
            need = 1
        elif 0xE0 <= byte <= 0xEF:
            need = 2
        elif 0xF0 <= byte <= 0xF4:
            need = 3
        else:
            raise WireError("string is not valid UTF-8", position)
        self._utf8_need = need
        self._utf8_seen = bytearray([byte])

    def _step_literal(self, byte: int, position: int) -> Iterator[tuple[Event, int]]:
        if byte in _LITERAL_DELIMITER:
            text = bytes(self._literal).decode("ascii")
            self._validate_literal(text, position)
            start = self._literal_start
            self._in_literal = False
            self._literal = []
            self._literal_start = -1
            self._last_literal = (start, position - 1, text)
            yield Event.LITERAL_END, position
            if byte in _CLOSE:
                yield from self._step(byte, position)
            return
        if byte not in _NUMBER_BODY and not (ord("a") <= byte <= ord("z")):
            raise WireError("invalid JSON literal", position)
        self._literal.append(byte)

    def _validate_literal(self, text: str, position: int) -> None:
        if text in _KEYWORDS:
            return
        if not _is_json_number(text):
            raise WireError(f"invalid JSON literal {text!r}", position)

    def finish_stream(self) -> None:
        """Assert no value is left unterminated at end of input."""
        if self._in_string:
            if self._utf8_need:
                raise WireError("string is not valid UTF-8", self.offset)
            raise WireError("unterminated string in stream", self._string_start)
        if self._in_literal:
            raise WireError("unterminated literal in stream", self.offset)
        if self._depth:
            raise WireError("unterminated JSON value in stream", self.offset)
