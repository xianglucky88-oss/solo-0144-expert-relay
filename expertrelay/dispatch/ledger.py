"""Archive work exchanges by pairing requests with their receipts.

An *exchange* is one request packet and the rank reply that acknowledges it.
The two sides may arrive in either order and may be re-sent; the ledger keeps
them in separate pending states until a complete, matching pair exists, then
moves exactly one canonical record per exchange into the confirmed archive.

Identity and matching reuse the wire level bindings:

* the request key is :attr:`Packet.signature`;
* a reply names the request through ``request_signature`` and must also agree
  on plan, topology and rank, the same checks the rank collector applies;
* a re-send carrying the identical bytes is idempotent and never creates a
  second record, while a conflicting re-send (same key, different payload) is
  rejected and the original trace is preserved.

The ledger is durable: each accepted side is written into the caller provided
archive directory and the JSON index is replaced atomically.  Exchanges that
can never be confirmed (only one side observed) remain queryable as pending
traces, and confirmed records stay readable from the same index.
"""

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from enum import Enum

from expertrelay.dispatch.packet import Packet
from expertrelay.dispatch.reply import Reply
from expertrelay.errors import ContractError

_INDEX_NAME = "index.json"
_REQUEST_DIR = "requests"
_REPLY_DIR = "records"


class ExchangeState(str, Enum):
    """Lifecycle of an exchange inside the archive."""

    AWAITING_REPLY = "awaiting_reply"
    AWAITING_REQUEST = "awaiting_request"
    CONFIRMED = "confirmed"
    CONFLICT = "conflict"


@dataclass(frozen=True, slots=True)
class ExchangeRecord:
    """A queryable view of one exchange, confirmed or still pending."""

    key: str
    state: ExchangeState
    rank: int
    plan: str
    topology: str
    request_path: str | None
    reply_path: str | None
    request_offset: int | None = None
    reply_offset: int | None = None
    conflicts: tuple[str, ...] = field(default_factory=tuple)

    @property
    def confirmed(self) -> bool:
        return self.state is ExchangeState.CONFIRMED


def _canonical_request_path(archive_dir: str, key: str) -> str:
    return os.path.join(archive_dir, _REQUEST_DIR, f"{key}.msg")


def _canonical_reply_path(archive_dir: str, key: str) -> str:
    return os.path.join(archive_dir, _REPLY_DIR, f"{key}.msg")


class ExchangeLedger:
    """Durable archive that pairs requests and receipts into exchanges."""

    def __init__(self, archive_dir: str) -> None:
        self.archive_dir = archive_dir
        self._index_path = os.path.join(archive_dir, _INDEX_NAME)
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        os.makedirs(os.path.join(archive_dir, _REQUEST_DIR), exist_ok=True)
        os.makedirs(os.path.join(archive_dir, _REPLY_DIR), exist_ok=True)
        self._load()

    # -- public API --------------------------------------------------------

    def record_request(self, packet: Packet, raw: bytes | None = None,
                       offset: int | None = None) -> ExchangeRecord:
        """Archive a request, pairing it with any earlier matching receipt."""
        with self._lock:
            return self._record_side("request", packet.signature, packet, raw, offset)

    def record_reply(self, reply: Reply, raw: bytes | None = None,
                     offset: int | None = None) -> ExchangeRecord:
        """Archive a receipt, pairing it with any earlier matching request."""
        with self._lock:
            return self._record_side("reply", reply.request_signature, reply, raw, offset)

    def record(self, message: Packet | Reply, raw: bytes | None = None,
               offset: int | None = None) -> ExchangeRecord:
        """Archive either a request packet or a rank reply."""
        if isinstance(message, Packet):
            return self.record_request(message, raw, offset)
        if isinstance(message, Reply):
            return self.record_reply(message, raw, offset)
        raise ContractError("ledger accepts Packet or Reply messages")

    def get(self, key: str) -> ExchangeRecord | None:
        """Return the record for an exchange key, or ``None`` if unknown."""
        with self._lock:
            entry = self._entries.get(key)
            return self._to_record(key, entry) if entry is not None else None

    def states(self, *states: ExchangeState) -> tuple[ExchangeRecord, ...]:
        """Return all records in the given states (all records if omitted)."""
        wanted = set(states) if states else set(ExchangeState)
        with self._lock:
            return tuple(self._to_record(key, entry)
                         for key, entry in sorted(self._entries.items())
                         if ExchangeState(entry["state"]) in wanted)

    @property
    def confirmed(self) -> tuple[ExchangeRecord, ...]:
        return self.states(ExchangeState.CONFIRMED)

    @property
    def pending(self) -> tuple[ExchangeRecord, ...]:
        return self.states(ExchangeState.AWAITING_REPLY, ExchangeState.AWAITING_REQUEST)

    def load_request(self, key: str) -> Packet | None:
        """Decode the archived request bytes for a key."""
        from expertrelay.dispatch.wire import unpack_request
        with self._lock:
            entry = self._entries.get(key)
            path = entry["request_path"] if entry else None
        if path is None or not os.path.exists(path):
            return None
        with open(path, "rb") as handle:
            return unpack_request(handle.read())

    def load_reply(self, key: str) -> Reply | None:
        """Decode the archived receipt bytes for a key."""
        from expertrelay.dispatch.wire import unpack_reply
        with self._lock:
            entry = self._entries.get(key)
            path = entry["reply_path"] if entry else None
        if path is None or not os.path.exists(path):
            return None
        with open(path, "rb") as handle:
            return unpack_reply(handle.read())

    # -- internals ---------------------------------------------------------

    def _record_side(self, side: str, key: str, message: Packet | Reply,
                     raw: bytes | None, offset: int | None) -> ExchangeRecord:
        from expertrelay.dispatch.wire import pack_reply, pack_request
        if raw is None:
            raw = pack_request(message) if side == "request" else pack_reply(message)  # type: ignore[arg-type]
        entry = self._entries.get(key)
        path_field = f"{side}_path"
        offset_field = f"{side}_offset"
        canonical = (_canonical_request_path(self.archive_dir, key) if side == "request"
                     else _canonical_reply_path(self.archive_dir, key))
        if entry is None:
            entry = self._new_entry(side, key, message, offset)
            entry[path_field] = canonical
            self._entries[key] = entry
            self._write_message(canonical, raw)
        else:
            self._guard_consistency(side, key, entry, message)
            if entry[path_field] is not None:
                # Identical re-send: verify the archived bytes are the same.
                with open(entry[path_field], "rb") as handle:
                    if handle.read() != raw:
                        self._mark_conflict(entry, side, key)
                        self._persist()
                        raise ContractError(
                            f"conflicting {side} re-send for exchange {key}")
                return self._to_record(key, entry)
            entry[path_field] = canonical
            entry[offset_field] = offset
            self._write_message(canonical, raw)
        self._recompute_state(entry)
        self._persist()
        return self._to_record(key, entry)

    def _new_entry(self, side: str, key: str, message: Packet | Reply,
                   offset: int | None) -> dict:
        if side == "request":
            assert isinstance(message, Packet)
            rank, plan, topology = message.destination, message.plan, message.topology
            return {"key": key, "state": ExchangeState.AWAITING_REPLY.value, "rank": rank,
                    "plan": plan, "topology": topology,
                    "request_path": None, "reply_path": None,
                    "request_offset": offset, "reply_offset": None, "conflicts": []}
        assert isinstance(message, Reply)
        return {"key": key, "state": ExchangeState.AWAITING_REQUEST.value,
                "rank": message.rank, "plan": message.plan, "topology": message.topology,
                "request_path": None, "reply_path": None,
                "request_offset": None, "reply_offset": offset, "conflicts": []}

    def _guard_consistency(self, side: str, key: str, entry: dict,
                           message: Packet | Reply) -> None:
        if side == "request":
            assert isinstance(message, Packet)
            header = (message.plan, message.topology, message.destination)
        else:
            assert isinstance(message, Reply)
            if message.request_signature != key:
                raise ContractError("reply is filed under a different request signature")
            header = (message.plan, message.topology, message.rank)
        if header != (entry["plan"], entry["topology"], entry["rank"]):
            self._mark_conflict(entry, side, key)
            self._persist()
            raise ContractError(f"conflicting {side} header for exchange {key}")

    def _mark_conflict(self, entry: dict, side: str, key: str) -> None:
        entry["state"] = ExchangeState.CONFLICT.value
        note = f"{side}:{key}"
        if note not in entry["conflicts"]:
            entry["conflicts"].append(note)

    def _recompute_state(self, entry: dict) -> None:
        if entry["state"] == ExchangeState.CONFLICT.value:
            return
        if entry["request_path"] is not None and entry["reply_path"] is not None:
            entry["state"] = ExchangeState.CONFIRMED.value
        elif entry["request_path"] is not None:
            entry["state"] = ExchangeState.AWAITING_REPLY.value
        else:
            entry["state"] = ExchangeState.AWAITING_REQUEST.value

    def _write_message(self, path: str, raw: bytes) -> None:
        directory = os.path.dirname(path)
        handle = tempfile.NamedTemporaryFile(dir=directory, delete=False)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(handle.name, path)
        except BaseException:
            handle.close()
            if os.path.exists(handle.name):
                os.unlink(handle.name)
            raise

    def _persist(self) -> None:
        payload = json.dumps(self._entries, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True).encode("ascii")
        handle = tempfile.NamedTemporaryFile(dir=self.archive_dir, delete=False)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(handle.name, self._index_path)
        except BaseException:
            handle.close()
            if os.path.exists(handle.name):
                os.unlink(handle.name)
            raise

    def _load(self) -> None:
        if not os.path.exists(self._index_path):
            self._entries = {}
            return
        with open(self._index_path, "rb") as handle:
            data = handle.read()
        if not data:
            self._entries = {}
            return
        loaded = json.loads(data.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ContractError("corrupt exchange archive index")
        self._entries = loaded

    def _to_record(self, key: str, entry: dict) -> ExchangeRecord:
        return ExchangeRecord(
            key=key,
            state=ExchangeState(entry["state"]),
            rank=entry["rank"],
            plan=entry["plan"],
            topology=entry["topology"],
            request_path=entry["request_path"],
            reply_path=entry["reply_path"],
            request_offset=entry["request_offset"],
            reply_offset=entry["reply_offset"],
            conflicts=tuple(entry["conflicts"]))
