import hashlib
import json


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def fingerprint(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()
