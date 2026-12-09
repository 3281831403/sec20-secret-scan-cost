"""Secret scanner (current build).

The snapshot collects every token that showed up anywhere inside a confirmed
secret during training and flags a record when one of those tokens appears in
it.  With a narrow token alphabet the collected set stays small and precise;
with a wide one it drags in the ordinary filler that secrets are padded with.
"""

from __future__ import annotations

import struct

_MAGIC = b"SS0"


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    tokens = set()
    for item in samples:
        if int(item["label"]):
            for raw in item["tokens"]:
                tokens.add(int(raw))
    return {"tokens": sorted(tokens)}


def score(model, queries):
    known = set(model["tokens"])
    out = []
    for query in queries:
        hit = 0
        for raw in query["tokens"]:
            if int(raw) in known:
                hit = 1
                break
        out.append(hit)
    return out


def serialize(model):
    tokens = model["tokens"]
    body = bytearray()
    for token in tokens:
        body.extend(struct.pack("<H", token & 0xFFFF))
    return _MAGIC + struct.pack("<H", len(tokens)) + bytes(body)


def deserialize(data):
    head = len(_MAGIC) + 2
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total = struct.unpack("<H", data[len(_MAGIC):head])[0]
    body = data[head:]
    if len(body) != total * 2:
        raise ValueError("truncated snapshot")
    return {"tokens": [struct.unpack("<H", body[2 * i:2 * i + 2])[0] for i in range(total)]}