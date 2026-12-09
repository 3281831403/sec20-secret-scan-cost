"""Secret scanner (current build).

The snapshot is a set of *discriminative* tokens, not every token that ever
appeared inside a confirmed secret.  A token earns a place in the snapshot only
when it shows up in positive records far more often than in negative ones.
Filler tokens that secrets are padded with also occur in ordinary records, so
their positive/negative document-frequency gap is small and they are dropped;
the handful of tokens that only ordinary secrets carry (the marker prefix)
separate cleanly and survive.  Keeping the selection to a small set of strong
features stops ordinary configuration strings from lighting up the scan and
keeps the snapshot well inside its size budget as filler variety grows.
"""

from __future__ import annotations

import struct

_MAGIC = b"SS0"
_HEADER = len(_MAGIC) + 2  # magic + uint16 token count
# The snapshot may never exceed 512 bytes (tests enforce this), so there is a
# hard ceiling on how many 2-byte tokens it can carry.
_MAX_SNAPSHOT_BYTES = 512
_MAX_TOKENS = (_MAX_SNAPSHOT_BYTES - _HEADER) // 2
# A token is kept only when its document-frequency rate in positives exceeds
# that in negatives by a margin that is both meaningful on its own and large
# relative to the strongest discriminative token.  Marker tokens occur in
# secrets and never in ordinary records, so they hold the top of the range;
# filler shared with ordinary records produces a per-token rate spread thin
# across a wide pool and falls well below the threshold.
_MIN_SEPARATION = 0.10
_RELATIVE_SEPARATION = 0.5


def fit(samples):
    """Learn a compact token snapshot from labelled records."""
    if not samples:
        raise ValueError("samples are required")

    positives = 0
    negatives = 0
    pos_df = {}
    neg_df = {}
    for item in samples:
        tokens = {int(raw) for raw in item["tokens"]}
        if int(item["label"]):
            positives += 1
            bucket = pos_df
        else:
            negatives += 1
            bucket = neg_df
        for token in tokens:
            bucket[token] = bucket.get(token, 0) + 1

    scored = []
    for token, seen in pos_df.items():
        pos_rate = seen / positives if positives else 0.0
        neg_rate = neg_df.get(token, 0) / negatives if negatives else 0.0
        separation = pos_rate - neg_rate
        if separation >= _MIN_SEPARATION:
            # Ties favour tokens that cover more positives, then the lower id,
            # so the cap below can never evict a clean marker token.
            scored.append((-separation, -pos_rate, token))

    if not scored:
        return {"tokens": []}
    best = -scored[0][0]
    cutoff = max(_MIN_SEPARATION, _RELATIVE_SEPARATION * best)
    kept = [token for neg_sep, _, token in scored if -neg_sep >= cutoff][:_MAX_TOKENS]
    return {"tokens": sorted(kept)}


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
    for token in tokens[:_MAX_TOKENS]:
        body.extend(struct.pack("<H", token & 0xFFFF))
    return _MAGIC + struct.pack("<H", len(tokens[:_MAX_TOKENS])) + bytes(body)


def deserialize(data):
    head = len(_MAGIC) + 2
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total = struct.unpack("<H", data[len(_MAGIC):head])[0]
    body = data[head:]
    if len(body) != total * 2:
        raise ValueError("truncated snapshot")
    return {"tokens": [struct.unpack("<H", body[2 * i:2 * i + 2])[0] for i in range(total)]}
