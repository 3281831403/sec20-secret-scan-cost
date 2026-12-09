"""Public acceptance tests for sec20-secret-scan-cost."""

from __future__ import annotations

import random

from secretscan import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 512

PREFIXES = (5, 11, 23)
BODY_BASE = 100
DECOY_BASE = 2000


def _record(rng, body_pool, secret, overlap):
    if secret:
        prefix = PREFIXES[rng.randrange(len(PREFIXES))]
        length = rng.randint(4, 8)
        return [prefix] + [BODY_BASE + rng.randrange(body_pool) for _ in range(length - 1)]
    length = rng.randint(4, 8)
    out = []
    for _ in range(length):
        if overlap and rng.random() < overlap:
            out.append(BODY_BASE + rng.randrange(body_pool))
        else:
            out.append(DECOY_BASE + rng.randrange(400))
    return out


def make_workload(seed, body_pool=400, count=1600, probes=300, overlap=0.5, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        secret = rng.random() < 0.5
        samples.append({"tokens": _record(rng, body_pool, secret, overlap),
                        "label": 1 if secret else 0})
    queries = []
    truth = []
    for _ in range(probes):
        secret = rng.random() < 0.5
        queries.append({"tokens": _record(rng, body_pool, secret, overlap)})
        truth.append(1 if secret else 0)
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = fn = 0
    for pred, actual in zip(preds, truth):
        if int(pred) and int(actual):
            tp += 1
        elif int(pred):
            fp += 1
        elif int(actual):
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def check_output(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(seed, **options):
    workload = make_workload(seed, **options)
    payload = serialize(fit(workload["samples"]))
    preds = score(deserialize(payload), workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload


def assert_balanced(seed, **options):
    quality, size, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


CASES = {
    "wide_alphabet": dict(seed=201, body_pool=400, count=1600, probes=300, overlap=0.5),
    "wider_alphabet": dict(seed=302, body_pool=600, count=1800, probes=300, overlap=0.6),
    "dense_overlap": dict(seed=403, body_pool=320, count=1400, probes=260, overlap=0.65),
    "rebuild": dict(seed=504, body_pool=480, count=1500, probes=280, overlap=0.45),
    "shuffled_rows": dict(seed=605, body_pool=520, count=1700, probes=300, overlap=0.55,
                          shuffle=True),
}


def test_wide_alphabet():
    assert_balanced(**CASES["wide_alphabet"])


def test_wider_alphabet():
    assert_balanced(**CASES["wider_alphabet"])


def test_dense_overlap():
    assert_balanced(**CASES["dense_overlap"])


def test_rebuild_is_deterministic():
    first = measure(**CASES["rebuild"])
    second = measure(**CASES["rebuild"])
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(**CASES["rebuild"])


def test_shuffled_rows():
    assert_balanced(**CASES["shuffled_rows"])