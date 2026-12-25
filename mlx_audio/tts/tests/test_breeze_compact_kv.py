"""Block-by-block KV resizing must give the same bits as ``BatchKVCache``."""

import random

import pytest

try:
    import mlx.core as mx
except (ImportError, RuntimeError) as exc:  # pragma: no cover - no Metal host
    pytest.skip(f"MLX device unavailable: {exc}", allow_module_level=True)

from mlx_audio.lm.models import compact_kv
from mlx_audio.lm.models.cache import BatchKVCache
from mlx_audio.tts.tests.test_breeze_batch import (  # noqa: F401 - cpu is a fixture
    ROWS,
    _batch,
    _model,
    cpu,
)

LAYERS = 3


def _caches(rows, length, dtype, pads):
    mx.random.seed(3)
    caches = []
    for _ in range(LAYERS):
        cache = BatchKVCache(pads)
        cache.step = 64
        states = mx.random.normal((rows, 2, length, 8)).astype(dtype)
        cache.update_and_fetch(states, states * 2)
        caches.append(cache)
    return caches


def _write(caches, rows, dtype):
    states = mx.ones((rows, 2, 1, 8), dtype) * 1.5
    for cache in caches:
        cache.update_and_fetch(states, states)


def _assert_same(actual, expected):
    for a, b in zip(actual, expected):
        assert a._idx == b._idx
        for x, y in ((a.keys, b.keys), (a.values, b.values)):
            assert x.shape == y.shape and x.dtype == y.dtype
            x, y = x[..., : a._idx, :], y[..., : b._idx, :]
            if x.dtype.size == 2:
                x, y = x.view(mx.uint16), y.view(mx.uint16)
            assert mx.array_equal(x, y)
        assert mx.array_equal(a.offset, b.offset)
        assert mx.array_equal(a.left_padding, b.left_padding)


def _refuse(first, times):
    """A probe that fails ``times`` times in a row from block ``first`` on."""
    left = [first, times]

    def fits(size):
        assert size > 0
        if left[0]:
            left[0] -= 1
            return True
        left[1] -= 1
        return left[1] < 0

    return fits


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("seed", range(8))
def test_resizing_matches_the_lazy_cache(cpu, dtype, seed):  # noqa: F811
    rng = random.Random(seed)
    rows, length = rng.randint(2, 9), rng.choice([64, 100, 128, 191])
    pads = [rng.randint(1, 20) for _ in range(rows)]
    expected, actual = (_caches(rows, length, dtype, pads) for _ in range(2))
    blocks = 2 * LAYERS

    def resize(function, *args):
        if not seed:  # no probe: nothing may be parked
            assert function(actual, *args) == 0
            return
        first = rng.randrange(blocks)
        times = rng.randint(1, blocks - first)
        parked = function(actual, *args, _refuse(first, times))
        # one refusal may be settled by waiting for the replaced blocks
        assert parked in (times - 1, times)

    while not compact_kv.needs_growth(expected[0], 1):
        _write(expected, rows, dtype)
        _write(actual, rows, dtype)
    resize(compact_kv.grow, 1)
    _write(expected, rows, dtype)
    _write(actual, rows, dtype)
    _assert_same(actual, expected)

    keep = sorted(rng.sample(range(rows), rng.randint(1, rows - 1)))
    index = mx.array(keep, dtype=mx.int32)
    for cache in expected:
        cache.filter(index)
    resize(compact_kv.keep_rows, index)
    _assert_same(actual, expected)
    _write(expected, len(keep), dtype)
    _write(actual, len(keep), dtype)
    _assert_same(actual, expected)


def test_no_room_is_reported_and_host_memory_is_bounded(cpu, monkeypatch):  # noqa: F811
    with pytest.raises(compact_kv.KVNoRoom):
        compact_kv.grow(_caches(2, 64, mx.float16, [0, 0]), 1, lambda size: False)
    monkeypatch.setattr(compact_kv, "PARK_LIMIT", 0)
    with pytest.raises(compact_kv.KVNoRoom):
        compact_kv.grow(_caches(2, 64, mx.float16, [0, 0]), 1, _refuse(0, 1))


@pytest.mark.parametrize("guarded", [False, True])
def test_batch_generate_output_does_not_change(cpu, monkeypatch, guarded):  # noqa: F811
    # one cache step per frame, so the batch grows often and compacts CFG rows
    monkeypatch.setattr(
        "mlx_audio.tts.models.breeze_tts.breeze_tts.BACKBONE_CACHE_STEP", 4
    )
    calls = {"grow": 0, "keep_rows": 0}
    for name in calls:
        original = getattr(compact_kv, name)

        def counted(*args, _name=name, _original=original):
            calls[_name] += 1
            return _original(*args)

        monkeypatch.setattr(
            f"mlx_audio.tts.models.breeze_tts.breeze_tts.{name}", counted
        )
    probes = []

    def fits(size):  # refuse now and then, so blocks are parked as well
        probes.append(size)
        return len(probes) % 5 != 0

    model, ref = _model(0), mx.ones((20,))
    options = dict(cfg_scale=3.0, temperature=0.9, seed=5, max_tokens=30)
    expected, expected_codes = _batch(model, ROWS, ref, **options)
    assert not any(calls.values())
    results, codes = _batch(
        model, ROWS, ref, compact_kv=True, kv_fits=fits if guarded else None, **options
    )
    assert calls["grow"] and calls["keep_rows"]
    assert bool(probes) == guarded
    assert codes == expected_codes
    assert [r.token_count for r in results] == [r.token_count for r in expected]


def test_probe_needs_compact_kv(cpu):  # noqa: F811
    with pytest.raises(ValueError, match="compact_kv"):
        list(_model(0).batch_generate(["a"], kv_fits=lambda size: True))


def test_growth_before_the_first_step_releases_the_prefill(
    cpu, monkeypatch
):  # noqa: F811
    # a cache step of 1 leaves no spare position after the prefill
    module = "mlx_audio.tts.models.breeze_tts.breeze_tts"
    monkeypatch.setattr(f"{module}.BACKBONE_CACHE_STEP", 1)
    freed, original = [], compact_kv.grow

    def grow(caches, n, fits):
        if not freed:
            size, old = caches[0].keys.nbytes, []

            def refuse_once(_):
                old.append(mx.get_active_memory())
                return len(old) > 1

            assert original(caches, n, refuse_once) == 1
            freed.append((old[0] - old[1], size))
            return 1
        return original(caches, n, fits)

    monkeypatch.setattr(f"{module}.grow", grow)
    options = dict(cfg_scale=3.0, temperature=0, max_tokens=3)
    expected, codes = _batch(_model(0), ROWS, mx.ones((20,)), **options)
    results, actual = _batch(
        _model(0), ROWS, mx.ones((20,)), compact_kv=True, **options
    )
    assert actual == codes
    ((released, size),) = freed
    assert released >= size
