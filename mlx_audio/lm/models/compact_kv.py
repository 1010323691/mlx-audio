"""Resize a batched KV cache one block at a time to keep the memory peak low.

``BatchKVCache`` concatenates or filters every layer lazily, so one decode step
allocates the new K/V blocks of all layers while the old ones wait for the GPU
to finish with them.  Several old blocks then live next to their replacements,
and how many depends on host timing.  ``grow`` and ``keep_rows`` give the same
bits as the lazy versions, but replace one K or V block after another and wait
until the old memory is really returned: after every block, or after every
``GROUP`` bytes when ``fits`` guards the allocations (fewer waits, faster).

``fits(size)`` may report whether ``size`` bytes can be allocated right now.
Blocks that do not fit make room by parking blocks not yet processed in host
memory (at most ``PARK_LIMIT`` bytes).  If that is not enough either,
``KVNoRoom`` is raised before the failing allocation is attempted, so the GPU
stays usable and the caller can retry with fewer rows.
"""

import mlx.core as mx
import numpy as np

GROUP = 128 << 20
PARK_LIMIT = 4 << 30


class KVNoRoom(MemoryError):
    """The next block does not fit.  The cache is incomplete: redo the batch."""


def _settle():
    mx.synchronize()  # the GPU is done with the replaced blocks
    mx.clear_cache()  # hand them back to the driver


def _reshape(caches, on_card, on_host, count, fits):
    """Replace every K/V block; returns how many were parked in host memory.

    ``on_card`` and ``on_host`` are the MLX and numpy versions of one
    transform, ``count`` gives the number of elements of its result.
    """
    slots = [(cache, name) for cache in caches for name in ("keys", "values")]
    parked, moved, waiting = {}, 0, 0
    mx.eval([getattr(*slot) for slot in slots])
    _settle()

    def park(k):
        x = getattr(*slots[k])
        setattr(*slots[k], None)
        # numpy has no bfloat16, so 2-byte types travel as raw bits
        parked[k] = np.array(x.view(mx.uint16) if x.dtype.size == 2 else x), x.dtype
        del x
        _settle()

    want = [count(getattr(*slot)) * getattr(*slot).dtype.size for slot in slots]
    for k, slot in enumerate(slots):
        while fits is not None and not fits(want[k]):
            if waiting:  # first let the blocks already replaced go
                _settle()
                waiting = 0
                continue
            # park the last blocks first and this one last
            rest = [j for j in [*range(len(slots) - 1, k, -1), k] if j not in parked]
            held = sum(raw.nbytes for raw, _ in parked.values())
            if not rest or held + getattr(*slots[rest[0]]).nbytes > PARK_LIMIT:
                raise KVNoRoom(f"KV block of {want[k]} bytes does not fit")
            park(rest[0])
            moved += 1
        if k in parked:
            raw, dtype = parked.pop(k)
            # transformed on the host, so the card only needs the new block
            new = mx.array(on_host(raw))
            if new.dtype != dtype:
                new = new.view(dtype)
            del raw
        else:
            old = getattr(*slot)
            setattr(*slot, None)
            new = on_card(old)
            waiting += old.nbytes
            del old
        setattr(*slot, new)
        mx.async_eval(new)
        del new
        if waiting >= (GROUP if fits is not None else 1):
            _settle()
            waiting = 0
    _settle()
    return moved


def needs_growth(cache, n):
    """Whether writing ``n`` more positions makes ``cache`` allocate."""
    return cache.keys is not None and cache._idx + n > cache.keys.shape[2]


def grow(caches, n=1, fits=None):
    """Make room for ``n`` positions, as ``update_and_fetch`` would.

    All caches must hold the same number of positions.  Returns the number of
    blocks parked in host memory.
    """
    prev, step = caches[0]._idx, caches[0].step
    if any(cache._idx != prev for cache in caches):
        raise ValueError("all layer caches must have the same length")
    size = prev + (n + step - 1) // step * step

    def resize(xp, old):
        new = xp.zeros((*old.shape[:2], size, old.shape[3]), old.dtype)
        new[..., :prev, :] = old[..., :prev, :]
        return new

    return _reshape(
        caches,
        lambda old: resize(mx, old),
        lambda old: resize(np, old),
        lambda old: old.size // old.shape[2] * size,
        fits,
    )


def keep_rows(caches, index, fits=None):
    """Same as ``cache.filter(index)`` for every cache.

    Returns the number of blocks parked in host memory.
    """
    rows = np.array(index)
    moved = _reshape(
        caches,
        lambda old: old[index],
        lambda old: np.ascontiguousarray(old[rows]),
        lambda old: old.size // old.shape[0] * len(rows),
        fits,
    )
    for cache in caches:
        keys, values, before = cache.keys, cache.values, cache._idx
        # without keys, filter() only updates the offsets and the left padding
        cache.keys = cache.values = None
        cache.filter(index)
        pad = before - cache._idx
        cache.keys = keys[..., pad:, :] if pad else keys
        cache.values = values[..., pad:, :] if pad else values
    return moved
