"""Array kernels for the reference and CUDA paths."""

from functools import lru_cache
from importlib.resources import files

import numpy as np


@lru_cache(maxsize=2)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(
        files(__package__).joinpath("kernels.cu").read_text(),
        name,
        options=("--fmad=false",),
    )


def shifts(xp, im, guide, rx, ry, cap):
    nf, h, w = im.shape
    if xp is not np:
        out = xp.empty((nf, 2), xp.int32)
        _kernel("match")(
            (nf,),
            (256,),
            (
                im,
                xp.asarray(guide),
                out,
                *map(np.int32, (w, h, len(guide), rx, ry)),
                np.float64(cap),
            ),
        )
        return out

    def search(p, x, y):
        ok = (abs(x) <= rx) & (abs(y) <= ry)
        x = x[ok]
        y = y[ok]
        scores = np.zeros(len(x))
        for gx, gy in guide:
            u, v = x + gx, y + gy
            good = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            scores[good] += np.clip(p[v[good] - 1, u[good] - 1], 0, cap)
        i = np.argmax(scores)
        return x[i], y[i]

    xx, yy = np.meshgrid(np.arange(-rx, rx + 1, 3), np.arange(-ry, ry + 1, 3))
    a, b = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
    result = []
    for frame in im:
        p = np.zeros((h - 2, w - 2))
        for j in range(3):
            for i in range(3):
                p += frame[j : j + h - 2, i : i + w - 2]
        x, y = search(p, xx, yy)
        result.append(search(p, x + a, y + b))
    return np.array(result)


def window(xp, im, pos, m):
    y, x = xp.mgrid[-m : m + 1, -m : m + 1]
    u, v = xp.rint(pos).astype(xp.int64).transpose(2, 0, 1)
    return (
        im[
            xp.arange(len(im))[:, None, None, None],
            v[..., None, None] + y,
            u[..., None, None] + x,
        ],
        x,
        y,
    )


def centers(xp, im, initial):
    _, h, w = im.shape
    if bool(((initial < 23) | (initial >= xp.asarray([w - 23, h - 23]))).any()):
        raise ValueError("Tracking window crosses image boundary")
    cut, _, _ = window(xp, im, initial, 4)
    scores = sum(cut[..., j : j + 7, i : i + 7] for j in range(3) for i in range(3))
    idx = scores.reshape(*scores.shape[:2], 49).argmax(-1)
    peaks = xp.rint(initial) + xp.stack((idx % 7 - 3, idx // 7 - 3), -1)
    cut, x, y = window(xp, im, peaks, 19)
    weights = xp.maximum(cut - xp.median(cut, axis=(-2, -1), keepdims=True) - 5, 0)
    dx = dy = 0
    for _ in range(3):
        a = weights * ((x - dx) ** 2 + (y - dy) ** 2 < 16)
        total = a.sum((-2, -1), keepdims=True)
        if bool((total < 100).any()):
            raise ValueError("Insufficient centroid signal")
        dx = (a * x).sum((-2, -1), keepdims=True) / total
        dy = (a * y).sum((-2, -1), keepdims=True) / total
    if bool((dx * dx + dy * dy > 16).any()):
        raise ValueError("Centroid drift exceeds local search")
    return peaks + xp.stack([z[..., 0, 0] for z in (dx, dy)], -1)


def primitive(x, y, r):
    a = np.minimum(abs(x), r)
    b = np.minimum(abs(y), r)
    c = np.sqrt(np.maximum(0, r * r - b * b))
    val = 0.5 * (
        c * b
        + a * np.sqrt(np.maximum(0, r * r - a * a))
        + r * r * (np.arcsin(a / r) - np.arcsin(c / r))
    )
    return np.where((x < 0) != (y < 0), -1.0, 1.0) * np.where(
        a * a + b * b > r * r, val, a * b
    )


def circles(xp, im, pos, rs, center):
    nf, h, w = im.shape
    ns = pos.shape[1]
    out = xp.empty((nf, ns, len(rs), 2), dtype=xp.float64)
    if xp is not np:
        _kernel("circles")(
            (out.size // 2,),
            (256,),
            (
                im,
                xp.ascontiguousarray(pos),
                xp.asarray(rs),
                out,
                *map(np.int32, (w, h, ns, len(rs), center)),
            ),
        )
        return out
    for j, r in enumerate(rs):
        m = int(np.ceil(r))
        cut, x, y = window(np, im, pos, m)
        dx, dy = (np.rint(pos) - pos).transpose(2, 0, 1)[..., None, None]
        x = x + dx
        y = y + dy
        if center:
            area = x * x + y * y < r * r
        else:
            area = sum(
                i * k * primitive(x + i * 0.5, y + k * 0.5, r)
                for i in [-1, 1]
                for k in [-1, 1]
            )
            area = np.where(
                np.maximum(abs(x) - 0.5, 0) ** 2 + np.maximum(abs(y) - 0.5, 0) ** 2
                >= r * r,
                0,
                area,
            )
        out[:, :, j, 0] = (area * cut).sum((-2, -1))
        out[:, :, j, 1] = area.sum((-2, -1))
    return out
