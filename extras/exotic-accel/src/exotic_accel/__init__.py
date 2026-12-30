"""Optional batch photometry. No imports from EXOTIC or GPU packages at import time."""

from dataclasses import dataclass

import numpy as np

from .backend import CudaUnavailable, dispatch, host
from .io import read_image, read_stack
from .ops import centers, circles, shifts, window

__all__ = [
    "CudaUnavailable",
    "Result",
    "guides",
    "read_image",
    "read_stack",
    "reduce_fits",
    "reduce",
    "apertures",
]


@dataclass(frozen=True)
class Result:
    flux: np.ndarray
    sky: np.ndarray
    xy: np.ndarray
    shift: np.ndarray
    backend: str


def _finite(x, ndim):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite array of the specified rank")
    return x


def _radii(radii):
    r = _finite(radii, 1)
    if np.any((r <= 0) | (r > 128)):
        raise ValueError("Radii must lie in (0,128]")
    return r


def _check(xp, im, pos, m):
    if pos.shape[0] != len(im) or pos.shape[-1] != 2:
        raise ValueError("Expected (frames, stars, 2) coordinates")
    z = xp.rint(pos)
    if bool(((z < m) | (z >= xp.asarray(im.shape[:0:-1]) - m)).any()):
        raise ValueError("Incomplete aperture or background window")


def apertures(images, xy, radii, *, backend="auto", center=False):
    """Return (raw sums and areas [...,2], actual backend), without estimating sky."""
    im = _finite(images, 3)
    pos = _finite(xy, 3)
    rs = _radii(radii)
    _check(np, im, pos, int(np.ceil(rs.max())))
    return dispatch(
        backend,
        lambda xp: host(circles(xp, xp.asarray(im), xp.asarray(pos), rs, center)),
    )


def _sky(xp, im, xy, r, method):
    m = int(np.rint(r + 9))
    cut, x, y = window(xp, im, xy, m)
    dx, dy = (xp.rint(xy) - xy).transpose(2, 0, 1)[..., None, None]
    d = (x + dx) ** 2 + (y + dy) ** 2
    ring = (d > (r + 2) ** 2) & (d < (r + 9) ** 2)
    shape = cut.shape[:2]
    n = ring.sum((-2, -1))
    ordered = xp.sort(xp.where(ring, cut, xp.inf).reshape(*shape, -1), axis=-1)

    def at(i):
        return xp.take_along_axis(ordered, i[..., None], axis=-1)[..., 0]

    if method == "median":
        return (at(n // 2) + at((n - 1) // 2)) * 0.5
    # EXOTIC 4.3.1: cap the square using the annular percentile, then take its mode.
    rank = 99 * (n - 1)
    cutoff = (
        at(rank // 100)
        + (at((rank + 99) // 100) - at(rank // 100)) * (rank % 100) / 100.0
    )
    z = xp.sort(cut.reshape(*shape, -1), axis=-1)
    if xp is not np:
        from .ops import _kernel

        result = xp.empty(shape, dtype=xp.float64)
        _kernel("mode_rows")(
            ((result.size + 127) // 128,),
            (128,),
            (
                z,
                xp.ascontiguousarray(cutoff),
                result,
                np.int32(z.shape[-1]),
                np.int32(result.size),
            ),
        )
        return result
    starts = xp.concatenate(
        [xp.ones((*shape, 1), dtype=bool), z[..., 1:] != z[..., :-1]], -1
    )
    col = xp.arange(z.shape[-1])
    count = col - xp.maximum.accumulate(xp.where(starts, col, 0), axis=-1) + 1
    idx = xp.where(z <= cutoff[..., None], count, 0).argmax(-1)
    return xp.take_along_axis(z, idx[..., None], axis=-1)[..., 0]


def reduce(
    images,
    stars,
    *,
    guides=None,
    dark=None,
    radii=(3.0,),
    search=(100, 70),
    cap=9000.0,
    guide_sky=False,
    sky="median",
    backend="auto",
):
    """Reduce (frames, height, width) using a single reference field. Coordinates are zero-based x,y."""
    im = _finite(images, 3)
    star = _finite(stars, 2)
    rs = _radii(radii)
    guide = _finite(star if guides is None else guides, 2)
    if dark is not None:
        dark = _finite(dark, 2)
        if dark.shape != im.shape[1:]:
            raise ValueError("Dark shape mismatch")
    if sky not in ("legacy", "median"):
        raise ValueError("Unknown sky estimator")
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Expected positive guide cap")
    for a in (star, guide):
        if a.shape[1] != 2 or np.any((a < 0) | (a >= im.shape[:0:-1])):
            raise ValueError("Invalid reference positions")
    if len(search) != 2 or not all(
        isinstance(i, int) and 0 <= i <= 4096 for i in search
    ):
        raise ValueError("Invalid search extent")

    def execute(xp):
        data = xp.asarray(im)
        if dark is not None:
            data = data - xp.asarray(dark)
        if not bool(xp.isfinite(data).all()):
            raise ValueError("Nonfinite calibrated pixels")
        registration = data
        if guide_sky:
            registration = data - xp.median(
                data[:, ::8, ::8], axis=(1, 2), keepdims=True
            )
        shift = shifts(xp, registration, np.rint(guide).astype(np.int32), *search, cap)
        xy = centers(xp, data, xp.asarray(star)[None] + shift[:, None])
        _check(xp, data, xy, int(np.ceil(rs.max() + 9)))
        raw = circles(xp, data, xy, rs, False)
        bg = xp.stack([_sky(xp, data, xy, r, sky) for r in rs], axis=-1)
        flux = raw[..., 0] - bg * raw[..., 1]
        if not bool(xp.isfinite(flux).all()):
            raise ValueError("Nonfinite photometry")
        return tuple(map(host, (flux, bg, xy, shift)))

    arrays, actual = dispatch(backend, execute)
    return Result(*arrays, actual)


def reduce_fits(
    paths,
    stars,
    *,
    hdu=None,
    dark_path=None,
    dark_hdu=None,
    workers=4,
    batch_size=16,
    backend="auto",
    **kwargs,
):
    """Reduce ordered paths in bounded batches. Never mix backends within a result."""
    paths = list(paths)
    if not paths or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Invalid batch size or empty input")
    dark = None if dark_path is None else read_image(dark_path, dark_hdu)

    def run(mode):
        blocks = []
        shape = None
        for i in range(0, len(paths), batch_size):
            images = read_stack(paths[i : i + batch_size], hdu=hdu, workers=workers)
            if shape is not None and shape != images.shape[1:]:
                raise ValueError("Inconsistent image shapes")
            shape = images.shape[1:]
            block = reduce(images, stars, dark=dark, backend=mode, **kwargs)
            mode = block.backend
            blocks.append(block)
        return Result(
            *(
                np.concatenate([getattr(b, k) for b in blocks])
                for k in ("flux", "sky", "xy", "shift")
            ),
            mode,
        )

    try:
        return run(backend)
    except CudaUnavailable:
        if backend != "auto":
            raise
        import warnings

        warnings.warn("CUDA failed mid-batch; restarting on CPU", RuntimeWarning)
        return run("cpu")


def guides(a):
    """Suggest up to 20 well-separated peaks. Check them for saturation and artifacts."""
    a = _finite(a, 2)
    if min(a.shape) < 45:
        raise ValueError("Guide selection requires at least 45 pixels on both axes")

    m = sum(
        a[1 + y : a.shape[0] - 1 + y, 1 + x : a.shape[1] - 1 + x]
        for y in [-1, 0, 1]
        for x in [-1, 0, 1]
    )
    m[:20] = m[-20:] = -np.inf
    m[:, :20] = m[:, -20:] = -np.inf
    points = []
    for _ in range(20):
        y, x = np.unravel_index(m.argmax(), m.shape)
        if not np.isfinite(m[y, x]):
            break
        points.append([x + 1, y + 1])
        m[y - 10 : y + 11, x - 10 : x + 11] = -np.inf
    return points
