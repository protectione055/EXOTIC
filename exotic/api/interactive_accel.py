"""Run-scoped aperture selection for the standard EXOTIC reducer."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np


@dataclass
class Reduction:
    backend: str
    cuda_stars: int = 0
    cpu_stars: int = 0

    def measure(self, images, positions, radii, center):
        from exotic_accel import apertures

        values, actual = apertures(
            images, positions, radii, backend=self.backend, center=center
        )
        if actual == "cuda":
            self.cuda_stars += len(images)
        else:
            self.cpu_stars += len(images)
            if self.backend == "auto":
                self.backend = "cpu"
        return values


_active = ContextVar("aperture_reduction", default=None)


@contextmanager
def selection(mode):
    if mode is None:
        mode = os.getenv("EXOTIC_APERTURE_BACKEND", "native")
    if mode not in {"auto", "cpu", "cuda", "native"}:
        raise ValueError("Invalid aperture backend")
    state = Reduction(mode)
    token = _active.set(state)
    try:
        yield state
    finally:
        _active.reset(token)


def frame_sums(data, stars, radii, center):
    """Pack finite interior star cutouts in one launch. Return raw sums and areas by ID."""
    state = _active.get()
    if state is None:
        state = Reduction(os.getenv("EXOTIC_APERTURE_BACKEND", "native"))
    if state.backend == "native":
        return {}
    r = np.asarray(radii, dtype=float).reshape(-1)
    if not r.size or not np.isfinite(r).all() or r.min() <= 0 or r.max() > 128:
        return {}
    m = int(np.ceil(r.max())) + 1
    keys, tiles, positions = [], [], []
    for key, (xc, yc) in stars.items():
        if not np.isfinite([xc, yc]).all():
            continue
        x, y = round(xc), round(yc)
        if not (m <= x < data.shape[1] - m and m <= y < data.shape[0] - m):
            continue
        tile = data[y - m : y + m + 1, x - m : x + m + 1]
        if np.isfinite(tile).all():
            keys.append(key)
            tiles.append(tile)
            positions.append([[xc - x + m, yc - y + m]])
    if not keys:
        return {}
    values = state.measure(np.stack(tiles), positions, r, center)[:, 0]
    return dict(zip(keys, values))


def save_posterior(fit, directory):
    """Write the final weighted UltraNest samples, preserving exact parameter order."""
    keys = list(getattr(fit, "sampled_keys", []))
    if not keys or getattr(fit, "ns_type", None) != "ultranest":
        raise ValueError("No final UltraNest posterior available")
    points, logl, weights = fit._get_triangle_plot_samples()
    if (
        weights is None
        or points.shape != (len(weights), len(keys))
        or logl.shape != weights.shape
        or not np.isfinite(logl).all()
        or not np.isfinite(points).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid posterior samples")
    weights = weights / weights.sum()
    np.savetxt(
        directory / "FinalPosterior.csv",
        np.column_stack([points, logl, weights]),
        delimiter=",",
        header=",".join([*keys, "logl", "weight"]),
        comments="",
    )
    return len(weights), float(1.0 / (weights @ weights))
