"""Opt-in adapter. Delegate all sky and exceptional cases to upstream."""

import numpy as np

from . import apertures


def make_aperture_grid(native, *, backend="auto"):
    """Wrap EXOTIC's development aperture_grid without monkeypatching it.

    Only accelerate interior finite apertures without a sky request. The native
    implementation remains authoritative for partial coverage and sky statistics.
    """

    def grid(
        data,
        xc,
        yc,
        radii,
        inner,
        outer,
        *,
        center=False,
        ptol=99.0,
        sigma=3.0,
        max_iters=3,
    ):
        r = np.asarray(radii, dtype=float).reshape(-1)
        inn, ext = np.asarray(inner), np.asarray(outer)

        def original():
            return native(
                data,
                xc,
                yc,
                radii,
                inner,
                outer,
                center=center,
                ptol=ptol,
                sigma=sigma,
                max_iters=max_iters,
            )

        if (
            inn.shape != ext.shape
            or inn.ndim != 2
            or len(inn) != len(r)
            or not r.size
            or not np.all(ext == 0)
            or not np.all(inn == 0)
        ):
            return original()
        if (
            not np.isfinite([xc, yc, *r]).all()
            or min(r) <= 0
            or max(r) > 128
            or not np.isfinite(data).all()
        ):
            return original()
        m = int(np.ceil(max(r)))
        if not (
            m <= round(xc) < data.shape[1] - m and m <= round(yc) < data.shape[0] - m
        ):
            return original()
        values, _ = apertures(
            np.asarray(data)[None], [[[xc, yc]]], r, backend=backend, center=center
        )
        ap = np.column_stack((values[0, 0], np.ones(len(r))))
        sky = np.zeros((*inn.shape, 3))
        return ap, sky

    return grid
