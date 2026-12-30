"""Parallel ingestion of real-valued 2-D FITS image planes."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits


def read_image(path, hdu=None):
    """Read physical values. Auto-select only an unambiguous 2-D image."""
    with fits.open(path, memmap=False, uint=True) as hdus:
        if hdu is None:
            images = [h for h in hdus if h.is_image and h.header.get("NAXIS") == 2]
            if len(images) != 1:
                raise ValueError("Expected one 2-D image; select an HDU explicitly")
            h = images[0]
        else:
            h = hdus[hdu]
        if (
            not h.is_image
            or h.data is None
            or h.data.ndim != 2
            or h.data.dtype.kind not in "iuf"
        ):
            raise ValueError("Expected a real-valued 2-D FITS image")
        arr = np.array(h.data, dtype=np.float64, order="C", copy=True)
        if not np.isfinite(arr).all():
            raise ValueError("Mask or repair invalid pixels before reduction")
        return arr


def read_stack(paths, *, hdu=None, workers=4):
    """Preserve caller order. Dark frame selection and time interpretation are caller-owned."""
    paths = list(paths)
    if not paths:
        raise ValueError("Empty image sequence")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(lambda p: read_image(p, hdu), paths)
        first = next(rows)
        out = np.empty((len(paths), *first.shape), dtype=np.float64)
        out[0] = first
        for i, frame in enumerate(rows, 1):
            if frame.shape != first.shape:
                raise ValueError("Inconsistent image shapes")
            out[i] = frame
    return out
