"""Optional ABI parity check against the EXOTIC checkout, with no Python imports from it."""

import ctypes as c
import os

import numpy as np
import pytest

from exotic_accel.adapter import make_aperture_grid


@pytest.mark.parametrize("center", [True, False])
def test_native(center):
    if not os.getenv("EXOTIC_NATIVE"):
        pytest.skip("set EXOTIC_NATIVE to the compiled hybrid4 C ABI")
    fn = c.CDLL(os.environ["EXOTIC_NATIVE"]).exotic_aperture_grid
    i, d, p, n = c.c_int, c.c_double, c.c_void_p, c.c_size_t
    fn.argtypes = [p, i, i, i, i, d, d, n, p, n, p, p, i, d, d, i, p, p, p, n]
    img = np.random.default_rng(77).normal(100, 15, (91, 128))
    r = np.array([1.7, 3.0, 4.2, 8.0])
    z = np.zeros((4, 1))
    ap = np.empty((4, 3))
    bg = np.empty((4, 1, 3))
    msg = c.create_string_buffer(512)
    for x, y in [(64.0, 45.0), (62.47, 34.63)]:
        assert (
            fn(
                img.ctypes.data,
                128,
                91,
                0,
                0,
                x,
                y,
                4,
                r.ctypes.data,
                1,
                z.ctypes.data,
                z.ctypes.data,
                center,
                99.0,
                3.0,
                3,
                ap.ctypes.data,
                bg.ctypes.data,
                msg,
                512,
            )
            == 0
        )
        for mode in ["cpu", "cuda"] if os.getenv("TEST_CUDA") else ["cpu"]:
            a, b = make_aperture_grid(None, backend=mode)(
                img, x, y, r, z, z, center=center
            )
            np.testing.assert_allclose(a, ap, rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(b, bg)
