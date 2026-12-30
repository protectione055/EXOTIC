import os
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

import exotic_accel as ea
from exotic_accel import backend
from exotic_accel.adapter import make_aperture_grid


@pytest.mark.parametrize("dtype", ["int16", "int32", "uint16", "float32", "float64"])
def test_fits(tmp_path, dtype):
    a = np.arange(72 * 98).reshape(72, 98).astype(dtype)
    if dtype == "uint16":
        a += 40000
    files = []
    for i in [2, 0, 1]:
        path = tmp_path / f"{i}.fits.gz"
        fits.writeto(path, a + i)
        files.append(path)
    np.testing.assert_array_equal(ea.read_stack(files, workers=2), [a + 2, a, a + 1])


def test_hdus(tmp_path):
    a = np.arange(128 * 64, dtype="int16").reshape(64, 128)
    path = tmp_path / "extensions.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.CompImageHDU(a, name="SCI"),
            fits.ImageHDU(a + 2, name="VAR"),
        ]
    ).writeto(path)
    with pytest.raises(ValueError):
        ea.read_image(path)
    np.testing.assert_array_equal(ea.read_image(path, "SCI"), a)
    np.testing.assert_array_equal(ea.read_image(path, 2), a + 2)
    with pytest.raises(ValueError):
        ea.read_image(path, 0)
    fits.writeto(tmp_path / "cube.fit", a[None])
    with pytest.raises(ValueError):
        ea.read_image(tmp_path / "cube.fit")


def test_scaled(tmp_path):
    p = tmp_path / "scaled.fits"
    h = fits.PrimaryHDU(np.arange(6, dtype="int16").reshape(2, 3))
    h.header["BZERO"] = 80
    h.header["BSCALE"] = 0.5
    h.writeto(p)
    np.testing.assert_allclose(ea.read_image(p), np.arange(6).reshape(2, 3) * 0.5 + 80)


def test_failure(tmp_path):
    fits.writeto(tmp_path / "bad.fits", np.array([[np.nan]]))
    with pytest.raises(ValueError):
        ea.read_image(tmp_path / "bad.fits")
    with pytest.raises(ValueError):
        ea.reduce(np.zeros((1, 80, 90)), [[40, 40]], dark=np.zeros((1, 1)))
    with pytest.raises(ValueError):
        ea.apertures(np.ones((1, 50, 50)), [[[1, 1]]], [4])
    with pytest.raises(ValueError):
        ea.apertures(np.ones((1, 50, 50)), [[[20, 20]]], [-2])
    with pytest.raises(ValueError):
        ea.reduce(np.zeros((1, 80, 90)), [[40, 40]], backend="cpu", search=(0, 0))
    with pytest.raises(ValueError):
        ea.read_stack([])


def test_no_gpu(monkeypatch):
    def unavailable():
        raise ea.CudaUnavailable("mock")

    monkeypatch.setattr(backend, "_cuda", unavailable)
    args = (np.ones((1, 64, 64)), [[[32, 32]]], [3])
    with pytest.warns(RuntimeWarning):
        assert ea.apertures(*args)[1] == "cpu"
    with pytest.raises(ea.CudaUnavailable):
        ea.apertures(*args, backend="cuda")
    with pytest.raises(ValueError):
        ea.apertures(*args, backend="invalid")
    assert ea.apertures(*args, backend="cpu")[1] == "cpu"


def test_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            'import sys;sys.modules["scipy"]=None; import exotic_accel; assert "cupy" not in sys.modules',
        ],
        check=True,
    )


def test_adapter_fallback():
    def native(*args, **kwargs):
        return "original"

    call = make_aperture_grid(native, backend="cpu")
    img = np.ones((80, 100))
    assert call(img, 35, 35, [3], [[5]], [[10]]) == "original"
    assert call(img, 0, 0, [3], [[0]], [[0]]) == "original"
    ap, sky = call(img, 35, 35, [3], [[0]], [[0]])
    np.testing.assert_allclose(ap, [[9 * np.pi, 9 * np.pi, 1]])
    assert not sky.any()


modes = ["cpu"] + (["cuda"] if os.environ.get("TEST_CUDA") else [])


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("shape", [(90, 110), (133, 173)])
def test_synthetic(tmp_path, mode, shape):
    y, x = np.indices(shape)
    seeds = np.array([[32.0, 32.0], [65.0, 58.0]])
    dark = np.full(shape, 32780, dtype="uint16")
    fits.writeto(tmp_path / "dark.fit", dark)
    files = []
    expected = []
    for i, (dx, dy) in enumerate([(0, 0), (5, -4), (-2, 3)]):
        pos = seeds + [dx + 0.15, dy - 0.2]
        expected.append(pos)
        a = dark + sum(
            900 * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 2.5) for u, v in pos
        )
        path = tmp_path / f"frame{i}.fit"
        fits.writeto(path, a.astype("uint16"))
        files.append(path)
    result = ea.reduce_fits(
        files,
        seeds,
        dark_path=tmp_path / "dark.fit",
        radii=[2.5, 4],
        search=(7, 7),
        backend=mode,
        batch_size=2,
    )
    assert result.backend == mode
    np.testing.assert_allclose(result.xy, expected, atol=0.03)
    assert (result.flux[:, :, 1] > result.flux[:, :, 0]).all()
    rr = np.array([0.3, 2, 3.25, 6.7, 10])
    val, _ = ea.apertures(np.ones((3, *shape)), expected, rr, backend=mode)
    np.testing.assert_allclose(val[..., 0] / (np.pi * rr**2), 1, atol=1e-11)


def test_auto_uses_available_backend():
    args = (np.ones((1, 50, 50)), [[[25, 25]]], [3])
    if os.getenv("TEST_CUDA"):
        assert ea.apertures(*args)[1] == "cuda"
    elif os.getenv("CPU_ONLY"):
        with pytest.warns(RuntimeWarning):
            assert ea.apertures(*args)[1] == "cpu"
    else:
        assert ea.apertures(*args)[1] in {"cpu", "cuda"}


def test_no_scipy():
    assert "scipy" not in sys.modules
