"""Offline tests for the opt-in EXOTIC entry point."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import exotic
from exotic.api.limbdarkfast_cpp import claret_transit
from exotic.api.photometry_cpp import aperture_grid, fit_gaussian
from exotic.batch_fits import fit_transit


def test_fit_injected_signal():
    t = np.linspace(-0.11, 0.11, 120) + 2457000
    am = 1.2 + np.linspace(0, 0.4, len(t))
    exposure = np.full_like(t, 60 / 86400)
    planet = {
        "tmid": 2457000.003,
        "rprs": 0.147,
        "per": 3.0,
        "ars": 10.0,
        "inc": 89.0,
        "ecc": 0.0,
        "omega": 90.0,
        "u0": 0.0,
        "u1": 0.8,
        "u2": 0.0,
        "u3": -0.2,
    }
    flux = claret_transit(t, dict(planet, _exposure_time_days=exposure)) * np.exp(
        0.023 * am
    )
    result, pred = fit_transit(
        t, flux, am, exposure, dict(planet, rprs=0.16, tmid=2457000.0)
    )
    assert abs(result["tmid"] - planet["tmid"]) < 1e-7
    assert abs(result["rprs"] - planet["rprs"]) < 1e-6
    np.testing.assert_allclose(pred, flux, atol=1e-7)
    with pytest.raises(ValueError):
        fit_transit(t, -flux, am, exposure, planet)


def test_solver_callback():
    y, x = np.mgrid[:21, :21]
    image = 100 * np.exp(-((x - 10.3) ** 2 + (y - 9.7) ** 2) / 8) + 20
    result = fit_gaussian(
        x,
        y,
        image,
        [10, 10, 95, 2, 2, 0, 20],
        ([5, 5, 10, 1, 1, -1, 0], [15, 15, 150, 3, 3, 1, 40]),
    )
    assert result.success and result["cost"] < 1e-7


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "backend", ["cpu", "cuda"] if os.getenv("TEST_CUDA") else ["cpu"]
)
def test_main_grid(monkeypatch, center, backend):
    pytest.importorskip("exotic_accel")
    image = np.random.default_rng(5).normal(44, 5, (100, 100))
    for x in [45.33, 46.5, 0.2]:
        args = image, x, 40.3, [2.3, 4.5], [[5, 0], [7, 0]], [[10, 0], [12, 0]]
        monkeypatch.delenv("EXOTIC_APERTURE_BACKEND", raising=False)
        ap, sky = aperture_grid(*args, center=center)
        monkeypatch.setenv("EXOTIC_APERTURE_BACKEND", backend)
        actual, bg = aperture_grid(*args, center=center)
        np.testing.assert_allclose(actual, ap, rtol=1e-11, atol=1e-9)
        np.testing.assert_array_equal(bg, sky)


@pytest.mark.parametrize("target", ["wasp", "hat"])
def test_observations(tmp_path, monkeypatch, target):
    if not os.getenv("BATCH_CONFIGS") or not os.getenv("TEST_CUDA"):
        pytest.skip("Set BATCH_CONFIGS and TEST_CUDA for private observation tests")
    config = Path(os.environ["BATCH_CONFIGS"]) / (target + ".json")

    def execute(mode):
        out = tmp_path / mode
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "exotic",
                "--batch-fits",
                str(config),
                "--output",
                str(out),
                "--backend",
                mode,
            ],
        )
        exotic.cli()
        fit = json.loads((out / "fit.json").read_text())
        assert fit["backend"] == mode
        assert fit["frames"] == {"wasp": 84, "hat": 142}[target]
        assert fit["rms_ppm"] < 10000
        return (
            fit,
            np.loadtxt(out / "curve.csv", delimiter=",", skiprows=1),
            np.load(out / "photometry.npz"),
        )

    a, c, p = execute("cpu")
    b, d, q = execute("cuda")
    np.testing.assert_allclose(c, d, rtol=0, atol=1e-10)
    for key in ("tmid", "rprs"):
        assert abs(a[key] - b[key]) < 1e-7
    for key in p.files:
        np.testing.assert_allclose(p[key], q[key], rtol=0, atol=1e-7)
