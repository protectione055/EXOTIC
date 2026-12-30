"""Opt-in tests for supplied observations. No network access or automatic downloads."""

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from exotic_accel import guides, read_image, reduce_fits


@pytest.mark.parametrize("target", ["wasp", "hat"])
def test_real(target):
    if not os.environ.get("OBS_ROOT"):
        pytest.skip("set OBS_ROOT to opt into real data")
    root = Path(os.environ["OBS_ROOT"])
    if target == "wasp":
        p = np.load(root / "pipeline/ref.npz")
        stars = [
            p["pos"][np.flatnonzero(p["ids"] == i)[0]]
            for i in [82, 23, 26, 28, 31, 35, 38]
        ]
        args = dict(
            guides=p["pos"][:16],
            dark_path=next((root / "data/darks").glob("*.FITS")),
            sky="legacy",
        )
        files = list((root / "data/images").glob("*.FITS"))
        assert len(files) == 84
    else:
        stars = [[424, 286], [465, 183], [512, 263]]
        files = list((root / "hat/HatP32Dec202017").glob("*.FITS"))
        assert len(files) == 142
    files.sort(key=lambda f: fits.getheader(f)["UT-OBS"])
    if target == "hat":
        args = dict(
            guides=guides(read_image(files[0])),
            sky="median",
            guide_sky=True,
            search=(310, 100),
            cap=14000.0,
        )

    def run(b):
        return reduce_fits(
            files, stars, backend=b, radii=[3.0, 3.5, 4.0, 4.5, 5.0, 6.0], **args
        )

    a = run("cpu")
    b = run("cuda")
    print(
        target,
        len(files),
        "shifts",
        a.shift.min(0),
        a.shift.max(0),
        "min flux",
        a.flux.min(),
        "xy delta",
        abs(a.xy - b.xy).max(),
        "flux delta",
        abs(a.flux - b.flux).max(),
    )
    np.testing.assert_array_equal(a.shift, b.shift)
    np.testing.assert_allclose(a.xy, b.xy, atol=1e-9, rtol=0)
    np.testing.assert_allclose(a.flux, b.flux, atol=1e-7, rtol=1e-10)
    assert a.flux.min() > 0
    if target == "hat":
        assert a.shift[:, 0].min() < -250
        assert abs(np.diff(a.xy, axis=0)).max() < 30
        np.testing.assert_allclose(
            a.xy - a.xy[:, :1],
            np.broadcast_to(a.xy[:1] - a.xy[:1, :1], a.xy.shape),
            atol=4,
        )
    if target == "wasp":
        ref = np.load(root / "pipeline/science.npz")
        print(
            "previous CUDA max deltas",
            abs(b.xy - ref["xy"]).max(),
            abs(b.flux - ref["flux"]).max(),
        )
        np.testing.assert_allclose(b.xy, ref["xy"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(b.flux, ref["flux"], atol=1e-7, rtol=1e-10)
