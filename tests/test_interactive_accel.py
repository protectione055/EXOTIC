import os
from types import SimpleNamespace

import numpy as np
import pytest

from exotic.api.interactive_accel import frame_sums, save_posterior, selection
from exotic.api.photometry_cpp import aperture_grid


@pytest.mark.parametrize(
    "backend", ["cpu", "cuda"] if os.getenv("TEST_CUDA") else ["cpu"]
)
@pytest.mark.parametrize("center", [False, True])
def test_multiple_stars_and_scoped_selection(backend, center):
    pytest.importorskip("exotic_accel")
    image = np.random.default_rng(12).normal(50, 10, (128, 120))
    image[10, 11] = np.nan
    stars = {1: (49.21, 30.88), 2: (10, 11), 5: (1, 1), 0: (65.5, 75.5)}
    r = [3.0, 4.1, 5.6]
    with selection("native"):
        with selection(backend) as state:
            result = frame_sums(image, stars, r, center)
            assert set(result) == {0, 1}
            assert state.cuda_stars == (2 if backend == "cuda" else 0)
            assert state.cpu_stars + state.cuda_stars == 2
        assert not frame_sums(image, stars, r, center)
        for i, values in result.items():
            args = (image, *stars[i], r, [[7, 0]] * 3, [[12, 0]] * 3)
            expected, bg = aperture_grid(*args, center=center)
            actual, sky = aperture_grid(*args, center=center, prepared=values)
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-9)
            np.testing.assert_array_equal(bg, sky)


def test_posterior(tmp_path):
    samples = np.array([[1.0, 0.12], [2.0, 0.13]])
    fit = SimpleNamespace(
        ns_type="ultranest",
        sampled_keys=["tmid", "rprs"],
        _get_triangle_plot_samples=lambda: (
            samples,
            np.array([-1.0, -2.0]),
            np.array([2.0, 2.0]),
        ),
    )
    assert save_posterior(fit, tmp_path) == (2, 2.0)
    table = np.genfromtxt(tmp_path / "FinalPosterior.csv", names=True, delimiter=",")
    assert table.dtype.names == ("tmid", "rprs", "logl", "weight")
    np.testing.assert_array_equal(table["weight"], [0.5, 0.5])
    fit._get_triangle_plot_samples = lambda: (samples, np.ones(2), None)
    with pytest.raises(ValueError, match="Invalid posterior"):
        save_posterior(fit, tmp_path)


def test_interactive_menu_scopes_backend(monkeypatch):
    pytest.importorskip("exotic_accel")
    pytest.importorskip("ultranest")
    from exotic import exotic as runtime

    monkeypatch.delenv("EXOTIC_APERTURE_BACKEND", raising=False)
    monkeypatch.setattr(
        runtime, "parse_args", lambda: SimpleNamespace(aperture_backend="ask")
    )
    monkeypatch.setattr(runtime, "user_input", lambda *a, **kw: "cpu")

    def evaluate(*args):
        return frame_sums(np.ones((40, 40)), {1: (20, 20)}, [3], False)

    monkeypatch.setattr(runtime, "_run_reduction", evaluate)
    assert runtime._main_impl()[1][0, 0] == pytest.approx(9 * np.pi)
    assert not evaluate()
