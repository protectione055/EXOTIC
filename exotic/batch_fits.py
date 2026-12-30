"""Offline FITS reduction for a fixed ensemble and known transit geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers

from .api.limbdarkfast_cpp import claret_transit


def timestamps(paths, cfg):
    """UTC exposure starts, sorted by time, with explicit east-positive longitude."""
    rows = []
    for path in paths:
        header = fits.getheader(path, cfg.get("header_hdu", 0))
        stamp = (
            str(header[cfg.get("time_key", "UT-OBS")])
            .removesuffix("-0000")
            .removesuffix("Z")
        )
        rows.append((stamp, float(header["EXPTIME"]), path))
    if len(rows) < 8:
        raise ValueError("Need at least eight exposures")
    stamps, seconds, paths = zip(*rows)
    seconds = np.asarray(seconds)
    if not np.all(np.isfinite(seconds) & (seconds > 0)):
        raise ValueError("Invalid exposure duration")
    lon, lat, height = cfg["site"]
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)
    target = SkyCoord(*cfg["radec"], unit="deg")
    with iers.conf.set_temp("auto_download", False):
        mid = (
            Time(list(stamps), format="isot", scale="utc", location=loc)
            + seconds * u.s / 2
        )
        bjd = (mid.tdb + mid.light_travel_time(target)).jd
        am = target.transform_to(AltAz(obstime=mid, location=loc)).secz.value
    idx = np.argsort(bjd)
    if not np.all(np.diff(bjd[idx]) > 0) or not np.all(np.isfinite(am) & (am >= 1)):
        raise ValueError("Duplicate times or invalid airmass")
    return [paths[i] for i in idx], bjd[idx], am[idx], seconds[idx] / 86400


def fit_transit(t, flux, am, exposure, planet):
    """Profile out a constant and airmass slope in log flux; refine Tc and radius locally."""
    if not np.all(np.isfinite(flux) & (flux > 0)):
        raise ValueError("Invalid differential flux")
    design = np.column_stack((np.ones_like(t), am - am.mean()))
    if np.linalg.matrix_rank(design) < 2:
        raise ValueError("Insufficient airmass variation")
    project = np.linalg.pinv(design)
    log_flux = np.log(flux)
    epoch = planet["tmid"]
    period = planet["per"]
    center = epoch + round((np.median(t) - epoch) / period) * period
    params = dict(planet, _exposure_time_days=exposure)

    def objective(point):
        radius, offset = point
        if not (0 < radius < 1 and t.min() < center + offset < t.max()):
            return np.inf, None, None
        params.update(rprs=radius, tmid=center + offset)
        transit = claret_transit(t, params)
        y = log_flux - np.log(transit)
        coeff = project @ y
        residual = y - design @ coeff
        return residual @ residual, transit * np.exp(design @ coeff), coeff

    point = np.array([planet["rprs"], 0.0])
    score, model, coeff = objective(point)
    if not np.isfinite(score):
        raise ValueError("Check transit epoch and radius")
    step = np.array([0.01, 0.005])
    directions = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    for _ in range(120):
        improved = False
        for candidate in point + step * directions:
            cost, prediction, trend = objective(candidate)
            if cost < score:
                point, score, model, coeff = candidate, cost, prediction, trend
                improved = True
        if not improved:
            step *= 0.5
            if step.max() < 1e-8:
                break
    else:
        raise ValueError("Fit did not converge")
    if np.ptp(model / np.exp(design @ coeff)) < 1e-7:
        raise ValueError("No resolved transit in model")
    return {
        "rprs": float(point[0]),
        "tmid": float(center + point[1]),
        "airmass_slope": float(coeff[1]),
        "rms_ppm": float(np.sqrt(np.mean((flux - model) ** 2)) * 1e6),
    }, model


def run(config, output, backend="auto"):
    from exotic_accel import guides, read_image, reduce_fits

    config = Path(config)
    cfg = json.loads(config.read_text(encoding="utf8"))
    root = config.parent
    paths, t, am, exposure = timestamps(
        (root / cfg["images"]).glob(cfg["pattern"]), cfg
    )
    options = dict(cfg.get("reduction", {}))
    if "dark_path" in options:
        options["dark_path"] = root / options["dark_path"]
    if "guides" not in options:
        options["guides"] = guides(read_image(paths[0], options.get("hdu")))
    if len(cfg["stars"]) < 2:
        raise ValueError("Supply target and at least one comparison")
    result = reduce_fits(
        paths, cfg["stars"], backend=backend, radii=[cfg["radius"]], **options
    )
    counts = result.flux[:, :, 0]
    if not np.all(np.isfinite(counts) & (counts > 0)):
        raise ValueError("Invalid stellar counts")
    flux = counts[:, 0] / counts[:, 1:].sum(axis=1)
    flux /= np.median(flux)
    summary, model = fit_transit(t, flux, am, exposure, cfg["planet"])
    summary.update(backend=result.backend, frames=len(t))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output / "curve.csv",
        np.column_stack((t, am, flux, model, flux - model)),
        delimiter=",",
        header="bjd_tdb,airmass,flux,model,residual",
        comments="",
    )
    np.savez(
        output / "photometry.npz",
        xy=result.xy,
        counts=counts,
        shift=result.shift,
        sky=result.sky,
    )
    (output / "fit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return summary


def run_cli(argv):
    parser = argparse.ArgumentParser(prog="exotic --batch-fits", description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    try:
        result = run(args.config, args.output, args.backend)
    except ModuleNotFoundError as exc:
        parser.error(f"Missing dependency {exc.name}. Install EXOTIC and exotic-accel.")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        ArithmeticError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(
            f"{type(exc).__name__} reducing {args.config.name}. Check inputs and backend."
        )
    print(json.dumps(result))
