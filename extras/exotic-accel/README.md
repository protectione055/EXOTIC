# Optional EXOTIC batch photometry

This optional package adds a NumPy reference backend and optional CUDA kernels for translation tracking and circular aperture integration. It does not modify EXOTIC defaults, packaging or its native ABI. It targets development revision cba23c3262239283e325aeecafbefbcba368dfe6.

## Install

Run these commands from this module directory in a fresh Python 3.12 environment. For CPU processing use `python -m pip install '.[test]'`. For CUDA 12 with a compatible NVIDIA driver use `python -m pip install '.[cuda12,test]'`. The wheel includes the CUDA source. CuPy compiles it on first use. No CUDA-specific dependency is required for CPU processing.

## Example

```python
from pathlib import Path
from exotic_accel import reduce_fits

# Provide science files in observation order and zero-based reference coordinates.
paths = sorted(Path("HatP32Dec202017").glob("*.FITS"))
from astropy.io import fits
paths.sort(key=lambda p: fits.getheader(p)["UT-OBS"])
# For this field use the guide selection helper
# or provide your own bright isolated reference stars.
from exotic_accel import read_image
from exotic_accel import guides
result = reduce_fits(
    paths, [[424,286], [465,183], [512,263]],
    guides=guides(read_image(paths[0])), search=(310,100),
    cap=14000, guide_sky=True, radii=[3,4,5], backend="auto",
)
print(result.backend, result.flux.shape)
```

The public API includes read_image, read_stack, reduce_fits, reduce and apertures. The last accepts supplied centroids shaped (frames, stars, 2) and returns raw sums and areas plus the actual backend. The reduce functions return NumPy arrays for flux and sky (frames, stars, radii), xy (frames, stars, 2), and integer shift (frames, 2). Auto tries CUDA, warns on unavailability or resource failure and runs CPU. A failure in a later batch restarts all batches on CPU. Explicit cuda fails closed. Invalid science inputs raise errors on either backend.

The Astropy reader preserves input order, supports 2-D images, compressed FITS, scaling and named or numbered HDUs. Ambiguous HDUs need an explicit selection. Cubes, mixed dimensions, nonfinite pixels and incomplete windows are rejected. Specify a matched dark_path and optional dark_hdu for dark subtraction. No automatic flat, bias, gain normalization or timing corrections are applied. Choose worker count and batch_size to fit memory. FP64 arrays can be substantially larger than stored FITS data.

## Science limits

The reference pattern must overlap the sequence within the requested translation search. No blind solving, field rotation, meridian flip or moving-target support is implied. Verify reference star identities and drift on each new field. Tracking uses a 39-pixel window, three radius-4 centroid iterations and counts above median plus 5, with a minimum excess of 100 per iteration. This assumes count-like units. An annulus extends from r+2 to r+9 pixels. The default median estimator suits continuous values. The optional legacy mode reproduces the 4.3.1 capped-box mode on the tested integer observations. Do not equate either with development-branch weighted, sigma-clipped sky estimates.

## Integration boundary

Pass the original EXOTIC aperture_grid callable to exotic_accel.adapter.make_aperture_grid. The returned callable accelerates only fully covered finite no-sky apertures. It delegates background estimation, partial apertures and unsupported geometry to the original implementation. No automatic patching occurs. Prefer the batched apertures API over per-star GPU transfers. Test actual throughput before enabling any default. The earlier data-specific benchmark does not describe this portable package.

## Regression

Run `python -m pytest -q` for portable tests. Set TEST_CUDA=1 for GPU checks. To compare against the development C ABI on Linux, build the unmodified source in a separate checkout.

```bash
g++ -O2 -std=c++17 -shared -fPIC "$EXOTIC_ROOT/exotic/api/native/hybrid4_capi.cpp" -o native.so
EXOTIC_NATIVE=./native.so TEST_CUDA=1 python -m pytest -q tests/check_native.py
```

Set OBS_ROOT to a local observation directory to run real GPU tests. The HAT-P-32 sample is available in [EXOTIC_sampledata](https://github.com/rzellem/EXOTIC_sampledata/tree/e48fda38ff0d245d961369528f1ab71cd643de22). Place it at hat/HatP32Dec202017 beneath OBS_ROOT and run `python -m pytest -q tests/check_real.py -k hat`. The optional WASP-10 test expects local data/images and data/darks, plus pipeline/ref.npz (ids, pos) and pipeline/science.npz (xy, flux) from an independent baseline. Observations and historical results are excluded from the repository. Tests never download data.

Verified on WSL2, Python 3.12, Astropy 8.0.1 and CuPy 14.3.0. CPU and GPU centroids agreed on 84 WASP-10 and 142 HAT-P-32 frames. Maximum absolute flux differences were below 3e-11 ADU. HAT-P-32 exercises relative agreement and drift consistency, not independent validation of planet parameters. The adapter was checked against the compiled aperture ABI. Cross-platform CLI verification remains separate work.

## EXOTIC command integration

Install this branch of EXOTIC as well as the optional package above. A regular
EXOTIC reduction uses the original aperture kernel by default. To switch the
C++ photometry path's interior aperture sums, set EXOTIC_APERTURE_BACKEND to
cpu, cuda or auto. Native sky, partial apertures, bad pixels and unsupported
radii remain on the original path. Per-star transfers can be expensive.

For bulk tracking and fitting, use the dedicated mode of the same console command.
Adapt hat-example.json to the observation and run

    exotic --batch-fits hat-example.json --backend auto --output results

The example targets HatP32Dec202017 from EXOTIC_sampledata. It uses orbital
seeds from inits.json and illustrative Claret coefficients for regression.
Input paths are relative to the configuration. Supply site as east longitude
and latitude in degrees plus height in metres, radec as ICRS degrees, radius
in pixels, and stars as zero-based x,y pairs with target first. Use UTC ISO
exposure starts (time_key defaults to UT-OBS, header_hdu to 0), EXPTIME in
seconds and optionally a matched reduction.dark_path. Other reduction options
pass through to reduce_fits. Check automatically chosen guides or supply
reduction.guides in reference coordinates. Batch size trades memory for
throughput. Set backend cuda to disallow CPU retry.

The command sorts by mid-exposure BJD TDB, uses a fixed comparison sum,
normalizes by the median and fits the native exposure-integrated Claret model
in log flux with an intercept and linear airmass term. Period and epoch are in
days (BJD TDB for the epoch), inc and omega in degrees. Only radius ratio and
the nearby transit midpoint vary in the nonlinear search. Use a reliable seed
and check coverage, contamination and residuals. There is no automatic
outlier rejection, uncertainty estimation, interactive aperture selection or
AAVSO export in this mode. Outputs curve.csv, photometry.npz and fit.json
replace like-named files. The fit runs on CPU with either backend.

For the optional CLI regression, set BATCH_CONFIGS to a directory with
wasp.json and hat.json for the 84 and 142 frame series, set TEST_CUDA=1
and run python -m pytest -q tests/test_batch_fits.py from the repository root.

## Complete interactive reduction with posterior sampling

From an installation of this fork and exotic-accel, run

    exotic --aperture-backend ask --save-posterior

Choose cuda, Complete Reduction, an initialization file, then FITS aperture
photometry. You can also use the normal --reduce option with the file name
and --aperture-backend cuda. Enable aperture photometry in the input file.
The menu is opt-in. The default remains native unless EXOTIC_APERTURE_BACKEND
is set. Explicit CLI selection overrides the environment for this invocation.
The cpu and auto choices use the optional package. Auto can retry on NumPy.

The standard reducer retains calibration, geometric alignment, PSF centroids,
sky clipping, noise budgets, comparison selection, UltraNest and the AAVSO
writer. It batches interior stellar cutouts for each frame on the selected
aperture backend. Edges and invalid cutouts remain native. The log counts
accelerator evaluations including aperture tuning, not unique stars or frames.
PSF-only reductions cannot benefit from this option. GPU startup and data
transfer can outweigh savings, particularly on small frames.

For a complete transit fit, --save-posterior writes FinalPosterior.csv into
working_artifacts with the sampled parameter names, log likelihood and
normalized weights. Preserve these weights in posterior summaries. Quick Look
does not perform this sampling. AAVSO output is generated locally. For an
unnamed passband entered with manual limb darkening, --manual-filter-code
accepts an explicit observer-supplied AAVSO filter code. Verify the passband,
timestamp convention, calibration and fit quality before submitting data.
