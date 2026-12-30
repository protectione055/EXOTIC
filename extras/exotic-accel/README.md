# Optional EXOTIC batch photometry

This standalone experiment adds a NumPy reference backend and optional CUDA kernels for translation tracking and circular aperture integration. It does not modify EXOTIC defaults, packaging or its native ABI. It targets development revision cba23c3262239283e325aeecafbefbcba368dfe6.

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

Verified on WSL2, Python 3.12, Astropy 8.0.1 and CuPy 14.3.0. CPU and GPU centroids agreed on 84 WASP-10 and 142 HAT-P-32 frames. Maximum absolute flux differences were below 3e-11 ADU. HAT-P-32 exercises relative agreement and drift consistency, not independent validation of planet parameters. The adapter was checked against the compiled aperture ABI. Full EXOTIC application integration and its cross-platform CI remain separate work.
