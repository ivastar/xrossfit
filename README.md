<img width="518" height="213" alt="Screenshot 2026-07-16 at 13 42 07" src="https://github.com/user-attachments/assets/daccc716-9289-4126-9961-e3b9ce1d3ee0" />

Python tools for jointly fitting photometry and spectroscopy for astronomical sources.

## Features

- Validated input models for photometry and 1D spectra, both in CGS f_lambda
  (erg/s/cm2/Angstrom) — the same convention grizli's `GroupFitter.set_photometry`
  uses. A shared template coefficient in the joint fit only means one consistent
  physical amplitude if both channels are on the same physical flux convention;
  real catalog photometry (typically f_nu, e.g. Jy/microJy) must be converted
  before constructing `PhotometryData` (e.g. via `astropy.units.spectral_density`
  at each filter's pivot wavelength — see `scale_spectrum_to_photometry` for a
  worked example).
- Redshift-grid joint fitter with weighted photometry + spectrum objective.
- With the default `non_negative_templates=True`, the fitter projects out
  the signed spectral polynomial using QR, scales the template columns
  and solves for non-negative amplitudes with SciPy NNLS. It then recovers
  the polynomial coefficients. A full bounded least-squares solve handles
  rank-deficient polynomials and NNLS convergence failures.
  Setting `non_negative_templates=False` keeps ordinary least squares.
- Template basis loaded from eazy-py's basis sets (e.g. `fsps_full/tweak_fsps_QSF_12_v3`),
  with photometry projected through real filter transmission curves (`eazy.filters`,
  requesting f_lambda) rather than reinvented filter/template machinery.
- Spectral templates convolved to instrument resolution (Gaussian LSF set by
  `JointFitConfig.resolution_R`/`velocity_fwhm`) before resampling onto the
  observed grid, following the pattern in msaexp's `smooth_template_disp` —
  reimplemented in plain numpy since msaexp itself pulls in a numba pin
  incompatible with current Python and isn't a runtime dependency here.
- For slitless spectroscopy the LSF isn't set by a slit — it's the source's
  own spatial profile projected onto the dispersion axis. `SpectrumData.morphological_sigma_pix`
  carries that per-source width (in pixels; the caller derives it from
  whatever morphology catalog is at hand — e.g. a SExtractor-style semi-minor
  axis when the dispersion direction is aligned with it) and is combined in
  quadrature with the instrumental term. No survey-specific shape parameters
  are known to this package.
- Grizli-like fit output keys (`zbest`, `zgrid`, `chibest`, `coeffs`, `chi2`).
- `scale_spectrum_to_photometry` calibrates a spectrum's flux normalization onto
  photometry before fitting — real slitless-extracted spectra are commonly on a
  different absolute flux scale than broadband photometry. Follows the shape of
  grizli's `GroupFitter.scale_to_photometry` (fit a continuum, integrate it
  through filters that overlap the spectrum, solve for a wavelength-dependent
  scale), but solved as a plain weighted linear least squares rather than a
  nonlinear optimizer, and — since Euclid's ~6000 Å RGS window is comparable in
  width to a single NISP filter rather than much wider, as grizli assumes for
  JWST PRISM — extrapolates the continuum across each filter's full width
  instead of requiring near-total containment.
- `JointFitConfig.spec_sys_err`/`phot_min_err` are fractional systematic error
  floors added in quadrature to the spectral/photometric errors before
  fitting, matching grizli's `MultiBeam(sys_err=...)`/`set_photometry(min_err=...)`.
  Real per-pixel noise estimates are often formally too small (correlated or
  rebinned pixels, template mismatch), which — left unguarded — makes the fit
  overconfident: a statistical redshift uncertainty from chi2 curvature can
  come out unrealistically tiny even though it's computed correctly, simply
  because the input errors were too small to begin with. Both default to 0
  (no floor, matching prior behavior); grizli's own photometry default is 0.02.

## Installation

Install from PyPI:

```bash
pip install xrossfit
```

Real eazy-py template and filter data (including the Euclid VIS/Y/J/H filters)
is not bundled with the package and must be fetched once. This needs `git`, and
clones the eazy-photoz repository into the eazy-py installation:

```bash
python -c "import eazy; eazy.fetch_eazy_photoz()"
```

## Quick Start

```python
from xrossfit.example import run_synthetic_joint_fit

fit = run_synthetic_joint_fit()

print(fit["zbest"])
print(fit["chibest"])
print(fit["coeffs"])
```

For direct use with real eazy-py templates and Euclid filters:

```python
from xrossfit import FilterSet, TemplateLibrary

templates = TemplateLibrary.from_eazy_param_file("templates/fsps_full/tweak_fsps_QSF_12_v3.param")
filters = FilterSet.from_names(["Euclid_NISP.Y", "Euclid_NISP.J", "Euclid_NISP.H"])
```

then instantiate `JointTemplateFitter` with your own `PhotometryData` and
`SpectrumData` (see `spectrum_from_euclid_fits` for loading Euclid grism spectra).
Pass the grism's resolving power explicitly rather than relying on the default:

```python
from xrossfit import JointFitConfig, JointTemplateFitter

config = JointFitConfig(zgrid=..., resolution_R=450.0)  # override for your grism/band
fitter = JointTemplateFitter(config)
```

To guard against overconfident fits from formally-too-small input errors (both default to 0/off — grizli's own photometry default is 0.02; there's no equivalent standard default for the spectral floor, and neither has been calibrated against real Euclid data here, so pick values informed by your own residuals rather than copying an example number):

```python
config = JointFitConfig(zgrid=..., spec_sys_err=..., phot_min_err=...)
```

To calibrate a spectrum's flux scale onto photometry before fitting:

```python
from xrossfit import scale_spectrum_to_photometry

result = scale_spectrum_to_photometry(spectrum, photometry, filters)
calibrated_spectrum = result.spectrum  # use this in JointFitInput instead of the raw spectrum
```

See [`docs/notebooks/forward_model_templates.ipynb`](https://github.com/ivastar/xrossfit/blob/main/docs/notebooks/forward_model_templates.ipynb)
for a worked, executed example of forward-modeling eazy templates through
Euclid photometry and a resolution-convolved spectrum using the real
`PhotometryProjector`/`SpectrumProjector` code paths, and
[`docs/notebooks/validate_simulated_source.ipynb`](https://github.com/ivastar/xrossfit/blob/main/docs/notebooks/validate_simulated_source.ipynb)
for an end-to-end validation — a simulated source built from real templates
and filters, with an injected phot/spec calibration offset, noise, and
masked pixels, recovered via the full production pipeline (redshift,
template coefficients, and calibration scale). The same scenario runs as an
automated regression test in `tests/test_integration.py`.

## Development

This project uses [Pixi](https://pixi.sh) for a reproducible environment; install
Pixi first, then from a clone of the repository:

```bash
pixi install
pixi run fetch-eazy-data
```

Run tests:

```bash
pixi run test
```

Run lint/format checks:

```bash
pixi run lint
pixi run format-check
```

Build docs locally:

```bash
pixi run docs
```
