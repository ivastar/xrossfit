# xrossfit

Python tools for jointly fitting photometry and spectroscopy for astronomical sources.

## Features

- Validated input models for photometry and 1D spectra.
- Redshift-grid joint fitter with weighted photometry + spectrum objective.
- Template basis loaded from eazy-py's basis sets (e.g. `fsps_full/tweak_fsps_QSF_12_v3`),
  with photometry projected through real filter transmission curves (`eazy.filters`)
  rather than reinvented filter/template machinery.
- Grizli-like fit output keys (`zbest`, `zgrid`, `chibest`, `coeffs`, `chi2`).

## Installation

This project uses [Pixi](https://pixi.sh) for a reproducible environment; install
Pixi first, then:

```bash
pixi install
```

Real eazy-py template and filter data (including the Euclid VIS/Y/J/H filters)
is not bundled with the package and must be fetched once:

```bash
pixi run fetch-eazy-data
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

## Development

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
