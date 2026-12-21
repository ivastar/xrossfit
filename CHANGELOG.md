# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.1.0] - 2026-12-21

First release. xrossfit measures the redshift of a source by fitting its
broadband photometry and its 1D spectrum together, with linear
combinations of eazy-py templates on a grid of redshifts. It reads Euclid
grism spectra directly; other spectra and filters can be given as arrays
and eazy-py filter names.

### Added

- `JointTemplateFitter` fits photometry and a spectrum together on the
  redshift grid set in `JointFitConfig`, and returns a `JointFitResult`
  with the best redshift, the chi-squared curves, p(z) and the template
  coefficients. `JointFitResult.as_grizli_like_dict()` gives the same
  results under grizli's key names.
- `TemplateLibrary.from_eazy_param_file` loads an eazy-py template set and
  `FilterSet.from_names` picks filters from the eazy-py filter file. The
  template and filter data are not part of the package: fetch them once
  with `eazy.fetch_eazy_photoz()`.
- `PhotometryData` and `SpectrumData` hold the measurements. Both take
  fluxes in f_lambda (erg/s/cm2/Angstrom), so catalog photometry in f_nu
  has to be converted first.
- `spectrum_from_euclid_fits` turns a Euclid SIR combined 1D spectrum table
  into `SpectrumData`, applying the file's flux scale and its quality
  mask.
- The templates are smoothed to the resolution of the spectrum before they
  are compared with it: `JointFitConfig.resolution_R`, combined with a
  line width `velocity_fwhm` in km/s. The default `resolution_R=450` is a
  rough value for the Euclid NISP red grism; pass the resolving power of
  the grism and wavelength range in use. For slitless spectra,
  `SpectrumData.morphological_sigma_pix` adds the width of the source
  along the dispersion direction.
- `scale_spectrum_to_photometry` brings a spectrum onto the flux scale of
  the photometry before the fit, and returns the scaled spectrum in a
  `SpectrumScaleResult`.
- `JointFitConfig.spec_sys_err` and `phot_min_err` add a fractional error
  floor to the spectrum and the photometry, for input errors that are too
  small and would make the fit overconfident. Both are 0 (off) by
  default.
- `JointFitConfig.w_spec` weights the spectrum against the photometry.
  `polynomial_order` adds a polynomial to the spectral model only, for
  offsets the templates cannot fit: the default 0 is a constant, and -1
  turns it off.
- Template amplitudes are non-negative by default, while the polynomial
  coefficients can take either sign. Set
  `JointFitConfig.non_negative_templates=False` for an unconstrained
  least-squares fit.

[Unreleased]: https://github.com/ivastar/xrossfit/compare/0.1.0...HEAD
[0.1.0]: https://github.com/ivastar/xrossfit/releases/tag/0.1.0
