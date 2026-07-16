from dataclasses import dataclass, replace

import astropy.units as u
import numpy as np

from .data_models import PhotometryData, SpectrumData
from .filters import FilterSet


@dataclass(frozen=True)
class SpectrumScaleResult:
    """Outcome of scaling a spectrum onto a photometric flux calibration."""

    spectrum: SpectrumData
    scale_coeffs: np.ndarray
    filters_used: tuple[str, ...]


def _filter_coverage_fraction(filt, wmin: float, wmax: float) -> float:
    """Fraction of a filter's throughput-weighted integral inside [wmin, wmax]."""
    wave = filt.wave
    throughput = filt.throughput
    significant = throughput > 1.0e-3 * throughput.max()
    if significant.sum() < 2:
        return 0.0

    total = np.trapezoid(throughput[significant], wave[significant])
    if total <= 0:
        return 0.0

    inside = significant & (wave >= wmin) & (wave <= wmax)
    if inside.sum() < 2:
        return 0.0

    covered = np.trapezoid(throughput[inside], wave[inside])
    return float(covered / total)


def scale_spectrum_to_photometry(
    spectrum: SpectrumData,
    photometry: PhotometryData,
    filters: FilterSet,
    scale_poly_order: int = 1,
    continuum_poly_order: int = 3,
    min_filter_coverage: float = 0.3,
    flux_unit: u.Unit = u.erg / u.s / u.cm**2 / u.AA,
    min_valid_pixels: int = 100,
) -> SpectrumScaleResult:
    """Rescale a spectrum's flux calibration onto photometry.

    Follows the shape of grizli's ``GroupFitter.scale_to_photometry``: fit a
    smooth continuum to the spectrum (here a low-order polynomial, chosen to
    not chase narrow emission lines), and solve for a low-order
    wavelength-dependent scale factor so the continuum's own synthetic
    photometry matches the real photometric fluxes. Unlike grizli, this is
    solved as a plain weighted linear least squares rather than with a
    nonlinear optimizer: since the scale multiplies the continuum pointwise
    and filter integration is linear, the synthetic photometry is linear in
    the scale-polynomial coefficients.

    Unlike grizli (which assumes photometric filters are ~fully contained in
    a much wider spectrum, as for JWST PRISM), Euclid's ~6000 Angstrom RGS
    window is comparable in width to a single NISP filter, so no filter is
    ever close to fully covered — the fitted continuum polynomial is
    extrapolated across each usable filter's full width rather than clipped
    to the spectrum's observed range, so partial overlap doesn't bias the
    synthetic photometry toward zero. ``min_filter_coverage`` then only
    needs to guard against filters with little-to-no overlap (pure
    extrapolation), not require near-total containment.

    Requires real eazy filter curves (``FilterSet.from_names``/``from_indices``),
    not the pivot-only synthetic ``FilterSet.from_pivot_wavelengths``, since
    it needs each filter's actual transmission curve.

    Parameters
    ----------
    spectrum : SpectrumData
        Spectrum to rescale.
    photometry : PhotometryData
        Photometric fluxes/errors, one per filter in ``filters``, in
        ``flux_unit`` (f_lambda by default, matching `PhotometryData`'s
        CGS f_lambda convention).
    filters : FilterSet
        Filters corresponding to ``photometry``, in the same order.
    scale_poly_order : int
        Requested order of the wavelength-dependent scale polynomial (0 =
        constant). Capped at ``n_usable_filters - 1`` since the system is
        otherwise underdetermined.
    continuum_poly_order : int
        Order of the polynomial fit to the spectrum used as an emission-line-safe
        continuum proxy for the filter integration.
    min_filter_coverage : float
        Minimum throughput-weighted fraction of a filter that must overlap
        the spectrum's wavelength range to use that filter (the rest of the
        filter's width is covered by extrapolating the continuum). If no
        filter meets this, falls back to the single best-covered filter
        (constant scale only).
    flux_unit : astropy.units.Unit
        Unit ``photometry.flux``/``.error`` are expressed in (default CGS
        f_lambda, erg/s/cm2/Angstrom, matching `PhotometryData`'s
        convention). Converted explicitly via `astropy.units` rather than
        assumed to already match, in case callers pass photometry in some
        other f_lambda-equivalent unit.
    min_valid_pixels : int
        Minimum number of valid (``spectrum.mask``) pixels required to trust
        a continuum fit at all. Below this, abandon rather than let a
        polynomial fit to too little data drive a calibration.

    Returns
    -------
    SpectrumScaleResult
    """
    from eazy.templates import Template

    if len(filters) != len(photometry.flux):
        raise ValueError("filters length must match photometry length")

    if int(np.sum(spectrum.mask)) < min_valid_pixels:
        raise ValueError(
            f"spectrum has only {int(np.sum(spectrum.mask))} valid pixels "
            f"(< min_valid_pixels={min_valid_pixels}); refusing to calibrate"
        )

    wmin = float(spectrum.wavelength.min())
    wmax = float(spectrum.wavelength.max())

    coverage = np.array([_filter_coverage_fraction(filt, wmin, wmax) for filt in filters.filters])
    usable = coverage >= min_filter_coverage

    if not np.any(usable):
        usable = np.zeros(len(filters), dtype=bool)
        usable[int(np.argmax(coverage))] = True
        scale_poly_order = 0

    n_usable = int(usable.sum())
    order = min(scale_poly_order, n_usable - 1)
    if order < 0:
        raise ValueError("no usable photometric filter found to calibrate against")

    usable_filters = [filt for filt, ok in zip(filters.filters, usable) if ok]
    filters_used = tuple(f.name for f in usable_filters)
    phot_flux = photometry.flux[usable]
    phot_err = photometry.error[usable]

    valid = spectrum.mask
    continuum = np.polynomial.Polynomial.fit(
        spectrum.wavelength[valid], spectrum.flux[valid], deg=continuum_poly_order, w=1.0 / spectrum.error[valid]
    )

    center = np.mean([filt.pivot for filt in usable_filters])
    norm_x = 1000.0
    # Extend the grid the continuum is evaluated on to cover each usable
    # filter's full significant-throughput width, not just the spectrum's
    # own range, so integrate_filter doesn't silently treat out-of-range
    # wavelengths as zero flux for partially-covered filters. Beyond the
    # spectrum's own observed range the continuum polynomial is evaluated
    # at the boundary wavelength (flat extrapolation) rather than
    # following the raw polynomial out — an order>=2 polynomial fit to a
    # narrow observed range diverges fast once evaluated far outside it,
    # which flat extrapolation avoids at the cost of some accuracy in the
    # uncovered part of a partially-covered filter.
    filter_lo = min(
        filt.wave[filt.throughput > 1.0e-3 * filt.throughput.max()].min() for filt in usable_filters
    )
    filter_hi = max(
        filt.wave[filt.throughput > 1.0e-3 * filt.throughput.max()].max() for filt in usable_filters
    )
    continuum_wave = np.linspace(min(wmin, filter_lo), max(wmax, filter_hi), 4000)
    continuum_flam = continuum(np.clip(continuum_wave, wmin, wmax))
    x = (continuum_wave - center) / norm_x

    design = np.zeros((n_usable, order + 1), dtype=float)
    for k in range(order + 1):
        basis_flam = (x**k) * continuum_flam
        basis_template = Template(arrays=(continuum_wave, basis_flam), name=f"scale_basis_{k}")
        basis_flam_cgs = basis_template.integrate_filter(usable_filters, flam=True, z=0.0)
        basis_flam_cgs = basis_flam_cgs * (u.erg / u.s / u.cm**2 / u.AA)
        design[:, k] = basis_flam_cgs.to(flux_unit).value

    weighted_design = design / phot_err[:, None]
    weighted_data = phot_flux / phot_err
    coeffs, *_ = np.linalg.lstsq(weighted_design, weighted_data, rcond=None)

    scale = np.zeros_like(spectrum.wavelength)
    x_spec = (spectrum.wavelength - center) / norm_x
    for k, c in enumerate(coeffs):
        scale += c * x_spec**k
    # A flux-calibration scale should be positive; floor rather than let a
    # poorly constrained edge extrapolation go negative and violate
    # SpectrumData's error > 0 requirement.
    scale = np.maximum(scale, 1.0e-6)

    scaled_spectrum = replace(spectrum, flux=spectrum.flux * scale, error=spectrum.error * scale)

    return SpectrumScaleResult(spectrum=scaled_spectrum, scale_coeffs=coeffs, filters_used=filters_used)
