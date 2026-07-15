import astropy.units as u
import numpy as np
import pytest

from conftest import requires_eazy_data
from xrossfit.calibration import scale_spectrum_to_photometry
from xrossfit.data_models import PhotometryData, SpectrumData
from xrossfit.filters import FilterSet


def _phot_flux_uJy(true_flam_fn, pivot_wavelengths):
    equiv = lambda piv: u.spectral_density(piv * u.AA)  # noqa: E731
    return np.array(
        [
            (true_flam_fn(piv) * u.erg / u.s / u.cm**2 / u.AA).to(u.uJy, equivalencies=equiv(piv)).value
            for piv in pivot_wavelengths
        ]
    )


@requires_eazy_data
def test_scale_recovers_injected_slope_with_two_bands():
    filters = FilterSet.from_names(["Euclid_NISP.Y", "Euclid_NISP.J", "Euclid_NISP.H"])

    wave = np.linspace(12500.0, 18500.0, 400)
    true_flam_fn = lambda w: 3e-17 - 5e-22 * (w - 15000.0)  # noqa: E731
    rng = np.random.default_rng(0)
    flux = true_flam_fn(wave) * 0.2 + rng.normal(0, 5e-19, wave.shape)  # under-calibrated by ~5x
    spectrum = SpectrumData(
        wavelength=wave, flux=flux, error=np.full_like(wave, 5e-19), mask=np.ones_like(wave, dtype=bool)
    )

    phot_flux = _phot_flux_uJy(true_flam_fn, filters.pivot_wavelengths)
    photometry = PhotometryData(flux=phot_flux, error=phot_flux * 0.02)

    result = scale_spectrum_to_photometry(spectrum, photometry, filters, scale_poly_order=1)

    assert len(result.filters_used) == 2
    assert "Euclid_NISP.Y" not in " ".join(result.filters_used)  # Y has ~0 coverage here

    ratio = result.spectrum.flux / spectrum.flux
    assert ratio.min() == pytest.approx(5.0, rel=0.05)
    assert ratio.max() == pytest.approx(5.0, rel=0.05)


@requires_eazy_data
def test_scale_single_band_fallback_is_stable_not_wildly_extrapolated():
    filters = FilterSet.from_names(["Euclid_NISP.Y", "Euclid_NISP.J", "Euclid_NISP.H"])

    # Narrow spectrum window deep inside J only -> single-band constant scale.
    wave = np.linspace(13400.0, 13800.0, 100)
    true_flam_fn = lambda w: 2e-17 + 0.0 * w  # noqa: E731
    rng = np.random.default_rng(1)
    flux = true_flam_fn(wave) * 0.5 + rng.normal(0, 3e-19, wave.shape)  # under-calibrated by 2x
    spectrum = SpectrumData(
        wavelength=wave, flux=flux, error=np.full_like(wave, 3e-19), mask=np.ones_like(wave, dtype=bool)
    )

    phot_flux = _phot_flux_uJy(true_flam_fn, filters.pivot_wavelengths)
    photometry = PhotometryData(flux=phot_flux, error=phot_flux * 0.02)

    result = scale_spectrum_to_photometry(spectrum, photometry, filters, scale_poly_order=1)

    assert len(result.filters_used) == 1
    assert len(result.scale_coeffs) == 1  # order forced to 0: can't fit a slope from one band

    ratio = result.spectrum.flux / spectrum.flux
    assert ratio == pytest.approx(2.0, rel=0.05)


@requires_eazy_data
def test_scale_rejects_too_few_valid_pixels():
    filters = FilterSet.from_names(["Euclid_NISP.J"])
    wave = np.linspace(13400.0, 13800.0, 50)
    spectrum = SpectrumData(
        wavelength=wave, flux=np.ones_like(wave), error=np.ones_like(wave), mask=np.ones_like(wave, dtype=bool)
    )
    photometry = PhotometryData(flux=np.array([1.0]), error=np.array([0.1]))

    with pytest.raises(ValueError, match="valid pixels"):
        scale_spectrum_to_photometry(spectrum, photometry, filters, min_valid_pixels=100)


@requires_eazy_data
def test_scale_requires_matching_filters_and_photometry_length():
    filters = FilterSet.from_names(["Euclid_NISP.J", "Euclid_NISP.H"])
    wave = np.linspace(13400.0, 13800.0, 150)
    spectrum = SpectrumData(
        wavelength=wave, flux=np.ones_like(wave), error=np.ones_like(wave), mask=np.ones_like(wave, dtype=bool)
    )
    photometry = PhotometryData(flux=np.array([1.0]), error=np.array([0.1]))

    with pytest.raises(ValueError, match="filters length"):
        scale_spectrum_to_photometry(spectrum, photometry, filters)
