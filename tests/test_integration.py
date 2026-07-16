import numpy as np
import pytest

from conftest import requires_eazy_data
from xrossfit.calibration import scale_spectrum_to_photometry
from xrossfit.data_models import JointFitInput, PhotometryData, SpectrumData
from xrossfit.filters import FilterSet
from xrossfit.fitter import JointFitConfig, JointTemplateFitter
from xrossfit.projectors import PhotometryProjector, SpectrumProjector
from xrossfit.templates import TemplateLibrary


@requires_eazy_data
def test_end_to_end_recovers_redshift_coefficients_and_calibration_scale():
    """Exercise the full production pipeline on synthetic-but-realistic data.

    Real eazy FSPS templates + real Euclid filters generate "true" photometry
    and spectrum via the actual PhotometryProjector/SpectrumProjector (not a
    reimplementation), with noise, a masked fraction of bad spectral pixels,
    and a deliberately injected flux-calibration offset between the spectrum
    and photometry (as real slitless-extracted spectra commonly have).
    scale_spectrum_to_photometry should recover that offset, and the joint
    fitter should then recover the true redshift and template coefficients
    from the calibrated data.
    """
    rng = np.random.default_rng(42)

    templates = TemplateLibrary.from_eazy_param_file("templates/fsps_full/tweak_fsps_QSF_12_v3.param")
    filters = FilterSet.from_names(["Euclid_VIS.vis", "Euclid_NISP.Y", "Euclid_NISP.J", "Euclid_NISP.H"])

    z_true = 1.0
    true_coeffs = np.zeros(templates.n_components)
    true_coeffs[0] = 1.0
    true_coeffs[6] = 0.3

    phot_projector = PhotometryProjector()
    spec_projector = SpectrumProjector(resolution_R=450.0, velocity_fwhm=100.0)

    spec_wave = np.linspace(12500.0, 18500.0, 400)
    morph_sigma_pix = 1.5

    phot_model = phot_projector.project(templates, z_true, filters)
    true_phot_flux = true_coeffs @ phot_model
    phot_err = np.abs(true_phot_flux) / 20.0  # SNR ~20
    photometry = PhotometryData(flux=true_phot_flux + rng.normal(0, phot_err), error=phot_err)

    spec_model = spec_projector.project(templates, z_true, spec_wave, morphological_sigma_pix=morph_sigma_pix)
    true_spec_flux = true_coeffs @ spec_model
    spec_err = np.full_like(spec_wave, np.median(np.abs(true_spec_flux)) / 8.0)  # SNR ~8
    spec_flux_noisy = true_spec_flux + rng.normal(0, spec_err)

    mask = np.ones_like(spec_wave, dtype=bool)
    mask[rng.choice(len(spec_wave), size=15, replace=False)] = False

    calibration_offset_true = 0.35  # spectrum under-calibrated relative to photometry
    spectrum_raw = SpectrumData(
        wavelength=spec_wave,
        flux=spec_flux_noisy * calibration_offset_true,
        error=spec_err * calibration_offset_true,
        mask=mask,
        morphological_sigma_pix=morph_sigma_pix,
    )

    cal_result = scale_spectrum_to_photometry(spectrum_raw, photometry, filters, scale_poly_order=1)
    recovered_offset = float(np.median(cal_result.spectrum.flux / spectrum_raw.flux))
    assert recovered_offset == pytest.approx(1.0 / calibration_offset_true, rel=0.05)

    data = JointFitInput(photometry=photometry, spectrum=cal_result.spectrum)
    zgrid = np.arange(0.5, 1.5, 0.02)
    config = JointFitConfig(zgrid=zgrid, w_spec=1.0, polynomial_order=0, resolution_R=450.0, velocity_fwhm=100.0)
    fitter = JointTemplateFitter(config)
    result = fitter.fit(data=data, templates=templates, filters=filters)

    assert result.zbest == pytest.approx(z_true, abs=0.02)
    assert result.coeffs[0] == pytest.approx(true_coeffs[0], rel=0.15)
    assert result.coeffs[6] == pytest.approx(true_coeffs[6], rel=0.15)
    # The two injected templates should dominate the recovered mix.
    ranked = np.argsort(result.coeffs)[::-1]
    assert set(ranked[:2]) == {0, 6}
