import pytest
import numpy as np

from astropy.table import Table

from conftest import requires_eazy_data
from xrossfit.data_models import JointFitInput, PhotometryData, SpectrumData, spectrum_from_euclid_fits
from xrossfit.filters import FilterSet
from xrossfit.fitter import JointFitConfig, JointTemplateFitter
from xrossfit.templates import TemplateComponent, TemplateLibrary


def test_photometry_validation():
    with pytest.raises(ValueError):
        PhotometryData(flux=[1.0], error=[0.0])


def test_spectrum_validation():
    with pytest.raises(ValueError):
        SpectrumData(wavelength=[1.0, 2.0], flux=[1.0], error=[1.0], mask=[True])


def test_spectrum_rejects_negative_morphological_sigma():
    with pytest.raises(ValueError):
        SpectrumData(
            wavelength=[1.0, 2.0],
            flux=[1.0, 1.0],
            error=[1.0, 1.0],
            mask=[True, True],
            morphological_sigma_pix=-1.0,
        )


def test_spectrum_from_euclid_fits_mask_convention():
    # MASK follows Euclid's MSK_FLAG_* bitmask: 0 = MSK_FLAG_GOOD. Only
    # MSK_FLAG_NOT_USE (bit 1) or VAR<=0 excludes a pixel; every other flag
    # bit (e.g. ABS_FLUX=64) is a soft issue that only down-weights it.
    table = Table(
        {
            "WAVELENGTH": [10000.0, 10010.0, 10020.0, 10030.0],
            "SIGNAL": [1.0, 2.0, 3.0, 4.0],
            "MASK": [0, 1, 0, 64],
            "QUALITY": [0.9, 0.1, 0.95, 0.5],
            "VAR": [0.01, 0.02, 0.0, 0.03],
            "NDITH": [4, 4, 0, 4],
        }
    )

    spectrum = spectrum_from_euclid_fits(table)

    np.testing.assert_array_equal(spectrum.mask, [True, False, False, True])
    assert np.isfinite(spectrum.error[0])
    assert spectrum.error[0] == pytest.approx(np.sqrt(0.01))
    assert np.isinf(spectrum.error[2])  # VAR<=0 pixel gets error=inf, not error=0
    assert spectrum.contamination_weight[0] == pytest.approx(0.9)  # MSK_FLAG_GOOD: unpenalized
    assert spectrum.contamination_weight[3] == pytest.approx(0.5 * 0.5)  # ABS_FLUX: soft penalty applied


def test_spectrum_from_euclid_fits_applies_fscale():
    # FSCALE (from the FITS header, e.g. 1e-16) must be read per-file and
    # applied, not hardcoded, since it isn't guaranteed constant across
    # different SIR products.
    table = Table({"WAVELENGTH": [10000.0], "SIGNAL": [2.0], "MASK": [0], "QUALITY": [1.0], "VAR": [4.0], "NDITH": [4]})
    table.meta["FSCALE"] = 1e-16

    spectrum = spectrum_from_euclid_fits(table)

    assert spectrum.flux[0] == pytest.approx(2.0 * 1e-16)
    assert spectrum.error[0] == pytest.approx(np.sqrt(4.0) * 1e-16)


def test_spectrum_from_euclid_fits_defaults_fscale_to_one_when_absent():
    table = Table({"WAVELENGTH": [10000.0], "SIGNAL": [2.0], "MASK": [0], "QUALITY": [1.0], "VAR": [4.0], "NDITH": [4]})

    spectrum = spectrum_from_euclid_fits(table)

    assert spectrum.flux[0] == pytest.approx(2.0)
    assert spectrum.error[0] == pytest.approx(2.0)


def test_joint_fitter_recovers_zbest():
    templates = TemplateLibrary.from_list(
        [
            TemplateComponent(
                name="cont_blue",
                wave_rest=np.array([3500.0, 4500.0, 5500.0, 6500.0]),
                flux_rest=np.array([1.2, 1.0, 0.8, 0.7]),
            ),
            TemplateComponent(
                name="cont_red",
                wave_rest=np.array([3500.0, 4500.0, 5500.0, 6500.0]),
                flux_rest=np.array([0.6, 0.7, 1.0, 1.3]),
            ),
        ]
    )

    z_true = 1.0
    coeff_true = np.array([1.5, 0.5])
    filters = FilterSet.from_pivot_wavelengths([7000.0, 8500.0, 10000.0])
    spec_wave = np.linspace(6800.0, 12000.0, 80)

    cfg = JointFitConfig(zgrid=np.array([0.8, 1.0, 1.2]), polynomial_order=0)
    fitter = JointTemplateFitter(cfg)

    pcomp = fitter.phot_projector.project(templates, z_true, filters)
    scomp = fitter.spec_projector.project(templates, z_true, spec_wave)

    data = JointFitInput(
        photometry=PhotometryData(
            flux=coeff_true @ pcomp,
            error=np.full(len(filters), 0.05),
        ),
        spectrum=SpectrumData(
            wavelength=spec_wave,
            flux=coeff_true @ scomp,
            error=np.full(spec_wave.shape, 0.05),
            mask=np.ones(spec_wave.shape, dtype=bool),
        ),
    )

    result = fitter.fit(data=data, templates=templates, filters=filters)

    assert result.zbest == pytest.approx(z_true)
    assert result.coeffs.shape[0] == templates.n_components
    assert np.all(result.coeffs >= 0)


def test_low_contamination_weight_downweights_a_pixel_not_upweights_it():
    # contamination_weight is a quality weight (higher = more trustworthy).
    # A near-zero-weight outlier pixel must be down-weighted (effectively
    # ignored), not given near-infinite influence over the fit.
    templates = TemplateLibrary.from_list(
        [TemplateComponent(name="flat", wave_rest=np.array([4000.0, 5000.0, 6000.0]), flux_rest=np.array([1.0, 1.0, 1.0]))]
    )
    filters = FilterSet.from_pivot_wavelengths([8000.0])
    spec_wave = np.linspace(7000.0, 9000.0, 50)

    cfg = JointFitConfig(zgrid=np.array([1.0]), polynomial_order=0)
    fitter = JointTemplateFitter(cfg)
    scomp = fitter.spec_projector.project(templates, 1.0, spec_wave)
    pcomp = fitter.phot_projector.project(templates, 1.0, filters)

    true_coeff = 2.0
    spec_flux = true_coeff * scomp[0]
    contamination_weight = np.ones_like(spec_wave)

    outlier_idx = 25
    spec_flux[outlier_idx] = 1000.0
    contamination_weight[outlier_idx] = 1e-8

    data = JointFitInput(
        photometry=PhotometryData(flux=true_coeff * pcomp[0], error=np.array([0.01])),
        spectrum=SpectrumData(
            wavelength=spec_wave,
            flux=spec_flux,
            error=np.full_like(spec_wave, 0.05),
            mask=np.ones_like(spec_wave, dtype=bool),
            contamination_weight=contamination_weight,
        ),
    )

    result = fitter.fit(data=data, templates=templates, filters=filters)

    assert result.coeffs[0] == pytest.approx(true_coeff, rel=0.1)


def test_error_floors_reduce_overconfident_chi2_curvature():
    # spec_sys_err/phot_min_err are fractional systematic error floors
    # (grizli's sys_err/min_err). With unrealistically tiny input errors,
    # chi2(z) curvature (and thus the implied statistical redshift
    # uncertainty) should be much less extreme once the floor dominates.
    templates = TemplateLibrary.from_list(
        [TemplateComponent(name="flat", wave_rest=np.array([4000.0, 5000.0, 6000.0]), flux_rest=np.array([1.0, 1.0, 1.0]))]
    )
    filters = FilterSet.from_pivot_wavelengths([8000.0])
    spec_wave = np.linspace(7000.0, 9000.0, 50)

    cfg0 = JointFitConfig(zgrid=np.array([1.0]), polynomial_order=0)
    fitter0 = JointTemplateFitter(cfg0)
    scomp = fitter0.spec_projector.project(templates, 1.0, spec_wave)
    pcomp = fitter0.phot_projector.project(templates, 1.0, filters)

    true_coeff = 2.0
    data = JointFitInput(
        photometry=PhotometryData(flux=true_coeff * pcomp[0], error=np.array([0.001])),
        spectrum=SpectrumData(
            wavelength=spec_wave,
            flux=true_coeff * scomp[0],
            error=np.full_like(spec_wave, 0.001),
            mask=np.ones_like(spec_wave, dtype=bool),
        ),
    )

    zgrid = np.linspace(0.9, 1.1, 101)
    result_no_floor = JointTemplateFitter(JointFitConfig(zgrid=zgrid, polynomial_order=0)).fit(
        data=data, templates=templates, filters=filters
    )
    result_with_floor = JointTemplateFitter(
        JointFitConfig(zgrid=zgrid, polynomial_order=0, spec_sys_err=0.05, phot_min_err=0.05)
    ).fit(data=data, templates=templates, filters=filters)

    assert result_with_floor.chi2_total.max() < result_no_floor.chi2_total.max()
    # zbest recovery should be roughly unaffected by the floor (same true
    # model) even though the now-flatter minimum makes exact-grid-step
    # precision less meaningful.
    assert result_with_floor.zbest == pytest.approx(1.0, abs=0.01)


def test_grizli_like_output_keys():
    templates = TemplateLibrary.from_list(
        [
            TemplateComponent(
                name="base",
                wave_rest=np.array([4000.0, 5000.0, 6000.0]),
                flux_rest=np.array([1.0, 1.0, 1.0]),
            )
        ]
    )

    filters = FilterSet.from_pivot_wavelengths([8000.0, 10000.0])
    spec_wave = np.array([8000.0, 9000.0, 10000.0])

    fitter = JointTemplateFitter(JointFitConfig(zgrid=np.array([1.0]), polynomial_order=0))
    pcomp = fitter.phot_projector.project(templates, 1.0, filters)
    scomp = fitter.spec_projector.project(templates, 1.0, spec_wave)

    data = JointFitInput(
        photometry=PhotometryData(
            flux=(np.array([1.0]) @ pcomp),
            error=np.array([0.1, 0.1]),
        ),
        spectrum=SpectrumData(
            wavelength=spec_wave,
            flux=(np.array([1.0]) @ scomp),
            error=np.array([0.1, 0.1, 0.1]),
            mask=np.array([True, True, True]),
        ),
    )

    out = fitter.fit(data=data, templates=templates, filters=filters).as_grizli_like_dict()

    for key in ["zbest", "chibest", "zgrid", "chi2", "coeffs", "pz", "chi_poly"]:
        assert key in out


@requires_eazy_data
def test_joint_fitter_with_real_eazy_templates_and_euclid_filters():
    templates = TemplateLibrary.from_eazy_param_file("templates/fsps_full/tweak_fsps_QSF_12_v3.param")
    filters = FilterSet.from_names(["Euclid_NISP.Y", "Euclid_NISP.J", "Euclid_NISP.H"])

    assert templates.n_components == 12
    assert filters.names == [
        f.name for f in filters.filters
    ]  # sanity: names resolved from the real FILTER.RES.latest

    z_true = 1.0
    coeff_true = np.zeros(templates.n_components)
    coeff_true[0] = 1.0

    spec_wave = np.linspace(12000.0, 18000.0, 100)

    fitter = JointTemplateFitter(JointFitConfig(zgrid=np.array([0.8, 1.0, 1.2]), polynomial_order=0))
    pcomp = fitter.phot_projector.project(templates, z_true, filters)
    scomp = fitter.spec_projector.project(templates, z_true, spec_wave)

    phot_flux = coeff_true @ pcomp
    spec_flux = coeff_true @ scomp

    data = JointFitInput(
        photometry=PhotometryData(
            flux=phot_flux,
            error=np.abs(phot_flux) * 0.05 + 1e-10,
        ),
        spectrum=SpectrumData(
            wavelength=spec_wave,
            flux=spec_flux,
            error=np.abs(spec_flux) * 0.05 + 1e-10,
            mask=np.ones(spec_wave.shape, dtype=bool),
        ),
    )

    result = fitter.fit(data=data, templates=templates, filters=filters)

    assert result.zbest == pytest.approx(z_true)
    assert result.coeffs.shape[0] == templates.n_components
