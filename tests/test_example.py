import os

import pytest
import numpy as np

from xrossfit.data_models import JointFitInput, PhotometryData, SpectrumData
from xrossfit.filters import FilterSet
from xrossfit.fitter import JointFitConfig, JointTemplateFitter
from xrossfit.templates import TemplateComponent, TemplateLibrary


def _eazy_data_available() -> bool:
    try:
        import eazy.utils as eazy_utils
    except ImportError:
        return False
    return os.path.exists(os.path.join(eazy_utils.DATA_PATH, "filters", "FILTER.RES.latest"))


requires_eazy_data = pytest.mark.skipif(
    not _eazy_data_available(),
    reason="eazy-photoz filters/templates not fetched; run eazy.fetch_eazy_photoz() to enable",
)


def test_photometry_validation():
    with pytest.raises(ValueError):
        PhotometryData(flux=[1.0], error=[0.0])


def test_spectrum_validation():
    with pytest.raises(ValueError):
        SpectrumData(wavelength=[1.0, 2.0], flux=[1.0], error=[1.0], mask=[True])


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
