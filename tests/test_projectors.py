import numpy as np
import pytest

from conftest import requires_eazy_data
from xrossfit.projectors import SpectrumProjector
from xrossfit.templates import TemplateComponent, TemplateLibrary


def _narrow_line_template(center=5000.0, sigma_rest=0.3):
    import eazy.templates as eazy_templates

    wave_rest = np.linspace(center - 200.0, center + 200.0, 8000)
    flux_rest = np.exp(-((wave_rest - center) ** 2) / (2.0 * sigma_rest**2))
    return eazy_templates.Template(arrays=(wave_rest, flux_rest), name="narrow_line")


@requires_eazy_data
def test_spectral_convolution_broadens_narrow_line_by_instrument_resolution():
    templ = _narrow_line_template(center=5000.0, sigma_rest=0.3)
    component = TemplateComponent(
        name="narrow_line",
        wave_rest=templ.wave,
        flux_rest=templ.flux_flam(),
        kind="line",
        eazy_template=templ,
    )
    templates = TemplateLibrary.from_list([component])

    wavelength_obs = np.linspace(4900.0, 5100.0, 400)

    sharp = SpectrumProjector(resolution_R=5000.0)
    broad = SpectrumProjector(resolution_R=200.0)

    model_sharp = sharp.project(templates, z=0.0, wavelength_obs=wavelength_obs)[0]
    model_broad = broad.project(templates, z=0.0, wavelength_obs=wavelength_obs)[0]

    def fwhm(y, x):
        half_max = y.max() / 2.0
        above = x[y >= half_max]
        return above.max() - above.min()

    assert fwhm(model_broad, wavelength_obs) > fwhm(model_sharp, wavelength_obs)
    # Flux is conserved (area under curve roughly constant) while the peak drops
    # as the line is spread over more pixels by the broader instrumental LSF.
    assert model_broad.max() < model_sharp.max()
    assert np.trapezoid(model_broad, wavelength_obs) == pytest.approx(
        np.trapezoid(model_sharp, wavelength_obs), rel=0.05
    )


@requires_eazy_data
def test_morphological_broadening_widens_extended_source_more_than_point_source():
    templ = _narrow_line_template(center=5000.0, sigma_rest=0.3)
    component = TemplateComponent(
        name="narrow_line",
        wave_rest=templ.wave,
        flux_rest=templ.flux_flam(),
        kind="line",
        eazy_template=templ,
    )
    templates = TemplateLibrary.from_list([component])

    wavelength_obs = np.linspace(4900.0, 5100.0, 400)
    projector = SpectrumProjector(resolution_R=2000.0)

    model_point = projector.project(templates, z=0.0, wavelength_obs=wavelength_obs, morphological_sigma_pix=0.0)[0]
    model_extended = projector.project(
        templates, z=0.0, wavelength_obs=wavelength_obs, morphological_sigma_pix=5.0
    )[0]

    def fwhm(y, x):
        half_max = y.max() / 2.0
        above = x[y >= half_max]
        return above.max() - above.min()

    assert fwhm(model_extended, wavelength_obs) > fwhm(model_point, wavelength_obs)
    assert model_extended.max() < model_point.max()


@requires_eazy_data
def test_morphological_broadening_absent_by_default():
    templ = _narrow_line_template(center=5000.0, sigma_rest=0.3)
    component = TemplateComponent(
        name="narrow_line",
        wave_rest=templ.wave,
        flux_rest=templ.flux_flam(),
        kind="line",
        eazy_template=templ,
    )
    templates = TemplateLibrary.from_list([component])
    wavelength_obs = np.linspace(4900.0, 5100.0, 400)
    projector = SpectrumProjector(resolution_R=2000.0)

    model_default = projector.project(templates, z=0.0, wavelength_obs=wavelength_obs)[0]
    model_explicit_zero = projector.project(
        templates, z=0.0, wavelength_obs=wavelength_obs, morphological_sigma_pix=0.0
    )[0]

    np.testing.assert_allclose(model_default, model_explicit_zero)


@requires_eazy_data
def test_photometry_projector_matches_eazy_integrate_filter():
    # PhotometryProjector bypasses eazy's own (slow, without grizli's
    # C-accelerated interp_conserve_c) integrate_filter with a precomputed
    # fine-grid kernel for speed; verify it still agrees closely.
    from xrossfit.filters import FilterSet
    from xrossfit.projectors import PhotometryProjector

    templates = TemplateLibrary.from_eazy_param_file("templates/fsps_full/tweak_fsps_QSF_12_v3.param")
    filters = FilterSet.from_names(["Euclid_VIS.vis", "Euclid_NISP.Y", "Euclid_NISP.J", "Euclid_NISP.H"])

    projector = PhotometryProjector()
    kernel = projector.build_kernel(filters)

    for z in (0.0, 1.0, 2.5):
        fast = projector.project(templates, z, filters, kernel=kernel)
        for i, comp in enumerate(templates.components):
            slow = comp.eazy_template.integrate_filter(list(filters.filters), flam=True, z=z)
            np.testing.assert_allclose(fast[i], slow, rtol=0.02)


@requires_eazy_data
def test_precomputed_kernel_gives_identical_results_to_auto_build():
    templ = _narrow_line_template(center=5000.0, sigma_rest=0.3)
    component = TemplateComponent(
        name="narrow_line", wave_rest=templ.wave, flux_rest=templ.flux_flam(), kind="line", eazy_template=templ
    )
    templates = TemplateLibrary.from_list([component])
    wavelength_obs = np.linspace(4900.0, 5100.0, 400)
    projector = SpectrumProjector(resolution_R=450.0)

    kernel = projector.build_kernel(wavelength_obs, morphological_sigma_pix=2.0)

    for z in (0.0, 0.05, -0.02):
        auto = projector.project(templates, z=z, wavelength_obs=wavelength_obs, morphological_sigma_pix=2.0)[0]
        reused = projector.project(templates, z=z, wavelength_obs=wavelength_obs, kernel=kernel)[0]
        np.testing.assert_allclose(reused, auto)


@requires_eazy_data
def test_spectral_convolution_falls_back_to_interpolation_without_eazy_template():
    component = TemplateComponent(
        name="synthetic",
        wave_rest=np.array([4000.0, 5000.0, 6000.0]),
        flux_rest=np.array([1.0, 2.0, 1.0]),
    )
    templates = TemplateLibrary.from_list([component])
    wavelength_obs = np.array([4500.0, 5000.0, 5500.0])

    projector = SpectrumProjector(resolution_R=100.0)
    model = projector.project(templates, z=0.0, wavelength_obs=wavelength_obs)[0]

    expected = np.interp(wavelength_obs, component.wave_rest, component.flux_rest)
    np.testing.assert_allclose(model, expected)
