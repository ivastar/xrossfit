import numpy as np

from .data_models import JointFitInput, PhotometryData, SpectrumData
from .filters import FilterSet
from .fitter import JointFitConfig, JointTemplateFitter
from .templates import TemplateComponent, TemplateLibrary


def run_synthetic_joint_fit() -> dict:
    """Run a small synthetic joint fit and return grizli-like outputs."""
    templates = TemplateLibrary.from_list(
        [
            TemplateComponent(
                name="cont_blue",
                wave_rest=np.array([3500.0, 4500.0, 5500.0, 6500.0]),
                flux_rest=np.array([1.2, 1.0, 0.8, 0.7]),
                kind="continuum",
                source_set="demo",
            ),
            TemplateComponent(
                name="cont_red",
                wave_rest=np.array([3500.0, 4500.0, 5500.0, 6500.0]),
                flux_rest=np.array([0.6, 0.7, 1.0, 1.3]),
                kind="continuum",
                source_set="demo",
            ),
        ]
    )

    z_true = 1.0
    coeff_true = np.array([1.5, 0.5])

    filters = FilterSet.from_pivot_wavelengths([7000.0, 8500.0, 10000.0])
    spec_wave = np.linspace(6800.0, 12000.0, 64)

    fitter = JointTemplateFitter(JointFitConfig(zgrid=np.array([0.8, 1.0, 1.2]), polynomial_order=0))

    pcomp = fitter.phot_projector.project(templates, z_true, filters)
    scomp = fitter.spec_projector.project(templates, z_true, spec_wave)

    phot_flux = coeff_true @ pcomp
    spec_flux = coeff_true @ scomp

    data = JointFitInput(
        photometry=PhotometryData(
            flux=phot_flux,
            error=np.full_like(phot_flux, 0.05),
        ),
        spectrum=SpectrumData(
            wavelength=spec_wave,
            flux=spec_flux,
            error=np.full_like(spec_flux, 0.05),
            mask=np.ones_like(spec_flux, dtype=bool),
        ),
    )

    result = fitter.fit(data=data, templates=templates, filters=filters)
    return result.as_grizli_like_dict()
