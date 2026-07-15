from dataclasses import dataclass

import numpy as np

from .filters import FilterSet
from .templates import TemplateLibrary


@dataclass(frozen=True)
class PhotometryProjector:
    """Project rest-frame templates to observed-frame photometry points.

    Components carrying an ``eazy_template`` are integrated through the
    actual filter transmission curves via `eazy.templates.Template.integrate_filter`
    (fnu, matching the Jy convention of `PhotometryData`). Components without
    one (ad hoc/synthetic templates) fall back to interpolating the redshifted
    template onto each filter's pivot wavelength.
    """

    def project(self, templates: TemplateLibrary, z: float, filters: FilterSet) -> np.ndarray:
        pivot = filters.pivot_wavelengths
        model = np.zeros((templates.n_components, len(filters)), dtype=float)

        for i, comp in enumerate(templates.components):
            if comp.eazy_template is not None:
                model[i] = comp.eazy_template.integrate_filter(list(filters.filters), flam=False, z=z)
            else:
                obs_wave = comp.wave_rest * (1.0 + z)
                model[i] = np.interp(pivot, obs_wave, comp.flux_rest, left=0.0, right=0.0)

        return model


@dataclass(frozen=True)
class SpectrumProjector:
    """Project rest-frame templates to observed-frame spectral grid."""

    def project(self, templates: TemplateLibrary, z: float, wavelength_obs: np.ndarray) -> np.ndarray:
        wavelength_obs = np.asarray(wavelength_obs, dtype=float)
        model = np.zeros((templates.n_components, len(wavelength_obs)), dtype=float)

        for i, comp in enumerate(templates.components):
            obs_wave = comp.wave_rest * (1.0 + z)
            model[i] = np.interp(wavelength_obs, obs_wave, comp.flux_rest, left=0.0, right=0.0)

        return model

    @staticmethod
    def polynomial_basis(wavelength_obs: np.ndarray, order: int) -> np.ndarray:
        if order < 0:
            return np.empty((0, len(wavelength_obs)))

        wave = np.asarray(wavelength_obs, dtype=float)
        wave_span = np.ptp(wave)
        x = (wave - wave.mean()) / (wave_span if wave_span > 0 else 1.0)
        basis = [x**i for i in range(order + 1)]
        return np.array(basis, dtype=float)
