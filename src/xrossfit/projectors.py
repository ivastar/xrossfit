from dataclasses import dataclass

import numpy as np
from astropy.constants import c as speed_of_light

from .filters import FilterSet
from .templates import TemplateLibrary

CLIGHT_KM_S = speed_of_light.to_value("km/s")


@dataclass(frozen=True)
class PhotometryProjector:
    """Project rest-frame templates to observed-frame photometry points.

    Components carrying an ``eazy_template`` are integrated through the
    actual filter transmission curves via `eazy.templates.Template.integrate_filter`,
    requesting f_lambda (``flam=True``) rather than eazy's f_nu default, so
    the result is in the same CGS f_lambda convention as `SpectrumProjector`
    (matching `PhotometryData`). f_nu and f_lambda differ by a factor of
    order lambda^2/c (~1e8-1e9 at NIR wavelengths) — with f_nu, the same
    shared template coefficient used for both photometry and spectrum rows
    in the joint linear system would not represent one consistent physical
    amplitude, even though eazy's own arbitrary internal template
    normalization (nominally solLum/Angstrom, but not actually applied by
    ``flux_flam``/``flux_fnu``) is fine on its own — coefficients are
    designed to absorb that. Components without an eazy template fall back
    to interpolating the redshifted template onto each filter's pivot
    wavelength (already f_lambda, no conversion needed).
    """

    def project(self, templates: TemplateLibrary, z: float, filters: FilterSet) -> np.ndarray:
        pivot = filters.pivot_wavelengths
        model = np.zeros((templates.n_components, len(filters)), dtype=float)

        for i, comp in enumerate(templates.components):
            if comp.eazy_template is not None:
                model[i] = comp.eazy_template.integrate_filter(list(filters.filters), flam=True, z=z)
            else:
                obs_wave = comp.wave_rest * (1.0 + z)
                model[i] = np.interp(pivot, obs_wave, comp.flux_rest, left=0.0, right=0.0)

        return model


@dataclass(frozen=True)
class SpectrumProjector:
    """Project rest-frame templates onto an observed 1D spectral grid.

    Components carrying an ``eazy_template`` are convolved with a Gaussian
    line-spread function before resampling onto ``wavelength_obs``, following
    the pattern in msaexp's ``smooth_template_disp``. That logic is
    reimplemented here in plain numpy rather than taken as a dependency:
    msaexp pulls in a numba pin that doesn't support current Python.

    Two broadening terms are combined in quadrature:

    - an intrinsic, point-source instrumental term set by ``resolution_R``
      (plus a ``velocity_fwhm`` floor);
    - for slitless spectroscopy, an optional per-source spatial term from
      ``morphological_sigma_pix`` passed to ``project`` — the source's own
      light profile projected onto the dispersion axis, since there is no
      slit to set the LSF. It's converted from pixels to wavelength units
      using ``wavelength_obs``'s own median pixel spacing.

    Components without an eazy template fall back to plain interpolation of
    the redshifted rest-frame grid (morphological broadening is not applied).
    """

    resolution_R: float = 450.0
    velocity_fwhm: float = 100.0
    trim_pad_angstrom: float = 500.0

    def project(
        self,
        templates: TemplateLibrary,
        z: float,
        wavelength_obs: np.ndarray,
        morphological_sigma_pix: float | None = None,
    ) -> np.ndarray:
        wavelength_obs = np.asarray(wavelength_obs, dtype=float)
        model = np.zeros((templates.n_components, len(wavelength_obs)), dtype=float)

        morphological_sigma_angstrom = 0.0
        if morphological_sigma_pix is not None:
            pixel_scale_angstrom = np.median(np.abs(np.diff(wavelength_obs)))
            morphological_sigma_angstrom = morphological_sigma_pix * pixel_scale_angstrom

        for i, comp in enumerate(templates.components):
            if comp.eazy_template is not None:
                model[i] = self._project_eazy_component(comp, z, wavelength_obs, morphological_sigma_angstrom)
            else:
                obs_wave = comp.wave_rest * (1.0 + z)
                model[i] = np.interp(wavelength_obs, obs_wave, comp.flux_rest, left=0.0, right=0.0)

        return model

    def _project_eazy_component(
        self, comp, z: float, wavelength_obs: np.ndarray, morphological_sigma_angstrom: float
    ) -> np.ndarray:
        templ = comp.eazy_template
        wobs_full = templ.wave * (1.0 + z)

        lo = wavelength_obs.min() - self.trim_pad_angstrom
        hi = wavelength_obs.max() + self.trim_pad_angstrom
        keep = (wobs_full >= lo) & (wobs_full <= hi)
        if keep.sum() < 2:
            return np.zeros_like(wavelength_obs)

        wobs = wobs_full[keep]
        fobs = templ.flux_flam(z=z)[keep]

        # eazy templates are sampled non-uniformly (fine near spectral
        # features, tens of Angstroms elsewhere). Convolving directly
        # against that native grid under-resolves the Gaussian kernel
        # wherever sampling is coarser than sigma, producing ringing.
        # Resample onto a uniform grid fine enough to resolve the
        # narrowest kernel in this window before convolving.
        sigma_floor = (wobs.min() / self.resolution_R) / 2.3548
        fine_step = max(sigma_floor / 10.0, 0.05)
        wobs_fine = np.arange(wobs.min(), wobs.max(), fine_step)
        fobs_fine = np.interp(wobs_fine, wobs, fobs)

        fwhm = np.sqrt((wobs_fine / self.resolution_R) ** 2 + (self.velocity_fwhm / CLIGHT_KM_S * wobs_fine) ** 2)
        sigma_instrument = np.maximum(fwhm / 2.3548, fine_step)
        sigma = np.sqrt(sigma_instrument**2 + morphological_sigma_angstrom**2)

        diff = wavelength_obs[:, None] - wobs_fine[None, :]
        kernel = np.exp(-0.5 * (diff / sigma[None, :]) ** 2) / (np.sqrt(2.0 * np.pi) * sigma[None, :])
        return np.trapezoid(kernel * fobs_fine[None, :], x=wobs_fine, axis=1)

    @staticmethod
    def polynomial_basis(wavelength_obs: np.ndarray, order: int) -> np.ndarray:
        if order < 0:
            return np.empty((0, len(wavelength_obs)))

        wave = np.asarray(wavelength_obs, dtype=float)
        wave_span = np.ptp(wave)
        x = (wave - wave.mean()) / (wave_span if wave_span > 0 else 1.0)
        basis = [x**i for i in range(order + 1)]
        return np.array(basis, dtype=float)
