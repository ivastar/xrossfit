from dataclasses import dataclass

import numpy as np
from astropy.constants import c as speed_of_light

from .filters import FilterSet
from .templates import TemplateLibrary

CLIGHT_KM_S = speed_of_light.to_value("km/s")


@dataclass(frozen=True)
class PhotometryKernel:
    """Precomputed, redshift-independent per-filter integration weights.

    Each filter's throughput curve and wavelength grid are fixed
    (z-independent), so the f_nu integration weights can be precomputed
    once and reused across every (redshift, template) pair — mirroring
    `SpectralKernel`'s rationale. This bypasses
    `eazy.templates.Template.integrate_filter`, which — without grizli's
    optional C-accelerated ``interp_conserve_c`` (not a dependency here) —
    falls back to a slow pure-Python per-pixel loop that otherwise dominates
    fit runtime (profiled at >90% of total time for a real Euclid fit).
    """

    wave_fine: tuple[np.ndarray, ...]
    """One fine, fixed wavelength grid per filter, spanning its significant throughput."""
    fnu_weights: tuple[np.ndarray, ...]
    """Per-filter weights such that ``weights @ fnu_fine`` gives the band-integrated f_nu."""
    pivots: np.ndarray
    flam_scale: np.ndarray
    """CLIGHT*1e10/pivot**2, the f_nu -> f_lambda conversion factor at z=0; scaled by 1/(1+z)**2 per call."""


@dataclass(frozen=True)
class PhotometryProjector:
    """Project rest-frame templates to observed-frame photometry points.

    Components carrying an ``eazy_template`` are integrated through the
    actual filter transmission curves, in f_lambda, matching
    `SpectrumProjector`'s CGS f_lambda convention (and `PhotometryData`).
    f_nu and f_lambda differ by a factor of order lambda^2/c (~1e8-1e9 at NIR
    wavelengths) — with f_nu, the same shared template coefficient used for
    both photometry and spectrum rows in the joint linear system would not
    represent one consistent physical amplitude, even though eazy's own
    arbitrary internal template normalization (nominally solLum/Angstrom,
    but not actually applied by ``flux_flam``/``flux_fnu``) is fine on its
    own — coefficients are designed to absorb that. Components without an
    eazy template fall back to interpolating the redshifted template onto
    each filter's pivot wavelength (already f_lambda, no conversion needed).
    """

    fine_step_angstrom: float = 1.0

    def build_kernel(self, filters: FilterSet) -> PhotometryKernel:
        """Precompute per-filter integration weights for a fixed FilterSet.

        Call once (e.g. before a redshift-grid loop) and pass the result to
        `project` for every (redshift, template) pair — the kernel doesn't
        depend on either.
        """
        wave_fine_list = []
        weights_list = []
        for filt in filters.filters:
            if not hasattr(filt, "wave"):
                # Pivot-only synthetic filter (FilterSet.from_pivot_wavelengths):
                # no transmission curve to integrate. Only usable with
                # non-eazy template components, which fall back to plain
                # pivot-wavelength interpolation and never touch these slots.
                wave_fine_list.append(None)
                weights_list.append(None)
                continue

            wave = np.asarray(filt.wave, dtype=float)
            throughput = np.asarray(filt.throughput, dtype=float)
            significant = throughput > 1.0e-3 * throughput.max()
            wlo, whi = wave[significant].min(), wave[significant].max()

            wave_fine = np.arange(wlo, whi, self.fine_step_angstrom)
            throughput_fine = np.interp(wave_fine, wave, throughput, left=0.0, right=0.0)

            trapz_weights = np.full_like(wave_fine, self.fine_step_angstrom)
            trapz_weights[0] *= 0.5
            trapz_weights[-1] *= 0.5

            # f_nu/lam dlam == f_nu d(ln nu): matches eazy's own
            # integrate_filter normalization (throughput/wave, divided by
            # the same integral's own norm) so results agree closely.
            norm = float(np.sum(throughput_fine / wave_fine * trapz_weights))
            weight = throughput_fine / wave_fine * trapz_weights / norm

            wave_fine_list.append(wave_fine)
            weights_list.append(weight)

        pivots = filters.pivot_wavelengths
        flam_scale = speed_of_light.to_value("Angstrom/s") / pivots**2
        return PhotometryKernel(
            wave_fine=tuple(wave_fine_list), fnu_weights=tuple(weights_list), pivots=pivots, flam_scale=flam_scale
        )

    def project(
        self, templates: TemplateLibrary, z: float, filters: FilterSet, kernel: PhotometryKernel | None = None
    ) -> np.ndarray:
        if kernel is None:
            kernel = self.build_kernel(filters)

        model = np.zeros((templates.n_components, len(filters)), dtype=float)

        for i, comp in enumerate(templates.components):
            if comp.eazy_template is not None:
                model[i] = self._project_eazy_component(comp, z, kernel)
            else:
                obs_wave = comp.wave_rest * (1.0 + z)
                model[i] = np.interp(kernel.pivots, obs_wave, comp.flux_rest, left=0.0, right=0.0)

        return model

    def _project_eazy_component(self, comp, z: float, kernel: PhotometryKernel) -> np.ndarray:
        templ = comp.eazy_template
        wobs_full = templ.wave * (1.0 + z)
        fnu_full = templ.flux_fnu(z=z)

        out = np.zeros(len(kernel.pivots), dtype=float)
        for j, (wave_fine, weight) in enumerate(zip(kernel.wave_fine, kernel.fnu_weights)):
            if wave_fine is None:
                raise ValueError(
                    "eazy-backed template components require real filter transmission "
                    "curves (FilterSet.from_names/from_indices), not pivot-only synthetic filters"
                )
            if wobs_full[-1] < wave_fine[0] or wobs_full[0] > wave_fine[-1]:
                continue
            fnu_fine = np.interp(wave_fine, wobs_full, fnu_full, left=0.0, right=0.0)
            out[j] = weight @ fnu_fine

        # eazy's own flam conversion uses pivot/(1+z) (the rest-frame
        # equivalent pivot, matching the un-redshifted wave axis flux_fnu
        # operates on), i.e. an extra (1+z)**2 on top of the z=0 flam_scale.
        return out * kernel.flam_scale * (1.0 + z) ** 2


@dataclass(frozen=True)
class SpectralKernel:
    """Precomputed, redshift-independent Gaussian LSF kernel.

    The kernel only depends on the observed wavelength grid, the
    instrumental resolution, and the morphological broadening term — none of
    which change across a redshift grid or between templates. Building it
    once per `SpectrumProjector.project` call (rather than once per
    (redshift, template) pair) is the dominant cost saving in the joint
    fitter's redshift loop: only the cheap "redshift + interpolate the
    template flux onto ``wave_fine``" step actually needs repeating.
    """

    wave_fine: np.ndarray
    """Fixed fine-sampled grid the kernel is defined on (Angstrom, observed frame)."""
    matrix: np.ndarray
    """Shape (len(wavelength_obs), len(wave_fine)). Trapezoidal integration
    weights for ``wave_fine`` (uniform spacing, so the weights are just
    ``fine_step`` at interior points and ``fine_step/2`` at the two edges)
    are pre-multiplied in, so applying the kernel to a flux array is a
    single matrix-vector product (``matrix @ flux_fine``) — the same
    quantity a multiply-then-``np.trapezoid`` would give, but as one BLAS
    call instead of rebuilding an (n_obs, n_fine) temporary array on every
    (redshift, template) call.
    """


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
      ``morphological_sigma_pix`` — the source's own light profile projected
      onto the dispersion axis, since there is no slit to set the LSF. It's
      converted from pixels to wavelength units using ``wavelength_obs``'s
      own median pixel spacing.

    Components without an eazy template fall back to plain interpolation of
    the redshifted rest-frame grid (morphological broadening is not applied).
    """

    resolution_R: float = 450.0
    velocity_fwhm: float = 100.0
    trim_pad_angstrom: float = 500.0

    def build_kernel(
        self,
        wavelength_obs: np.ndarray,
        morphological_sigma_pix: float | None = None,
    ) -> SpectralKernel:
        """Precompute the Gaussian LSF kernel for a fixed observed grid.

        Call once (e.g. before a redshift-grid loop) and pass the result to
        `project` for every (redshift, template) pair — the kernel doesn't
        depend on either.
        """
        wavelength_obs = np.asarray(wavelength_obs, dtype=float)

        morphological_sigma_angstrom = 0.0
        if morphological_sigma_pix is not None:
            pixel_scale_angstrom = np.median(np.abs(np.diff(wavelength_obs)))
            morphological_sigma_angstrom = morphological_sigma_pix * pixel_scale_angstrom

        lo = wavelength_obs.min() - self.trim_pad_angstrom
        hi = wavelength_obs.max() + self.trim_pad_angstrom

        # eazy templates are sampled non-uniformly (fine near spectral
        # features, tens of Angstroms elsewhere). Convolving directly
        # against that native grid under-resolves the Gaussian kernel
        # wherever sampling is coarser than sigma, producing ringing.
        # Resample onto a uniform grid fine enough to resolve the
        # narrowest kernel in this window before convolving.
        sigma_floor = (max(lo, 1.0) / self.resolution_R) / 2.3548
        fine_step = max(sigma_floor / 10.0, 0.05)
        wave_fine = np.arange(lo, hi, fine_step)

        fwhm = np.sqrt((wave_fine / self.resolution_R) ** 2 + (self.velocity_fwhm / CLIGHT_KM_S * wave_fine) ** 2)
        sigma_instrument = np.maximum(fwhm / 2.3548, fine_step)
        sigma = np.sqrt(sigma_instrument**2 + morphological_sigma_angstrom**2)

        diff = wavelength_obs[:, None] - wave_fine[None, :]
        matrix = np.exp(-0.5 * (diff / sigma[None, :]) ** 2) / (np.sqrt(2.0 * np.pi) * sigma[None, :])

        # Trapezoidal weights for the uniform wave_fine grid, folded into the
        # kernel so applying it is a single matrix-vector product.
        trapz_weights = np.full_like(wave_fine, fine_step)
        trapz_weights[0] *= 0.5
        trapz_weights[-1] *= 0.5
        matrix = matrix * trapz_weights[None, :]

        return SpectralKernel(wave_fine=wave_fine, matrix=matrix)

    def project(
        self,
        templates: TemplateLibrary,
        z: float,
        wavelength_obs: np.ndarray,
        morphological_sigma_pix: float | None = None,
        kernel: SpectralKernel | None = None,
    ) -> np.ndarray:
        wavelength_obs = np.asarray(wavelength_obs, dtype=float)
        model = np.zeros((templates.n_components, len(wavelength_obs)), dtype=float)

        if kernel is None:
            kernel = self.build_kernel(wavelength_obs, morphological_sigma_pix)

        for i, comp in enumerate(templates.components):
            if comp.eazy_template is not None:
                model[i] = self._project_eazy_component(comp, z, wavelength_obs, kernel)
            else:
                obs_wave = comp.wave_rest * (1.0 + z)
                model[i] = np.interp(wavelength_obs, obs_wave, comp.flux_rest, left=0.0, right=0.0)

        return model

    def _project_eazy_component(
        self, comp, z: float, wavelength_obs: np.ndarray, kernel: SpectralKernel
    ) -> np.ndarray:
        templ = comp.eazy_template
        wobs_full = templ.wave * (1.0 + z)

        if wobs_full[-1] < kernel.wave_fine[0] or wobs_full[0] > kernel.wave_fine[-1]:
            return np.zeros_like(wavelength_obs)

        fobs_full = templ.flux_flam(z=z)
        fobs_fine = np.interp(kernel.wave_fine, wobs_full, fobs_full, left=0.0, right=0.0)

        return kernel.matrix @ fobs_fine

    @staticmethod
    def polynomial_basis(wavelength_obs: np.ndarray, order: int) -> np.ndarray:
        if order < 0:
            return np.empty((0, len(wavelength_obs)))

        wave = np.asarray(wavelength_obs, dtype=float)
        wave_span = np.ptp(wave)
        x = (wave - wave.mean()) / (wave_span if wave_span > 0 else 1.0)
        basis = [x**i for i in range(order + 1)]
        return np.array(basis, dtype=float)
