from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear, nnls

from .data_models import JointFitInput
from .filters import FilterSet
from .projectors import PhotometryProjector, SpectrumProjector
from .results import JointFitResult
from .templates import TemplateLibrary


@dataclass(frozen=True)
class JointFitConfig:
    """
    ``resolution_R``/``velocity_fwhm`` are passed straight to `SpectrumProjector`.
    The default ``resolution_R=450`` is only a rough mid-band placeholder for
    Euclid's NISP red grism (nominal R~380-450, degrading to ~250 at the band
    edges, and slitless resolution also depends on source morphology) —
    override it with the real value for the grism/wavelength range in use.

    ``spec_sys_err``/``phot_min_err`` are fractional systematic error floors
    added in quadrature to the spectral/photometric errors before fitting
    (``err_eff = sqrt(err**2 + (flux*floor)**2)``), matching grizli's
    ``MultiBeam(sys_err=...)``/``set_photometry(min_err=...)``. Real per-pixel
    noise estimates are often formally too small (correlated/rebinned
    pixels, template mismatch), which — left unguarded — makes the fit
    overconfident: statistical redshift uncertainties (e.g. from chi2
    curvature) can come out unrealistically tiny even though they're
    computed correctly, because the input errors were too small to begin
    with. Default 0 (no floor) for backward compatibility; grizli's own
    default for photometry is 0.02.
    """

    zgrid: np.ndarray
    w_spec: float = 1.0
    polynomial_order: int = 0
    non_negative_templates: bool = True
    resolution_R: float = 450.0
    velocity_fwhm: float = 100.0
    spec_sys_err: float = 0.0
    phot_min_err: float = 0.0


class JointTemplateFitter:
    """Grid-search joint fitter for photometry and 1D spectrum data."""

    def __init__(self, config: JointFitConfig):
        zgrid = np.asarray(config.zgrid, dtype=float)
        if zgrid.ndim != 1 or len(zgrid) == 0:
            raise ValueError("zgrid must be a non-empty 1D array")

        self.config = JointFitConfig(
            zgrid=zgrid,
            w_spec=float(config.w_spec),
            polynomial_order=int(config.polynomial_order),
            non_negative_templates=bool(config.non_negative_templates),
            resolution_R=float(config.resolution_R),
            velocity_fwhm=float(config.velocity_fwhm),
            spec_sys_err=float(config.spec_sys_err),
            phot_min_err=float(config.phot_min_err),
        )
        self.phot_projector = PhotometryProjector()
        self.spec_projector = SpectrumProjector(
            resolution_R=self.config.resolution_R,
            velocity_fwhm=self.config.velocity_fwhm,
        )

    def fit(self, data: JointFitInput, templates: TemplateLibrary, filters: FilterSet) -> JointFitResult:
        if len(filters) != len(data.photometry.flux):
            raise ValueError("filters length must match photometric points")

        zgrid = self.config.zgrid
        chi2_total = np.zeros_like(zgrid)
        chi2_phot = np.zeros_like(zgrid)
        chi2_spec = np.zeros_like(zgrid)
        coeff_grid = np.zeros((len(zgrid), templates.n_components), dtype=float)
        nuisance_grid = np.zeros((len(zgrid), self.config.polynomial_order + 1), dtype=float)

        valid = data.spectrum.mask

        # Fractional systematic error floors (grizli's sys_err/min_err),
        # added in quadrature before the contamination-weight down-weighting
        # below, so a pixel's *combined* error/weight reflects both effects.
        spec_err_floored = np.sqrt(data.spectrum.error**2 + (data.spectrum.flux * self.config.spec_sys_err) ** 2)
        phot_err = np.sqrt(data.photometry.error**2 + (data.photometry.flux * self.config.phot_min_err) ** 2)

        # contamination_weight is a quality weight (higher = more trustworthy,
        # e.g. Euclid's QUALITY column), so it must divide into the error
        # (inflating it for low-quality pixels, down-weighting them) rather
        # than multiply (which would shrink the error toward zero for a
        # near-zero-quality pixel, giving it a near-infinite weight instead
        # and numerically destroying the fit — exactly backwards).
        err_spec = spec_err_floored / np.sqrt(np.maximum(data.spectrum.contamination_weight, 1e-6))

        # The Gaussian LSF kernel depends only on the (fixed) observed
        # wavelength grid, resolution, and morphological term — not on
        # redshift or template — so it's built once here rather than inside
        # the redshift loop below (previously the dominant cost of a fit).
        spec_kernel = self.spec_projector.build_kernel(
            data.spectrum.wavelength, morphological_sigma_pix=data.spectrum.morphological_sigma_pix
        )
        # Same rationale for photometry: each filter's integration weights
        # are fixed regardless of redshift or template.
        phot_kernel = self.phot_projector.build_kernel(filters)

        for i, z in enumerate(zgrid):
            phot_model_comp = self.phot_projector.project(templates, z, filters, kernel=phot_kernel)
            spec_model_comp = self.spec_projector.project(templates, z, data.spectrum.wavelength, kernel=spec_kernel)
            poly_comp = self.spec_projector.polynomial_basis(data.spectrum.wavelength, self.config.polynomial_order)

            n_temp = templates.n_components
            n_poly = poly_comp.shape[0]

            design_phot = phot_model_comp.T / phot_err[:, None]
            if n_poly > 0:
                zeros_poly = np.zeros((design_phot.shape[0], n_poly), dtype=float)
                design_phot_full = np.hstack([design_phot, zeros_poly])
            else:
                design_phot_full = design_phot
            y_phot = data.photometry.flux / phot_err

            design_spec_temp = spec_model_comp.T / err_spec[:, None]
            if n_poly > 0:
                design_spec_poly = poly_comp.T / err_spec[:, None]
                design_spec_full = np.hstack([design_spec_temp, design_spec_poly])
            else:
                design_spec_full = design_spec_temp
            y_spec = data.spectrum.flux / err_spec

            design_all = np.vstack([design_phot_full, np.sqrt(self.config.w_spec) * design_spec_full[valid]])
            y_all = np.concatenate([y_phot, np.sqrt(self.config.w_spec) * y_spec[valid]])

            coeff_all = self._solve_linear(design_all, y_all, n_temp=n_temp)
            coeff_temp = coeff_all[:n_temp]
            coeff_poly = coeff_all[n_temp:] if len(coeff_all) > n_temp else np.array([], dtype=float)

            model_phot = design_phot_full @ coeff_all
            if n_poly > 0:
                model_spec = design_spec_full @ coeff_all
            else:
                model_spec = design_spec_temp @ coeff_all[:n_temp]

            resid_phot = y_phot - model_phot
            resid_spec = y_spec[valid] - model_spec[valid]

            chi2_phot[i] = float(np.sum(resid_phot**2))
            chi2_spec[i] = float(np.sum(resid_spec**2))
            chi2_total[i] = chi2_phot[i] + self.config.w_spec * chi2_spec[i]

            coeff_grid[i] = coeff_temp
            if n_poly > 0:
                nuisance_grid[i, :n_poly] = coeff_poly

        ibest = int(np.argmin(chi2_total))
        pz = self._chi2_to_pz(chi2_total)

        return JointFitResult(
            zbest=float(zgrid[ibest]),
            zgrid=zgrid,
            chi2_total=chi2_total,
            chi2_phot=chi2_phot,
            chi2_spec=chi2_spec,
            coeffs=coeff_grid[ibest],
            nuisance_coeffs=nuisance_grid[ibest],
            template_names=tuple(templates.names),
            pz=pz,
        )

    def _solve_linear(self, design: np.ndarray, y: np.ndarray, n_temp: int) -> np.ndarray:
        """Fit the weighted data with non-negative templates and a signed polynomial."""
        if not self.config.non_negative_templates or n_temp == 0:
            return np.linalg.lstsq(design, y, rcond=None)[0]

        templates = design[:, :n_temp]
        poly = design[:, n_temp:]
        projected, target = templates, y
        if poly.shape[1]:
            # For any template amplitudes the best polynomial absorbs the
            # residual along Q. Only its orthogonal complement enters NNLS.
            q, r = np.linalg.qr(poly, mode="reduced")
            if np.linalg.matrix_rank(r) < poly.shape[1]:
                # Masking or zero spectral weight can remove a polynomial mode.
                return _solve_bvls(design, y, n_temp)
            projected = templates - q @ (q.T @ templates)
            target = y - q @ (q.T @ y)

        # Column scaling keeps the solve independent of template flux units.
        # Avoid amplifying projection roundoff for a purely polynomial template.
        norms = np.linalg.norm(projected, axis=0)
        if poly.shape[1]:
            tol = np.finfo(projected.dtype).eps * max(poly.shape)
            if np.any((norms > 0) & (norms <= tol * np.linalg.norm(templates, axis=0))):
                return _solve_bvls(design, y, n_temp)
        norms[norms == 0] = 1
        try:
            coeff, _ = nnls(projected / norms, target, maxiter=10 * n_temp)
        except (RuntimeError, np.linalg.LinAlgError):
            return _solve_bvls(design, y, n_temp)
        coeff /= norms
        if not poly.shape[1]:
            return coeff
        nuisance = np.linalg.solve(r, q.T @ (y - templates @ coeff))
        return np.concatenate((coeff, nuisance))

    @staticmethod
    def _chi2_to_pz(chi2: np.ndarray) -> np.ndarray:
        dchi2 = chi2 - np.nanmin(chi2)
        pz = np.exp(-0.5 * dchi2)
        if len(pz) == 1:
            norm = pz[0]
        else:
            norm = np.trapezoid(pz)
        if norm > 0:
            pz = pz / norm
        return pz


def _solve_bvls(design: np.ndarray, y: np.ndarray, n_temp: int) -> np.ndarray:
    """Solve the full system with the same bounds if the reduced solve is unavailable."""
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1
    lower = np.full(design.shape[1], -np.inf)
    lower[:n_temp] = 0.0
    result = lsq_linear(design / norms, y, bounds=(lower, np.inf), method="bvls", tol=1e-12)
    if not result.success:
        raise RuntimeError(f"Bounded template fit failed: {result.message}")
    return result.x / norms
