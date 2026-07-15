from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointFitResult:
    """Results of a redshift-grid joint fit."""

    zbest: float
    zgrid: np.ndarray
    chi2_total: np.ndarray
    chi2_phot: np.ndarray
    chi2_spec: np.ndarray
    coeffs: np.ndarray
    nuisance_coeffs: np.ndarray
    template_names: tuple[str, ...]
    pz: np.ndarray

    @property
    def chibest(self) -> float:
        return float(np.min(self.chi2_total))

    def as_grizli_like_dict(self) -> dict:
        """Expose familiar key names used in grizli-style outputs."""
        return {
            "zbest": self.zbest,
            "chibest": self.chibest,
            "zgrid": self.zgrid,
            "chi2": self.chi2_total,
            "chi2_phot": self.chi2_phot,
            "chi2_spec": self.chi2_spec,
            "coeffs": dict(zip(self.template_names, self.coeffs, strict=False)),
            "chi_poly": self.chi2_total,
            "pz": self.pz,
        }
