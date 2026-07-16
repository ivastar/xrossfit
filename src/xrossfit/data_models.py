from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhotometryData:
    """Photometric fluxes with uncertainties, in CGS f_lambda (erg/s/cm2/Angstrom).

    Same convention as `SpectrumData.flux`, and matching grizli's own
    ``GroupFitter.set_photometry`` ("Flux densities and uncertainties in
    f-lambda cgs units"): `PhotometryProjector` integrates templates through
    filters in f_lambda specifically so a shared template coefficient means
    the same physical amplitude in both the photometric and spectroscopic
    rows of the joint fit. Real catalog photometry (typically f_nu, e.g.
    Jy/microJy) must be converted before constructing this — e.g. via
    ``astropy.units.spectral_density`` at each filter's pivot wavelength
    (see `scale_spectrum_to_photometry` for a worked example).

    Filter definitions (names, wavelengths, transmission curves) are managed
    externally in eazy-py and passed separately to the fitter.
    """

    flux: np.ndarray
    error: np.ndarray

    def __post_init__(self):
        flux = np.asarray(self.flux, dtype=float)
        error = np.asarray(self.error, dtype=float)

        if flux.ndim != 1 or error.ndim != 1:
            raise ValueError("flux and error must be 1D arrays")
        if len(flux) != len(error):
            raise ValueError("flux and error must have the same length")
        if np.any(error <= 0):
            raise ValueError("photometric errors must be positive")

        object.__setattr__(self, "flux", flux)
        object.__setattr__(self, "error", error)


@dataclass(frozen=True)
class SpectrumData:
    """1D spectrum with uncertainties and per-pixel validity mask.
    
    Spectra are in f_λ (flux per unit wavelength) in CGS units, consistent with 
    grizli and msaexp conventions. Typically 10^-16 or 10^-20 erg/s/cm²/Å.
    
    Spectra are always from +1 spectral order (slitless grism assumption).
    Per-pixel validity masks support contamination, skylines, cosmic rays, etc.
    """

    wavelength: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    mask: np.ndarray
    contamination_weight: np.ndarray | None = None
    morphological_sigma_pix: float | None = None
    """Along-dispersion source size (pixels), e.g. the source's semi-minor
    axis when the dispersion direction is aligned with it. For slitless
    spectroscopy this — not a slit width — sets the spectral LSF; the
    projector converts it to wavelength units using this spectrum's own
    pixel scale and combines it in quadrature with the instrumental term.
    Left as a plain scalar so no survey-specific shape parameters (SExtractor
    field names, position angles, etc.) need to be known by this package.
    """

    def __post_init__(self):
        wavelength = np.asarray(self.wavelength, dtype=float)
        flux = np.asarray(self.flux, dtype=float)
        error = np.asarray(self.error, dtype=float)
        mask = np.asarray(self.mask, dtype=bool)

        if wavelength.ndim != 1 or flux.ndim != 1 or error.ndim != 1 or mask.ndim != 1:
            raise ValueError("wavelength, flux, error, and mask must be 1D arrays")
        if not (len(wavelength) == len(flux) == len(error) == len(mask)):
            raise ValueError("wavelength, flux, error, and mask must have the same length")
        if np.any(error <= 0):
            raise ValueError("spectral errors must be positive")
        if self.morphological_sigma_pix is not None and self.morphological_sigma_pix < 0:
            raise ValueError("morphological_sigma_pix must be non-negative")

        if self.contamination_weight is None:
            contamination_weight = np.ones_like(flux)
        else:
            contamination_weight = np.asarray(self.contamination_weight, dtype=float)
            if contamination_weight.ndim != 1 or len(contamination_weight) != len(flux):
                raise ValueError("contamination_weight must be 1D and match spectrum length")
            if np.any(contamination_weight < 0):
                raise ValueError("contamination weights must be non-negative")

        object.__setattr__(self, "wavelength", wavelength)
        object.__setattr__(self, "flux", flux)
        object.__setattr__(self, "error", error)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "contamination_weight", contamination_weight)


@dataclass(frozen=True)
class JointFitInput:
    """Container for one source with photometric and spectroscopic data."""

    photometry: PhotometryData
    spectrum: SpectrumData


def spectrum_from_euclid_fits(table, soft_flag_weight_penalty: float = 0.5):
    """Convert an Euclid SIR 1D combined-spectrum FITS table to SpectrumData.

    Expects a table with columns: WAVELENGTH, SIGNAL, MASK, QUALITY, VAR, NDITH
    (e.g., from ``astropy.table.Table.read(path, hdu=...)`` on a
    ``EUC_SIR_W-COMBSPEC_*`` file's ``<n>_COMBINED1D_SIGNAL`` extension).

    Parameters
    ----------
    table : astropy.table.Table
        FITS table with spectral data.
    soft_flag_weight_penalty : float
        Multiplier applied to ``contamination_weight`` (on top of
        ``QUALITY``) for pixels with any Euclid ``MSK_FLAG_*`` bit set other
        than ``MSK_FLAG_NOT_USE`` — down-weighting rather than excluding
        them. Since the fitter divides error by ``sqrt(contamination_weight)``,
        the default ``0.5`` inflates their effective error by ``sqrt(2)``.

    Returns
    -------
    SpectrumData
        Validated spectrum object, with ``flux``/``error`` scaled by the
        table's own ``FSCALE`` header keyword (e.g. ``1e-16``) into absolute
        CGS units (erg/s/cm2/Angstrom) — not left in the file's scaled
        convention, since ``FSCALE`` isn't guaranteed to be the same for
        every SIR product. ``MASK`` is Euclid's bitmask (``MSK_FLAG_GOOD =
        0``; bits are ``MSK_FLAG_NOT_USE=1``, ``LOW_SNR=2``, ``EXT_PRB=4``,
        ``HIGH=8``, ``LOW=16``, ``REL_FLUX=32``, ``ABS_FLUX=64``). Only
        ``MSK_FLAG_NOT_USE`` (or ``VAR <= 0``) excludes a pixel entirely
        (``mask=False``); every other flag bit is treated as a soft quality
        issue and only reduces ``contamination_weight``, since excluding a
        pixel outright for e.g. a borderline absolute-flux-calibration flag
        would throw away otherwise-usable spectral information. Pixels with
        ``VAR <= 0`` get ``error = inf`` (satisfying ``SpectrumData``'s
        ``error > 0`` requirement while carrying zero weight).
    """
    fscale = float(table.meta.get("FSCALE", 1.0))

    wavelength = np.asarray(table["WAVELENGTH"], dtype=float)
    flux = np.asarray(table["SIGNAL"], dtype=float) * fscale
    var = np.asarray(table["VAR"], dtype=float) * fscale**2
    var_valid = var > 0
    error = np.where(var_valid, np.sqrt(np.where(var_valid, var, 1.0)), np.inf)

    mask_raw = np.asarray(table["MASK"], dtype=int)
    not_use = (mask_raw & 1) != 0  # MSK_FLAG_NOT_USE
    other_flags_set = (mask_raw & ~1) != 0  # any bit other than MSK_FLAG_NOT_USE
    mask = (~not_use) & var_valid

    quality = np.asarray(table["QUALITY"], dtype=float)
    contamination_weight = np.where(other_flags_set, quality * soft_flag_weight_penalty, quality)

    return SpectrumData(
        wavelength=wavelength,
        flux=flux,
        error=error,
        mask=mask,
        contamination_weight=contamination_weight,
    )
