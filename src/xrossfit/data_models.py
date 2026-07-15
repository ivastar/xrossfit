from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhotometryData:
    """Photometric fluxes in Jy with uncertainties.
    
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


def spectrum_from_euclid_fits(table):
    """Convert an Euclid SIR 1D combined-spectrum FITS table to SpectrumData.

    Expects a table with columns: WAVELENGTH, SIGNAL, MASK, QUALITY, VAR, NDITH
    (e.g., from ``astropy.table.Table.read(path, hdu=...)`` on a
    ``EUC_SIR_W-COMBSPEC_*`` file's ``<n>_COMBINED1D_SIGNAL`` extension).

    Parameters
    ----------
    table : astropy.table.Table
        FITS table with spectral data.

    Returns
    -------
    SpectrumData
        Validated spectrum object, with ``flux``/``error`` scaled by the
        table's own ``FSCALE`` header keyword (e.g. ``1e-16``) into absolute
        CGS units (erg/s/cm2/Angstrom) — not left in the file's scaled
        convention, since ``FSCALE`` isn't guaranteed to be the same for
        every SIR product. ``MASK`` is Euclid's bitmask (``MSK_FLAG_GOOD =
        0``; any nonzero bit — ``MSK_FLAG_NOT_USE=1``, ``LOW_SNR=2``,
        ``EXT_PRB=4``, ``HIGH=8``, ``LOW=16``, ``REL_FLUX=32``,
        ``ABS_FLUX=64`` — flags a problem), so a pixel is valid only when
        ``MASK == 0`` *and* ``VAR > 0``. Pixels with ``VAR <= 0`` get
        ``error = inf`` (satisfying ``SpectrumData``'s ``error > 0``
        requirement while carrying zero weight) and are masked out, since
        their variance can't be used directly. ``QUALITY`` becomes
        ``contamination_weight``.
    """
    fscale = float(table.meta.get("FSCALE", 1.0))

    wavelength = np.asarray(table["WAVELENGTH"], dtype=float)
    flux = np.asarray(table["SIGNAL"], dtype=float) * fscale
    var = np.asarray(table["VAR"], dtype=float) * fscale**2
    var_valid = var > 0
    error = np.where(var_valid, np.sqrt(np.where(var_valid, var, 1.0)), np.inf)
    mask_raw = np.asarray(table["MASK"], dtype=int)
    mask = (mask_raw == 0) & var_valid  # MSK_FLAG_GOOD (no bits set) and usable variance
    quality = np.asarray(table["QUALITY"], dtype=float)

    return SpectrumData(
        wavelength=wavelength,
        flux=flux,
        error=error,
        mask=mask,
        contamination_weight=quality,
    )
