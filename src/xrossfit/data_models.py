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
    """Convert Euclid grism FITS table to SpectrumData.
    
    Expects a table with columns: WAVELENGTH, SIGNAL, MASK, QUALITY, VAR, NDITH
    (e.g., from astropy.table.Table.read('...SPECTRA_RGS-sedm.fits'))
    
    Parameters
    ----------
    table : astropy.table.Table
        FITS table with spectral data.
    
    Returns
    -------
    SpectrumData
        Validated spectrum object with wavelength in Å, flux as SIGNAL,
        error from sqrt(VAR), mask from MASK > 0, and QUALITY as contamination_weight.
    """
    wavelength = np.asarray(table["WAVELENGTH"], dtype=float)
    flux = np.asarray(table["SIGNAL"], dtype=float)
    var = np.asarray(table["VAR"], dtype=float)
    error = np.sqrt(np.maximum(var, 0.0))  # Avoid negative variance edge cases
    mask_raw = np.asarray(table["MASK"], dtype=int)
    mask = mask_raw > 0  # MASK > 0 indicates valid data
    quality = np.asarray(table["QUALITY"], dtype=float)
    
    return SpectrumData(
        wavelength=wavelength,
        flux=flux,
        error=error,
        mask=mask,
        contamination_weight=quality,
    )
