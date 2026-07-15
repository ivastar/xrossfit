from . import _version
from .calibration import SpectrumScaleResult, scale_spectrum_to_photometry
from .data_models import JointFitInput, PhotometryData, SpectrumData, spectrum_from_euclid_fits
from .filters import FilterSet
from .fitter import JointFitConfig, JointTemplateFitter
from .results import JointFitResult
from .templates import TemplateComponent, TemplateLibrary


try:
    __version__ = _version.version
except Exception:
    __version__ = "dev"


__all__ = [
    "__version__",
    "FilterSet",
    "JointFitConfig",
    "JointFitInput",
    "JointFitResult",
    "JointTemplateFitter",
    "PhotometryData",
    "scale_spectrum_to_photometry",
    "SpectrumData",
    "spectrum_from_euclid_fits",
    "SpectrumScaleResult",
    "TemplateComponent",
    "TemplateLibrary",
]
