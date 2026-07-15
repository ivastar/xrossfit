from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TemplateComponent:
    """Rest-frame basis template used in linear combinations.

    ``eazy_template``, when set, is the underlying `eazy.templates.Template`
    this component was built from. Projectors use it (via
    ``integrate_filter``) for accurate filter convolution and IGM handling;
    components without one (e.g. ad hoc/synthetic templates) fall back to
    plain interpolation of ``wave_rest``/``flux_rest``.
    """

    name: str
    wave_rest: np.ndarray
    flux_rest: np.ndarray
    kind: str = "continuum"
    source_set: str = "custom"
    eazy_template: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        wave_rest = np.asarray(self.wave_rest, dtype=float)
        flux_rest = np.asarray(self.flux_rest, dtype=float)

        if wave_rest.ndim != 1 or flux_rest.ndim != 1:
            raise ValueError("wave_rest and flux_rest must be 1D arrays")
        if len(wave_rest) != len(flux_rest):
            raise ValueError("wave_rest and flux_rest must have the same length")
        if len(wave_rest) < 2:
            raise ValueError("template must have at least two wavelength samples")
        if np.any(np.diff(wave_rest) <= 0):
            raise ValueError("wave_rest must be strictly increasing")

        object.__setattr__(self, "wave_rest", wave_rest)
        object.__setattr__(self, "flux_rest", flux_rest)


@dataclass(frozen=True)
class TemplateLibrary:
    """Collection of template components and helper accessors."""

    components: tuple[TemplateComponent, ...]

    @classmethod
    def from_list(cls, components: list[TemplateComponent]):
        if len(components) == 0:
            raise ValueError("template library cannot be empty")
        return cls(components=tuple(components))

    @classmethod
    def from_eazy_param_file(cls, param_file: str, source_set: str = "eazy", kind: str = "continuum") -> "TemplateLibrary":
        """Load a template basis set via eazy-py's template list format.

        Parameters
        ----------
        param_file : str
            Path understood by `eazy.templates.read_templates_file`, e.g.
            ``"templates/fsps_full/tweak_fsps_QSF_12_v3.param"`` (resolved
            against eazy's fetched ``eazy-photoz`` data directory).
        source_set : str
            Provenance tag stored on each component.
        kind : str
            Component kind tag (e.g. "continuum" or "line").
        """
        import eazy.templates as eazy_templates

        eazy_tpls = eazy_templates.read_templates_file(param_file)
        components = [
            TemplateComponent(
                name=t.name,
                wave_rest=t.wave,
                flux_rest=t.flux_flam(),
                kind=kind,
                source_set=source_set,
                eazy_template=t,
            )
            for t in eazy_tpls
        ]
        return cls.from_list(components)

    @property
    def names(self) -> list[str]:
        return [comp.name for comp in self.components]

    @property
    def n_components(self) -> int:
        return len(self.components)
