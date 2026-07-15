from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _SyntheticFilter:
    """Minimal pivot-wavelength-only stand-in, for synthetic/test filter sets."""

    name: str
    pivot: float


@dataclass(frozen=True)
class FilterSet:
    """Photometric filters resolved from an eazy-py FILTER.RES file.

    Filters are addressed the way eazy-py catalogs do: 1-based indices into
    FILTER.RES.latest (or a name substring resolved via FilterFile.search).
    """

    filters: tuple
    indices: tuple[int, ...]

    @classmethod
    def from_indices(cls, indices, filter_file: str = "FILTER.RES.latest") -> "FilterSet":
        import eazy.filters as eazy_filters

        ff = eazy_filters.FilterFile(filter_file)
        filters = tuple(ff.filters[i - 1] for i in indices)
        return cls(filters=filters, indices=tuple(indices))

    @classmethod
    def from_names(cls, names, filter_file: str = "FILTER.RES.latest") -> "FilterSet":
        import eazy.filters as eazy_filters

        ff = eazy_filters.FilterFile(filter_file)
        indices = []
        filters = []
        for name in names:
            matches = ff.search(name, verbose=False)
            if len(matches) == 0:
                raise ValueError(f"no filter found matching {name!r}")
            i = int(matches[0])
            indices.append(i + 1)
            filters.append(ff.filters[i])
        return cls(filters=tuple(filters), indices=tuple(indices))

    @classmethod
    def from_pivot_wavelengths(cls, pivot_wavelengths, names=None) -> "FilterSet":
        """Build a lightweight, eazy-independent FilterSet from pivot wavelengths only.

        Intended for synthetic templates/tests where no real transmission curve
        is needed; ``PhotometryProjector`` falls back to pivot-wavelength
        interpolation for any component without an ``eazy_template``.
        """
        pivots = np.asarray(pivot_wavelengths, dtype=float)
        if names is None:
            names = [f"synthetic_{i}" for i in range(len(pivots))]
        filters = tuple(_SyntheticFilter(name=n, pivot=float(p)) for n, p in zip(names, pivots, strict=True))
        return cls(filters=filters, indices=tuple(range(1, len(pivots) + 1)))

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.filters]

    @property
    def pivot_wavelengths(self) -> np.ndarray:
        return np.array([f.pivot for f in self.filters], dtype=float)

    def __len__(self) -> int:
        return len(self.filters)
