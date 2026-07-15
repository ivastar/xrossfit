import os

import pytest


def _eazy_data_available() -> bool:
    try:
        import eazy.utils as eazy_utils
    except ImportError:
        return False
    return os.path.exists(os.path.join(eazy_utils.DATA_PATH, "filters", "FILTER.RES.latest"))


requires_eazy_data = pytest.mark.skipif(
    not _eazy_data_available(),
    reason="eazy-photoz filters/templates not fetched; run eazy.fetch_eazy_photoz() to enable",
)
