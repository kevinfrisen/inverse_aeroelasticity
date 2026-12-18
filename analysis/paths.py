"""Input locations shared by the notebooks, validation tools and command line."""

import os
from pathlib import Path

if "." in __package__:
    from ..inverse_aeroelasticity.experiments.expected_convergence.analysis import study
else:
    from inverse_aeroelasticity.experiments.expected_convergence.analysis import study


ROOT = study.PROJECT.parent
DESIGN = study.SETTINGS
REFERENCE = study.RESULTS / "reference"
REFERENCE_DATA = REFERENCE / "reference_data.json"
DEFAULT_FIELDS = study.PROJECT / "results" / "deformation_and_flow" / "very_low"
ARCHIVE_DATA = Path(__file__).resolve().parent / "data" / "archive"


def _location(variable, default):
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


DEFAULT_STUDY = _location("AERO_BO_ROOT", study.BO_ROOT)
DEFAULT_RANDOM = _location("AERO_RANDOM_ROOT", study.RANDOM_ROOT)
DEFAULT_MESH = _location("AERO_TEST_MESH", study.PROJECT / "meshes" / "wind_ground_truth_7000.msh")
