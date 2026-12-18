"""Read the two historical BO plots from method-level statistics only."""

import hashlib
import json

import pandas as pd

from ..paths import ARCHIVE_DATA


def _read_summary():
    path = ARCHIVE_DATA / "bo_exploration_summary.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != "c1a16cd2ba88b86ff247f7bf6d91e6296cdfd2be25f3f54dea5111b045cf0d41":
        raise ValueError(f"{path}: archived exploration summary checksum mismatch")
    return json.loads(raw)


def load_exploration(radii=(.05, .1)):
    """Return the cumulative fractions and intervals for the two archived radii."""
    if tuple(radii) != (.05, .1):
        raise ValueError("The archive contains radii 0.05 and 0.10 only. Use raw BO runs for other radii.")
    summary = pd.DataFrame(**_read_summary()["nearby_observations"])
    return {"local_summary": summary, "metadata": {"archived": True}}


def load_distances_to_best():
    """Return the archived ECDF and mean nearest-neighbor distance per method."""
    data = _read_summary()
    return {
        "summary": pd.DataFrame(**data["distances_to_best"]),
        "metadata": {"archived": True, "nearest_other_by_method": data["nearest_other_by_method"]},
    }
