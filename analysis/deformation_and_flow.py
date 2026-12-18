"""Read the three tables from one coupled solve and compare with the reference."""

from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from .paths import DEFAULT_FIELDS, REFERENCE_DATA


class ReferenceGridMismatch(ValueError):
    """A valid field export uses a different time grid from the reference."""


@dataclass
class Fields:
    metadata: dict
    deformation: pd.DataFrame
    flow: pd.DataFrame
    pressure: pd.DataFrame


def _read_table(path, times, identifier, coordinates, quantities):
    frame = pd.read_csv(path, float_precision="round_trip")
    columns = ["time_step", "time", identifier, *coordinates]
    columns.extend(f"{name}_{suffix}" for name in quantities for suffix in ("mean", "std"))
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty or not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: expected finite numeric data")
    if (frame[[f"{name}_std" for name in quantities]] < 0).any().any():
        raise ValueError(f"{path}: negative standard deviation")
    frame = frame.sort_values(["time_step", identifier], ignore_index=True)
    count = frame[identifier].nunique()
    if (len(frame) != len(times) * count
            or not np.array_equal(frame[identifier], np.tile(np.arange(1, count + 1), len(times)))
            or not np.array_equal(frame.time_step, np.repeat(np.arange(1, len(times) + 1), count))
            or not np.allclose(frame.time, np.repeat(times, count), atol=1e-12, rtol=0)):
        raise ValueError(f"{path}: inconsistent time grid or missing or duplicate IDs")
    geometry = frame[coordinates].to_numpy().reshape(len(times), count, -1)
    if not (geometry == geometry[0]).all():
        raise ValueError(f"{path}: geometry or cell mapping changed between steps")
    return frame


def load_fields(directory=DEFAULT_FIELDS):
    """Check time grids, pressure signs and links between plate faces and fluid cells."""
    root = Path(directory)
    with (root / "metadata.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    times = np.asarray(metadata["time_values"], dtype=float)
    if (metadata.get("joint_mean_converged") is not True or times.ndim != 1 or not times.size
            or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError(f"{root}: invalid time grid or unconverged solve")
    plate = _read_table(root / "deformation.csv", times, "point_id", ["x", "y"],
                        ["w", "plate_velocity"])
    flow = _read_table(root / "flow.csv", times, "cell_id", ["x", "y", "z"],
                       ["vx", "vy", "vz", "speed", "pressure"])
    pressure = _read_table(root / "pressure.csv", times, "facet_id",
                           ["x", "y", "area", "lower_cell", "upper_cell"],
                           ["p_lower", "p_upper", "delta_p"])
    if plate.point_id.nunique() != np.prod(np.array(metadata["observation_elements"]) + 1):
        raise ValueError(f"{root}: unexpected number of observation points")
    if (pressure.area <= 0).any() or not np.allclose(
        pressure.delta_p_mean, pressure.p_lower_mean - pressure.p_upper_mean, atol=1e-7, rtol=1e-10
    ):
        raise ValueError(f"{root}: invalid facet area or pressure jump")
    cells = flow.set_index(["time_step", "cell_id"])[["pressure_mean", "pressure_std"]]
    for side in ("lower", "upper"):
        keys = pd.MultiIndex.from_arrays([pressure.time_step, pressure[f"{side}_cell"]])
        face = pressure[[f"p_{side}_mean", f"p_{side}_std"]]
        if not np.allclose(face, cells.reindex(keys), atol=1e-9, rtol=1e-12):
            raise ValueError(f"{root}: {side} pressure does not match flow.csv")
    return Fields(metadata, plate, flow, pressure)


def reference_distance(fields, reference=REFERENCE_DATA):
    """Match the Julia relative L1 distance by observation coordinate and time."""
    data = json.loads(Path(reference).read_text(encoding="utf-8"))
    times = np.asarray(data["times"])
    observed = np.asarray(fields.metadata["time_values"])
    if times.shape != observed.shape or not np.allclose(times, observed, atol=1e-12, rtol=0):
        raise ReferenceGridMismatch("Reference and experiment need the same time grid")
    plate = fields.deformation
    index = pd.MultiIndex.from_frame(plate.loc[plate.time_step == 1, ["x", "y"]])
    points = pd.MultiIndex.from_tuples([tuple(point) for point in data["points"]])
    if not index.is_unique or not points.is_unique or set(index) != set(points):
        raise ValueError("Observation points differ from the reference grid")
    actual = plate.w_mean.to_numpy().reshape(len(times), len(index))[:, index.get_indexer(points)]
    target = np.asarray(data["deformation"], dtype=float)
    if target.shape != actual.shape or not np.isfinite(target).all() or not np.any(target):
        raise ValueError("Invalid reference deformation")
    return float(np.abs(actual - target).sum() / np.abs(target).sum())
