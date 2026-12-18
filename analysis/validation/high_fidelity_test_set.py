"""Load the completed 7,000-mesh test set without selecting a target subset.

Only recorded forward solutions are read. No physical solve, GP fit, removal of
training points, or filtering by ``mean_distance`` is performed here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tomllib

import numpy as np
import pandas as pd


PARAMETERS = ["E", "nu", "h", "rho"]
POINT_IDS = ["point_index", "anchor_index", "variant_index"]
POINT_COLUMNS = [*POINT_IDS, *PARAMETERS]
RESULT_NUMERIC = [*POINT_COLUMNS, "mean_distance", "joint_iterations", "evaluation_seconds"]


def _toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_hash(path, expected):
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError(f"Invalid SHA256 for {path}")
    if _hash(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def _require(condition, description):
    if not condition:
        raise ValueError(description)


def _positive_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0


def _read_points(path, n_points, *, results=False):
    frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    numeric = RESULT_NUMERIC if results else POINT_COLUMNS
    missing = set(numeric).difference(frame.columns)
    _require(not missing, f"{path}: missing columns {sorted(missing)}")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    _require(np.isfinite(frame[numeric].to_numpy(dtype=float)).all(),
             f"{path}: non-finite required data")
    integer_columns = [*POINT_IDS, *(["joint_iterations"] if results else [])]
    for column in integer_columns:
        values = frame[column].to_numpy(dtype=float)
        _require(np.equal(values, np.floor(values)).all(), f"{path}: invalid integer {column}")
        frame[column] = frame[column].astype("int64")
    frame = frame.sort_values("point_index").reset_index(drop=True)
    _require(len(frame) == n_points and np.array_equal(frame["point_index"], np.arange(1, n_points + 1)),
             f"{path}: point_index must cover 1 through {n_points} exactly once")
    _require(frame[["anchor_index", "variant_index"]].gt(0).all().all(),
             f"{path}: invalid anchor or variant index")
    _require(not frame.duplicated(PARAMETERS).any(), f"{path}: duplicate physical parameter vectors")
    if results:
        for column in ("finite", "joint_mean_converged"):
            _require(column in frame and frame[column].map(lambda value: isinstance(value, (bool, np.bool_)) and bool(value)).all(),
                     f"{path}: every {column} flag must be true")
        _require(frame[["mean_distance", "joint_iterations", "evaluation_seconds"]].ge(0).all().all(),
                 f"{path}: negative target, iteration count, or evaluation time")
        _require("convergence_reason" in frame and frame["convergence_reason"].notna().all()
                 and frame["convergence_reason"].astype(str).str.strip().ne("").all(),
                 f"{path}: missing convergence reason")
    return frame


def load_high_mesh_test_set(directory, *, expected_points=225):
    """Return ``(frame, overview)`` for one complete, provenance-checked test set.

    Rows are ordered by their persistent ``point_index`` and retain the supplied
    selection metadata. ``mean_distance``, ``target`` and ``distance`` all denote
    the same deterministic 7,000-mesh reference value. ``x_E`` through ``x_rho``
    use the bounds recorded in the bundle. Every evaluated point is retained,
    including targets above the threshold used to choose the original anchors.

    ``generation_seed`` is the perturbation/selection RNG seed, not a BO run ID.
    ``evaluation`` aliases ``point_index`` for existing display code. This set
    has no collector-run ``seed`` or ``master_seed`` identities.
    """
    directory = Path(directory).resolve()
    _require(_positive_int(expected_points), "expected_points must be a positive integer")
    config = _toml(directory / "config.toml")
    complete = _toml(directory / "complete.toml")
    evaluation = _toml(directory / "evaluation_manifest.toml")
    selection_path = directory / "manifest.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    for name, document in (("config", config), ("selection manifest", selection),
                           ("evaluation manifest", evaluation)):
        _require(document.get("format_version") == 1, f"Unsupported {name} format")
        _require(document.get("n_points") == expected_points,
                 f"{name}: expected {expected_points} points")
    _require(complete.get("status") == "complete"
             and complete.get("n_points") == expected_points
             and complete.get("completed_points") == expected_points
             and complete.get("failed_points") == 0
             and complete.get("nonconverged_points") == 0,
             "The high-mesh test set is incomplete, failed, or nonconverged")
    signature = evaluation.get("signature")
    _require(isinstance(signature, str) and re.fullmatch(r"[0-9a-f]{64}", signature) is not None
             and complete.get("signature") == signature, "Mixed evaluation signatures")
    _require(evaluation.get("target") == "mean_distance", "Unexpected high-mesh evaluation target")
    _check_hash(directory / "config.toml", evaluation.get("config_sha256"))
    _check_hash(selection_path, config.get("selection_manifest_sha256"))
    _check_hash(directory / "evaluations.csv", complete.get("evaluations_sha256"))

    # The selection and evaluator independently name the same immutable inputs.
    input_names = {"study_manifest": "source_manifest", "reference": "reference",
                   "candidate_mesh": "candidate_mesh", "test_points": "points"}
    for name, evaluation_name in input_names.items():
        path = Path(config[f"{name}_file"])
        if not path.is_absolute():
            path = directory / path
        digest = config.get(f"{name}_sha256")
        _check_hash(path, digest)
        _require(evaluation.get(f"{evaluation_name}_sha256") == digest,
                 f"Evaluation/config input hashes differ: {name}")
        if name == "test_points":
            _require(path.resolve() == directory / "test_points.csv", "Test-points path names another bundle")
        else:
            selected_input = selection.get("inputs", {}).get(name, {})
            _require(selected_input.get("sha256") == digest,
                     f"Selection/config input hashes differ: {name}")
    for name, artifact in selection.get("inputs", {}).items():
        path = Path(artifact["file"])
        _check_hash(path if path.is_absolute() else directory / path, artifact.get("sha256"))
    outputs = selection.get("outputs", {})
    _require("test_points.csv" in outputs, "Selection manifest does not identify test_points.csv")
    for filename, artifact in outputs.items():
        _require(Path(filename).name == filename, "Invalid selection output filename")
        _check_hash(directory / filename, artifact.get("sha256"))

    bounds = []
    for name in ("lower_bounds", "upper_bounds", "reference_parameters"):
        values = np.asarray(config.get(name), dtype=float)
        _require(values.shape == (4,) and np.isfinite(values).all(), f"Invalid {name}")
        _require(selection.get(name) == config[name], f"Selection/config {name} differ")
        bounds.append(values)
    lower, upper, reference = bounds
    _require(config.get("parameter_names") == PARAMETERS and selection.get("parameter_names") == PARAMETERS,
             "Unexpected physical parameter order")
    _require(np.all(upper > lower) and np.all(reference >= lower) and np.all(reference <= upper),
             "Invalid physical parameter bounds/reference")
    _require(_positive_int(config.get("seed")) and selection.get("seed") == config["seed"],
             "Invalid or inconsistent generation seed")

    points = _read_points(directory / "test_points.csv", expected_points)
    results = _read_points(directory / "evaluations.csv", expected_points, results=True)
    _require(np.array_equal(points[POINT_COLUMNS].to_numpy(), results[POINT_COLUMNS].to_numpy()),
             "Evaluation coordinates or identities differ from test_points.csv")
    coordinates = (points[PARAMETERS].to_numpy(dtype=float) - lower) / (upper - lower)
    _require(np.all(coordinates >= 0) and np.all(coordinates <= 1), "Test parameters outside saved bounds")

    # A CSV alone cannot expose mixed evaluator runs; validate every checkpoint.
    checkpoint_columns = [*RESULT_NUMERIC, "finite", "joint_mean_converged", "convergence_reason"]
    expected_checkpoints = {f"point_{index:06d}.toml" for index in range(1, expected_points + 1)}
    _require({path.name for path in (directory / "points").glob("*.toml")} == expected_checkpoints,
             "Missing or extra point checkpoints")
    for record in results.to_dict("records"):
        checkpoint = _toml(directory / "points" / f"point_{record['point_index']:06d}.toml")
        _require(checkpoint.get("signature") == signature, "Mixed evaluation signatures in point checkpoints")
        _require(all(checkpoint.get(column) == record[column] for column in checkpoint_columns),
                 f"Checkpoint differs from evaluations.csv: point {record['point_index']}")

    frame = points.merge(results, on=POINT_COLUMNS, how="left", validate="one_to_one", sort=False)
    frame[[f"x_{name}" for name in PARAMETERS]] = coordinates
    frame["source"] = "high_mesh_7000"
    frame["source_file"] = str(directory / "evaluations.csv")
    frame["evaluation"] = frame["point_index"]
    frame["generation_seed"] = int(config["seed"])
    frame["target"] = frame["distance"] = frame["mean_distance"]
    overview = {
        "source": "high_mesh_7000", "directory": str(directory), "target_column": "mean_distance",
        "mesh": "7000", "raw_points": len(frame), "retained_points": len(frame),
        "generation_seed": int(config["seed"]), "evaluation_signature": signature,
        "reference_sha256": config["reference_sha256"],
        "candidate_mesh_sha256": config["candidate_mesh_sha256"],
        "test_points_sha256": config["test_points_sha256"],
        "evaluations_sha256": complete["evaluations_sha256"],
        "parameter_names": PARAMETERS.copy(), "lower_bounds": lower.tolist(),
        "upper_bounds": upper.tolist(), "reference_parameters": reference.tolist(),
        "distance_definition": config.get("distance_definition", evaluation.get("definition", "")),
    }
    return frame, overview
