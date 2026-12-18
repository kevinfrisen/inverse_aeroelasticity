"""Read run-owned high-mesh validation points without starting a calculation.

Each final BO GP owns only its three nearby validation points.  By default
incomplete calculations return an empty frame and a progress overview.  An
explicit partial mode scores only complete, converged owner groups; targets
are never selected by their value or borrowed from another run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .high_fidelity_test_set import (
    PARAMETERS, POINT_COLUMNS, RESULT_NUMERIC, _check_hash, _positive_int,
    _read_points, _require, _toml,
)


PROVENANCE_COLUMNS = [
    "dataset_id", "run_id", "anchor_id", "variant_id", "source_case",
    "source_run_index", "source_seed", "source_evaluation", "source_bo_iteration",
    "source_file", "source_mean_distance", "source_distance",
    "normalized_distance", "normalized_radius",
]
PROVENANCE_INTEGERS = [
    "source_run_index", "source_seed", "source_evaluation", "source_bo_iteration",
]
PROVENANCE_FLOATS = [
    "source_mean_distance", "source_distance", "normalized_distance", "normalized_radius",
]
NORMALIZED_COLUMNS = [f"x_{name}" for name in PARAMETERS]
RESULT_COLUMNS = [
    "mean_distance", "finite", "joint_mean_converged", "convergence_reason",
    "joint_iterations", "evaluation_seconds", "in_good_region",
]
DERIVED_COLUMNS = [
    "source", "high_mesh_evaluations_file", "evaluation", "generation_seed",
    "target", "distance",
]


def _resolve(directory, value):
    path = Path(value)
    return (path if path.is_absolute() else directory / path).resolve()


def _numeric(frame, columns, description, *, integers=()):
    _require(not set(columns).difference(frame),
             f"{description}: missing columns {sorted(set(columns).difference(frame))}")
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    _require(np.isfinite(frame[columns].to_numpy(dtype=float)).all(),
             f"{description}: non-finite data")
    for column in integers:
        values = frame[column].to_numpy(dtype=float)
        _require(np.equal(values, np.floor(values)).all(), f"{description}: invalid integer {column}")
        frame[column] = frame[column].astype("int64")


def _same(actual, expected, description):
    _require(np.array_equal(np.asarray(actual), np.asarray(expected)), description)


def _validate_selection(directory, config, selection, expected_runs_per_case, variants_per_run):
    """Check immutable files and the identity and geometry of every owner."""
    n_runs, n_points = 2 * expected_runs_per_case, 2 * expected_runs_per_case * variants_per_run
    for name, document in (("config", config), ("selection manifest", selection)):
        _require(document.get("format_version") == 1, f"Unsupported {name} format")
        for key, expected in (("n_points", n_points), ("n_runs", n_runs),
                              ("variants_per_anchor", variants_per_run)):
            _require(document.get(key) == expected, f"{name}: expected {key}={expected}")
        _require(document.get("parameter_names") == PARAMETERS, f"{name}: unexpected parameter order")
    _require(selection.get("runs_per_case") == expected_runs_per_case,
             "Selection manifest: unexpected runs_per_case")
    for key in ("dataset_id", "seed", "study_root", "lower_bounds", "upper_bounds",
                "reference_parameters", "best_column", "threshold", "perturbation_space",
                "norm", "max_normalized_radius", "radius_safety_factor"):
        _require(key in config and config[key] == selection.get(key), f"Selection/config {key} differ")
    _require(isinstance(config["dataset_id"], str) and bool(config["dataset_id"]), "Invalid dataset_id")
    _require(isinstance(config["seed"], int) and not isinstance(config["seed"], bool)
             and config["seed"] >= 0, "Invalid generation seed")
    _require(config.get("point_provenance_columns") == PROVENANCE_COLUMNS,
             "Config: unexpected point provenance schema")
    _require(config["best_column"] == "mean_distance" and config["perturbation_space"] == "normalized_bounds"
             and config["norm"] == "l2", "Unexpected selection or perturbation definition")
    _require(np.isfinite(config["max_normalized_radius"]) and 0 < config["max_normalized_radius"] < 1,
             "Invalid max_normalized_radius")
    _require(np.isfinite(config["threshold"]) and config["threshold"] > 0
             and config.get("good_region_threshold") == config["threshold"], "Invalid good-region threshold")
    _require(np.isfinite(config["radius_safety_factor"]) and 0 < config["radius_safety_factor"] <= .5,
             "Invalid radius_safety_factor")
    bounds = [np.asarray(config[key], dtype=float)
              for key in ("lower_bounds", "upper_bounds", "reference_parameters")]
    _require(all(value.shape == (4,) and np.isfinite(value).all() for value in bounds),
             "Invalid physical parameter bounds/reference")
    lower, upper, reference = bounds
    _require(np.all(upper > lower) and np.all(reference >= lower) and np.all(reference <= upper),
             "Invalid physical parameter bounds/reference")

    _require(_resolve(directory, config["selection_manifest_file"]) == directory / "manifest.json",
             "Selection-manifest path names another bundle")
    _check_hash(directory / "manifest.json", config.get("selection_manifest_sha256"))
    for name in ("study_manifest", "reference", "candidate_mesh", "test_points"):
        path = _resolve(directory, config[f"{name}_file"])
        digest = config.get(f"{name}_sha256")
        _check_hash(path, digest)
        if name == "test_points":
            _require(path == directory / "test_points.csv", "Test-points path names another bundle")
        else:
            selected = selection.get("inputs", {}).get(name, {})
            _require(_resolve(directory, selected.get("file", "")) == path
                     and selected.get("sha256") == digest, f"Selection/config input differs: {name}")
    for artifact in selection.get("inputs", {}).values():
        _check_hash(_resolve(directory, artifact["file"]), artifact.get("sha256"))
    outputs = selection.get("outputs", {})
    _require({"test_points.csv", "run_best_anchors.csv"}.issubset(outputs),
             "Selection manifest does not identify points and anchors")
    for filename, artifact in outputs.items():
        _require(Path(filename).name == filename, "Invalid selection output filename")
        _check_hash(directory / filename, artifact.get("sha256"))
    _require(_resolve(directory, config["run_best_anchors_file"]) == directory / "run_best_anchors.csv",
             "Run-best-anchors path names another bundle")

    points = _read_points(directory / "test_points.csv", n_points)
    required = [*PROVENANCE_COLUMNS, *NORMALIZED_COLUMNS]
    _require(not set(required).difference(points), "Test points: missing owner or normalized metadata")
    _numeric(points, [*PROVENANCE_INTEGERS, *PROVENANCE_FLOATS, *NORMALIZED_COLUMNS],
             "Test points", integers=PROVENANCE_INTEGERS)
    _require(points[PROVENANCE_COLUMNS].notna().all().all(), "Test points: missing provenance")
    _require(points["dataset_id"].eq(config["dataset_id"]).all(), "Test-point dataset_id differs")
    _require(points["variant_id"].is_unique, "Duplicate variant_id")
    coordinates = (points[PARAMETERS].to_numpy(dtype=float) - lower) / (upper - lower)
    _require(np.all(coordinates >= 0) and np.all(coordinates <= 1), "Test parameters outside saved bounds")
    _require(np.allclose(coordinates, points[NORMALIZED_COLUMNS].to_numpy(), rtol=0, atol=2e-14),
             "Saved normalized coordinates differ from physical parameters")

    anchors = pd.read_csv(directory / "run_best_anchors.csv", float_precision="round_trip")
    anchor_shared = [name for name in PROVENANCE_COLUMNS
                     if name not in ("dataset_id", "variant_id", "normalized_distance")]
    required_anchors = ["anchor_index", *anchor_shared, *PARAMETERS, *NORMALIZED_COLUMNS,
                        "parameter_sha256", "source_metadata_file", "source_training_file"]
    _require(not set(required_anchors).difference(anchors), "Run-best anchors: missing metadata")
    _numeric(anchors, ["anchor_index", *PROVENANCE_INTEGERS, "source_mean_distance", "source_distance",
                       "normalized_radius", *PARAMETERS, *NORMALIZED_COLUMNS],
             "Run-best anchors", integers=["anchor_index", *PROVENANCE_INTEGERS])
    anchors = anchors.sort_values("anchor_index").reset_index(drop=True)
    _require(len(anchors) == n_runs
             and anchors["anchor_index"].tolist() == list(range(1, n_runs + 1)), "Invalid anchor identities")
    _require(anchors["run_id"].is_unique and anchors["anchor_id"].is_unique
             and not anchors.duplicated(["source_case", "source_seed"]).any()
             and not anchors.duplicated(["source_case", "source_run_index"]).any(), "Duplicate run owner")
    _require(anchors.groupby("source_case").size().to_dict()
             == {"case1": expected_runs_per_case, "case2": expected_runs_per_case}, "Unexpected run owners by case")
    for case, group in anchors.groupby("source_case"):
        _require(sorted(group["source_run_index"]) == list(range(1, expected_runs_per_case + 1)),
                 f"Invalid source_run_index for {case}")
    source_runs = selection.get("source_runs", [])
    _require(len(source_runs) == n_runs, "Selection manifest: missing source runs")
    owners = {(row["case"], row["seed"]): row for row in source_runs}
    _require(len(owners) == n_runs, "Selection manifest: duplicate source run")
    study_root = _resolve(directory, config["study_root"])
    for anchor in anchors.to_dict("records"):
        owner = (anchor["source_case"], anchor["source_seed"])
        run_id = f"{owner[0]}_{owner[1]}"
        _require(anchor["source_seed"] > 0 and anchor["run_id"] == run_id, f"Invalid owner identity: {run_id}")
        source = owners.get(owner)
        _require(source is not None and source["run_index"] == anchor["source_run_index"],
                 f"Source-run owner differs: {run_id}")
        for kind, anchor_field in (("csv", "source_file"), ("metadata", "source_metadata_file"),
                                    ("training", "source_training_file")):
            _require(source[f"{kind}_file"] == anchor[anchor_field], f"Source {kind} path differs: {run_id}")
            _check_hash(_resolve(study_root, source[f"{kind}_file"]), source.get(f"{kind}_sha256"))
        source_frame = pd.read_csv(_resolve(study_root, source["csv_file"]), float_precision="round_trip")
        _require(len(source_frame) == source.get("rows"), f"Source CSV row count differs: {run_id}")
        _numeric(source_frame, ["seed", "evaluation", "bo_iteration", *PARAMETERS, "mean_distance", "distance"],
                 f"Source CSV {run_id}", integers=["seed", "evaluation", "bo_iteration"])
        _require(source_frame["seed"].eq(owner[1]).all(), f"Source CSV seed differs: {run_id}")
        best = source_frame.sort_values(["mean_distance", "evaluation"]).iloc[0]
        for target, source_column in (("source_evaluation", "evaluation"), ("source_bo_iteration", "bo_iteration"),
                                       ("source_mean_distance", "mean_distance"), ("source_distance", "distance")):
            _require(anchor[target] == best[source_column], f"Anchor is not the source run's best evaluation: {run_id}")
        _same([anchor[name] for name in PARAMETERS], best[PARAMETERS].to_numpy(),
              f"Anchor parameters differ from source best: {run_id}")
        center = (best[PARAMETERS].to_numpy(dtype=float) - lower) / (upper - lower)
        _require(np.allclose(center, [anchor[name] for name in NORMALIZED_COLUMNS], atol=2e-14, rtol=0),
                 f"Anchor normalized coordinates differ: {run_id}")
        canonical = ",".join(float(anchor[name]).hex() for name in PARAMETERS).encode("ascii")
        parameter_hash = hashlib.sha256(canonical).hexdigest()
        anchor_hash = hashlib.sha256(f"{run_id}:{parameter_hash}".encode("ascii")).hexdigest()
        _require(anchor["parameter_sha256"] == parameter_hash and anchor["anchor_id"] == anchor_hash,
                 f"Anchor hashes differ: {run_id}")
        _require(0 <= anchor["source_mean_distance"] < config["threshold"], f"Source best outside good region: {run_id}")
        bad = source_frame.loc[source_frame["mean_distance"].ge(config["threshold"]), PARAMETERS].to_numpy(dtype=float)
        radius = config["max_normalized_radius"]
        if len(bad):
            nearest_bad = np.linalg.norm((bad - lower) / (upper - lower) - center, axis=1).min()
            radius = min(radius, config["radius_safety_factor"] * nearest_bad)
        _require(np.isclose(radius, anchor["normalized_radius"], rtol=0, atol=2e-14),
                 f"Adaptive normalized radius differs: {run_id}")
        group = points.loc[points["anchor_index"].eq(anchor["anchor_index"])]
        _require(len(group) == variants_per_run and sorted(group["variant_index"]) == list(range(1, variants_per_run + 1)),
                 f"Each run must have exactly {variants_per_run} variants: {run_id}")
        for column in anchor_shared:
            _require(group[column].eq(anchor[column]).all(), f"Test-point owner/anchor metadata differs: {run_id}: {column}")
        expected_ids = group["variant_index"].map(lambda index: f"{run_id}_neighbor{index}")
        _same(group["variant_id"], expected_ids, f"Variant identity differs: {run_id}")
        actual_distance = np.linalg.norm(group[NORMALIZED_COLUMNS].to_numpy() - center, axis=1)
        _require(np.allclose(actual_distance, group["normalized_distance"], rtol=0, atol=2e-14)
                 and np.all(actual_distance > 1e-12) and np.all(actual_distance <= radius + 2e-14),
                 f"Point outside its normalized neighborhood or wrong normalized_distance: {run_id}")
    _require(points["run_id"].nunique() == n_runs, "Test-point run owners differ from anchors")
    return points, lower, upper, reference


def _validate_evaluation(directory, evaluation, config, n_points):
    _require(evaluation.get("format_version") == 1 and evaluation.get("n_points") == n_points
             and evaluation.get("target") == "mean_distance", "Unexpected high-mesh evaluation manifest")
    signature = evaluation.get("signature")
    _require(isinstance(signature, str) and re.fullmatch(r"[0-9a-f]{64}", signature) is not None,
             "Invalid evaluation signature")
    _check_hash(directory / "config.toml", evaluation.get("config_sha256"))
    for config_name, evaluation_name in (("study_manifest", "source_manifest"), ("reference", "reference"),
                                         ("candidate_mesh", "candidate_mesh"), ("test_points", "points")):
        _require(config[f"{config_name}_sha256"] == evaluation.get(f"{evaluation_name}_sha256"),
                 f"Evaluation/config input hashes differ: {config_name}")
    return signature


def _partial_checkpoint_results(checkpoint_paths, points, signature, threshold):
    """Read atomic point files, checking every recorded field before selection."""
    records = []
    required = [*POINT_COLUMNS, *PROVENANCE_COLUMNS, *RESULT_COLUMNS, "signature"]
    expected = points.set_index("point_index", drop=False)
    for path in checkpoint_paths:
        record = _toml(path)
        index = int(path.stem.split("_")[1])
        description = f"Checkpoint {path.name}"
        _require(set(required).issubset(record), f"{description}: missing required checkpoint fields")
        _require(record["signature"] == signature, "Mixed evaluation signatures in point checkpoints")
        numeric = [*RESULT_NUMERIC, *PROVENANCE_INTEGERS, *PROVENANCE_FLOATS]
        _require(all(isinstance(record[name], (int, float)) and not isinstance(record[name], bool)
                     for name in numeric), f"{description}: invalid numeric data")
        _require(np.isfinite([record[name] for name in numeric]).all(),
                 f"{description}: non-finite data")
        integer_columns = ["point_index", "anchor_index", "variant_index", "joint_iterations", *PROVENANCE_INTEGERS]
        _require(all(record[name] == int(record[name]) for name in integer_columns),
                 f"{description}: invalid integer data")
        owner = expected.loc[index]
        _require(all(record[name] == owner[name] for name in [*POINT_COLUMNS, *PROVENANCE_COLUMNS]),
                 f"{description}: coordinates or owner provenance differ from test_points.csv")
        _require(record["finite"] is True, f"{description}: finite flag must be true")
        _require(isinstance(record["joint_mean_converged"], bool),
                 f"{description}: invalid joint_mean_converged flag")
        _require(all(record[name] >= 0 for name in ("mean_distance", "joint_iterations", "evaluation_seconds")),
                 f"{description}: negative target, iteration count, or evaluation time")
        _require(isinstance(record["convergence_reason"], str) and bool(record["convergence_reason"].strip()),
                 f"{description}: missing convergence reason")
        _require(isinstance(record["in_good_region"], bool)
                 and record["in_good_region"] == (record["mean_distance"] < threshold),
                 f"{description}: high-mesh good-region flags differ from targets")
        records.append({name: record[name] for name in required if name != "signature"})
    return pd.DataFrame(records, columns=[name for name in required if name != "signature"])


def _result_frame(points, results, config, directory, attrs, *, partial=False):
    """Add result fields without replacing owner metadata or normalized inputs."""
    frame = points.copy()
    for column in results:
        if column not in frame:
            frame[column] = results[column].to_numpy()
    frame["source"] = "high_mesh_7000_run_local"
    frame["high_mesh_evaluations_file"] = str(directory / ("points" if partial else "evaluations.csv"))
    frame["evaluation"] = frame["point_index"]
    frame["generation_seed"] = config["seed"]
    frame["target"] = frame["distance"] = frame["mean_distance"]
    frame.attrs = attrs.copy()
    return frame


def load_run_local_high_mesh_test_set(directory, *, expected_runs_per_case=50, variants_per_run=3,
                                     allow_partial=False):
    """Return ``(frame, overview)`` for complete or explicitly partial results.

    A ready frame has every input metadata column, result columns, ``target``
    and ``distance`` aliases for ``mean_distance``, and ``generation_seed``.
    ``source_file`` always remains the original owning BO CSV, while
    ``high_mesh_evaluations_file`` identifies the target file.  The owner key
    is ``(source_case, source_seed)``.  No point is removed above 0.05.

    ``allow_partial=True`` permits preliminary metrics while the solver runs.
    It reads only atomic point checkpoints, validates all recorded points, and
    retains a run only when all its variants are present and converged.  It
    never reads a CSV that the running solver may be rewriting.  Final data
    still require the completion manifest and final evaluation hash checks.
    """
    _require(_positive_int(expected_runs_per_case) and _positive_int(variants_per_run),
             "Expected run and variant counts must be positive integers")
    _require(isinstance(allow_partial, bool), "allow_partial must be a boolean")
    directory = Path(directory).resolve()
    config = _toml(directory / "config.toml")
    selection = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    points, lower, upper, reference = _validate_selection(
        directory, config, selection, expected_runs_per_case, variants_per_run)
    n_points, n_runs = len(points), 2 * expected_runs_per_case
    attrs = {
        "parameter_names": PARAMETERS.copy(), "lower_bounds": lower.tolist(), "upper_bounds": upper.tolist(),
        "reference_parameters": reference.tolist(), "dataset_id": config["dataset_id"],
        "config": config, "selection_manifest": selection, "directory": str(directory),
        "allow_partial": allow_partial, "complete": False, "expected_points": n_points,
        "expected_runs": n_runs, "expected_runs_per_case": expected_runs_per_case,
        "variants_per_run": variants_per_run,
    }
    overview = {
        **{key: attrs[key] for key in ("parameter_names", "lower_bounds", "upper_bounds", "reference_parameters", "dataset_id")},
        "directory": str(directory), "source": "high_mesh_7000_run_local", "target_column": "mean_distance",
        "mesh": "7000", "expected_points": n_points, "expected_runs": n_runs,
        "expected_runs_per_case": expected_runs_per_case, "allow_partial": allow_partial, "complete": False,
        "included_runs_by_case": {"case1": 0, "case2": 0},
        "variants_per_run": variants_per_run, "generation_seed": config["seed"],
        "raw_points": n_points, "retained_points": 0, "failed_points": 0, "nonconverged_points": 0,
        "reference_sha256": config["reference_sha256"], "candidate_mesh_sha256": config["candidate_mesh_sha256"],
        "test_points_sha256": config["test_points_sha256"], "distance_definition": config.get("distance_definition", ""),
    }
    empty = pd.DataFrame(columns=list(dict.fromkeys([*points.columns, *RESULT_COLUMNS, *DERIVED_COLUMNS])))
    empty.attrs = attrs.copy()
    evaluation_path, complete_path = directory / "evaluation_manifest.toml", directory / "complete.toml"
    checkpoint_paths = sorted((directory / "points").glob("*.toml"))
    expected_names = {f"point_{index:06d}.toml" for index in range(1, n_points + 1)}
    _require({path.name for path in checkpoint_paths}.issubset(expected_names), "Unexpected point checkpoint")
    if not evaluation_path.exists():
        _require(not checkpoint_paths and not complete_path.exists()
                 and not (directory / "evaluations.csv").exists(), "Evaluation artifacts without an evaluation manifest")
        return empty, {**overview, "ready": False, "status": "not_started", "completed_points": 0,
                       "completed_runs": 0, "message": f"High-mesh calculation not started (0/{n_points} points)."}
    evaluation = _toml(evaluation_path)
    signature = _validate_evaluation(directory, evaluation, config, n_points)
    overview["evaluation_signature"] = signature
    if not complete_path.exists():
        status_path = directory / "status.toml"
        status = _toml(status_path) if status_path.exists() else {}
        if status:
            _require(status.get("signature") == signature and status.get("n_points") == n_points,
                     "Status belongs to another evaluation")
            _require(isinstance(status.get("completed_points"), int)
                     and 0 <= status["completed_points"] <= n_points, "Invalid progress status")
        completed_indices = {int(path.stem.split("_")[1]) for path in checkpoint_paths}
        completed = points.loc[points["point_index"].isin(completed_indices)]
        completed_runs = int(completed.groupby(["source_case", "source_seed"]).size().eq(variants_per_run).sum())
        failures = int(status.get("failed_points", 0))
        nonconverged = int(status.get("nonconverged_points", 0))
        if allow_partial:
            results = _partial_checkpoint_results(
                checkpoint_paths, points, signature, config["good_region_threshold"])
            nonconverged = max(nonconverged, int((~results["joint_mean_converged"].astype(bool)).sum()))
            failures = max(failures, len(list((directory / "failures").glob("*.toml"))))
            valid = results.loc[results["joint_mean_converged"].eq(True)].copy()
            sizes = valid.groupby(["source_case", "source_seed"])["point_index"].transform("size")
            valid = valid.loc[sizes.eq(variants_per_run)].sort_values("point_index").reset_index(drop=True)
            selected = points.loc[points["point_index"].isin(valid["point_index"])].reset_index(drop=True)
            completed_runs = len(valid) // variants_per_run
            included = {case: int(valid.loc[valid["source_case"].eq(case), "source_seed"].nunique())
                        for case in ("case1", "case2")}
            message = (f"Preliminary partial results: {len(completed_indices)}/{n_points} point checkpoints; "
                       f"{completed_runs}/{n_runs} complete, converged runs "
                       f"(case1: {included['case1']}, case2: {included['case2']}). "
                       f"Only complete groups of {variants_per_run} points are scored.")
            if not completed_runs:
                message += " No run has all its converged points yet; no metrics can be plotted."
            if not all(included.values()):
                message += " A method has no completed runs; the two methods cannot yet be compared."
            frame = _result_frame(selected, valid, config, directory, attrs, partial=True) if len(valid) else empty
            return frame, {**overview, "ready": bool(completed_runs), "status": "partial",
                           "completed_points": len(completed_indices), "completed_runs": completed_runs,
                           "retained_points": len(valid), "included_runs_by_case": included,
                           "failed_points": failures, "nonconverged_points": nonconverged,
                           "message": message}
        progress = "failed" if failures or nonconverged else "in_progress"
        return empty, {**overview, "ready": False, "status": progress,
                       "completed_points": len(completed_indices), "completed_runs": completed_runs,
                       "failed_points": failures, "nonconverged_points": nonconverged,
                       "message": f"High-mesh calculation incomplete: {len(completed_indices)}/{n_points} points; "
                                  f"{completed_runs}/{n_runs} complete runs. Metrics wait for the complete test set."}

    complete = _toml(complete_path)
    _require(complete.get("status") == "complete" and complete.get("n_points") == n_points
             and complete.get("completed_points") == n_points and complete.get("failed_points") == 0
             and complete.get("nonconverged_points") == 0, "Completed high-mesh test set is failed or nonconverged")
    _require(complete.get("signature") == signature, "Mixed evaluation signatures")
    _require({path.name for path in checkpoint_paths} == expected_names, "Missing or extra point checkpoints")
    _check_hash(directory / "evaluations.csv", complete.get("evaluations_sha256"))
    results = _read_points(directory / "evaluations.csv", n_points, results=True)
    _require(set(PROVENANCE_COLUMNS).issubset(results), "Evaluations: missing run ownership metadata")
    shared = [column for column in points if column in results]
    _same(points[shared].to_numpy(), results[shared].to_numpy(),
          "Evaluation coordinates or owner provenance differ from test_points.csv")
    _require("in_good_region" in results and results["in_good_region"].map(
        lambda value: isinstance(value, (bool, np.bool_))).all(), "Invalid in_good_region flags")
    _same(results["in_good_region"], results["mean_distance"].lt(config["good_region_threshold"]),
          "High-mesh good-region flags differ from targets")
    for record in results.to_dict("records"):
        checkpoint = _toml(directory / "points" / f"point_{record['point_index']:06d}.toml")
        _require(checkpoint.get("signature") == signature, "Mixed evaluation signatures in point checkpoints")
        _require(all(checkpoint.get(column) == value for column, value in record.items()),
                 f"Checkpoint differs from evaluations.csv: point {record['point_index']}")
    # Shared coordinates and provenance were checked above.  Add only new
    # result fields, avoiding ambiguous _x/_y suffixes and overwritten owners.
    attrs["complete"] = True
    frame = _result_frame(points, results, config, directory, attrs)
    return frame, {**overview, "ready": True, "status": "complete", "complete": True,
                   "included_runs_by_case": {"case1": expected_runs_per_case, "case2": expected_runs_per_case},
                   "completed_points": n_points,
                   "completed_runs": n_runs, "retained_points": n_points,
                   "evaluations_sha256": complete["evaluations_sha256"],
                   "message": f"Complete: {n_points} high-mesh points belonging to {n_runs} BO runs."}
