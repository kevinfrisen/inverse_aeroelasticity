"""Validate and compare fixed BO recommendations using recorded reference solves.

No simulation, GP reconstruction or selection using high-mesh targets occurs.
The reported approximate simple regret uses the original reference optimum zero;
the 7000-mesh function's own global minimum is not assumed to be known.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..bo import surrogate_analysis as common
from . import prepare_test_set as preparation
from .high_fidelity_test_set import _check_hash, _positive_int, _read_points, _require, _toml
from .prepare_regret_evaluations import LOCAL_EVALUATOR_SHA256

PARAMETERS = preparation.PARAMETERS
CASE_METHODS = {"case1": "Case 1", "case2": "Case 2"}
SELECTION_RULE = "minimum_low_mesh_mean_distance"
POINT_COLUMNS = ["point_index", "anchor_index", "variant_index", *PARAMETERS, "point_id", "point_role"]
SOURCE_COLUMNS = [
    "dataset_id", "run_id", "source_case", "source_run_index", "source_seed",
    "source_evaluation", "source_bo_iteration", "source_file", "source_mean_distance",
    "source_distance", "selection_rule", "point_index", *PARAMETERS,
]
RESULT_COLUMNS = ["mean_distance", "finite", "joint_mean_converged", "convergence_reason",
                  "joint_iterations", "evaluation_seconds"]
RUN_COLUMNS = [*SOURCE_COLUMNS, "Method", "mean_distance", "approximate_simple_regret"]
SUMMARY_COLUMNS = ["Method", "Runs", "Mean regret", "95% CI low", "95% CI high",
                   "Median regret", "Minimum regret", "Success fraction <= 0.05"]
PAIR_COLUMNS = ["source_seed", "Case 1", "Case 2", "Our Method - Standard BO"]
SIGNATURE = "8c97af0e10b3bf42ad3e6360a2913041b773b2be120137c945323bb11d178816"
EXPERIMENT_SETTINGS = {
    "bo_simple_regret_7000_plate20x40": {
        "structure_elements": [20, 40],
        "settings_mode": "reference_except_aerodynamic_mesh",
        "archived_evaluator_sha256": "62513aaa36a28136dfe15f04cd84d58faa9e609dc8672b4afe5c3a02f0998fa3",
    },
    "bo_simple_regret_7000_plate10x20": {
        "structure_elements": [10, 20],
        "settings_mode": "reference_except_aerodynamic_mesh_and_plate",
        "archived_evaluator_sha256": "c785af7959b950b3067f64d3b410d24f7990cbef6212af86af82da5350c7fa6c",
    },
    "bo_simple_regret_7000_plate4x8": {
        "structure_elements": [4, 8],
        "settings_mode": "reference_except_aerodynamic_mesh_and_plate",
        "archived_evaluator_sha256": "c0e524d251af46caadb9217cfcce25e2e1e019038178bbae460586390d736edb",
    },
    "bo_simple_regret_7000_candidate_config": {
        "structure_elements": [4, 8],
        "settings_mode": "source_study_candidate",
        "archived_evaluator_sha256": "f4089e52d5160a28a5ff5201d9481f5570754749eb6c9fa2ef96400079a8562d",
    },
}


def _experiment_settings(config):
    profile = EXPERIMENT_SETTINGS.get(config.get("experiment_type"))
    _require(profile is not None, "Unsupported simple-regret experiment type")
    for key in ("structure_elements", "settings_mode"):
        _require(config.get(key) == profile[key], f"Unexpected reference-validation setting: {key}")
    return profile


def _resolve(directory, value):
    path = Path(value)
    return (path if path.is_absolute() else directory / path).resolve()


def _numeric(frame, columns, integers=()):
    _require(set(columns).issubset(frame.columns), "Missing required numeric columns")
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    _require(np.isfinite(frame[columns].to_numpy(dtype=float)).all(), "Non-finite input values")
    for column in integers:
        values = frame[column].to_numpy(dtype=float)
        _require(np.equal(values, np.floor(values)).all(), f"Invalid integer {column}")
        frame[column] = values.astype(np.int64)


def _validate_runtime(evaluation, local_evaluator_key):
    """Verify the archived local evaluator and the Julia project used for the solve."""
    _require(evaluation.get(local_evaluator_key) == LOCAL_EVALUATOR_SHA256,
             "SHA256 mismatch for the archived local validation evaluator")
    project = preparation.ROOT / "inverse_aeroelasticity"
    _check_hash(project / "Project.toml", evaluation.get("project_sha256"))
    _check_hash(project / "Manifest.toml", evaluation.get("manifest_sha256"))
    _require(evaluation.get("julia_version") == "1.10.11" and _positive_int(evaluation.get("blas_threads")),
             "Unexpected evaluation runtime")


def _validate_solver_config_source(directory, config, selection=None):
    """Bind candidate settings to the existing run-local experiment's provenance.

    The serialized canonical study contains the physical solver settings.  Julia
    validates those settings when preparing the solver; this reader checks the
    exact source configuration, its evaluation identity and shared input files.
    No source result or live checkpoint is reused as a recommendation score.
    """
    if config["settings_mode"] != "source_study_candidate":
        return None
    paths = {}
    for name in ("solver_config_source", "solver_config_evaluation_manifest"):
        path = _resolve(directory, config[f"{name}_file"])
        _check_hash(path, config.get(f"{name}_sha256"))
        paths[name] = path
        if selection is not None:
            artifact = selection.get("inputs", {}).get(name, {})
            _require(_resolve(directory, artifact.get("file", "")) == path
                     and artifact.get("sha256") == config[f"{name}_sha256"],
                     f"Selection/config input differs: {name}")
    source = _toml(paths["solver_config_source"])
    evaluation = _toml(paths["solver_config_evaluation_manifest"])
    source_directory = paths["solver_config_source"].parent
    _require(paths["solver_config_evaluation_manifest"] == source_directory / "evaluation_manifest.toml",
             "Solver settings source evaluation manifest names another experiment")
    for key in ("format_version", "n_runs", "parameter_names", "lower_bounds", "upper_bounds",
                "reference_parameters"):
        _require(source.get(key) == config.get(key), f"Solver settings source differs: {key}")
    _require(source.get("n_points") == 3 * config["n_runs"]
             and source.get("variants_per_anchor") == 3,
             "Solver settings source must be the three-neighbor run-local experiment")
    _require(_resolve(source_directory, source["study_root"]) == _resolve(directory, config["study_root"]),
             "Solver settings source uses another canonical study")
    for source_name, evaluation_name in (("study_manifest", "source_manifest"), ("reference", "reference"),
                                         ("candidate_mesh", "candidate_mesh"), ("test_points", "points")):
        source_path = _resolve(source_directory, source[f"{source_name}_file"])
        _check_hash(source_path, source.get(f"{source_name}_sha256"))
        _require(evaluation.get(f"{evaluation_name}_sha256") == source[f"{source_name}_sha256"],
                 f"Solver settings evaluation/source differs: {source_name}")
        if source_name != "test_points":
            _require(source_path == _resolve(directory, config[f"{source_name}_file"])
                     and source[f"{source_name}_sha256"] == config[f"{source_name}_sha256"],
                     f"Solver settings source uses another {source_name}")
    _require(evaluation.get("config_sha256") == config["solver_config_source_sha256"]
             and evaluation.get("format_version") == 1
             and evaluation.get("n_points") == source["n_points"]
             and evaluation.get("target") == "mean_distance"
             and evaluation.get("source_study_signature") == SIGNATURE,
             "Solver settings source evaluation identity differs")
    _require(isinstance(evaluation.get("signature"), str)
             and re.fullmatch(r"[a-f0-9]{64}", evaluation["signature"]),
             "Invalid solver settings source signature")
    _validate_runtime(evaluation, "evaluator_sha256")
    _require(isinstance(evaluation.get("model_source_sha256"), str)
             and re.fullmatch(r"[a-f0-9]{64}", evaluation["model_source_sha256"]),
             "Invalid solver settings source model identity")
    return evaluation


def _validate_inputs(directory, config, selection, expected_runs):
    _require(config.get("format_version") == selection.get("format_version") == 1,
             "Unsupported experiment format")
    _require(config.get("dataset_id") == selection.get("dataset_id")
             and bool(config.get("dataset_id")), "Selection/config dataset differs")
    _require(config.get("selection_rule") == SELECTION_RULE,
             "Unexpected recommendation selection rule")
    _require(config.get("n_runs") == 2 * expected_runs, "Unexpected number of BO owners")
    _require(config.get("parameter_names") == PARAMETERS, "Unexpected parameter order")
    _require(config.get("regret_baseline") == 0.0, "Original-reference regret baseline must be zero")
    profile = _experiment_settings(config)
    for key, expected in (("experiment_type", config["experiment_type"]),
                          ("structure_elements", profile["structure_elements"]),
                          ("settings_mode", profile["settings_mode"]),
                          ("reference_control_point_index", 1),
                          ("regret_kind", "approximate_reference_simple_regret")):
        _require(config.get(key) == selection.get(key) == expected,
                 f"Unexpected reference-validation setting: {key}")
    _require(_resolve(directory, config["selection_manifest_file"]) == directory / "manifest.json",
             "Selection manifest names another experiment")
    _check_hash(directory / "manifest.json", config.get("selection_manifest_sha256"))
    for name in ("study_manifest", "reference", "candidate_mesh", "test_points", "source_points"):
        path = _resolve(directory, config[f"{name}_file"])
        _check_hash(path, config.get(f"{name}_sha256"))
        if name in ("test_points", "source_points"):
            _require(path == directory / f"{name}.csv", "CSV path names another experiment")
        else:
            artifact = selection.get("inputs", {}).get(name, {})
            _require(_resolve(directory, artifact.get("file", "")) == path
                     and artifact.get("sha256") == config[f"{name}_sha256"],
                     f"Selection/config input differs: {name}")
    outputs = selection.get("outputs", {})
    _require({"test_points.csv", "source_points.csv"}.issubset(outputs),
             "Manifest does not identify both experiment CSVs")
    for filename, artifact in outputs.items():
        _require(Path(filename).name == filename, "Invalid output filename")
        _check_hash(directory / filename, artifact.get("sha256"))
    for artifact in selection.get("inputs", {}).values():
        _check_hash(_resolve(directory, artifact["file"]), artifact.get("sha256"))
    _validate_solver_config_source(directory, config, selection)

    study_root = _resolve(directory, config["study_root"])
    study = preparation.load_study(study_root, expected_runs=expected_runs)
    canonical = {(row["case"], int(row["seed"])): row for row in study["provenance"]}
    recorded = {(row["case"], int(row["seed"])): row for row in selection.get("source_runs", [])}
    _require(len(recorded) == len(canonical) and recorded == canonical,
             "Source-run provenance differs from the canonical BO study")
    for key, expected in (("lower_bounds", study["lower"]), ("upper_bounds", study["upper"]),
                          ("reference_parameters", study["reference_parameters"])):
        _require(np.array_equal(config.get(key), expected), f"Canonical {key} differs")

    points = _read_points(directory / "test_points.csv", config["n_points"])
    _require(set(POINT_COLUMNS).issubset(points), "Missing point identity or role")
    _require(points["point_id"].notna().all() and points["point_id"].is_unique,
             "Missing or duplicate point IDs")
    _require(points["anchor_index"].eq(points["point_index"]).all(), "Unexpected anchor identity")
    for row in points.to_dict("records"):
        _require(row["point_id"] == preparation.point_id([row[name] for name in PARAMETERS]),
                 "Point ID does not match physical coordinates")
        _require(row["point_role"] == ("reference_control" if row["point_index"] == 1 else "recommendation"),
                 "Unexpected physical point role")
    _require(points["variant_index"].eq(1).all(), "Unexpected perturbed point")
    _require(np.all(points[PARAMETERS].to_numpy() >= study["lower"])
             and np.all(points[PARAMETERS].to_numpy() <= study["upper"]),
             "Physical evaluation point outside canonical bounds")
    _require(np.array_equal(points.iloc[0][PARAMETERS].to_numpy(dtype=float), study["reference_parameters"]),
             "Point 1 must be the unchanged reference-parameter control")
    sources = pd.read_csv(directory / "source_points.csv", float_precision="round_trip")
    _require(set(SOURCE_COLUMNS).issubset(sources) and len(sources) == len(canonical),
             "Missing source-owner mapping")
    _require(not sources[SOURCE_COLUMNS].isna().any().any(), "Missing source-owner metadata")
    integers = ["source_run_index", "source_seed", "source_evaluation", "source_bo_iteration", "point_index"]
    _numeric(sources, [*integers, "source_mean_distance", "source_distance", *PARAMETERS], integers)
    _require(not sources.duplicated(["source_case", "source_seed"]).any()
             and sources["run_id"].is_unique, "Duplicate BO owner")
    _require(sources["dataset_id"].eq(config["dataset_id"]).all()
             and sources["selection_rule"].eq(SELECTION_RULE).all(),
             "Source selection rule or dataset differs")
    rows_by_owner = {}
    for row in study["sources"]:
        rows_by_owner.setdefault((row["source_case"], int(row["seed"])), []).append(row)
    for seed in {owner[1] for owner in canonical}:
        initial = []
        for case in CASE_METHODS:
            ordered = sorted(rows_by_owner[case, seed], key=lambda row: int(row["evaluation"]))[:25]
            initial.append(np.asarray([[float(row[name]) for name in PARAMETERS] for row in ordered]))
        _require(np.array_equal(*initial), f"Paired seed {seed} has different initial parameter designs")
    by_index = points.set_index("point_index")
    for row in sources.to_dict("records"):
        owner = row["source_case"], int(row["source_seed"])
        _require(owner in canonical, "Unknown source case/seed owner")
        provenance = canonical[owner]
        best = min(rows_by_owner[owner], key=lambda item: (float(item["mean_distance"]), int(item["evaluation"])))
        _require(row["run_id"] == f"{owner[0]}_{owner[1]}"
                 and row["source_file"] == provenance["csv_file"]
                 and row["source_run_index"] == provenance["run_index"], "Source run identity differs")
        for target, source in (("source_evaluation", "evaluation"), ("source_bo_iteration", "bo_iteration"),
                               ("source_mean_distance", "mean_distance"), ("source_distance", "distance")):
            _require(row[target] == float(best[source]), "Recommendation is not the minimum low-mesh mean_distance")
        _require(row["point_index"] in by_index.index, "Source mapping references an unknown point")
        coordinates = np.asarray([row[name] for name in PARAMETERS])
        _require(np.array_equal(coordinates, np.asarray([float(best[name]) for name in PARAMETERS]))
                 and np.array_equal(coordinates, by_index.loc[row["point_index"], PARAMETERS].to_numpy(dtype=float)),
                 "Source recommendation coordinates differ from unchanged best parameters")
    _require(set(sources["point_index"]) | {1} == set(points["point_index"]),
             "Evaluation points must be exactly control plus deduplicated recommendations")
    return points, sources


def _validate_evaluation(directory, config, evaluation):
    profile = _experiment_settings(config)
    _require(evaluation.get("format_version") == 1 and evaluation.get("n_points") == config["n_points"]
             and evaluation.get("target") == "mean_distance", "Unexpected evaluation manifest")
    signature = evaluation.get("signature")
    _require(isinstance(signature, str) and re.fullmatch(r"[a-f0-9]{64}", signature),
             "Invalid evaluation signature")
    _check_hash(directory / "config.toml", evaluation.get("config_sha256"))
    for source, target in (("study_manifest", "source_manifest"), ("test_points", "points"),
                           ("reference", "reference"), ("candidate_mesh", "candidate_mesh"),
                           ("selection_manifest", "selection_manifest"), ("source_points", "source_points")):
        _require(evaluation.get(f"{target}_sha256") == config[f"{source}_sha256"],
                 f"Evaluation/config hashes differ: {source}")
    _require(evaluation.get("source_study_signature") == SIGNATURE, "Unexpected source study signature")
    identity_keys = ["evaluator_sha256", "shared_evaluator_sha256", "model_source_sha256", "project_sha256",
                     "manifest_sha256", "effective_settings_sha256"]
    if profile["structure_elements"] != [20, 40]:
        identity_keys.append("reference_evaluator_sha256")
    if profile["settings_mode"] == "source_study_candidate":
        identity_keys.extend(["solver_config_source_sha256", "solver_config_evaluation_manifest_sha256"])
    for key in identity_keys:
        _require(isinstance(evaluation.get(key), str) and re.fullmatch(r"[a-f0-9]{64}", evaluation[key]),
                 f"Invalid evaluation identity: {key}")
        if key in config:
            _require(evaluation[key] == config[key], f"Evaluation/config identity differs: {key}")
    _validate_runtime(evaluation, "shared_evaluator_sha256")
    for key in ("experiment_type", "dataset_id", "structure_elements", "settings_mode", "regret_kind", "regret_baseline"):
        _require(evaluation.get(key) == config[key], f"Evaluation/config settings differ: {key}")
    _require(evaluation["evaluator_sha256"] == profile["archived_evaluator_sha256"],
             f"SHA256 mismatch for archived evaluator: {config['experiment_type']}")
    if profile["structure_elements"] != [20, 40]:
        reference = EXPERIMENT_SETTINGS["bo_simple_regret_7000_plate20x40"]
        _require(evaluation["reference_evaluator_sha256"] == reference["archived_evaluator_sha256"],
                 "SHA256 mismatch for the archived reference evaluator")
    source_evaluation = _validate_solver_config_source(directory, config)
    if source_evaluation is not None:
        for source, target in (("evaluator_sha256", "shared_evaluator_sha256"),
                               ("model_source_sha256", "model_source_sha256"),
                               ("project_sha256", "project_sha256"), ("manifest_sha256", "manifest_sha256"),
                               ("julia_version", "julia_version"), ("blas_threads", "blas_threads")):
            _require(evaluation.get(target) == source_evaluation.get(source),
                     f"Evaluation differs from solver settings source: {target}")
    return signature


def _read_checkpoints(paths, points, signature):
    expected = points.set_index("point_index", drop=False)
    records = []
    for path in paths:
        match = re.fullmatch(r"point_(\d{6})\.toml", path.name)
        _require(match is not None, f"Unexpected checkpoint filename: {path.name}")
        index = int(match.group(1))
        record = _toml(path)
        _require(index in expected.index and record.get("signature") == signature,
                 f"Unknown point or mixed evaluation signature: {path.name}")
        _require(all(name in record for name in [*POINT_COLUMNS, *RESULT_COLUMNS, "completed_at"]),
                 f"Incomplete checkpoint: {path.name}")
        _require(all(record[name] == expected.loc[index, name] for name in POINT_COLUMNS),
                 f"Checkpoint coordinates or metadata differ: {path.name}")
        numeric = ["point_index", "anchor_index", "variant_index", *PARAMETERS,
                   "mean_distance", "joint_iterations", "evaluation_seconds"]
        _require(all(isinstance(record[name], (int, float)) and not isinstance(record[name], bool)
                     for name in numeric) and np.isfinite([record[name] for name in numeric]).all(),
                 f"Invalid numerical checkpoint values: {path.name}")
        _require(all(record[name] == int(record[name]) for name in
                     ("point_index", "anchor_index", "variant_index", "joint_iterations")),
                 f"Invalid integer checkpoint values: {path.name}")
        _require(all(record[name] >= 0 for name in ("mean_distance", "joint_iterations", "evaluation_seconds"))
                 and record["finite"] is True and isinstance(record["joint_mean_converged"], bool),
                 f"Invalid physical result: {path.name}")
        _require(isinstance(record["convergence_reason"], str) and record["convergence_reason"].strip()
                 and isinstance(record["completed_at"], str) and record["completed_at"].strip(),
                 f"Missing completion diagnostics: {path.name}")
        records.append({name: record[name] for name in [*POINT_COLUMNS, *RESULT_COLUMNS]})
    return pd.DataFrame(records, columns=[*POINT_COLUMNS, *RESULT_COLUMNS])


def summarize_regret_runs(runs):
    """Compute intervals across BO runs and differences for seeds present in both cases."""
    summary = []
    for method in common.METHODS:
        values = runs.loc[runs["Method"].eq(method), "approximate_simple_regret"].to_numpy(dtype=float)
        if len(values):
            mean, low, high = common.student_t_mean_interval(values)
            summary.append({"Method": method, "Runs": len(values), "Mean regret": float(mean),
                            "95% CI low": float(low), "95% CI high": float(high),
                            "Median regret": float(np.median(values)), "Minimum regret": float(values.min()),
                            "Success fraction <= 0.05": float(np.mean(values <= .05))})
    pairs = pd.DataFrame(columns=PAIR_COLUMNS)
    if not runs.empty:
        pivot = runs.pivot(index="source_seed", columns="Method", values="approximate_simple_regret")
        pivot = pivot.reindex(columns=common.METHODS).dropna()
        pairs = pivot.rename_axis(columns=None).reset_index()
        pairs["Our Method - Standard BO"] = pairs["Case 2"] - pairs["Case 1"]
    paired_summary = {"Pairs": len(pairs), "Mean difference": None, "95% CI low": None, "95% CI high": None,
                      "Fraction Our Method lower": None, "Difference": "Our Method - Standard BO"}
    if len(pairs):
        mean, low, high = common.student_t_mean_interval(pairs["Our Method - Standard BO"].to_numpy(dtype=float))
        paired_summary.update({"Mean difference": float(mean), "95% CI low": float(low), "95% CI high": float(high),
                               "Fraction Our Method lower": float(pairs["Our Method - Standard BO"].lt(0).mean())})
    return pd.DataFrame(summary, columns=SUMMARY_COLUMNS), pairs.reindex(columns=PAIR_COLUMNS), paired_summary


def analyze_simple_regret(directory, *, expected_runs_per_case=50, allow_partial=True):
    """Return validated recorded points, per-run regrets, paired differences and progress.

    Atomic TOML checkpoints are used even during partial evaluation. Finite but
    nonconverged points remain in the audit table and are excluded from scores.
    One shared physical result can map to several independent run owners.
    """
    _require(_positive_int(expected_runs_per_case) and expected_runs_per_case <= 50,
             "Expected runs per case must be between 1 and 50")
    _require(isinstance(allow_partial, bool), "allow_partial must be boolean")
    directory = Path(directory).resolve()
    config = _toml(directory / "config.toml")
    selection = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    points, sources = _validate_inputs(directory, config, selection, expected_runs_per_case)
    paths = sorted((directory / "points").glob("*.toml"))
    manifest = directory / "evaluation_manifest.toml"
    _require(manifest.is_file() or not paths, "Point checkpoints have no evaluation manifest")
    if manifest.is_file():
        signature = _validate_evaluation(directory, config, _toml(manifest))
        results = _read_checkpoints(paths, points, signature)
    else:
        results = pd.DataFrame(columns=[*POINT_COLUMNS, *RESULT_COLUMNS])
    valid = results.loc[results["joint_mean_converged"].eq(True)]
    runs = sources.merge(valid[["point_index", "mean_distance"]], on="point_index", how="inner", validate="many_to_one")
    runs["Method"] = runs["source_case"].map(CASE_METHODS)
    runs["approximate_simple_regret"] = runs["mean_distance"] - config["regret_baseline"]
    runs = runs.reindex(columns=RUN_COLUMNS).sort_values(["source_case", "source_run_index"]).reset_index(drop=True)
    control_rows = valid.loc[valid["point_index"].eq(1)]
    control = None if control_rows.empty else float(control_rows.iloc[0]["mean_distance"])
    summary, pairs, paired_summary = summarize_regret_runs(runs)
    counts = {case: int(runs["source_case"].eq(case).sum()) for case in CASE_METHODS}
    complete = len(valid) == len(points)
    failures = sorted((directory / "failures").glob("*.toml"))
    metadata = {
        "dataset_id": config["dataset_id"], "directory": str(directory), "complete": complete,
        "experiment_type": config["experiment_type"],
        "structure_elements": config["structure_elements"], "settings_mode": config["settings_mode"],
        "analysis_state": "complete" if complete else "preliminary", "expected_points": len(points),
        "recorded_points": len(results), "converged_points": len(valid),
        "nonconverged_points": int(results["joint_mean_converged"].eq(False).sum()),
        "missing_points": len(points) - len(results), "failure_records": len(failures),
        "failure_files": [path.name for path in failures], "expected_runs_per_case": expected_runs_per_case,
        "included_runs_by_case": counts, "paired_runs": len(pairs), "selection_rule": SELECTION_RULE,
        "regret_baseline": 0.0, "control_mean_distance": control,
        "metric": "approximate simple regret against original reference optimum zero",
        "limitation": "The 7000-mesh function's own minimum is unknown; control is not an optimum or a subtraction baseline.",
    }
    if config["settings_mode"] == "source_study_candidate":
        for name in ("solver_config_source", "solver_config_evaluation_manifest"):
            metadata[f"{name}_file"] = str(_resolve(directory, config[f"{name}_file"]))
            metadata[f"{name}_sha256"] = config[f"{name}_sha256"]
    _require(allow_partial or complete, "Physical evaluations are incomplete or nonconverged")
    return {"points": results, "runs": runs, "summary": summary,
            "pairs": pairs, "paired_summary": paired_summary, "metadata": metadata}


def save_simple_regret_report(report, directory):
    """Save auditable scores and actual sample counts; never write evaluation inputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("points", "runs", "summary", "pairs"):
        path = directory / f"bo_simple_regret_{key}.csv"
        report[key].to_csv(path, index=False)
        paths[key] = path
    metadata = {**report["metadata"], "paired_summary": report["paired_summary"]}
    # JSON null expresses an unavailable one-run interval without invalid NaN JSON.
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    path = directory / "bo_simple_regret_report.json"
    path.write_text(json.dumps(clean(metadata), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    paths["metadata"] = path
    return paths
