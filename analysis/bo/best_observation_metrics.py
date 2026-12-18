"""Score saved BO GPs at their unchanged best observed parameter inputs.

The physical results and owner mapping are validated by the simple-regret
reader. These are GP training inputs evaluated with a different mesh, not
held-out inputs. No GP fitting or forward simulation takes place.
"""
from __future__ import annotations

import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from . import surrogate_analysis as common
from ..validation import simple_regret as physical


RUN_BEST_SCORE_METRICS = (
    ("squared_error", "RMSE", "distance units"),
    ("absolute_error", "MAE", "distance units"),
    ("nlpd", "NLPD", "nats"),
    ("crps", "CRPS", "distance units"),
)
CASE_METHODS = physical.CASE_METHODS
PARAMETERS = common.GP_PARAMETER_COLUMNS
UNIT_PARAMETERS = [f"x_{name}" for name in PARAMETERS]
OWNERS = ["source_case", "source_seed"]
EXPERIMENT_TYPE = "bo_simple_regret_7000_candidate_config"
SCORE_COLUMNS = ["target", "predictive_mean", "latent_variance", "score_variance",
                 "error", "squared_error", "absolute_error", "nlpd", "crps"]
SEED_COLUMNS = ["Experiment", "Method", "GP seed", "run_id", *OWNERS,
                "source_run_index", "source_evaluation", "point_index", "Test points",
                *[label for _, label, _ in RUN_BEST_SCORE_METRICS]]
SUMMARY_COLUMNS = ["Experiment", "Method", "GP seeds", "Test points", "Total test points",
                   *[name for _, label, _ in RUN_BEST_SCORE_METRICS
                     for name in (label, f"{label} CI low", f"{label} CI high")]]
AUDIT_COLUMNS = ["Method", "GP seed", "run_id", *OWNERS, "point_index",
                 "source_evaluation", "Training points", "Test points",
                 "Training row distance", "Training value", "Source distance",
                 "GP reconstruction", "Export", "Noise model", "Used jitter",
                 "Input role", "score_variance"]


def evaluate_run_best_gps(study_root, experiment_directory, *, expected_runs_per_case=50,
                         allow_partial=True):
    """Score each owned recommendation with its own saved GP and 7000-mesh target.

    A deduplicated physical solve may supply targets to several run owners.
    The reference control is never added as a separate GP observation. Partial
    results contain only owners whose physical solve converged. Each run has
    one score point, so its RMSE equals its absolute error and MAE.
    """
    root = Path(study_root).resolve()
    directory = Path(experiment_directory).resolve()
    # This reader owns source selection, signatures, hashes and convergence.
    validation = physical.analyze_simple_regret(
        directory, expected_runs_per_case=expected_runs_per_case, allow_partial=allow_partial)
    if validation["metadata"]["experiment_type"] != EXPERIMENT_TYPE:
        raise ValueError("Run-best GP scoring requires the candidate-config experiment")
    config = tomllib.loads((directory / "config.toml").read_text(encoding="utf-8"))
    configured_root = Path(config["study_root"])
    configured_root = (configured_root if configured_root.is_absolute()
                       else directory / configured_root).resolve()
    if configured_root != root:
        raise ValueError("Run-best experiment uses another canonical study_root")
    lower = np.asarray(config["lower_bounds"], dtype=float)
    upper = np.asarray(config["upper_bounds"], dtype=float)
    reference = np.asarray(config["reference_parameters"], dtype=float)
    reference_unit = (reference - lower) / (upper - lower)
    runs = validation["runs"].copy()
    if runs.duplicated(OWNERS).any():
        raise ValueError("Duplicate run-best owner mapping")
    if not runs.empty and (
            not runs["source_case"].isin(CASE_METHODS).all()
            or not runs["run_id"].eq(runs["source_case"] + "_" + runs["source_seed"].astype(str)).all()
            or not runs["Method"].eq(runs["source_case"].map(CASE_METHODS)).all()):
        raise ValueError("Run-best source case/seed ownership is inconsistent")
    diagnostics = validation["points"][["point_index", *physical.RESULT_COLUMNS[1:]]]
    runs = runs.merge(diagnostics, on="point_index", how="left", validate="many_to_one")
    predictions, scores, audit = [], [], []
    for row in runs.to_dict("records"):
        case, seed = row["source_case"], int(row["source_seed"])
        export = root / case / "low" / f"{case}_{seed}_gp_export"
        gp = common.load_portable_gp(export)
        common.validate_bobyqa_export_metadata(gp["metadata"], export, case, seed)
        for key, expected in (("parameter_names", PARAMETERS), ("lower_bounds", lower),
                              ("upper_bounds", upper), ("reference_parameters", reference),
                              ("reference_unit_parameters", reference_unit)):
            actual = np.asarray(gp["metadata"][key])
            equal = (np.allclose(actual, expected, atol=1e-12, rtol=0)
                     if key == "reference_unit_parameters" else np.array_equal(actual, expected))
            if not equal:
                raise ValueError(f"{case}_{seed}: GP {key} differs from validated study")
        normalized = (np.asarray([row[name] for name in PARAMETERS], dtype=float) - lower) / (upper - lower)
        evaluation = int(row["source_evaluation"])
        if not 1 <= evaluation <= len(gp["X"]):
            raise ValueError(f"{case}_{seed}: source evaluation is outside saved GP training rows")
        train_distance = float(np.linalg.norm(normalized - gp["X"][evaluation - 1]))
        training_value = float(gp["training"].iloc[evaluation - 1]["value"])
        if train_distance > 1e-12 or not np.isclose(
                training_value, float(row["source_distance"]), rtol=2e-14, atol=1e-15):
            raise ValueError(f"{case}_{seed}: source evaluation does not match its GP training row")
        mean, variance = common.predict_latent_gp(gp, normalized[None, :])
        if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError(f"{case}_{seed}: invalid mean or non-positive latent variance")
        target = float(row["mean_distance"])
        mu, value_variance = float(mean[0]), float(variance[0])
        error = mu - target
        point = {**row, **dict(zip(UNIT_PARAMETERS, normalized)),
                 "experiment": "BO", "gp_seed": seed, "method": CASE_METHODS[case],
                 "target": target, "predictive_mean": mu,
                 "latent_variance": value_variance, "score_variance": value_variance,
                 "error": error, "squared_error": error**2, "absolute_error": abs(error),
                 "nlpd": float(common.gaussian_nlpd(target, mu, value_variance)),
                 "crps": float(common.gaussian_crps(target, mu, value_variance))}
        predictions.append(point)
        scores.append({"Experiment": "BO", "Method": CASE_METHODS[case], "GP seed": seed,
                       **{key: row[key] for key in ("run_id", *OWNERS, "source_run_index",
                                                   "source_evaluation", "point_index")},
                       "Test points": 1,
                       **{label: float(np.sqrt(point[column])) if label == "RMSE" else point[column]
                          for column, label, _ in RUN_BEST_SCORE_METRICS}})
        audit.append({"Method": CASE_METHODS[case], "GP seed": seed,
                      **{key: row[key] for key in ("run_id", *OWNERS, "point_index", "source_evaluation")},
                      "Training points": len(gp["X"]), "Test points": 1,
                      "Training row distance": train_distance,
                      "Training value": training_value, "Source distance": float(row["source_distance"]),
                      "GP reconstruction": gp["reconstruction"], "Export": str(export),
                      "Noise model": gp["noise_model"], "Used jitter": gp["gp_jitter"],
                      "Input role": "observed GP training input; cross-fidelity validation",
                      "score_variance": "latent GP variance; no observation noise added"})
    per_run = pd.DataFrame(scores, columns=SEED_COLUMNS).sort_values(["Method", "GP seed"]).reset_index(drop=True)
    summary = []
    for method in CASE_METHODS.values():
        selected = per_run.loc[per_run["Method"].eq(method)]
        if selected.empty:
            continue
        row = {"Experiment": "BO", "Method": method, "GP seeds": len(selected),
               "Test points": 1, "Total test points": len(selected)}
        for _, label, _ in RUN_BEST_SCORE_METRICS:
            mean, low, high = common.student_t_mean_interval(selected[label].to_numpy(dtype=float))
            row.update({label: float(mean), f"{label} CI low": float(low), f"{label} CI high": float(high)})
        summary.append(row)
    counts = {case: int(per_run["source_case"].eq(case).sum()) for case in CASE_METHODS}
    complete = bool(validation["metadata"]["complete"]) and len(per_run) == 2 * expected_runs_per_case
    metadata = {**validation["metadata"], "ready": bool(len(per_run)),
                "complete": complete, "preliminary": not complete,
                "analysis_state": "complete" if complete else "preliminary",
                "counts_by_case": counts, "completed_runs_per_case": counts,
                "expected_runs": 2 * expected_runs_per_case, "completed_runs": len(per_run),
                "completed_score_points": len(per_run),
                "unique_scored_physical_points": int(runs["point_index"].nunique()),
                "variants_per_run": 1, "owner_key": OWNERS,
                "metric": "RMSE, MAE, NLPD and CRPS at each run's own best observed input",
                "limitation": "Inputs are GP training locations, not held-out points. Case 2 is trained on sampled trajectory distances, whereas the validation target is the distance of the mean trajectory.",
                "evaluation_scope": "observed GP training inputs evaluated at higher fidelity; not held-out inputs",
                "prediction": "saved low-mesh latent GP; no refit or added observation noise",
                "target": "7000-mesh deterministic mean_distance, without threshold filtering",
                "control": "reference control excluded as an additional GP score",
                "comparison": "each GP at its own minimum-low-mesh-mean-distance input; locations differ",
                "aggregation": "one score per BO run, then mean and 95% Student-t CI across BO runs; RMSE equals MAE within each run because there is one score point"}
    point_columns = [*runs.columns, *UNIT_PARAMETERS, "experiment", "gp_seed", "method", *SCORE_COLUMNS]
    result = {"points": pd.DataFrame(predictions, columns=point_columns).sort_values(
                  ["source_case", "source_run_index"]).reset_index(drop=True),
              "seed_scores": per_run, "summary": pd.DataFrame(summary, columns=SUMMARY_COLUMNS),
              "audit": pd.DataFrame(audit, columns=AUDIT_COLUMNS), "metadata": metadata}
    if len(result["points"]) != len(runs) or (not allow_partial and not complete):
        raise ValueError("Run-best scoring did not preserve the one-owner/one-score mapping")
    for key in ("points", "seed_scores", "summary", "audit"):
        result[key].attrs.update(metadata)
    return result


def save_run_best_report(report, directory):
    """Save scores and provenance separately from all immutable solver inputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("points", "seed_scores", "summary", "audit"):
        path = directory / f"gp_run_best_{key}.csv"
        report[key].to_csv(path, index=False)
        paths[key] = path
    metadata = {"metrics": [label for _, label, _ in RUN_BEST_SCORE_METRICS],
                "point_scores": len(report["points"]), "run_scores": len(report["seed_scores"]),
                **report["metadata"]}
    path = directory / "gp_run_best_report.json"
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paths["metadata"] = path
    return paths
