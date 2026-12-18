"""Score each saved low-mesh BO GP only on the neighbors owned by its run.

No GP fitting or forward solve takes place. Unlike a common-test-set comparison,
the methods have different test locations. The statistical unit is a BO run:
compute RMSE and mean point scores within each run, then form Student-t
intervals across runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import surrogate_analysis as common
from ..validation import prepare_test_set as preparation


RUN_LOCAL_SCORE_METRICS = (
    ("squared_error", "RMSE", "distance units"),
    ("absolute_error", "MAE", "distance units"),
    ("nlpd", "NLPD", "nats"),
    ("crps", "CRPS", "distance units"),
)
CASE_METHODS = {"case1": "Case 1", "case2": "Case 2"}
PARAMETERS = common.GP_PARAMETER_COLUMNS
UNIT_PARAMETERS = [f"x_{name}" for name in PARAMETERS]
OWNERS = ["source_case", "source_seed"]


def _canonical_study(study_root, expected_runs):
    common.validate_study_design(study_root)
    return preparation.load_study(study_root, expected_runs=expected_runs)


def _integer_column(frame, column):
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    if (not np.isfinite(values).all() or np.any(values != np.floor(values))
            or np.any(values < 0) or np.any(values > np.iinfo(np.int64).max)):
        raise ValueError(f"Invalid nonnegative integer column: {column}")
    frame[column] = values.astype(np.int64)


def _validate_points(test_frame, study, variants_per_run, *, allow_partial=False):
    frame = test_frame.copy()
    # The original attributes are checked by evaluate_run_local_gps. DataFrame
    # concatenation compares attrs with ==, which fails for NumPy-valued attrs.
    frame.attrs = {}
    required = {
        "point_index", "anchor_index", "variant_index", "run_id", "source_case",
        "source_seed", "source_run_index", "source_evaluation", "source_bo_iteration",
        "source_file", "source_mean_distance", "source_distance",
        "normalized_distance", "normalized_radius", "mean_distance",
        *PARAMETERS, *UNIT_PARAMETERS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Run-local test set is missing columns: {sorted(missing)}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Run-local test points must be nonempty and complete")
    for column in ("point_index", "anchor_index", "variant_index", "source_seed",
                   "source_run_index", "source_evaluation", "source_bo_iteration"):
        _integer_column(frame, column)
    if frame["point_index"].duplicated().any():
        raise ValueError("Duplicate point_index in run-local test set")
    if frame.duplicated([*OWNERS, "variant_index"]).any():
        raise ValueError("Duplicate variant for a run owner")
    if "dataset_id" in frame and frame["dataset_id"].nunique(dropna=False) != 1:
        raise ValueError("Run-local test points mix dataset IDs")
    expected = {(row["case"], int(row["seed"])) for row in study["provenance"]}
    actual = set(map(tuple, frame[OWNERS].itertuples(index=False, name=None)))
    if not actual.issubset(expected) or (not allow_partial and actual != expected):
        raise ValueError("Run-local owner set differs from canonical case/seed runs")
    if (not frame["point_index"].between(1, len(expected) * variants_per_run).all()
            or not frame["anchor_index"].between(1, len(expected)).all()):
        raise ValueError("Run-local point or anchor index outside the canonical test set")
    if not frame["run_id"].eq(frame["source_case"] + "_" + frame["source_seed"].astype(str)).all():
        raise ValueError("run_id disagrees with source_case/source_seed owner")
    if frame.groupby("anchor_index")["run_id"].nunique().gt(1).any():
        raise ValueError("An anchor_index belongs to multiple run owners")
    if not np.isfinite(frame[[*PARAMETERS, *UNIT_PARAMETERS, "mean_distance"]].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite test coordinates or high-mesh target")
    if frame["mean_distance"].lt(0).any():
        raise ValueError("Negative high-mesh mean_distance")
    for owner, group in frame.groupby(OWNERS, sort=False):
        if (len(group) != variants_per_run
                or set(group["variant_index"]) != set(range(1, variants_per_run + 1))):
            raise ValueError(f"Owner {owner} must have exactly {variants_per_run} distinct variants")
        if group["anchor_index"].nunique() != 1:
            raise ValueError(f"Owner {owner} has multiple anchor indices")
    return frame


def _validate_owner_points(group, source_rows, provenance, study):
    """Check ownership against the actual minimum-mean-distance source row."""
    best = min(source_rows, key=lambda row: (float(row["mean_distance"]), int(row["evaluation"])))
    case, seed = provenance["case"], int(provenance["seed"])
    expected_strings = {"source_file": provenance["csv_file"]}
    expected_numbers = {
        "source_run_index": int(provenance["run_index"]),
        "source_evaluation": int(best["evaluation"]),
        "source_bo_iteration": int(best["bo_iteration"]),
        "source_mean_distance": float(best["mean_distance"]),
        "source_distance": float(best["distance"]),
    }
    for column, expected in expected_strings.items():
        if not group[column].astype(str).eq(expected).all():
            raise ValueError(f"{case}_{seed}: {column} disagrees with owner provenance")
    for column, expected in expected_numbers.items():
        if not np.equal(group[column].to_numpy(dtype=float), expected).all():
            raise ValueError(f"{case}_{seed}: {column} does not match its best source evaluation")
    lower, upper = study["lower"], study["upper"]
    normalized = (group[PARAMETERS].to_numpy(dtype=float) - lower) / (upper - lower)
    if ((normalized < 0) | (normalized > 1)).any():
        raise ValueError(f"{case}_{seed}: test point outside GP domain")
    if not np.allclose(normalized, group[UNIT_PARAMETERS].to_numpy(dtype=float), atol=1e-12, rtol=0):
        raise ValueError(f"{case}_{seed}: normalized coordinates disagree with physical parameters")
    center = (np.asarray([float(best[name]) for name in PARAMETERS]) - lower) / (upper - lower)
    distances = np.linalg.norm(normalized - center, axis=1)
    radii = group["normalized_radius"].to_numpy(dtype=float)
    recorded = group["normalized_distance"].to_numpy(dtype=float)
    if (not np.isfinite([radii, recorded]).all() or np.any(radii <= 0)
            or np.any(radii > .01 + 1e-14) or not np.all(radii == radii[0])
            or not np.allclose(distances, recorded, atol=1e-12, rtol=0)
            or np.any(distances <= 1e-12) or np.any(distances > radii + 1e-12)):
        raise ValueError(f"{case}_{seed}: invalid normalized neighborhood of its own best point")
    return normalized


def evaluate_run_local_gps(study_root, test_frame, *, expected_runs_per_case=50,
                          variants_per_run=3, allow_partial=False):
    """Return point scores, per-run metrics, across-run summary and provenance audit.

    All input point columns are retained. ``mean_distance`` is the deterministic
    high-mesh target, including values >= 0.05. Scoring uses latent GP variance:
    training noise is used during reconstruction, with no test noise added.
    With ``allow_partial=True``, a nonempty subset of complete run neighborhoods
    can be scored while other forward solves are pending. A run is never scored
    using fewer than ``variants_per_run`` points. Such results are explicitly
    marked preliminary until the full test set is complete.
    """
    if (not isinstance(expected_runs_per_case, int) or isinstance(expected_runs_per_case, bool)
            or not 1 <= expected_runs_per_case <= 50):
        raise ValueError("expected_runs_per_case must be an integer between 1 and 50")
    if (not isinstance(variants_per_run, int) or isinstance(variants_per_run, bool)
            or variants_per_run < 1):
        raise ValueError("variants_per_run must be a positive integer")
    if not isinstance(allow_partial, bool):
        raise ValueError("allow_partial must be a boolean")
    root = Path(study_root).resolve()
    study = _canonical_study(root, expected_runs_per_case)
    frame = _validate_points(test_frame, study, variants_per_run, allow_partial=allow_partial)
    for attribute, expected in (("parameter_names", PARAMETERS),
                                ("lower_bounds", study["lower"]),
                                ("upper_bounds", study["upper"]),
                                ("reference_parameters", study["reference_parameters"])):
        if attribute in test_frame.attrs and not np.array_equal(np.asarray(test_frame.attrs[attribute]), np.asarray(expected)):
            raise ValueError(f"Test-set {attribute} differs from GP study")
    sources = {}
    for row in study["sources"]:
        sources.setdefault((row["source_case"], int(row["seed"])), []).append(row)
    predictions, run_scores, audit = [], [], []
    for provenance in study["provenance"]:
        case, seed = provenance["case"], int(provenance["seed"])
        method = CASE_METHODS[case]
        group = frame.loc[frame["source_case"].eq(case) & frame["source_seed"].eq(seed)].sort_values("variant_index").copy()
        if group.empty:
            continue
        normalized = _validate_owner_points(group, sources[case, seed], provenance, study)
        directory = root / case / "low" / f"{case}_{seed}_gp_export"
        gp = common.load_portable_gp(directory)
        common.validate_bobyqa_export_metadata(gp["metadata"], directory, case, seed)
        for key, expected in (("parameter_names", PARAMETERS), ("lower_bounds", study["lower"]),
                              ("upper_bounds", study["upper"]),
                              ("reference_parameters", study["reference_parameters"])):
            if not np.array_equal(np.asarray(gp["metadata"][key]), np.asarray(expected)):
                raise ValueError(f"{case}_{seed}: GP {key} differs from canonical study")
        reference_unit = (study["reference_parameters"] - study["lower"]) / (study["upper"] - study["lower"])
        if not np.allclose(gp["metadata"]["reference_unit_parameters"], reference_unit, atol=1e-12, rtol=0):
            raise ValueError(f"{case}_{seed}: invalid normalized GP reference")
        nearest = np.linalg.norm(normalized[:, None, :] - gp["X"][None, :, :], axis=2).min(axis=1)
        if np.any(nearest <= 1e-12):
            raise ValueError(f"{case}_{seed}: held-out point overlaps its GP training set")
        mean, variance = common.predict_latent_gp(gp, normalized)
        target = group["mean_distance"].to_numpy(dtype=float)
        if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError(f"{case}_{seed}: non-finite predictions or non-positive latent variance")
        group["experiment"] = "BO"
        group["gp_seed"] = seed
        group["method"] = method
        group["target"] = target
        group["predictive_mean"] = mean
        group["latent_variance"] = variance
        group["score_variance"] = variance
        group["error"] = mean - target
        group["absolute_error"] = np.abs(mean - target)
        group["squared_error"] = np.square(mean - target)
        group["nlpd"] = common.gaussian_nlpd(target, mean, variance)
        group["crps"] = common.gaussian_crps(target, mean, variance)
        predictions.append(group)
        run_scores.append({
            "Experiment": "BO", "Method": method, "GP seed": seed,
            "run_id": f"{case}_{seed}", "source_case": case, "source_seed": seed,
            "source_run_index": int(provenance["run_index"]),
            "anchor_index": int(group["anchor_index"].iloc[0]),
            "source_evaluation": int(group["source_evaluation"].iloc[0]),
            "Test points": len(group),
            **{label: float(np.sqrt(group[column].mean()) if label == "RMSE" else group[column].mean())
               for column, label, _ in RUN_LOCAL_SCORE_METRICS},
        })
        audit.append({
            "Experiment": "BO", "Method": method, "GP seed": seed,
            "run_id": f"{case}_{seed}", "source_case": case, "source_seed": seed,
            "Training points": len(gp["X"]), "Test points": len(group),
            "point_indices": ",".join(group["point_index"].astype(str)),
            "Minimum train/test distance": float(nearest.min()), "Overlap count": 0,
            "GP reconstruction": gp["reconstruction"], "Export": str(directory),
            "Noise model": gp["noise_model"], "Used jitter": gp["gp_jitter"],
            "score_variance": "latent GP variance; no observation noise added",
            "source_file": provenance["csv_file"],
            **{key: value for key, value in provenance.items() if key.endswith("_sha256")},
        })
    per_run = pd.DataFrame(run_scores).sort_values(["Method", "GP seed"]).reset_index(drop=True)
    summary = []
    for method in CASE_METHODS.values():
        selected = per_run.loc[per_run["Method"].eq(method)]
        if selected.empty:
            continue
        row = {"Experiment": "BO", "Method": method, "GP seeds": len(selected),
               "Test points": variants_per_run, "Total test points": int(selected["Test points"].sum())}
        for _, label, _ in RUN_LOCAL_SCORE_METRICS:
            mean, low, high = common.student_t_mean_interval(selected[label].to_numpy())
            row.update({label: float(mean), f"{label} CI low": float(low), f"{label} CI high": float(high)})
        summary.append(row)
    completed_by_case = {case: int(per_run["source_case"].eq(case).sum()) for case in CASE_METHODS}
    all_runs_present = len(per_run) == 2 * expected_runs_per_case
    complete = all_runs_present and bool(test_frame.attrs.get("complete", True))
    metadata = {
        "analysis_state": "complete" if complete else "preliminary",
        "complete": complete, "preliminary": not complete,
        "expected_runs_per_case": {case: expected_runs_per_case for case in CASE_METHODS},
        "completed_runs_per_case": completed_by_case,
        "expected_runs": 2 * expected_runs_per_case, "completed_runs": len(per_run),
        "expected_points": 2 * expected_runs_per_case * variants_per_run,
        "completed_points": len(frame), "variants_per_run": variants_per_run,
        "cohort": "complete owned neighborhoods only; pending runs omitted",
    }
    result = {"points": pd.concat(predictions, ignore_index=True).sort_values("point_index").reset_index(drop=True),
              "seed_scores": per_run, "summary": pd.DataFrame(summary), "audit": pd.DataFrame(audit),
              "metadata": metadata}
    if (len(result["points"]) != len(frame)
            or len(per_run) != len(frame) // variants_per_run
            or len(per_run) > 2 * expected_runs_per_case
            or (not allow_partial and not all_runs_present)):
        raise ValueError("Run-local scoring did not preserve the one-owner/one-score mapping")
    for key in ("points", "seed_scores", "summary", "audit"):
        result[key].attrs.update(metadata)
    return result


def save_run_local_report(report, directory):
    """Export only the four requested metrics and their auditable run mapping."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("points", "seed_scores", "summary", "audit"):
        path = directory / f"gp_run_local_{key}.csv"
        report[key].to_csv(path, index=False)
        paths[key] = path
    metadata = {
        "metrics": [label for _, label, _ in RUN_LOCAL_SCORE_METRICS],
        "point_scores": len(report["points"]), "run_scores": len(report["seed_scores"]),
        "owner_key": OWNERS, "prediction": "saved low-mesh latent GP; no refit or added observation noise",
        "target": "7000-mesh deterministic mean_distance, without threshold filtering",
        "aggregation": "RMSE is the root mean squared error within each BO run; other metrics are mean point scores; then mean and 95% Student-t CI of the per-run metrics across BO runs",
        "comparison": "each method is evaluated near its own run best; test locations differ, no paired common-point comparison",
        **report.get("metadata", {}),
    }
    path = directory / "gp_run_local_report.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    paths["metadata"] = path
    return paths
