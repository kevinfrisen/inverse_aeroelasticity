"""Describe where each saved BO run observed relative to its own best point.

The best observation minimizes the source CSV's deterministic ``mean_distance``.
Distances are Euclidean after scaling all four physical parameters by the fixed
study bounds. All 125 GP observations count, including the best observation and
any repeated coordinates. This analysis needs no high-mesh solutions or GP fits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import surrogate_analysis as common
from . import local_prediction_metrics as run_local


PARAMETERS = common.GP_PARAMETER_COLUMNS
UNIT_PARAMETERS = [f"x_{name}" for name in PARAMETERS]
CASE_METHODS = run_local.CASE_METHODS
DOMAIN_DIAMETER = float(np.sqrt(len(PARAMETERS)))


def _radius_grid(radii):
    """Return explicit, ordered radii without hiding the domain's maximum."""
    if radii is None:
        return np.linspace(0., DOMAIN_DIAMETER, 401)
    values = np.asarray(radii, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > DOMAIN_DIAMETER)
            or np.any(np.diff(values) <= 0)):
        raise ValueError("radii must be strictly increasing finite values within [0, 2]")
    return values


def analyze_observations_to_best(study_root, *, expected_runs_per_case=50, radii=None,
                                 cumulative=False):
    """Return observation distances and run-averaged distribution curves.

    By default, each run's curve is ``mean(distance_to_best > r)`` at radius
    ``r``. With ``cumulative=True``, it is the inclusive ECDF,
    ``mean(distance_to_best <= r)``. Curves are evaluated at the supplied radii
    or, by default, 401 equally spaced radii over [0, 2]; the default grid does
    not locate every empirical jump. Summary intervals are pointwise 95%
    Student-t intervals across runs, with each run weighted equally. They are
    not intervals treating GP observations as independent replications.
    Interval endpoints are exported without clipping; a plot may clip their
    display to [0, 1].
    """
    if (not isinstance(expected_runs_per_case, int)
            or isinstance(expected_runs_per_case, bool)
            or not 1 <= expected_runs_per_case <= 50):
        raise ValueError("expected_runs_per_case must be an integer between 1 and 50")
    radius_grid = _radius_grid(radii)
    root = Path(study_root).resolve()
    study = run_local._canonical_study(root, expected_runs_per_case)
    return _distance_report(study, root, radius_grid, cumulative, default_grid=radii is None)


def _distance_report(study, root, radius_grid, cumulative, *, default_grid):
    """Measure distances to the minimum mean-distance observation in each run."""
    sources = {}
    for row in study["sources"]:
        sources.setdefault((row["source_case"], int(row["seed"])), []).append(row)
    point_frames, run_rows, curve_frames = [], [], []
    scale = study["upper"] - study["lower"]
    for provenance in study["provenance"]:
        case, seed = provenance["case"], int(provenance["seed"])
        rows = sorted(sources[case, seed], key=lambda row: int(row["evaluation"]))
        best = min(rows, key=lambda row: (float(row["mean_distance"]), int(row["evaluation"])))
        objectives = {key: [float(row[key]) for row in rows] for key in ("mean_distance", "distance")}
        physical = np.asarray([[float(row[name]) for name in PARAMETERS] for row in rows])
        unit = (physical - study["lower"]) / scale
        best_physical = np.asarray([float(best[name]) for name in PARAMETERS])
        best_unit = (best_physical - study["lower"]) / scale
        distances = np.linalg.norm(unit - best_unit, axis=1)
        identity = {
            "Method": CASE_METHODS[case], "GP seed": seed,
            "source_case": case, "source_seed": seed,
            "source_run_index": int(provenance["run_index"]),
            "run_id": f"{case}_{seed}", "source_file": provenance["csv_file"],
            "best_evaluation": int(best["evaluation"]),
            "best_bo_iteration": int(best["bo_iteration"]),
            "best_mean_distance": float(best["mean_distance"]),
            "best_distance": float(best["distance"]),
        }
        frame = pd.DataFrame({
            **identity,
            "evaluation": [int(row["evaluation"]) for row in rows],
            "phase": [row["phase"] for row in rows],
            "bo_iteration": [int(row["bo_iteration"]) for row in rows],
            **objectives,
            **dict(zip(PARAMETERS, physical.T)),
            **dict(zip(UNIT_PARAMETERS, unit.T)),
            **{f"best_{name}": value for name, value in zip(PARAMETERS, best_physical)},
            **{f"best_x_{name}": value for name, value in zip(PARAMETERS, best_unit)},
            "distance_to_best": distances,
        })
        frame["is_best_evaluation"] = frame["evaluation"].eq(identity["best_evaluation"])
        nearest = frame.loc[~frame["is_best_evaluation"]].sort_values(
            ["distance_to_best", "evaluation"], kind="stable").iloc[0]
        point_frames.append(frame)
        fraction = (distances[:, None] > radius_grid[None, :]).mean(axis=0)
        curve_frames.append(pd.DataFrame({
            **identity, "Observations": len(rows), "Radius": radius_grid,
            "Fraction farther": fraction,
        }))
        run_rows.append({
            **identity, "Observations": len(rows),
            "Initial observations": sum(row["phase"] == "initial" for row in rows),
            "BO observations": sum(row["phase"] == "bo" for row in rows),
            "Zero-distance observations": int(np.count_nonzero(distances == 0)),
            "Mean distance to best": float(distances.mean()),
            "Median distance to best": float(np.median(distances)),
            "Maximum distance to best": float(distances.max()),
            "Nearest other evaluation": int(nearest["evaluation"]),
            "Nearest other distance to best": float(nearest["distance_to_best"]),
            **{key: value for key, value in provenance.items() if key.endswith("_sha256")},
        })
    seed_curves = pd.concat(curve_frames, ignore_index=True)
    summaries = []
    for method in CASE_METHODS.values():
        selected = seed_curves.loc[seed_curves["Method"].eq(method)]
        matrix = selected.pivot(index="GP seed", columns="Radius", values="Fraction farther")
        means, low, high = common.student_t_mean_interval(matrix.to_numpy(), axis=0)
        summaries.append(pd.DataFrame({
            "Method": method, "Radius": matrix.columns.to_numpy(dtype=float),
            "Mean fraction farther": means, "95% CI low": low, "95% CI high": high,
            "GP seeds": len(matrix), "Observations per run": 125,
        }))
    summary = pd.concat(summaries, ignore_index=True)
    if cumulative:
        seed_curves = seed_curves.rename(columns={"Fraction farther": "Fraction within"})
        seed_curves["Fraction within"] = 1 - seed_curves["Fraction within"]
        summary = summary.rename(columns={"Mean fraction farther": "Mean fraction within"})
        summary["Mean fraction within"] = 1 - summary["Mean fraction within"]
        low = summary["95% CI low"].copy()
        summary["95% CI low"] = 1 - summary["95% CI high"]
        summary["95% CI high"] = 1 - low
    distances_frame = pd.concat(point_frames, ignore_index=True)
    nearest_by_method = {}
    for method in CASE_METHODS.values():
        minima = [row["Nearest other distance to best"] for row in run_rows if row["Method"] == method]
        nearest_by_method[method] = {"mean_normalized_distance": float(np.mean(minima)), "runs": len(minima)}
    metadata = {
        "study_root": str(root), "parameter_names": PARAMETERS,
        "lower_bounds": study["lower"].tolist(), "upper_bounds": study["upper"].tolist(),
        "normalization": "x_j = (parameter_j - lower_j) / (upper_j - lower_j)",
        "distance": "Euclidean distance in the fixed normalized [0,1]^4 parameter domain",
        "domain_diameter": DOMAIN_DIAMETER,
        "center": "Own run's source observation minimizing mean_distance; earliest evaluation breaks ties",
        "observations": "All 125 saved GP observations per run: 25 initial plus 100 BO; no deduplication; best included",
        "nearest_other_definition": "Within each run, minimum distance to its own best, excluding only the best evaluation identity; repeated coordinates remain eligible. Means weight BO runs equally.",
        "nearest_other_by_method": nearest_by_method,
        "curve": ("Within each run: fraction of observations with distance_to_best less than or equal to Radius"
                  if cumulative else
                  "Within each run: fraction of observations with distance_to_best strictly greater than Radius"),
        "distribution_mode": "ecdf" if cumulative else "survival",
        "aggregation": "Equal-weight mean and pointwise 95% Student-t CI across independent BO runs",
        "interval_display": "Raw endpoints exported; clip to [0,1] for display if needed",
        "high_mesh_dependency": False,
        "runs_per_case": {case: study["runs_per_case"] for case in CASE_METHODS},
        "total_runs": len(run_rows), "total_observations": len(distances_frame),
        "radii": radius_grid.tolist(),
        "radius_grid": ("401 equally spaced radii over [0, 2]; evaluated distribution values, not every empirical jump"
                        if default_grid else "User-supplied radii; evaluated distribution values"),
        "maximum_observed_distance": float(distances_frame["distance_to_best"].max()),
    }
    return {
        "distances": distances_frame, "seed_curves": seed_curves,
        "summary": summary,
        "run_summary": pd.DataFrame(run_rows), "metadata": metadata,
    }


def save_observations_to_best(report, directory):
    """Export point provenance, per-run curves, interval summary and definitions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("distances", "seed_curves", "summary", "run_summary"):
        path = directory / f"gp_observations_to_best_{key}.csv"
        report[key].to_csv(path, index=False)
        paths[key] = path
    metadata_path = directory / "gp_observations_to_best_report.json"
    metadata_path.write_text(json.dumps(report["metadata"], indent=2) + "\n", encoding="utf-8")
    paths["metadata"] = metadata_path
    return paths
