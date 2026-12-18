"""Measure spatial exploration of the saved low-mesh BO trajectories.

OTSD follows the closed-tour, chronological insertion heuristic in Algorithm 1
of Papenmeier et al. (2025), not an exact TSP solver. The paper's normalization
uses the full observation count, including the 25 initial Sobol observations.
Nearest-previous distances use only observations available before each query.
No posterior fitting, predictions, or high-mesh calculations are needed.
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
INITIAL_OBSERVATIONS = 25
BO_ITERATIONS = 100
SOURCE_URL = "https://proceedings.mlr.press/v286/papenmeier25a.html"
ALGORITHM_URL = "https://arxiv.org/html/2502.08208v1#S3.SS2"


def _coordinates(points):
    values = np.asarray(points, dtype=float)
    if (values.ndim != 2 or not len(values) or not values.shape[1]
            or not np.isfinite(values).all()):
        raise ValueError("points must be a nonempty finite matrix of coordinates")
    return values


def chronological_otsd(points):
    """Return closed-tour insertion lengths for every chronological prefix.

    The next observation is inserted into the current tour's edge with the
    smallest increase in length. The closing last-to-first edge is included.
    Earlier prefixes never depend on later observations; ties use the first
    edge in current tour order, as in the authors' reference implementation.
    Repeated coordinates remain observations and have zero insertion cost.
    """
    values = _coordinates(points)
    distances = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
    lengths = np.zeros(len(values))
    tour = [0]
    for next_index in range(1, len(values)):
        left = np.asarray(tour, dtype=int)
        right = np.roll(left, -1)
        increases = (distances[left, next_index] + distances[next_index, right]
                     - distances[left, right])
        best = int(np.argmin(increases))
        tour.insert(best + 1, next_index)
        # Direct summation avoids accumulation error for long duplicate runs.
        indices = np.asarray(tour, dtype=int)
        lengths[next_index] = distances[indices, np.roll(indices, -1)].sum()
    return lengths


def otsd_normalizer(dimension, observations):
    """Paper Eq. (2): Psi(d,n)=2 sqrt(5d) (3n/2)^(1-1/d), for d>=3.

    The theoretical upper bound is for the optimal TSP tour. Dividing the
    insertion heuristic by it does not guarantee a value below one.
    """
    if (not isinstance(dimension, int) or isinstance(dimension, bool)
            or dimension < 3):
        raise ValueError("dimension must be an integer at least 3")
    counts = np.asarray(observations, dtype=float)
    if (not np.isfinite(counts).all() or np.any(counts < 1)
            or np.any(counts != np.floor(counts))):
        raise ValueError("observations must contain positive integer counts")
    return 2 * np.sqrt(5 * dimension) * (1.5 * counts) ** (1 - 1 / dimension)


def nearest_previous_distances(points):
    """Return distance and zero-based nearest index for every point after first.

    Entry k describes point k+1 and compares exclusively with points 0..k.
    Equal distances are resolved in favor of the earliest previous observation.
    """
    values = _coordinates(points)
    distances = np.empty(len(values) - 1)
    nearest = np.empty(len(values) - 1, dtype=int)
    for index in range(1, len(values)):
        previous = np.linalg.norm(values[:index] - values[index], axis=1)
        nearest[index - 1] = int(np.argmin(previous))
        distances[index - 1] = previous[nearest[index - 1]]
    return distances, nearest


def _radii(radii):
    values = np.asarray(radii, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > np.sqrt(len(PARAMETERS)))
            or np.any(np.diff(values) <= 0)):
        raise ValueError("radii must be strictly increasing finite values in [0, 2]")
    return values


def _summary(curves, *, group_columns, value_column, mean_column):
    rows = []
    for keys, group in curves.groupby(["Method", *group_columns], sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        values = group[value_column].to_numpy(dtype=float)
        mean, low, high = common.student_t_mean_interval(values)
        rows.append({**dict(zip(["Method", *group_columns], keys)),
                     mean_column: float(mean), "95% CI low": float(low),
                     "95% CI high": float(high), "GP seeds": len(values)})
    return pd.DataFrame(rows)


def analyze_bo_exploration(study_root, *, expected_runs_per_case=50, radii=(.05, .1)):
    """Return causal per-run OTSD and cumulative fractions of nearby BO queries.

    OTSD at BO iteration zero uses the 25 initial points; at iteration t it
    uses the first 25+t observations. The local curve averages the indicators
    d_j<=r for adaptive queries j=1..t. Each d_j compares that new query with
    all 25 initial points plus earlier adaptive queries, excluding itself and
    future queries. Means and pointwise 95% Student-t intervals use BO runs as
    independent replicates, weighted equally, rather than individual queries.
    """
    if (not isinstance(expected_runs_per_case, int)
            or isinstance(expected_runs_per_case, bool)
            or not 1 <= expected_runs_per_case <= 50):
        raise ValueError("expected_runs_per_case must be an integer between 1 and 50")
    radii = _radii(radii)
    root = Path(study_root).resolve()
    # Validates physical coordinates against all 125 saved training inputs and
    # enforces evaluation chronology, source identity and the fixed study bounds.
    study = run_local._canonical_study(root, expected_runs_per_case)
    return _exploration_report(study, root, radii)


def _exploration_report(study, root, radii):
    """Compute exploration statistics from validated BO trajectories."""
    grouped_sources = {}
    for row in study["sources"]:
        grouped_sources.setdefault((row["source_case"], int(row["seed"])), []).append(row)
    point_frames, otsd_frames, local_frames, run_rows = [], [], [], []
    iterations = np.arange(BO_ITERATIONS + 1)
    counts = INITIAL_OBSERVATIONS + iterations
    normalizers = otsd_normalizer(len(PARAMETERS), counts)
    adaptive_iterations = np.arange(1, BO_ITERATIONS + 1)
    for provenance in study["provenance"]:
        case, seed = provenance["case"], int(provenance["seed"])
        rows = sorted(grouped_sources[case, seed], key=lambda row: int(row["evaluation"]))
        physical = np.asarray([[float(row[name]) for name in PARAMETERS] for row in rows])
        unit = (physical - study["lower"]) / (study["upper"] - study["lower"])
        identity = {
            "Method": CASE_METHODS[case], "GP seed": seed,
            "source_case": case, "source_seed": seed,
            "source_run_index": int(provenance["run_index"]),
            "run_id": f"{case}_{seed}", "source_file": provenance["csv_file"],
        }
        lengths = chronological_otsd(unit)[INITIAL_OBSERVATIONS - 1:]
        normalized = lengths / normalizers
        otsd_frames.append(pd.DataFrame({
            **identity, "BO iteration": iterations, "Observations": counts,
            "OTSD": lengths, "OTSD normalization": normalizers,
            "Normalized OTSD": normalized,
        }))
        previous_distances, previous_indices = nearest_previous_distances(unit)
        # Entry 24 describes evaluation 26: the first adaptive observation.
        previous_distances = previous_distances[INITIAL_OBSERVATIONS - 1:]
        previous_indices = previous_indices[INITIAL_OBSERVATIONS - 1:]
        adaptive = rows[INITIAL_OBSERVATIONS:]
        previous_rows = [rows[index] for index in previous_indices]
        objectives = {
            key: [float(row[key]) for row in adaptive] for key in ("mean_distance", "distance")
        }
        point_frames.append(pd.DataFrame({
            **identity, "evaluation": [int(row["evaluation"]) for row in adaptive],
            "phase": "bo", "bo_iteration": adaptive_iterations,
            **dict(zip(PARAMETERS, physical[INITIAL_OBSERVATIONS:].T)),
            **dict(zip(UNIT_PARAMETERS, unit[INITIAL_OBSERVATIONS:].T)),
            **objectives,
            "distance_to_previous": previous_distances,
            "nearest_previous_evaluation": [int(row["evaluation"]) for row in previous_rows],
            "nearest_previous_phase": [row["phase"] for row in previous_rows],
            "nearest_previous_bo_iteration": [int(row["bo_iteration"]) for row in previous_rows],
        }))
        fractions = {}
        for radius in radii:
            nearby = previous_distances <= radius
            cumulative_count = np.cumsum(nearby)
            cumulative_fraction = cumulative_count / adaptive_iterations
            local_frames.append(pd.DataFrame({
                **identity, "BO iteration": adaptive_iterations, "Radius": radius,
                "Distance to previous": previous_distances, "Within radius": nearby,
                "Cumulative nearby count": cumulative_count,
                "Cumulative fraction nearby": cumulative_fraction,
            }))
            fractions[f"Fraction distance <= {radius:g}"] = float(cumulative_fraction[-1])
        run_rows.append({
            **identity, "Observations": len(rows),
            "Initial observations": INITIAL_OBSERVATIONS, "BO observations": BO_ITERATIONS,
            "OTSD": float(lengths[-1]), "Normalized OTSD": float(normalized[-1]),
            "Mean distance to previous": float(previous_distances.mean()),
            "Median distance to previous": float(np.median(previous_distances)),
            "Repeated-coordinate BO observations": int(np.count_nonzero(previous_distances == 0)),
            **fractions,
            **{key: value for key, value in provenance.items() if key.endswith("_sha256")},
        })
    otsd_curves = pd.concat(otsd_frames, ignore_index=True)
    local_curves = pd.concat(local_frames, ignore_index=True)
    points = pd.concat(point_frames, ignore_index=True)
    otsd_summary = _summary(
        otsd_curves, group_columns=["BO iteration", "Observations"],
        value_column="Normalized OTSD", mean_column="Mean normalized OTSD")
    local_summary = _summary(
        local_curves, group_columns=["BO iteration", "Radius"],
        value_column="Cumulative fraction nearby", mean_column="Mean cumulative fraction nearby")
    metadata = {
        "study_root": str(root), "parameter_names": PARAMETERS,
        "lower_bounds": study["lower"].tolist(), "upper_bounds": study["upper"].tolist(),
        "normalization": "x_j = (parameter_j - lower_j) / (upper_j - lower_j)",
        "distance": "Euclidean distance in the fixed normalized [0,1]^4 parameter domain",
        "source": "Papenmeier et al. (2025), Exploring Exploration in Bayesian Optimization",
        "source_url": SOURCE_URL, "algorithm_url": ALGORITHM_URL,
        "otsd_algorithm": "Algorithm 1 chronological cheapest-edge insertion into a CLOSED tour; float64; earliest edge breaks ties; heuristic, not exact TSP",
        "otsd_normalization": "Eq. (2): OTSD_norm = OTSD / Psi(d,n); Psi(d,n) = 2*sqrt(5*d)*(3*n/2)**(1-1/d); d=4; n=25+BO iteration",
        "otsd_bound": "Psi bounds the optimal TSP; the insertion heuristic is not guaranteed to yield OTSD_norm <= 1",
        "otsd_observations": "All 25 initial plus earlier/current BO observations; BO iteration 0 contains initial 25; duplicate coordinates retained",
        "local_distance": "d_t = min_{i < 25+t} ||x_(25+t) - x_i||_2, one-based source evaluations; no self or future points",
        "local_curve": "At adaptive iteration t: (1/t)*sum_{j=1..t} 1[d_j <= Radius]; inclusive threshold; initial observations in history but excluded from numerator/denominator",
        "interpretation": "Lower normalized OTSD and higher nearby fractions indicate spatially concentrated sampling; neither alone establishes exploitation of good objective values",
        "aggregation": "Equal-weight mean and pointwise 95% Student-t CI across independent BO runs, not individual observations",
        "interval_display": "Raw endpoints exported; local fraction intervals may be clipped to [0,1] for display",
        "high_mesh_dependency": False, "gp_fitting": False,
        "runs_per_case": {case: study["runs_per_case"] for case in CASE_METHODS},
        "total_runs": len(run_rows), "total_observations": len(run_rows) * 125,
        "total_adaptive_observations": len(points), "radii": radii.tolist(),
        "initial_observations_per_run": INITIAL_OBSERVATIONS,
        "adaptive_observations_per_run": BO_ITERATIONS,
    }
    return {
        "points": points, "otsd_curves": otsd_curves, "otsd_summary": otsd_summary,
        "local_curves": local_curves, "local_summary": local_summary,
        "run_summary": pd.DataFrame(run_rows), "metadata": metadata,
    }


def save_bo_exploration(report, directory):
    """Save six audit/plot tables and the source, formulas and cohort metadata."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("points", "otsd_curves", "otsd_summary", "local_curves", "local_summary", "run_summary"):
        path = directory / f"gp_bo_exploration_{key}.csv"
        report[key].to_csv(path, index=False)
        paths[key] = path
    path = directory / "gp_bo_exploration_report.json"
    path.write_text(json.dumps(report["metadata"], indent=2) + "\n", encoding="utf-8")
    paths["metadata"] = path
    return paths
