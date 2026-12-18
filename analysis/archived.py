"""Read archived results independently of the current experiment directories.

The archive contains aggregate GP scores and the evaluated BO recommendations.
It does not include fitted GPs, individual test-point predictions or solver checkpoints.
"""

import numpy as np
import pandas as pd

from .bo.local_prediction_metrics import RUN_LOCAL_SCORE_METRICS
from .bo.surrogate_analysis import METHOD_DISPLAY_NAMES, METHODS, student_t_mean_interval
from .paths import ARCHIVE_DATA, study
from .validation.simple_regret import CASE_METHODS, SELECTION_RULE, summarize_regret_runs


# The archived study used master seed 2026 and 50 runs per method.
_SEEDS = study.experiment_seeds(2026, 50)


def _read_runs(filename, seed_column):
    runs = pd.read_csv(ARCHIVE_DATA / filename, float_precision="round_trip")
    expected = pd.MultiIndex.from_product([METHODS, _SEEDS])
    actual = pd.MultiIndex.from_frame(runs[["Method", seed_column]])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"{filename} must contain exactly one run per method for each of the 50 seeds.")
    return runs


def _check_summary(filename, computed):
    expected = pd.read_csv(ARCHIVE_DATA / filename, float_precision="round_trip")
    try:
        pd.testing.assert_frame_equal(
            computed, expected, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-14,
        )
    except AssertionError as error:
        raise ValueError(f"Per-run statistics disagree with {filename}.") from error


def load_gp_scores():
    """Recompute 95% Student-t intervals across runs, each scored at three local points."""
    scores = _read_runs("gp_neighbor_metrics_by_run.csv", "GP seed")
    if not scores["Test points"].eq(3).all():
        raise ValueError("The archived GP analysis uses three local test points per run.")
    rows = []
    for method in METHODS:
        selected = scores.loc[scores["Method"].eq(method)]
        row = {"Method": method, "Display method": METHOD_DISPLAY_NAMES[method],
               "GP seeds": len(selected), "Test points per run": 3}
        for _, metric, _ in RUN_LOCAL_SCORE_METRICS:
            mean, low, high = student_t_mean_interval(selected[metric])
            row.update({metric: mean, f"{metric} CI low": low, f"{metric} CI high": high})
        rows.append(row)
    summary = pd.DataFrame(rows)
    _check_summary("gp_neighbor_metrics_by_method.csv", summary)
    return {"summary": summary, "seed_scores": scores}


def load_regret():
    """Summarize the archived recommendation scores against the original zero baseline."""
    runs = _read_runs("bo_simple_regret_by_run.csv", "source_seed")
    if (not runs["source_case"].map(CASE_METHODS).equals(runs["Method"])
            or not runs["selection_rule"].eq(SELECTION_RULE).all()
            or not runs["dataset_id"].eq("simple_regret_7000_run_best_mean_candidate_config").all()
            or not runs["mean_distance"].ge(0).all()
            or not runs["mean_distance"].eq(runs["approximate_simple_regret"]).all()):
        raise ValueError("The archived recommendations do not match the regret definition.")
    summary, pairs, paired_summary = summarize_regret_runs(runs)
    _check_summary("bo_simple_regret_by_method.csv", summary)
    metadata = {
        "dataset_id": runs["dataset_id"].iloc[0],
        "source": "Archived CSV exports",
        "paired_runs": len(pairs),
        "included_runs_by_case": runs["source_case"].value_counts().to_dict(),
        "regret_baseline": 0.0,
        "limitation": "The validation mesh optimum is unknown. The archive contains only run-level scores.",
    }
    return {"summary": summary, "runs": runs, "pairs": pairs,
            "paired_summary": paired_summary, "metadata": metadata}


def load_best_scores():
    """Keep the original notebook's displayed precision for the best-observation scores."""
    scores = _read_runs("gp_best_point_metrics_by_run_rounded.csv", "GP seed")
    summary = pd.read_csv(ARCHIVE_DATA / "gp_best_point_metrics_by_method_rounded.csv")
    keys = ["run_id", "source_case", "source_seed", "source_evaluation", "point_index"]
    matched = scores.merge(load_regret()["runs"], on=keys, validate="one_to_one")
    if (len(matched) != len(scores) or not scores["Test points"].eq(1).all()
            or not scores["GP seed"].equals(scores.source_seed)
            or not scores.source_case.map(CASE_METHODS).equals(scores.Method)
            or list(summary.Method) != list(METHODS)):
        raise ValueError("Archived GP scores do not match the selected recommendations")
    for method in METHODS:
        rows = scores[scores.Method == method]
        for _, name, _ in RUN_LOCAL_SCORE_METRICS:
            cols = [name, f"{name} CI low", f"{name} CI high"]
            expected = summary.loc[summary.Method == method, cols].to_numpy()[0]
            # The notebook displayed six decimals or six digits after the decimal in scientific notation.
            if not np.allclose(student_t_mean_interval(rows[name]), expected, atol=1e-6, rtol=1e-6):
                raise ValueError(f"{method}: inconsistent rounded {name} scores")
    return {"summary": summary, "seed_scores": scores}


def load_convergence():
    """Read the historical low-mesh means and bootstrap limits for the three methods."""
    raw = pd.read_csv(ARCHIVE_DATA / "expected_convergence_low_mesh.csv", float_precision="round_trip")
    curves = raw.loc[raw.metric == "best_mean_distance"].copy()
    names = {"Case 1": "case1", "Case 2": "case2", "Baseline": "random_search"}
    if set(curves.method) != set(names) or not curves.n.eq(50).all():
        raise ValueError("Expected 50 historical runs per method")
    best = load_regret()["runs"].groupby("Method").source_mean_distance.mean()
    for method, group in curves.groupby("method"):
        if (group.evaluation.tolist() != list(range(1, 126))
                or not np.isfinite(group[["mean", "ci_low", "ci_high"]]).all().all()
                or not group["mean"].is_monotonic_decreasing
                or not group["mean"].between(group.ci_low, group.ci_high).all()):
            raise ValueError(f"Invalid historical convergence curve for {method}")
        if method in best and not np.isclose(group["mean"].iloc[-1], best[method], atol=1e-14, rtol=0):
            raise ValueError(f"Final {method} distance differs from the original recommendations")
    curves["mesh"] = "low"
    curves["method"] = curves.method.map(names)
    return curves.drop(columns="metric")
