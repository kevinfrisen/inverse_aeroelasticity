"""Paired convergence of Case 1, Case 2 and Random Search."""

from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DEFAULT_RANDOM, DEFAULT_STUDY, DESIGN, study

if "." in __package__:
    from ..inverse_aeroelasticity.experiments.expected_convergence.analysis import summarize
else:
    from inverse_aeroelasticity.experiments.expected_convergence.analysis import summarize


def load_convergence(bo_root=DEFAULT_STUDY, random_root=DEFAULT_RANDOM, *, meshes=("very_low",),
                     runs=DESIGN["runs_per_case_and_mesh"], evaluations=study.EVALUATIONS):
    """Use the experiment's own seed, reference, completion and history checks."""
    rows = summarize.summarize(
        Path(bo_root), Path(random_root), study.parse_meshes(meshes),
        DESIGN["master_seed"], runs, evaluations,
    )
    return pd.DataFrame(rows, columns=summarize.COLUMNS)


def read_summary(path):
    """Read an exported summary when the individual run files are unavailable."""
    frame = pd.read_csv(path, float_precision="round_trip")
    if tuple(frame.columns) != summarize.COLUMNS or frame.empty:
        raise ValueError(f"{path}: invalid expected_convergence.csv schema or empty file")
    for column in ("evaluation", "n", "mean", "std", "ci_low", "ci_high"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    for mesh, data in frame.groupby("mesh", dropna=False):
        if (mesh not in study.MESHES or set(data.method) != set(study.METHODS)
                or data.n.nunique(dropna=False) != 1):
            raise ValueError(f"{path}: inconsistent methods or run counts for {mesh}")
        runs = data.n.iloc[0]
        if not np.isfinite(runs) or runs < 1 or int(runs) != runs:
            raise ValueError(f"{path}: invalid run count for {mesh}")
        budget = len(data) // len(study.METHODS)
        for method, curve in data.groupby("method"):
            curve = curve.sort_values("evaluation")
            if (not np.array_equal(curve.evaluation, np.arange(1, budget + 1))
                    or not np.isfinite(curve["mean"]).all() or (curve["mean"] < 0).any()
                    or (curve["mean"].diff() > 1e-12).any()):
                raise ValueError(f"{path}: invalid best-so-far curve for {mesh}/{method}")
        limits = data[["std", "ci_low", "ci_high"]]
        if runs == 1:
            if limits.notna().any().any():
                raise ValueError(f"{path}: scatter and confidence limits require multiple runs")
        elif (not np.isfinite(limits).all().all() or (data["std"] < 0).any()
              or (data.ci_low > data["mean"]).any() or (data.ci_high < data["mean"]).any()):
            raise ValueError(f"{path}: invalid standard deviations or confidence limits")
    return frame.sort_values(["mesh", "method", "evaluation"], ignore_index=True)
