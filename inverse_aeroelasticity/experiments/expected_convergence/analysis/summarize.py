"""Summarize paired BO and Random Search histories at equal evaluation budgets."""

import argparse
import csv
import math
from pathlib import Path
import statistics

if __package__:
    from . import study
else:
    import study

BO_ROOT, RANDOM_ROOT = study.BO_ROOT, study.RANDOM_ROOT
CASES, METHODS = study.CASES, study.METHODS
EVALUATIONS, SETTINGS = study.EVALUATIONS, study.SETTINGS


COLUMNS = ("mesh", "method", "evaluation", "n", "mean", "std", "ci_low", "ci_high")


def student_t_critical_975(df):
    """Same 95% pointwise intervals as viz/convergence_plotting.py, without NumPy."""
    table = (
        12.7062047364, 4.3026527297, 3.18244630528, 2.7764451052, 2.57058183564,
        2.44691185114, 2.36462425159, 2.3060041352, 2.26215716285, 2.22813885196,
        2.20098516008, 2.17881282966, 2.16036865646, 2.14478668792, 2.13144954556,
        2.11990529922, 2.10981557783, 2.10092204024, 2.09302405441, 2.08596344727,
        2.07961384473, 2.0738730679, 2.06865761042, 2.06389856163, 2.05953855275,
        2.05552943864, 2.05183051648, 2.0484071418, 2.04522964213, 2.0422724563,
    )
    if df <= len(table):
        return table[df - 1]
    z = 1.959963984540054
    return (
        z + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def read_curve(path, method, master_seed, seed, evaluations):
    study.check_completed_history(path)
    # Case 2's noisy objective can rank candidates differently from their mean trajectory.
    metric = "mean_distance" if method in CASES else "distance"
    best = math.inf
    curve = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), start=1):
            source = f"{path} row {i}"
            study.check_fields(source, row, dict(master_seed=str(master_seed), seed=str(seed), evaluation=str(i)))
            if None in row or None in row.values() or not {metric, f"best_{metric}"} <= row.keys():
                raise ValueError(f"{source}: malformed history or missing {metric} columns")
            value = float(row[metric])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{source}: invalid {metric}")
            best = min(best, value)
            study.check_number(f"{source} best_{metric}", row[f"best_{metric}"], best)
            curve.append(best)
    if len(curve) != evaluations:
        raise ValueError(f"{path}: expected {evaluations} evaluations, found {len(curve)}")
    return curve


def summarize(bo_root, random_root, meshes, master_seed, runs, evaluations):
    if runs < 1 or evaluations < 1:
        raise ValueError("Runs and evaluations must be positive")
    seeds = study.experiment_seeds(master_seed, runs)
    references = set()
    for root in (bo_root, random_root):
        reference = root / "reference_deformation.bin"
        if not reference.stat().st_size:
            raise ValueError(f"{reference}: empty reference")
        references.add(study.sha256_file(reference))
        study.check_seed_manifest(root / "seeds.csv", master_seed, seeds)
    if len(references) != 1:
        raise ValueError("BO and Random Search use different reference deformations")

    critical = student_t_critical_975(runs - 1) if runs > 1 else None
    rows = []
    for mesh in meshes:
        for method in METHODS:
            directory = (bo_root if method in CASES else random_root) / method / mesh
            curves = [read_curve(directory / f"{method}_{seed}.csv", method, master_seed,
                                 seed, evaluations) for seed in seeds]
            for i, values in enumerate(zip(*curves, strict=True), start=1):
                mean = statistics.fmean(values)
                std = low = high = None
                if runs > 1:
                    std = statistics.stdev(values)
                    margin = critical * std / math.sqrt(runs)
                    low, high = mean - margin, mean + margin
                rows.append((mesh, method, i, runs, mean, std, low, high))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bo-root", type=Path, default=BO_ROOT, help="BO study directory")
    parser.add_argument("--random-root", type=Path, default=RANDOM_ROOT, help="Random Search directory")
    parser.add_argument("--meshes", nargs="+", help="Mesh names, default all four")
    parser.add_argument("--master-seed", type=int, default=SETTINGS["master_seed"], help="Shared master seed")
    parser.add_argument("--runs", type=int, default=SETTINGS["runs_per_case_and_mesh"], help="Seeds per method")
    parser.add_argument("--evaluations", type=int, default=EVALUATIONS,
                        help="Evaluations per seed including BO initial points")
    parser.add_argument("--output", type=Path, help="CSV file, default <bo-root>/expected_convergence.csv")
    args = parser.parse_args()
    try:
        rows = summarize(args.bo_root, args.random_root, study.parse_meshes(args.meshes),
                         args.master_seed, args.runs, args.evaluations)
        output = args.output or args.bo_root / "expected_convergence.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {output}")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
