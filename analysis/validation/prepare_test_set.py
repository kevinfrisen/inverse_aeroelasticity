"""Prepare immutable, perturbed high-mesh test inputs from the low-mesh BOBYQA runs.

No forward solutions are computed here. ``mean_distance`` means the distance of
the deterministic joint posterior mean, not the average of sampled distances.
Run ``python -m analysis.validation.prepare_test_set --help`` from inverse_struct.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import tomllib

import numpy as np


if __package__:
    from ..paths import ROOT, DEFAULT_STUDY, DEFAULT_MESH
else:
    # Also support running the preparation scripts directly from any directory.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from analysis.paths import ROOT, DEFAULT_STUDY, DEFAULT_MESH


DEFAULT_OUTPUT_NAME = "test_set_7000_mean_lt_0p05_diverse75_random25_jitter2pct_plus_run_best_plus_random28"
PARAMETERS = ["E", "nu", "h", "rho"]
OVERLAP_TOLERANCE = 1e-12
DISTANCE_DEFINITION = (
    "Deterministic joint posterior mean trajectory distance: "
    "sum_t ||observation_operator * joint_mean_t - reference_t||_1 / "
    "sum_t ||reference_t||_1. This is d(E[W_theta], W_ref), as recorded "
    "in experiment CSV mean_distance; it is not the arithmetic average "
    "of sampled distances (empirical_mean_distance)."
)


def add_input_arguments(parser):
    parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY,
                        help="Expected-convergence BO directory with both low-mesh cases (default: %(default)s)")
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH,
                        help="Original 7016-node validation mesh (default: %(default)s)")


def validation_mesh(mesh):
    path = Path(mesh).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing or empty validation mesh: {path}. Pass the original 7016-node mesh with --mesh."
        )
    return path


def file_hash(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty required input: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate CSV columns: {path}")
        return list(reader), reader.fieldnames


def integer(value, label):
    try:
        result = int(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid integer {label}: {value!r}") from error
    if str(result) != str(value):
        raise ValueError(f"Invalid integer {label}: {value!r}")
    return result


def csv_bytes(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def point_id(point):
    canonical = ",".join(float(value).hex() for value in point).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


def load_study(study_root, *, expected_runs=50):
    """Validate the canonical runs and return sources, anchors and all GP inputs."""
    root = Path(study_root).resolve()
    seed_file = root / "seeds.csv"
    if not seed_file.is_file():
        raise FileNotFoundError(
            f"Missing BO seed manifest: {seed_file}. Use --study-root to select the "
            "expected-convergence BO directory containing seeds.csv, case1/low and case2/low."
        )
    seeds, _ = read_csv(seed_file)
    seeds.sort(key=lambda row: integer(row["run_index"], "run_index"))
    if len(seeds) != expected_runs:
        raise ValueError(f"Expected {expected_runs} study seeds, found {len(seeds)}")
    seed_ids = [integer(row["seed"], "seed") for row in seeds]
    masters = [integer(row["master_seed"], "master_seed") for row in seeds]
    if (len(set(seed_ids)) != expected_runs or min(seed_ids) <= 0
            or len(set(masters)) != 1
            or [integer(row["run_index"], "run_index") for row in seeds]
            != list(range(1, expected_runs + 1))):
        raise ValueError(f"Invalid seed manifest: {seed_file}")
    provenance = []
    all_sources = []
    all_training = []
    domain = None
    csv_columns = None
    for case in ("case1", "case2"):
        directory = root / case / "low"
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing low-mesh BO histories and GP exports: {directory}")
        pattern = re.compile(rf"{case}_(\d+)\.csv")
        actual_seeds = {
            int(match.group(1)) for path in directory.glob(f"{case}_*.csv")
            if (match := pattern.fullmatch(path.name))
        }
        if actual_seeds != set(seed_ids):
            raise ValueError(f"Canonical CSV seeds differ from seeds.csv: {directory}")
        export_pattern = re.compile(rf"{case}_(\d+)_gp_export")
        export_seeds = {
            int(match.group(1)) for path in directory.glob(f"{case}_*_gp_export")
            if path.is_dir() and (match := export_pattern.fullmatch(path.name))
        }
        if export_seeds != set(seed_ids):
            raise ValueError(f"Canonical GP export seeds differ from seeds.csv: {directory}")
        for seed_row in seeds:
            run_seed = integer(seed_row["seed"], "seed")
            csv_file = directory / f"{case}_{run_seed}.csv"
            export = directory / f"{case}_{run_seed}_gp_export"
            metadata_file, training_file = export / "metadata.toml", export / "training.csv"
            metadata = tomllib.loads(metadata_file.read_text(encoding="utf-8"))
            if (metadata.get("format_version") != 1 or metadata.get("case") != case
                    or metadata.get("seed") != run_seed
                    or metadata.get("parameter_names") != PARAMETERS
                    or metadata.get("kernel") != "ard_rbf"
                    or metadata.get("hyperparameter_optimizer") != "LN_BOBYQA"
                    or metadata.get("hyperparameter_optimization") != "wide_bounds_log_space_bobyqa"
                    or metadata.get("n_observations") != 125):
                raise ValueError(f"Not a canonical 125-observation BOBYQA export: {metadata_file}")
            current_domain = np.asarray([
                metadata["lower_bounds"], metadata["upper_bounds"],
                metadata["reference_parameters"],
            ], dtype=float)
            if (current_domain.shape != (3, 4) or not np.isfinite(current_domain).all()
                    or np.any(current_domain[1] <= current_domain[0])
                    or np.any(current_domain[2] < current_domain[0])
                    or np.any(current_domain[2] > current_domain[1])):
                raise ValueError(f"Invalid parameter bounds/reference: {metadata_file}")
            if domain is None:
                domain = current_domain
            elif not np.array_equal(domain, current_domain):
                raise ValueError(f"BOBYQA domains/reference parameters differ: {metadata_file}")
            rows, columns = read_csv(csv_file)
            required = {*PARAMETERS, "master_seed", "seed", "evaluation", "phase",
                        "bo_iteration", "mean_distance", "distance"}
            if not required.issubset(columns) or len(rows) != 125:
                raise ValueError(f"Incomplete experiment CSV: {csv_file}")
            if csv_columns is None:
                csv_columns = columns
            elif columns != csv_columns:
                raise ValueError(f"Experiment CSV schemas differ: {csv_file}")
            training, training_columns = read_csv(training_file)
            if (len(training) != 125 or not {
                *[f"x_{name}" for name in PARAMETERS], "value", "value_variance",
                "effective_noise_variance",
            }.issubset(training_columns)):
                raise ValueError(f"Incomplete GP training data: {training_file}")
            normalized = np.asarray([
                [float(row[f"x_{name}"]) for name in PARAMETERS] for row in training
            ])
            physical = np.asarray([[float(row[name]) for name in PARAMETERS] for row in rows])
            values = np.asarray([[float(row[name]) for name in (
                "value", "value_variance", "effective_noise_variance"
            )] for row in training])
            means = np.asarray([float(row["mean_distance"]) for row in rows])
            distances = np.asarray([float(row["distance"]) for row in rows])
            lower, upper = domain[:2]
            if (not np.isfinite(physical).all() or not np.isfinite(normalized).all()
                    or not np.isfinite(values).all() or np.any(values < 0)
                    or not np.isfinite(means).all() or np.any(means < 0)
                    or not np.isfinite(distances).all() or np.any(distances < 0)
                    or np.any(normalized < 0) or np.any(normalized > 1)
                    or np.any(physical < lower) or np.any(physical > upper)
                    or not np.allclose((physical - lower) / (upper - lower), normalized,
                                       atol=OVERLAP_TOLERANCE, rtol=0)
                    or not np.allclose(values[:, 0], distances, atol=1e-12, rtol=0)):
                raise ValueError(f"Invalid or mismatching physical/GP training data: {csv_file}")
            for index, row in enumerate(rows, 1):
                expected_phase = "initial" if index <= 25 else "bo"
                expected_iteration = 0 if index <= 25 else index - 25
                if (integer(row["master_seed"], "master_seed") != masters[0]
                        or integer(row["seed"], "seed") != run_seed
                        or integer(row["evaluation"], "evaluation") != index
                        or row["phase"] != expected_phase
                        or integer(row["bo_iteration"], "bo_iteration") != expected_iteration):
                    raise ValueError(f"Invalid run/evaluation identity: {csv_file}, row {index}")
                all_sources.append({
                    "source_case": case,
                    "source_file": csv_file.relative_to(root).as_posix(),
                    "metadata_file": metadata_file.relative_to(root).as_posix(),
                    "training_file": training_file.relative_to(root).as_posix(),
                    **row,
                })
            all_training.append(normalized)
            provenance.append({
                "case": case, "run_index": integer(seed_row["run_index"], "run_index"),
                "seed": run_seed, "rows": len(rows),
                **{f"{label}_file": path.relative_to(root).as_posix()
                   for label, path in (("csv", csv_file), ("metadata", metadata_file),
                                       ("training", training_file))},
                **{f"{label}_sha256": file_hash(path)
                   for label, path in (("csv", csv_file), ("metadata", metadata_file),
                                       ("training", training_file))},
            })
    return {
        "sources": all_sources, "source_columns": csv_columns,
        "training": np.unique(np.vstack(all_training), axis=0),
        "lower": domain[0], "upper": domain[1], "reference_parameters": domain[2],
        "provenance": provenance, "runs_per_case": expected_runs,
    }


def select_anchors(sources, threshold):
    """Retain every qualifying source row and deduplicate exact physical inputs."""
    selected = [dict(row) for row in sources if float(row["mean_distance"]) < threshold]
    if not selected:
        raise ValueError(f"No low-mesh points have mean_distance < {threshold}")
    points = sorted({tuple(float(row[name]) for name in PARAMETERS) for row in selected})
    lookup = {point: index for index, point in enumerate(points, 1)}
    grouped = {index: [] for index in lookup.values()}
    for source_index, row in enumerate(selected, 1):
        point = tuple(float(row[name]) for name in PARAMETERS)
        row["source_index"] = source_index
        row["anchor_index"] = lookup[point]
        grouped[lookup[point]].append(row)
    anchors = []
    for index, point in enumerate(points, 1):
        group = grouped[index]
        means = [float(row["mean_distance"]) for row in group]
        anchors.append({
            "anchor_index": index, "anchor_id": point_id(point),
            **dict(zip(PARAMETERS, point)), "source_count": len(group),
            "min_mean_distance": min(means), "max_mean_distance": max(means),
            "source_indices": ";".join(str(row["source_index"]) for row in group),
            "qualifies_threshold": True,
        })
    return selected, anchors


def normalized_points(anchors, lower, upper):
    physical = np.asarray([[row[name] for name in PARAMETERS] for row in anchors], dtype=float).reshape(-1, 4)
    return (physical - np.asarray(lower)) / (np.asarray(upper) - np.asarray(lower))


def nearest_distances(points):
    """Nearest-neighbor distances, using bounded-size temporary arrays."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return np.asarray([], dtype=float)
    nearest = np.full(len(points), np.inf)
    for start in range(0, len(points), 128):
        block = points[start:start + 128]
        difference = block[:, None, :] - points[None, :, :]
        squared = np.einsum("ijk,ijk->ij", difference, difference)
        squared[np.arange(len(block)), np.arange(start, start + len(block))] = np.inf
        nearest[start:start + len(block)] = np.sqrt(squared.min(axis=1))
    return nearest


def distance_summary(points):
    nearest = nearest_distances(points)
    if not len(nearest):
        return {"n_points": len(points)}
    names = ["minimum", "q01", "q05", "q25", "median", "q75", "q95", "q99", "maximum"]
    quantiles = np.quantile(nearest, [0, .01, .05, .25, .5, .75, .95, .99, 1])
    return {"n_points": len(points), "nearest_neighbor": {
        **dict(zip(names, quantiles.tolist())), "mean": float(nearest.mean()),
    }}


def choose_anchors(anchors, lower, upper, *, diverse_points=75, random_points=25,
                   seed=20261026, baseline_repetitions=100, min_separation=0.005):
    """Farthest-pair initialized greedy max-min plus an independent random remainder.

    Greedy max-min is a deterministic heuristic, not the exact maximum-distance
    subset. Each next diverse point maximizes distance to its nearest selected
    point. Ties follow the ascending physical-parameter/anchor-index order.
    """
    n = len(anchors)
    if (not isinstance(diverse_points, int) or not isinstance(random_points, int)
            or diverse_points < 0 or random_points < 0
            or diverse_points + random_points < 1 or diverse_points + random_points > n):
        raise ValueError("Diverse/random counts must be nonnegative and their positive sum cannot exceed the anchors")
    if not math.isfinite(min_separation) or min_separation < 0:
        raise ValueError("min_separation must be finite and nonnegative")
    coordinates = normalized_points(anchors, lower, upper)
    chosen = []
    if diverse_points == 1:
        # The lexicographically first anchor is a deterministic singleton.
        chosen = [0]
    elif diverse_points >= 2:
        best_squared = -1.0
        farthest_pair = None
        for first in range(n - 1):
            difference = coordinates[first + 1:] - coordinates[first]
            squared = np.einsum("ij,ij->i", difference, difference)
            offset = int(np.argmax(squared))
            if float(squared[offset]) > best_squared:
                best_squared = float(squared[offset])
                farthest_pair = [first, first + 1 + offset]
        chosen = farthest_pair
        difference = coordinates[:, None, :] - coordinates[np.asarray(chosen)][None, :, :]
        nearest_squared = np.einsum("ijk,ijk->ij", difference, difference).min(axis=1)
        nearest_squared[chosen] = -1
        while len(chosen) < diverse_points:
            next_index = int(np.argmax(nearest_squared))
            chosen.append(next_index)
            difference = coordinates - coordinates[next_index]
            squared = np.einsum("ij,ij->i", difference, difference)
            nearest_squared = np.minimum(nearest_squared, squared)
            nearest_squared[chosen] = -1
    remaining = np.asarray(sorted(set(range(n)).difference(chosen)), dtype=int)
    random_seed = int.from_bytes(hashlib.sha256(
        f"bobyqa-test-selection-random-v1:{seed}".encode("ascii")
    ).digest(), "big")
    rng = np.random.Generator(np.random.PCG64(random_seed))
    if len(chosen) >= 2 and nearest_distances(coordinates[chosen]).min() < min_separation:
        raise ValueError("Greedy diverse points cannot satisfy the requested minimum separation")
    randomized = []
    eligible_sizes = []
    for _ in range(random_points):
        occupied = chosen + randomized
        if occupied:
            difference = coordinates[remaining, None, :] - coordinates[np.asarray(occupied)][None, :, :]
            squared = np.einsum("ijk,ijk->ij", difference, difference).min(axis=1)
            eligible = remaining[squared >= min_separation ** 2]
        else:
            eligible = remaining
        if not len(eligible):
            raise ValueError("Not enough eligible random anchors at the requested minimum separation")
        eligible_sizes.append(len(eligible))
        index = int(rng.choice(eligible))
        randomized.append(index)
        remaining = remaining[remaining != index]
    indices = chosen + randomized
    selected = [dict(anchors[index], selection_index=order,
                     selection_group="diverse" if order <= diverse_points else "random")
                for order, index in enumerate(indices, 1)]
    baseline_seed = int.from_bytes(hashlib.sha256(
        f"bobyqa-test-selection-baseline-v1:{seed}".encode("ascii")
    ).digest(), "big")
    baseline_rng = np.random.Generator(np.random.PCG64(baseline_seed))
    baselines = []
    for repetition in range(1, baseline_repetitions + 1):
        baseline = baseline_rng.choice(n, size=len(indices), replace=False)
        summary = distance_summary(coordinates[baseline])
        baselines.append({"repetition": repetition, "n_points": len(indices),
                          **summary.get("nearest_neighbor", {})})
    after = distance_summary(coordinates[indices])
    comparisons = {}
    if len(indices) >= 2:
        for metric, actual in after["nearest_neighbor"].items():
            values = np.asarray([row[metric] for row in baselines])
            comparisons[metric] = {
                "selected": actual, "baseline_median": float(np.median(values)),
                "baseline_q05": float(np.quantile(values, .05)),
                "baseline_q95": float(np.quantile(values, .95)),
                "baseline_percentile_rank": float(100 * np.mean(values <= actual)),
            }
    analysis = {
        "metric": "Euclidean distance in normalized [E,nu,h,rho] bound coordinates",
        "method": "deterministic farthest-pair initialized greedy max-min heuristic on all qualifying anchors, then sequential uniform sampling without replacement from the eligible remainder at minimum normalized distance",
        "optimality": "Greedy heuristic; no claim of an exact globally optimal subset",
        "tie_break": "ascending anchor_index, with anchors sorted by physical parameter tuple",
        "seed": seed, "diverse_points": diverse_points, "random_points": random_points,
        "min_separation": min_separation, "random_eligible_pool_sizes": eligible_sizes,
        "selected_anchor_indices": [row["anchor_index"] for row in selected],
        "all_anchors": distance_summary(coordinates), "selected_all": after,
        "selected_diverse": distance_summary(coordinates[chosen]),
        "selected_random": distance_summary(coordinates[randomized]),
        "baseline_repetitions": baseline_repetitions,
        "baseline_sampling": f"uniform subsets of {len(indices)} distinct anchors, without replacement",
        "comparison_to_random_baselines": comparisons,
    }
    return selected, analysis, baselines


def add_run_bests(anchors, selected, sources, *, best_column="mean_distance",
                  relative_jitter=0.02, best_relative_jitter=0.01):
    """Add each run's best physical point once, keeping the primary selection."""
    if best_column not in {"mean_distance", "distance"}:
        raise ValueError("best_column must be mean_distance or distance")
    if not math.isfinite(best_relative_jitter) or best_relative_jitter <= 0:
        raise ValueError("best_relative_jitter must be finite and positive")
    anchors = [dict(row) for row in anchors]
    selected = [dict(row, relative_jitter=relative_jitter) for row in selected]
    key = lambda row: tuple(float(row[name]) for name in PARAMETERS)
    lookup = {key(row): row for row in anchors}
    selected_lookup = {key(row): row for row in selected}
    primary_keys = set(selected_lookup)
    grouped = {}
    for source in sources:
        grouped.setdefault((source["source_case"], integer(source["seed"], "seed")), []).append(source)
    mappings = []
    outside = 0
    for rows in grouped.values():
        best = min(rows, key=lambda row: (float(row[best_column]), integer(row["evaluation"], "evaluation")))
        point = key(best)
        if point not in lookup:
            same_point = [source for source in sources if key(source) == point]
            means = [float(source["mean_distance"]) for source in same_point]
            anchor = {
                "anchor_index": len(anchors) + 1, "anchor_id": point_id(point),
                **dict(zip(PARAMETERS, point)), "source_count": 0,
                "min_mean_distance": min(means), "max_mean_distance": max(means),
                "source_indices": "", "qualifies_threshold": False,
            }
            anchors.append(anchor)
            lookup[point] = anchor
            outside += 1
        anchor = lookup[point]
        if point in primary_keys:
            status = "already_selected_primary"
        elif point in selected_lookup:
            status = "duplicate_extra"
        else:
            status = "added_extra"
            selected_anchor = dict(anchor, selection_index=len(selected) + 1,
                                   selection_group="run_best", relative_jitter=best_relative_jitter)
            selected.append(selected_anchor)
            selected_lookup[point] = selected_anchor
        mappings.append({
            "run_best_index": len(mappings) + 1, "anchor_index": anchor["anchor_index"],
            "anchor_id": anchor["anchor_id"], "selection_status": status,
            "selection_index": selected_lookup[point]["selection_index"],
            "selection_group": selected_lookup[point]["selection_group"],
            "relative_jitter": selected_lookup[point]["relative_jitter"],
            "best_column": best_column, "best_value": float(best[best_column]),
            "qualifies_threshold": anchor["qualifies_threshold"], **best,
        })
    summary = {
        "best_column": best_column,
        "tie_break": "earliest evaluation index within each run",
        "run_best_sources": len(mappings),
        "unique_best_points": len({row["anchor_id"] for row in mappings}),
        "already_selected_primary_unique": len({row["anchor_id"] for row in mappings
                                                  if row["selection_status"] == "already_selected_primary"}),
        "added_extra_points": sum(row["selection_status"] == "added_extra" for row in mappings),
        "duplicate_extra_sources": sum(row["selection_status"] == "duplicate_extra" for row in mappings),
        "best_points_outside_threshold_pool": outside,
        "best_relative_jitter": best_relative_jitter,
        "duplicate_elision": "exact physical (E,nu,h,rho) tuple, first retaining primary 75+25, then earlier run best",
    }
    return anchors, selected, mappings, summary


def add_random_anchors(anchors, selected, lower, upper, *, additional_random_points=28,
                       relative_jitter=0.02, min_separation=0.005, seed=20261026):
    """Append new good-region anchors without changing any previous selection."""
    if (not isinstance(additional_random_points, int) or additional_random_points < 0
            or not math.isfinite(min_separation) or min_separation < 0):
        raise ValueError("Additional random count must be nonnegative and minimum separation finite/nonnegative")
    selected = [dict(row) for row in selected]
    selected_ids = {point_id([row[name] for name in PARAMETERS]) for row in selected}
    pool = [row for row in anchors
            if row.get("qualifies_threshold", True)
            and point_id([row[name] for name in PARAMETERS]) not in selected_ids]
    if additional_random_points > len(pool):
        raise ValueError("Additional random count exceeds the remaining qualifying anchors")
    coordinates = normalized_points(pool, lower, upper)
    occupied = normalized_points(selected, lower, upper)
    remaining = np.arange(len(pool), dtype=int)
    local_seed = int.from_bytes(hashlib.sha256(
        f"bobyqa-test-selection-additional-random-v1:{seed}".encode("ascii")
    ).digest(), "big")
    rng = np.random.Generator(np.random.PCG64(local_seed))
    eligible_sizes = []
    added_ids = []
    for _ in range(additional_random_points):
        difference = coordinates[remaining, None, :] - occupied[None, :, :]
        squared = np.einsum("ijk,ijk->ij", difference, difference).min(axis=1)
        eligible = remaining[squared >= min_separation ** 2]
        if not len(eligible):
            raise ValueError("Not enough eligible additional anchors at the requested minimum separation")
        eligible_sizes.append(len(eligible))
        index = int(rng.choice(eligible))
        row = dict(pool[index], selection_index=len(selected) + 1,
                   selection_group="additional_random", relative_jitter=relative_jitter)
        selected.append(row)
        added_ids.append(row["anchor_index"])
        occupied = np.vstack([occupied, coordinates[index]])
        remaining = remaining[remaining != index]
    summary = {
        "n_points": additional_random_points,
        "method": "sequential uniform sampling without replacement from qualifying anchors not already selected, at minimum normalized distance from every previously selected anchor",
        "seed": seed, "min_separation": min_separation,
        "relative_jitter": relative_jitter,
        "unselected_qualifying_pool_size": len(pool),
        "eligible_pool_sizes": eligible_sizes,
        "anchor_indices": added_ids,
        "append_policy": "append after all primary and run-best points; retain previous point order and parameter-hash RNG streams",
    }
    return selected, summary


def generate_points(anchors, lower, upper, training, *, relative_jitter=0.01,
                    variants_per_anchor=1, seed=20261026, max_attempts=100000,
                    min_separation=0.005):
    """Draw bounded 4-D relative perturbations, excluding GP/test overlaps."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    training = np.asarray(training, dtype=float)
    if (not math.isfinite(relative_jitter) or relative_jitter <= 0
            or not isinstance(variants_per_anchor, int) or variants_per_anchor < 1
            or not isinstance(seed, int) or seed < 0
            or not math.isfinite(min_separation) or min_separation < 0):
        raise ValueError("Use finite positive jitter, positive variants and a nonnegative integer seed")
    accepted = []
    rows = []
    rejected = Counter()
    tolerance_squared = OVERLAP_TOLERANCE ** 2
    for anchor in anchors:
        original = np.asarray([anchor[name] for name in PARAMETERS], dtype=float)
        anchor_jitter = float(anchor.get("relative_jitter", relative_jitter))
        if not math.isfinite(anchor_jitter) or anchor_jitter <= 0:
            raise ValueError(f"Invalid relative jitter for anchor {anchor['anchor_index']}")
        payload = f"bobyqa-test-set-7000-v1:{seed}:{point_id(original)}".encode("ascii")
        local_seed = int.from_bytes(hashlib.sha256(payload).digest(), "big")
        rng = np.random.Generator(np.random.PCG64(local_seed))
        for variant in range(1, variants_per_anchor + 1):
            for _attempt in range(max_attempts):
                candidate = original * (1.0 + rng.uniform(-anchor_jitter, anchor_jitter, 4))
                if not np.isfinite(candidate).all() or np.any(candidate < lower) or np.any(candidate > upper):
                    rejected["bounds"] += 1
                    continue
                normalized = (candidate - lower) / (upper - lower)
                difference = training - normalized
                if (len(training) and np.min(np.einsum("ij,ij->i", difference, difference))
                        <= tolerance_squared):
                    rejected["training_overlap"] += 1
                    continue
                if accepted:
                    difference = np.asarray(accepted) - normalized
                    nearest_squared = np.min(np.einsum("ij,ij->i", difference, difference))
                    if nearest_squared <= tolerance_squared:
                        rejected["test_overlap"] += 1
                        continue
                    if nearest_squared < min_separation ** 2:
                        rejected["test_min_separation"] += 1
                        continue
                accepted.append(normalized)
                rows.append({
                    "point_index": len(rows) + 1, "anchor_index": anchor["anchor_index"],
                    "variant_index": variant, **dict(zip(PARAMETERS, candidate.tolist())),
                    "relative_jitter": anchor_jitter,
                    **({"selection_group": anchor["selection_group"]}
                       if "selection_group" in anchor else {}),
                })
                break
            else:
                raise ValueError(f"Cannot generate independent bounded variation for anchor {anchor['anchor_index']}")
    return rows, dict(rejected)


def immutable_write(path, data):
    """Atomically create a file; an existing file must have identical bytes."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Existing output differs; choose a new --output directory: {path}")
        return
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            # A hard link publishes the completed bytes and cannot replace a
            # concurrently created destination (on both Windows and POSIX).
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise FileExistsError(f"Existing output differs: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def build(study_root=DEFAULT_STUDY, output=None, *, relative_jitter=0.02,
          variants_per_anchor=1, seed=20261026, threshold=0.05, mesh=DEFAULT_MESH,
          diverse_points=75, random_points=25, best_column="mean_distance",
          best_relative_jitter=0.01, min_separation=0.005, additional_random_points=28):
    root = Path(study_root).resolve()
    output = (root / DEFAULT_OUTPUT_NAME if output is None else Path(output)).resolve()
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    study = load_study(root)
    mesh = validation_mesh(mesh)
    selected, anchors = select_anchors(study["sources"], threshold)
    chosen, selection_analysis, baseline_rows = choose_anchors(
        anchors, study["lower"], study["upper"], diverse_points=diverse_points,
        random_points=random_points, seed=seed,
        min_separation=min_separation,
    )
    good_anchor_count = len(anchors)
    anchors, chosen, run_best_sources, run_best_summary = add_run_bests(
        anchors, chosen, study["sources"], best_column=best_column,
        relative_jitter=relative_jitter, best_relative_jitter=best_relative_jitter,
    )
    selection_analysis["run_best_augmentation"] = run_best_summary
    selection_analysis["selected_with_run_bests"] = distance_summary(
        normalized_points(chosen, study["lower"], study["upper"])
    )
    chosen, additional_random_summary = add_random_anchors(
        anchors, chosen, study["lower"], study["upper"],
        additional_random_points=additional_random_points, relative_jitter=relative_jitter,
        min_separation=min_separation, seed=seed,
    )
    selection_analysis["additional_random_augmentation"] = additional_random_summary
    selection_analysis["selected_with_additional_random"] = distance_summary(
        normalized_points(chosen, study["lower"], study["upper"])
    )
    points, rejected = generate_points(
        chosen, study["lower"], study["upper"], study["training"],
        relative_jitter=relative_jitter, variants_per_anchor=variants_per_anchor, seed=seed,
        min_separation=min_separation,
    )
    selection_analysis["perturbed_test_points"] = distance_summary(
        normalized_points(points, study["lower"], study["upper"])
    )
    input_files = {
        "study_manifest": root / "study_manifest.bin",
        "reference": root / "reference_deformation.bin",
        "candidate_mesh": mesh,
        "seeds": root / "seeds.csv",
        "repeat_settings": root / "repeat_settings.toml",
    }
    inputs = {
        label: {"file": path.as_posix(), "sha256": file_hash(path)}
        for label, path in input_files.items()
    }
    settings = tomllib.loads(input_files["repeat_settings"].read_text(encoding="utf-8"))
    if settings.get("reference_sha256") != inputs["reference"]["sha256"]:
        raise ValueError("Reference SHA256 differs from repeat_settings.toml")
    payloads = {
        "anchor_sources.csv": csv_bytes(selected, [
            "source_index", "anchor_index", "source_case", "source_file", "metadata_file",
            "training_file", *study["source_columns"],
        ]),
        "anchors.csv": csv_bytes(anchors, [
            "anchor_index", "anchor_id", *PARAMETERS, "source_count", "min_mean_distance",
            "max_mean_distance", "source_indices",
            "qualifies_threshold",
        ]),
        "selected_anchors.csv": csv_bytes(chosen, [
            "selection_index", "selection_group", "anchor_index", "anchor_id", *PARAMETERS,
            "source_count", "min_mean_distance", "max_mean_distance", "source_indices",
            "qualifies_threshold", "relative_jitter",
        ]),
        "test_points.csv": csv_bytes(points, [
            "point_index", "anchor_index", "variant_index", *PARAMETERS,
            "relative_jitter", "selection_group",
        ]),
        "run_best_sources.csv": csv_bytes(run_best_sources, [
            "run_best_index", "anchor_index", "anchor_id", "selection_status",
            "selection_index", "selection_group", "relative_jitter", "best_column",
            "best_value", "qualifies_threshold", "source_case", "source_file",
            "metadata_file", "training_file", *study["source_columns"],
        ]),
        "selection_analysis.json": (json.dumps(selection_analysis, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "selection_random_baselines.csv": csv_bytes(baseline_rows, list(baseline_rows[0])),
    }
    counts = dict(Counter(row["source_case"] for row in selected))
    manifest = {
        "format_version": 1, "study_root": root.as_posix(), "density": "low",
        "parameter_names": PARAMETERS, "lower_bounds": study["lower"].tolist(),
        "upper_bounds": study["upper"].tolist(),
        "reference_parameters": study["reference_parameters"].tolist(),
        "threshold": threshold, "selection": "experiment CSV mean_distance < threshold (strict)",
        "distance_definition": DISTANCE_DEFINITION,
        "relative_jitter": relative_jitter, "variants_per_anchor": variants_per_anchor,
        "diverse_points": diverse_points, "random_points": random_points,
        "additional_random_points": additional_random_points,
        "additional_random_augmentation": additional_random_summary,
        "best_column": best_column, "best_relative_jitter": best_relative_jitter,
        "run_best_augmentation": run_best_summary,
        "anchor_selection": selection_analysis["method"],
        "seed": seed, "rng": "numpy PCG64, SHA256 of seed and float.hex parameter vector",
        "perturbation": "independent uniform +/- relative_jitter times each physical parameter; reject full vector outside bounds",
        "overlap_metric": "Euclidean distance in the four normalized physical parameter bounds",
        "overlap_distance_tolerance": OVERLAP_TOLERANCE,
        "min_separation": min_separation,
        "run_best_separation_policy": "Retain every distinct run best even when its original anchor is near another; enforce min_separation on all final perturbed test points",
        "runs_per_case": study["runs_per_case"], "source_rows": len(study["sources"]),
        "selected_source_rows": len(selected), "selected_rows_by_case": counts,
        "unique_anchors": len(anchors), "qualifying_unique_anchors": good_anchor_count,
        "selected_anchors": len(chosen), "unique_training_points": len(study["training"]),
        "n_points": len(points), "rejected_draws": rejected,
        "inputs": inputs, "source_runs": study["provenance"],
        "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest()}
                    for name, data in payloads.items()},
    }
    payloads["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    config = {
        "format_version": 1, "study_root": root.as_posix(),
        **{f"{label}_{field}": value for label in ("study_manifest", "reference", "candidate_mesh")
           for field, value in inputs[label].items()},
        "test_points_file": (output / "test_points.csv").as_posix(),
        "test_points_sha256": hashlib.sha256(payloads["test_points.csv"]).hexdigest(),
        "anchor_sources_file": (output / "anchor_sources.csv").as_posix(),
        "anchors_file": (output / "anchors.csv").as_posix(),
        "selected_anchors_file": (output / "selected_anchors.csv").as_posix(),
        "run_best_sources_file": (output / "run_best_sources.csv").as_posix(),
        "selection_manifest_file": (output / "manifest.json").as_posix(),
        "selection_manifest_sha256": hashlib.sha256(payloads["manifest.json"]).hexdigest(),
        "n_points": len(points), "parameter_names": PARAMETERS,
        "lower_bounds": study["lower"].tolist(), "upper_bounds": study["upper"].tolist(),
        "reference_parameters": study["reference_parameters"].tolist(),
        "threshold": threshold, "relative_jitter": relative_jitter,
        "variants_per_anchor": variants_per_anchor, "seed": seed,
        "diverse_points": diverse_points, "random_points": random_points,
        "additional_random_points": additional_random_points,
        "best_column": best_column, "best_relative_jitter": best_relative_jitter,
        "overlap_distance_tolerance": OVERLAP_TOLERANCE,
        "min_separation": min_separation,
        "distance_definition": DISTANCE_DEFINITION,
    }
    payloads["config.toml"] = "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in config.items()
    ).encode("utf-8")
    # Preflight the complete bundle before publishing any new files.
    for name, data in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Existing output differs; choose a new --output directory: {path}")
    output.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        immutable_write(output / name, data)
    return {
        "config": (output / "config.toml").as_posix(), "n_points": len(points),
        "selected_source_rows": len(selected), "selected_rows_by_case": counts,
        "unique_anchors": len(anchors), "unique_training_points": len(study["training"]),
        "run_best_augmentation": run_best_summary,
        "additional_random_augmentation": additional_random_summary,
        "test_points_sha256": config["test_points_sha256"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--relative-jitter", type=float, default=0.02)
    parser.add_argument("--variants-per-anchor", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--diverse-points", type=int, default=75)
    parser.add_argument("--random-points", type=int, default=25)
    parser.add_argument("--additional-random-points", type=int, default=28)
    parser.add_argument("--best-column", choices=["mean_distance", "distance"], default="mean_distance")
    parser.add_argument("--best-relative-jitter", type=float, default=0.01)
    parser.add_argument("--min-separation", type=float, default=0.005)
    args = parser.parse_args(argv)
    try:
        result = build(**vars(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
