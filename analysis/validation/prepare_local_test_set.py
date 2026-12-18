"""Prepare three normalized-space neighbors of each low-mesh BO run's best point.

Only immutable inputs are written; no forward solves or GP fits are started.
The owner of each point is the pair (source_case, source_seed), not seed alone.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tomllib

import numpy as np

if __package__:
    from . import prepare_test_set as common
else:
    import prepare_test_set as common


DEFAULT_OUTPUT_NAME = "test_set_7000_run_best_neighbors3_norm_radius0p01"
PARAMETERS = common.PARAMETERS
PROVENANCE_COLUMNS = [
    "dataset_id", "run_id", "anchor_id", "variant_id", "source_case",
    "source_run_index", "source_seed", "source_evaluation", "source_bo_iteration",
    "source_file", "source_mean_distance", "source_distance",
    "normalized_distance", "normalized_radius",
]


def select_run_bests(study, *, max_normalized_radius=.01, threshold=.05,
                     radius_safety_factor=.5):
    """Keep one anchor per run, including repeated coordinates across runs.

    Cap its radius at half the distance to the nearest observed bad point in
    that run. This is a geometric safeguard, not a guarantee on new targets.
    """
    if (not math.isfinite(max_normalized_radius) or not 0 < max_normalized_radius < 1
            or not math.isfinite(threshold) or threshold <= 0
            or not math.isfinite(radius_safety_factor) or not 0 < radius_safety_factor <= .5):
        raise ValueError("Require 0 < normalized radius < 1, positive threshold and 0 < safety factor <= .5")
    grouped = {}
    for row in study["sources"]:
        grouped.setdefault((row["source_case"], int(row["seed"])), []).append(row)
    lower, upper = study["lower"], study["upper"]
    anchors = []
    for run in study["provenance"]:
        case, seed = run["case"], run["seed"]
        rows = grouped[(case, seed)]
        best = min(rows, key=lambda row: (float(row["mean_distance"]), int(row["evaluation"])))
        if float(best["mean_distance"]) >= threshold:
            raise ValueError(f"Best point is outside the requested good region: {case}_{seed}")
        physical = np.asarray([float(best[name]) for name in PARAMETERS])
        normalized = (physical - lower) / (upper - lower)
        bad = [row for row in rows if float(row["mean_distance"]) >= threshold]
        nearest_bad = None
        radius = max_normalized_radius
        if bad:
            bad_normalized = common.normalized_points(bad, lower, upper)
            nearest_bad = float(np.linalg.norm(bad_normalized - normalized, axis=1).min())
            radius = min(radius, radius_safety_factor * nearest_bad)
        if radius <= common.OVERLAP_TOLERANCE:
            raise ValueError(f"No nonzero safe neighborhood for {case}_{seed}")
        run_id = f"{case}_{seed}"
        parameter_hash = common.point_id(physical)
        anchors.append({
            "anchor_index": len(anchors) + 1,
            "anchor_id": hashlib.sha256(f"{run_id}:{parameter_hash}".encode("ascii")).hexdigest(),
            "run_id": run_id, "source_case": case,
            "source_run_index": run["run_index"], "source_seed": seed,
            "source_evaluation": int(best["evaluation"]),
            "source_bo_iteration": int(best["bo_iteration"]),
            "source_file": best["source_file"],
            "source_mean_distance": float(best["mean_distance"]),
            "source_distance": float(best["distance"]),
            **dict(zip(PARAMETERS, physical.tolist())),
            **dict(zip((f"x_{name}" for name in PARAMETERS), normalized.tolist())),
            "parameter_sha256": parameter_hash, "normalized_radius": radius,
            "nearest_bad_normalized_distance": nearest_bad,
            "source_metadata_file": best["metadata_file"],
            "source_training_file": best["training_file"],
        })
    return anchors


def generate_neighbors(anchors, lower, upper, training, *, dataset_id=DEFAULT_OUTPUT_NAME,
                       variants_per_anchor=3, seed=20261027, max_attempts=100000):
    """Sample uniformly in each normalized 4-ball intersected with the domain.

    Rejection avoids clipping at bounds. RNG streams include run identity.
    Only numerical duplicates are rejected; there is no global repulsion.
    """
    if (not isinstance(variants_per_anchor, int) or isinstance(variants_per_anchor, bool)
            or variants_per_anchor < 1 or not isinstance(seed, int) or isinstance(seed, bool)
            or seed < 0 or not dataset_id):
        raise ValueError("Require a dataset ID, positive variant count and nonnegative integer seed")
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    training = np.asarray(training, dtype=float).reshape(-1, 4)
    accepted, points, rejected = [], [], Counter()
    for anchor in anchors:
        center = np.asarray([anchor[f"x_{name}"] for name in PARAMETERS])
        radius = anchor["normalized_radius"]
        payload = f"bobyqa-run-local-7000-v1:{seed}:{anchor['run_id']}:{anchor['anchor_id']}"
        local_seed = int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest(), "big")
        rng = np.random.Generator(np.random.PCG64(local_seed))
        for variant in range(1, variants_per_anchor + 1):
            for _ in range(max_attempts):
                direction = rng.normal(size=4)
                length = np.linalg.norm(direction)
                if length == 0:
                    continue
                candidate = center + radius * rng.random() ** .25 * direction / length
                if np.any(candidate < 0) or np.any(candidate > 1):
                    rejected["bounds"] += 1
                    continue
                # Test the physical float64 coordinates that are actually saved.
                physical = lower + (upper - lower) * candidate
                candidate = (physical - lower) / (upper - lower)
                distance = float(np.linalg.norm(candidate - center))
                if distance <= common.OVERLAP_TOLERANCE or distance > radius:
                    rejected["anchor_or_roundoff"] += 1
                    continue
                if len(training) and np.linalg.norm(training - candidate, axis=1).min() <= common.OVERLAP_TOLERANCE:
                    rejected["training_overlap"] += 1
                    continue
                if accepted and np.linalg.norm(np.asarray(accepted) - candidate, axis=1).min() <= common.OVERLAP_TOLERANCE:
                    rejected["test_overlap"] += 1
                    continue
                accepted.append(candidate)
                points.append({
                    "point_index": len(points) + 1,
                    "anchor_index": anchor["anchor_index"], "variant_index": variant,
                    **dict(zip(PARAMETERS, physical.tolist())),
                    "dataset_id": dataset_id,
                    **{name: anchor[name] for name in PROVENANCE_COLUMNS
                       if name in anchor and name != "normalized_distance"},
                    "variant_id": f"{anchor['run_id']}_neighbor{variant}",
                    "normalized_distance": distance,
                    **dict(zip((f"x_{name}" for name in PARAMETERS), candidate.tolist())),
                })
                break
            else:
                raise ValueError(f"Cannot sample a new neighbor of {anchor['run_id']}")
    return points, dict(rejected)


def build(study_root=common.DEFAULT_STUDY, output=None, *, max_normalized_radius=.01,
          variants_per_anchor=3, seed=20261027, threshold=.05, radius_safety_factor=.5,
          mesh=common.DEFAULT_MESH):
    root = Path(study_root).resolve()
    output = (root / DEFAULT_OUTPUT_NAME if output is None else Path(output)).resolve()
    study = common.load_study(root)
    mesh = common.validation_mesh(mesh)
    anchors = select_run_bests(study, max_normalized_radius=max_normalized_radius,
                               threshold=threshold, radius_safety_factor=radius_safety_factor)
    points, rejected = generate_neighbors(
        anchors, study["lower"], study["upper"], study["training"],
        dataset_id=output.name, variants_per_anchor=variants_per_anchor, seed=seed,
    )
    input_paths = {
        "study_manifest": root / "study_manifest.bin",
        "reference": root / "reference_deformation.bin", "candidate_mesh": mesh,
        "seeds": root / "seeds.csv", "repeat_settings": root / "repeat_settings.toml",
    }
    inputs = {label: {"file": path.as_posix(), "sha256": common.file_hash(path)}
              for label, path in input_paths.items()}
    settings = tomllib.loads(input_paths["repeat_settings"].read_text(encoding="utf-8"))
    if settings.get("reference_sha256") != inputs["reference"]["sha256"]:
        raise ValueError("Reference SHA256 differs from repeat_settings.toml")
    analysis = {
        "n_runs": len(anchors), "n_points": len(points),
        "runs_by_case": dict(Counter(row["source_case"] for row in anchors)),
        "points_by_case": dict(Counter(row["source_case"] for row in points)),
        "adaptive_radius_reductions": sum(row["normalized_radius"] < max_normalized_radius for row in anchors),
        "minimum_normalized_radius": min(row["normalized_radius"] for row in anchors),
        "maximum_normalized_radius": max(row["normalized_radius"] for row in anchors),
        "minimum_normalized_distance": min(row["normalized_distance"] for row in points),
        "maximum_normalized_distance": max(row["normalized_distance"] for row in points),
        "minimum_training_distance": min(float(np.linalg.norm(study["training"] - np.asarray([
            row[f"x_{name}"] for name in PARAMETERS]), axis=1).min()) for row in points),
        "rejected_draws": rejected,
    }
    payloads = {
        "run_best_anchors.csv": common.csv_bytes(anchors, list(anchors[0])),
        "test_points.csv": common.csv_bytes(points, [
            "point_index", "anchor_index", "variant_index", *PARAMETERS,
            *PROVENANCE_COLUMNS, *(f"x_{name}" for name in PARAMETERS),
        ]),
        "selection_analysis.json": (json.dumps(analysis, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }
    manifest = {
        "format_version": 1, "dataset_id": output.name, "study_root": root.as_posix(),
        "density": "low", "parameter_names": PARAMETERS,
        "lower_bounds": study["lower"].tolist(), "upper_bounds": study["upper"].tolist(),
        "reference_parameters": study["reference_parameters"].tolist(),
        "selection": "minimum experiment CSV mean_distance per (case, seed), ties use earliest evaluation; no run deduplication",
        "best_column": "mean_distance", "threshold": threshold,
        "n_points": len(points), "n_runs": len(anchors), "runs_per_case": study["runs_per_case"],
        "variants_per_anchor": variants_per_anchor, "seed": seed,
        "perturbation_space": "normalized_bounds", "norm": "l2",
        "max_normalized_radius": max_normalized_radius, "radius_safety_factor": radius_safety_factor,
        "radius_policy": "min(max_normalized_radius, safety_factor * distance to nearest own-run low-mesh point with mean_distance >= threshold)",
        "sampling": "uniform 4D ball intersected with [0,1]^4; Gaussian direction, U^(1/4) radius, full-vector bounds rejection; no clipping",
        "rng": "numpy PCG64; SHA256 of generation seed, run_id and anchor_id",
        "overlap_distance_tolerance": common.OVERLAP_TOLERANCE,
        "distance_definition": common.DISTANCE_DEFINITION,
        "good_region_check": "High-mesh mean_distance < threshold is recorded after solving; proximity does not guarantee this condition and results are never filtered",
        "analysis_pairing": "For own-run local GP validation, match source_case and source_seed to the owning GP; do not pool all neighbors for every GP",
        "inputs": inputs, "source_runs": study["provenance"],
        "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in payloads.items()},
    }
    payloads["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    config = {
        "format_version": 1, "dataset_id": output.name, "study_root": root.as_posix(),
        **{f"{label}_{field}": value for label in ("study_manifest", "reference", "candidate_mesh")
           for field, value in inputs[label].items()},
        "test_points_file": (output / "test_points.csv").as_posix(),
        "test_points_sha256": hashlib.sha256(payloads["test_points.csv"]).hexdigest(),
        "selection_manifest_file": (output / "manifest.json").as_posix(),
        "selection_manifest_sha256": hashlib.sha256(payloads["manifest.json"]).hexdigest(),
        "run_best_anchors_file": (output / "run_best_anchors.csv").as_posix(),
        "n_points": len(points), "n_runs": len(anchors), "parameter_names": PARAMETERS,
        "lower_bounds": study["lower"].tolist(), "upper_bounds": study["upper"].tolist(),
        "reference_parameters": study["reference_parameters"].tolist(),
        "variants_per_anchor": variants_per_anchor, "seed": seed,
        "point_provenance_columns": PROVENANCE_COLUMNS,
        "best_column": "mean_distance", "threshold": threshold, "good_region_threshold": threshold,
        "perturbation_space": "normalized_bounds", "norm": "l2",
        "max_normalized_radius": max_normalized_radius, "radius_safety_factor": radius_safety_factor,
        "distance_definition": common.DISTANCE_DEFINITION,
    }
    payloads["config.toml"] = "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n"
                                      for key, value in config.items()).encode("utf-8")
    for name, data in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Existing output differs; choose a new --output directory: {path}")
    output.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        common.immutable_write(output / name, data)
    return {"config": (output / "config.toml").as_posix(), **analysis}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_input_arguments(parser)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-normalized-radius", type=float, default=.01)
    parser.add_argument("--variants-per-anchor", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--threshold", type=float, default=.05)
    parser.add_argument("--radius-safety-factor", type=float, default=.5)
    args = parser.parse_args(argv)
    try:
        result = build(**vars(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
