"""Validate paired BO histories and optionally archive the verified study files."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import tomllib

if __package__:
    from .study import (
        CASES, MESHES, PROJECT, RESULTS_DIR, SETTINGS, STUDY_NAME, CollectionError,
        check_completed_history, check_fields, check_number, check_seed_manifest, csv_rows, experiment_seeds,
        parse_meshes, sha256_file,
    )
else:
    from study import (
        CASES, MESHES, PROJECT, RESULTS_DIR, SETTINGS, STUDY_NAME, CollectionError,
        check_completed_history, check_fields, check_number, check_seed_manifest, csv_rows, experiment_seeds,
        parse_meshes, sha256_file,
    )


PARAMETERS = ("E", "nu", "h", "rho")
LOWER = (50e9, 0.25, 0.02, 2500.0)
UPPER = (150e9, 0.35, 0.05, 3000.0)
REFERENCE_PARAMETERS = (70e9, 0.33, 0.035, 2700.0)
HISTORY_COLUMNS = (
    "master_seed", "seed", "evaluation", "phase", "bo_iteration", *PARAMETERS,
    "distance", "mean_distance", "best_distance", "incumbent_mean_distance",
    "best_mean_distance", "parameter_error_unit", *(f"incumbent_{p}" for p in PARAMETERS),
    "distance_variance", "n_distance_samples", "evaluation_seconds", "iteration_seconds",
    "elapsed_seconds", "log_acquisition", "log_ei", "gp_noise_variance",
)
TRAINING_COLUMNS = (*(f"x_{p}" for p in PARAMETERS), "value", "value_variance", "effective_noise_variance")


@dataclass(frozen=True)
class StudyDesign:
    meshes: tuple[str, ...] = MESHES
    n_runs: int = SETTINGS["runs_per_case_and_mesh"]
    n_initial: int = SETTINGS["n_initial"]
    n_iterations: int = SETTINGS["n_iterations"]


def unit_coordinates(point):
    return [(x - lo) / (hi - lo) for x, lo, hi in zip(point, LOWER, UPPER, strict=True)]


def validate_run(case, seed, design, history, training, metadata, snapshot_hash):
    n = design.n_initial + design.n_iterations
    hp = SETTINGS["hyperparameters"]
    meta = tomllib.loads(metadata.read_text(encoding="utf-8"))
    check_fields(metadata, meta, {
        "snapshot_sha256": snapshot_hash, "format_version": 1, "kernel": "ard_rbf",
        "case": case, "seed": seed, "n_observations": n, "parameter_names": list(PARAMETERS),
        "lower_bounds": list(LOWER), "upper_bounds": list(UPPER),
        "reference_parameters": list(REFERENCE_PARAMETERS),
        "noise_model": "shared_fitted" if case == "case1" else "per_observation",
        "hyperparameter_seed": seed, "hyperparameter_maxeval": hp["maxeval_per_start"],
        "hyperparameter_optimization": "wide_bounds_log_space_bobyqa",
        "hyperparameter_initialization": "fresh_initial_data_then_same_run_incumbent",
        **{f"hyperparameter_{k}": hp[k] for k in
           ("optimizer", "starts", "refit_interval", "bounds", "initial_step", "xtol_rel", "ftol_rel")},
    })
    scales = meta.get("length_scales")
    if not isinstance(scales, list) or len(scales) != len(PARAMETERS):
        raise CollectionError(f"{metadata}: expected one length scale per parameter")
    fitted = [*scales, meta.get("signal_variance")]
    if case == "case1":
        fitted.append(meta.get("shared_noise_variance"))
    jitter = meta.get("gp_jitter")
    if (any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in fitted)
            or type(jitter) not in (int, float) or not math.isfinite(jitter) or jitter < 0):
        raise CollectionError(f"{metadata}: invalid GP scale, variance or jitter")
    rows = csv_rows(history, HISTORY_COLUMNS)
    gp = csv_rows(training, TRAINING_COLUMNS)
    if len(rows) != n or len(gp) != n:
        raise CollectionError(f"{history} and {training} must each have {n} observations")

    initial = []
    best = best_mean = math.inf
    for i, (row, fit) in enumerate(zip(rows, gp), start=1):
        source = f"{history} row {i}"
        check_fields(source, row, {
            "master_seed": str(SETTINGS["master_seed"]), "seed": str(seed), "evaluation": str(i),
            "phase": "initial" if i <= design.n_initial else "bo",
            "bo_iteration": str(max(0, i - design.n_initial)),
            "n_distance_samples": "1" if case == "case1" else str(SETTINGS["solver"]["case2_distance_samples"]),
        })
        point = unit_coordinates([float(row[p]) for p in PARAMETERS])
        if not all(0 <= x <= 1 for x in point):
            raise CollectionError(f"{source}: material point out of bounds")
        if i <= design.n_initial:
            initial.append(point)
        value, mean, variance = (float(row[k]) for k in ("distance", "mean_distance", "distance_variance"))
        if not all(math.isfinite(v) and v >= 0 for v in (value, mean, variance)):
            raise CollectionError(f"{source}: invalid objective or variance")
        if case == "case1":
            check_number(f"{source} mean_distance", mean, value)
        best, best_mean = min(best, value), min(best_mean, mean)
        check_number(f"{source} best_distance", row["best_distance"], best)
        check_number(f"{source} best_mean_distance", row["best_mean_distance"], best_mean)

        noise = meta["shared_noise_variance"] if case == "case1" else variance
        for key, expected in zip(TRAINING_COLUMNS, (*point, value, variance, noise), strict=True):
            label = "effective noise" if key == "effective_noise_variance" else key
            check_number(f"{training} row {i} {label}", fit[key], expected)
    check_number(f"{metadata} best_value", meta["best_value"], best)
    return initial


def validate_study(project, *, design=StudyDesign(), expected_reference_sha256=SETTINGS["reference_sha256"],
                   study_dir=None):
    root = study_dir or project / RESULTS_DIR / STUDY_NAME
    files, hashes = {}, {}

    def include(name, path=None):
        path = path or root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise CollectionError(f"Missing or empty file: {path}")
        files[name] = path
        hashes[name] = sha256_file(path)
        return path

    n = design.n_initial + design.n_iterations
    interval = SETTINGS["hyperparameters"]["refit_interval"]
    settings = include("repeat_settings.toml")
    check_fields(settings, tomllib.loads(settings.read_text(encoding="utf-8")), {
        **SETTINGS, "reference_sha256": expected_reference_sha256, "runs_per_case_and_mesh": design.n_runs,
        "n_initial": design.n_initial, "n_iterations": design.n_iterations, "final_gp_observations": n,
        "final_hyperparameter_fit_observations": design.n_initial + (design.n_iterations - 1) // interval * interval,
    })
    include("reference_deformation.bin")
    if hashes["reference_deformation.bin"] != expected_reference_sha256:
        raise CollectionError(f"{root}: unexpected reference SHA-256")
    include("study_manifest.bin")
    for name in ("Project.toml", "Manifest.toml"):
        include(f"provenance/runtime_{name}", project / name)

    master_seed = SETTINGS["master_seed"]
    seeds = experiment_seeds(master_seed, design.n_runs)
    check_seed_manifest(include("seeds.csv"), master_seed, seeds)

    initial = {}
    for mesh in parse_meshes(design.meshes):
        include(f"meshes/{mesh}.bin")
        mesh_name = f"wind_candidates_{mesh}.msh"
        include(f"provenance/{mesh_name}", project / "meshes" / mesh_name)
        for case in CASES:
            directory = root / case / mesh
            if {p.name for p in directory.glob("*.csv")} != {f"{case}_{seed}.csv" for seed in seeds}:
                raise CollectionError(f"{directory}: expected complete CSV filenames for all study seeds")
            for seed in seeds:
                stem = f"{case}/{mesh}/{case}_{seed}"
                snapshot = f"{stem}_final_gp.bin"
                include(snapshot)
                include(f"{stem}.done.bin")
                history = include(f"{stem}.csv")
                check_completed_history(history)
                points = validate_run(case, seed, design, history,
                                      include(f"{stem}_gp_export/training.csv"),
                                      include(f"{stem}_gp_export/metadata.toml"), hashes[snapshot])
                if initial.setdefault(seed, points) != points:
                    raise CollectionError(f"{stem}: expected shared fresh initial design")

    runs = len(CASES) * len(design.meshes) * design.n_runs
    summary = dict(selected_meshes=list(design.meshes), bo_csv_files=runs,
                   gp_binary_files=runs, total_observations=runs * n)
    return {"summary": summary, "sha256": hashes}, files


def write_archive(output, report, files):
    """Recheck the exact bytes being packed and never replace an existing file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = output.open("xb")
    except FileExistsError as exc:
        raise CollectionError(f"refusing to overwrite {output}") from exc
    checksums = {}

    def add(name, data):
        digest = hashlib.sha256(data).hexdigest()
        if name in files and digest != report["sha256"][name]:
            raise CollectionError(f"{name} changed after validation")
        entry = tarfile.TarInfo(name)
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
        checksums[name] = {"sha256": digest, "bytes": len(data)}

    try:
        with stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for name, path in files.items():
                add(name, path.read_bytes())
            add("collection_report.json", json.dumps(report, indent=2).encode())
            add("checksums.json", json.dumps({"files": checksums}, indent=2).encode())
    except BaseException:
        output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meshes", nargs="+", help="Selected meshes (default: all four)")
    parser.add_argument("--study-dir", type=Path, help=f"Override {RESULTS_DIR.as_posix()}/{STUDY_NAME}")
    parser.add_argument("--archive", type=Path, help="Create a new .tar.gz after validation")
    args = parser.parse_args()
    try:
        design = StudyDesign(meshes=parse_meshes(args.meshes))
        report, files = validate_study(PROJECT, design=design, study_dir=args.study_dir)
        if args.archive:
            write_archive(args.archive, report, files)
        print(json.dumps(report["summary"], indent=2))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
