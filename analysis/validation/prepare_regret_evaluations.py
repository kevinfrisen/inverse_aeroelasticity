"""Prepare unchanged per-run BO recommendations for reference-like validation.

No simulations are started. The original reference trajectory remains fixed;
the validation solver uses its settings and the requested plate with the
7016-node aerodynamic mesh. Regret is approximated relative to the ideal reference value
zero, not relative to an assumed minimum of the approximate validation model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np

if __package__:
    from . import prepare_test_set as common
else:
    import prepare_test_set as common


DEFAULT_OUTPUT_NAME = "simple_regret_7000_plate20x40_run_best_mean"
# The recorded evaluation manifests identify the retired Julia evaluator by its file hash.
LOCAL_EVALUATOR_SHA256 = "7d6f98ea0e90e711de2ed63a49f2a26559c752123854d29a5e4f5014307bef41"
EXPERIMENT_TYPE = "bo_simple_regret_7000_plate20x40"
SUPPORTED_PLATES = ((20, 40), (10, 20), (4, 8))
CANDIDATE_OUTPUT_NAME = "simple_regret_7000_run_best_mean_candidate_config"
SELECTION_RULE = "minimum_low_mesh_mean_distance"
POINT_COLUMNS = ["point_index", "anchor_index", "variant_index", *common.PARAMETERS,
                 "point_id", "point_role"]
SOURCE_COLUMNS = [
    "dataset_id", "run_id", "source_case", "source_run_index", "source_seed",
    "source_evaluation", "source_bo_iteration", "source_file", "source_mean_distance",
    "source_distance", "selection_rule", "point_index", *common.PARAMETERS,
]
REGRET_DEFINITION = (
    "Approximate simple regret with respect to the original reference objective: "
    "J_7000(theta_recommended) - 0. The original reference optimum is zero by "
    "construction; the global minimum of J_7000 is unknown. The value at the "
    "reference parameters is a separate discretization control, not an optimum."
)


def select_recommendations(study, *, dataset_id):
    """Select each run's earliest minimum mean; retain all owners of duplicates."""
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("Require a nonempty dataset_id")
    groups = {}
    for row in study["sources"]:
        groups.setdefault((row["source_case"], int(row["seed"])), []).append(row)
    expected = {(run["case"], int(run["seed"])) for run in study["provenance"]}
    if len(expected) != len(study["provenance"]) or set(groups) != expected:
        raise ValueError("Source observations and unique BO run identities differ")
    lower, upper = np.asarray(study["lower"]), np.asarray(study["upper"])
    reference = np.asarray(study["reference_parameters"], dtype=float)
    points, lookup = [], {}

    def add_point(theta, role):
        values = tuple(float(value) for value in theta)
        if (len(values) != 4 or not np.isfinite(values).all()
                or np.any(np.asarray(values) < lower) or np.any(np.asarray(values) > upper)):
            raise ValueError("Invalid physical point")
        if values not in lookup:
            index = len(points) + 1
            lookup[values] = index
            points.append({"point_index": index, "anchor_index": index, "variant_index": 1,
                           **dict(zip(common.PARAMETERS, values)),
                           "point_id": common.point_id(values), "point_role": role})
        return lookup[values]

    # This control runs first, so its approximation error is available early.
    add_point(reference, "reference_control")
    recommendations = []
    for run in study["provenance"]:
        case, seed = run["case"], int(run["seed"])
        rows = groups[(case, seed)]
        means = np.asarray([float(row["mean_distance"]) for row in rows])
        if not np.isfinite(means).all() or np.any(means < 0):
            raise ValueError("Invalid source mean_distance")
        best = min(rows, key=lambda row: (float(row["mean_distance"]), int(row["evaluation"])))
        theta = [float(best[name]) for name in common.PARAMETERS]
        index = add_point(theta, "recommendation")
        recommendations.append({
            "dataset_id": dataset_id, "run_id": f"{case}_{seed}", "source_case": case,
            "source_run_index": int(run["run_index"]), "source_seed": seed,
            "source_evaluation": int(best["evaluation"]),
            "source_bo_iteration": int(best["bo_iteration"]),
            "source_file": best["source_file"], "source_mean_distance": float(best["mean_distance"]),
            "source_distance": float(best["distance"]), "selection_rule": SELECTION_RULE,
            "point_index": index, **dict(zip(common.PARAMETERS, theta)),
        })
    return points, recommendations


def validation_profile(structure_elements):
    """Select an explicit evaluator profile without changing existing inputs."""
    try:
        plate = tuple(structure_elements)
    except TypeError as error:
        raise ValueError("Use structure_elements (20,40), (10,20) or (4,8)") from error
    if (plate not in SUPPORTED_PLATES
            or any(not isinstance(value, int) or isinstance(value, bool) for value in plate)):
        raise ValueError("Use structure_elements (20,40), (10,20) or (4,8)")
    suffix = f"plate{plate[0]}x{plate[1]}"
    return {
        "experiment_type": f"bo_simple_regret_7000_{suffix}",
        "default_output_name": f"simple_regret_7000_{suffix}_run_best_mean",
        "structure_elements": list(plate),
        "settings_mode": ("reference_except_aerodynamic_mesh" if plate == (20, 40)
                          else "reference_except_aerodynamic_mesh_and_plate"),
    }


def solver_config_source_inputs(study_root, config_file, mesh):
    """Pin the actual candidate configuration used by the ongoing local set."""
    root, path = Path(study_root).resolve(), Path(config_file).resolve()
    source = tomllib.loads(path.read_text(encoding="utf-8"))
    evaluation_path = path.parent / "evaluation_manifest.toml"
    evaluation = tomllib.loads(evaluation_path.read_text(encoding="utf-8"))
    if (Path(source["study_root"]).resolve() != root or source.get("n_points") != 300
            or source.get("dataset_id") != "test_set_7000_run_best_neighbors3_norm_radius0p01"
            or evaluation.get("config_sha256") != common.file_hash(path)
            or evaluation.get("target") != "mean_distance"):
        raise ValueError("Expected the signed 300-point run-local candidate configuration")
    for label, expected_path, evaluation_key in (
        ("study_manifest", root / "study_manifest.bin", "source_manifest_sha256"),
        ("reference", root / "reference_deformation.bin", "reference_sha256"),
        ("candidate_mesh", Path(mesh).resolve(), "candidate_mesh_sha256"),
    ):
        if (Path(source[f"{label}_file"]).resolve() != expected_path
                or source[f"{label}_sha256"] != common.file_hash(expected_path)
                or evaluation.get(evaluation_key) != source[f"{label}_sha256"]):
            raise ValueError(f"Source solver configuration differs: {label}")
    for label in ("test_points", "selection_manifest"):
        if common.file_hash(source[f"{label}_file"]) != source[f"{label}_sha256"]:
            raise ValueError(f"Source configuration has changed: {label}")
    if evaluation.get("points_sha256") != source["test_points_sha256"]:
        raise ValueError("Source evaluation point digest differs")
    if evaluation.get("evaluator_sha256") != LOCAL_EVALUATOR_SHA256:
        raise ValueError("SHA256 mismatch for the archived local validation evaluator")
    return {
        "solver_config_source": {"file": path.as_posix(), "sha256": common.file_hash(path)},
        "solver_config_evaluation_manifest": {
            "file": evaluation_path.as_posix(), "sha256": common.file_hash(evaluation_path)},
    }


def build(study_root=common.DEFAULT_STUDY, output=None, *, mesh=common.DEFAULT_MESH,
          structure_elements=(20, 40), solver_config_source=None):
    profile = validation_profile(structure_elements)
    root = Path(study_root).resolve()
    if solver_config_source is not None:
        if profile["structure_elements"] != [4, 8]:
            raise ValueError("The source candidate configuration requires --structure-elements 4 8")
        profile.update(experiment_type="bo_simple_regret_7000_candidate_config",
                       settings_mode="source_study_candidate", default_output_name=CANDIDATE_OUTPUT_NAME)
    output = (root / profile["default_output_name"] if output is None else Path(output)).resolve()
    study = common.load_study(root)
    mesh = common.validation_mesh(mesh)
    points, recommendations = select_recommendations(study, dataset_id=output.name)
    paths = {
        "study_manifest": root / "study_manifest.bin", "reference": root / "reference_deformation.bin",
        "candidate_mesh": mesh, "seeds": root / "seeds.csv",
        "repeat_settings": root / "repeat_settings.toml",
    }
    inputs = {label: {"file": path.as_posix(), "sha256": common.file_hash(path)}
              for label, path in paths.items()}
    if solver_config_source is not None:
        inputs.update(solver_config_source_inputs(root, solver_config_source, mesh))
    settings = tomllib.loads(paths["repeat_settings"].read_text(encoding="utf-8"))
    if settings.get("reference_sha256") != inputs["reference"]["sha256"]:
        raise ValueError("Reference SHA256 differs from repeat_settings.toml")
    solver = settings["solver"]
    if solver["reference_structure_elements"] != [20, 40]:
        raise ValueError("Expected the original (20,40) reference plate")
    analysis = {
        "n_runs": len(recommendations), "n_points": len(points), "n_reference_controls": 1,
        "n_unique_recommendations": len({row["point_index"] for row in recommendations}),
        "runs_by_case": dict(Counter(row["source_case"] for row in recommendations)),
        "selection_rule": SELECTION_RULE, "perturbations": False,
    }
    payloads = {
        "test_points.csv": common.csv_bytes(points, POINT_COLUMNS),
        "source_points.csv": common.csv_bytes(recommendations, SOURCE_COLUMNS),
        "selection_analysis.json": (json.dumps(analysis, indent=2, sort_keys=True) + "\n").encode(),
    }
    manifest = {
        "format_version": 1, "experiment_type": profile["experiment_type"], "dataset_id": output.name,
        "study_root": root.as_posix(), "density": "low", "parameter_names": common.PARAMETERS,
        "lower_bounds": study["lower"].tolist(), "upper_bounds": study["upper"].tolist(),
        "reference_parameters": study["reference_parameters"].tolist(),
        **analysis, "runs_per_case": study["runs_per_case"],
        "selection": "Earliest minimum low-mesh CSV mean_distance per (case, seed); all 125 observations; no target threshold",
        "selection_uses_validation_results": False,
        "owner_mapping": "source_points.csv preserves every BO run; equal physical points share one solve",
        "reference_control_point_index": 1, "structure_elements": profile["structure_elements"],
        "settings_mode": profile["settings_mode"],
        "reference_solver": {
            "joint_iterations": solver["reference_joint_iterations"],
            "causal_iterations": solver["causal_iterations"],
            "residual_sigmas": [1.0, 1.0, 1.0],
            "matern_smoothness": solver["reference_matern_smoothness"],
            "initial_material_parameters": study["reference_parameters"].tolist(),
            "observation_elements": solver["observation_elements"],
            "time_steps": solver["time_steps"], "time_step_size": solver["time_step_size"],
        },
        "regret_baseline": 0.0, "regret_kind": "approximate_reference_simple_regret",
        "regret_definition": REGRET_DEFINITION, "distance_definition": common.DISTANCE_DEFINITION,
        "inputs": inputs, "source_runs": study["provenance"],
        "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in payloads.items()},
    }
    if solver_config_source is not None:
        manifest["evaluation_solver"] = {
            "configuration_source": "Unmodified scientific.settings from the source BO study, exactly as in the 300-point evaluator",
            "structure_elements": solver["candidate_structure_elements"],
            "joint_iterations": solver["joint_iterations"],
            "causal_iterations": solver["causal_iterations"],
            "residual_sigmas": solver["candidate_residual_sigmas"],
            "matern_tau": solver["candidate_matern_tau"],
            "matern_range": solver["candidate_matern_range"],
            "matern_smoothness": solver["candidate_matern_smoothness"],
            "initial_material_parameters": solver["initial_material_parameters"],
            "observation_elements": solver["observation_elements"],
            "time_steps": solver["time_steps"], "time_step_size": solver["time_step_size"],
        }
    payloads["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    config = {
        "format_version": 1, "experiment_type": profile["experiment_type"], "dataset_id": output.name,
        "study_root": root.as_posix(),
        **{f"{label}_{field}": value for label in ("study_manifest", "reference", "candidate_mesh")
           for field, value in inputs[label].items()},
        **{f"{label}_file": (output / filename).as_posix()
           for label, filename in (("test_points", "test_points.csv"), ("source_points", "source_points.csv"),
                                   ("selection_manifest", "manifest.json"))},
        **{f"{label}_sha256": hashlib.sha256(payloads[filename]).hexdigest()
           for label, filename in (("test_points", "test_points.csv"), ("source_points", "source_points.csv"),
                                   ("selection_manifest", "manifest.json"))},
        "n_points": len(points), "n_runs": len(recommendations), "runs_per_case": study["runs_per_case"],
        "parameter_names": common.PARAMETERS, "lower_bounds": study["lower"].tolist(),
        "upper_bounds": study["upper"].tolist(), "reference_parameters": study["reference_parameters"].tolist(),
        "selection_rule": SELECTION_RULE, "structure_elements": profile["structure_elements"],
        "settings_mode": profile["settings_mode"], "reference_control_point_index": 1,
        "regret_baseline": 0.0, "regret_kind": "approximate_reference_simple_regret",
        "regret_definition": REGRET_DEFINITION, "distance_definition": common.DISTANCE_DEFINITION,
    }
    if solver_config_source is not None:
        config.update({f"{label}_{field}": value
                       for label in ("solver_config_source", "solver_config_evaluation_manifest")
                       for field, value in inputs[label].items()})
    payloads["config.toml"] = "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n"
                                      for key, value in config.items()).encode()
    # Check the complete bundle before writing any file, including after a run.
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
    parser.add_argument("--structure-elements", type=int, nargs=2, default=(20, 40),
                        metavar=("NX", "NY"), help="Validation plate: 20 40 (default), 10 20 or 4 8")
    parser.add_argument("--solver-config-source", type=Path,
                        help="Reuse the exact signed 300-point candidate solver configuration; requires --structure-elements 4 8")
    args = parser.parse_args(argv)
    try:
        result = build(**vars(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
