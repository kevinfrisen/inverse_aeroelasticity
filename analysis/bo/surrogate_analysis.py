"""Validate BO histories and compute paired scores from the saved GP models."""
from dataclasses import dataclass
from io import BytesIO
from math import erf
from pathlib import Path
from statistics import NormalDist
import re
import tomllib
import numpy as np
import pandas as pd

from ..paths import DESIGN
from .portable_gp import (
    GP_PARAMETER_COLUMNS,
    ard_rbf_covariance,
    discover_bo_exports,
    load_gp_pair,
    load_portable_gp,
    predict_latent_gp,
)
from .spatial_coverage import analyze_spatial_coverage

RUN_KEYS = ["master_seed", "seed"]
METHOD_DISPLAY_NAMES = {"Case 1": "Standard BO", "Case 2": "Our Method"}
BO_METRICS = (
    ("best_mean_distance", "Mean trajectory: best error found so far"),
    ("best_distance", "Actual observation: lowest objective value so far"),
)

@dataclass(frozen=True)
class AnalysisConfig:
    study_root: Path
    density: str = "low"
    reference_study_root: Path | None = None
    msll_reference_seed: int = 146899644
    gp_plot_exclusions: frozenset = frozenset()
    variance_seed: int | None = None

    @property
    def reference_root(self):
        if self.reference_study_root is None:
            raise ValueError("Set reference_study_root to the fixed GP calibration study for MSLL.")
        return Path(self.reference_study_root)


GP_SCORE_METRICS = (
    ("error", "ME", "distance units"),
    ("absolute_error", "MAE", "distance units"),
    ("msll", "MSLL", "relative to common Gaussian reference"),
    ("nlpd", "NLPD", "nats"),
    ("crps", "CRPS", "distance units"),
    ("prior_mean_distance", "Prior distance", "distance units"),
)


_gp_metrics_by_label = {label: (column, label, units) for column, label, units in GP_SCORE_METRICS}


GP_DIFFERENCE_METRICS = tuple(_gp_metrics_by_label[label] for label in ("MAE", "NLPD", "MSLL", "CRPS", "ME"))


GP_PLOT_METRICS = tuple(_gp_metrics_by_label[label] for label in ("ME", "MAE", "NLPD", "CRPS"))


GP_DIFFERENCE_PLOT_METRICS = GP_PLOT_METRICS


METHODS = ("Case 1", "Case 2")


def gaussian_nlpd(y, mean, variance):
    y, mean, variance = np.broadcast_arrays(
        np.asarray(y, dtype=float),
        np.asarray(mean, dtype=float),
        np.asarray(variance, dtype=float),
    )
    if not (np.isfinite(y).all() and np.isfinite(mean).all() and np.isfinite(variance).all()):
        raise ValueError("NLPD inputs must be finite.")
    if (variance <= 0).any():
        raise ValueError("NLPD requires strictly positive predictive variances.")
    return 0.5 * (
        np.log(2.0 * np.pi * variance) + np.square(y - mean) / variance
    )


def gaussian_crps(y, mean, variance):
    y, mean, variance = np.broadcast_arrays(
        np.asarray(y, dtype=float),
        np.asarray(mean, dtype=float),
        np.asarray(variance, dtype=float),
    )
    if not (np.isfinite(y).all() and np.isfinite(mean).all() and np.isfinite(variance).all()):
        raise ValueError("CRPS inputs must be finite.")
    if (variance < 0).any():
        raise ValueError("CRPS requires non-negative predictive variances.")

    positive = variance > 0
    sigma = np.sqrt(variance)
    safe_sigma = np.where(positive, sigma, 1.0)
    z = (y - mean) / safe_sigma
    phi = np.exp(-0.5 * np.square(z)) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + np.vectorize(erf, otypes=[float])(z / np.sqrt(2.0)))
    positive_result = sigma * (
        z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi)
    )
    return np.where(positive, positive_result, np.abs(y - mean))


def gp_test_keys(test_frame):
    """Use immutable high-mesh point IDs, retaining legacy collector compatibility."""
    if "point_index" in test_frame:
        return ["point_index"]
    return (["source"] if "source" in test_frame else []) + [*RUN_KEYS, "evaluation"]


def gp_test_target_column(test_frame):
    """Use explicit mean-trajectory labels; legacy random-search distance is f1."""
    return "mean_distance" if "mean_distance" in test_frame.columns else "distance"


def align_gp_test_scores(points, gp_seed, test_frame, methods=None):
    """Strictly align available or explicitly requested methods to held-out targets."""
    keys = gp_test_keys(test_frame)
    if len(test_frame) < 2 or test_frame[keys].isna().any().any():
        raise ValueError("At least two test points with complete keys are required.")
    if test_frame.duplicated(keys).any():
        raise ValueError("Duplicate canonical test-point keys.")
    canonical = test_frame.set_index(keys)
    expected = canonical.index
    selected = points.loc[points["gp_seed"].eq(gp_seed)]
    available = set(selected["method"])
    if not available or not available.issubset(METHODS):
        raise ValueError(f"GP seed {gp_seed}: missing or unknown method.")
    requested = tuple(method for method in METHODS if method in available) if methods is None else tuple(methods)
    if not requested or len(set(requested)) != len(requested) or not set(requested).issubset(available):
        raise ValueError(f"GP seed {gp_seed}: requested methods are unavailable or repeated.")
    aligned = {}
    audit = {"GP seed": int(gp_seed), "Test points": len(expected)}
    for method in requested:
        frame = selected.loc[selected["method"].eq(method)]
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"{method}: incomplete or duplicate test-point keys.")
        frame = frame.set_index(keys)
        missing = expected.difference(frame.index)
        extra = frame.index.difference(expected)
        if len(missing) or len(extra):
            raise ValueError(
                f"{method}: test-point keys differ (missing={len(missing)}, extra={len(extra)})."
            )
        audit[f"{method} reordered"] = not frame.index.equals(expected)
        frame = frame.reindex(expected)
        # Coordinates and target were copied directly from this test source;
        # exact equality catches mismatched rows even if their IDs agree.
        if not np.array_equal(
            frame[GP_PARAMETER_COLUMNS].to_numpy(dtype=float),
            canonical[GP_PARAMETER_COLUMNS].to_numpy(dtype=float),
        ):
            raise ValueError(f"{method}: test coordinates disagree with their keys.")
        if not np.array_equal(frame["target"].to_numpy(), canonical[gp_test_target_column(test_frame)].to_numpy()):
            raise ValueError(f"{method}: test targets disagree with their keys.")
        score_columns = [column for column, _, _ in GP_SCORE_METRICS]
        numeric_columns = [*GP_PARAMETER_COLUMNS, "target", "predictive_mean", "prior_mean",
                           "score_variance", "baseline_nlpd", *score_columns]
        if not np.isfinite(frame[numeric_columns].to_numpy(dtype=float)).all():
            raise ValueError(f"{method}: non-finite predictions or point scores.")
        if not np.allclose(frame["msll"], frame["nlpd"] - frame["baseline_nlpd"],
                           rtol=1e-12, atol=1e-12):
            raise ValueError(f"{method}: inconsistent pointwise MSLL scores.")
        aligned[method] = frame
    if len(aligned) == len(METHODS):
        case1, case2 = aligned["Case 1"], aligned["Case 2"]
        if not case1.index.equals(case2.index):
            raise ValueError("Case 1 and Case 2 test-point order differs after alignment.")
        if not np.array_equal(case1["baseline_nlpd"].to_numpy(), case2["baseline_nlpd"].to_numpy()):
            raise ValueError("MSLL requires the same Gaussian reference in both cases.")
    audit["Keys / coordinates / targets / reference"] = "all matched"
    return aligned, audit


def pair_gp_test_scores(points, gp_seed, test_frame):
    """Retain strict paired alignment for comparisons that require both methods."""
    aligned, audit = align_gp_test_scores(points, gp_seed, test_frame, methods=METHODS)
    return aligned["Case 1"], aligned["Case 2"], audit


def gp_cohort_info(points):
    """Describe method-specific fitted-GP cohorts and their paired intersection."""
    if points.empty or points[["gp_seed", "method"]].isna().any().any():
        raise ValueError("A GP cohort requires complete method and seed identifiers.")
    if set(points["method"]) != set(METHODS):
        raise ValueError("Both GP methods must have at least one available fitted seed.")
    seeds = {
        method: set(points.loc[points["method"].eq(method), "gp_seed"].astype(int))
        for method in METHODS
    }
    counts = {method: len(method_seeds) for method, method_seeds in seeds.items()}
    paired_seeds = sorted(seeds["Case 1"] & seeds["Case 2"])
    # Plot legends show method names only; cohort sizes remain in audit output.
    labels = {method: METHOD_DISPLAY_NAMES[method] for method in METHODS}
    tag = (
        str(counts["Case 1"]) if len(set(counts.values())) == 1
        else f"case1_{counts['Case 1']}_case2_{counts['Case 2']}"
    )
    description = "; ".join(
        f"{labels[method]} (n={counts[method]})" for method in METHODS
    )
    return {
        "seeds": seeds, "paired_seeds": paired_seeds, "labels": labels,
        "tag": tag, "description": description,
    }


T95_BY_DF = (
    np.nan, 12.706204736174728, 4.30265272974946, 3.1824463052837078,
    2.7764451051977934, 2.570581835636314, 2.446911851144969, 2.364624251592784,
    2.306004135204166, 2.2621571627982044, 2.228138851986274, 2.2009851600916384,
    2.1788128296672284, 2.160368656462792, 2.1447866879178035, 2.1314495455597746,
    2.119905299221254, 2.1098155778333165, 2.1009220402410382, 2.0930240544083096,
    2.0859634472658644, 2.07961384472768, 2.0738730679040263, 2.068657610419048,
    2.063898561628025, 2.0595385527532977, 2.0555294386428726, 2.051830516480285,
    2.0484071417952445, 2.045229642132704, 2.0422724563012378, 2.0395134463964086,
    2.0369333434601016, 2.034515297449338, 2.0322445093177195, 2.0301079282503434,
    2.02809400098045, 2.02619246302911, 2.0243941639119694, 2.0226909200367604,
    2.0210753903062737, 2.019540970441375, 2.018081702818444, 2.016692199227823,
    2.015367574443764, 2.014103388880846, 2.0128955989194295, 2.011740513729765,
    2.0106347576242323, 2.009575237129228,
)


def student_t_mean_interval(values, axis=0):
    """Mean and 95% Student-t interval across the available 1..50 GP seeds."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Student-t intervals require finite, non-empty values.")
    n = values.shape[axis]
    mean = values.mean(axis=axis)
    if n == 1:
        missing = np.full_like(np.asarray(mean, dtype=float), np.nan, dtype=float)
        return mean, missing, missing
    if not 2 <= n <= 50:
        raise ValueError(f"This study supports up to 50 fitted GP seeds, received {n}.")
    standard_error = values.std(axis=axis, ddof=1) / np.sqrt(n)
    radius = T95_BY_DF[n - 1] * standard_error
    return mean, mean - radius, mean + radius


def interpret_gp_difference(label, low, high):
    if not np.isfinite([low, high]).all():
        return "At least two fitted GP seeds are required for an interval"
    if label == "ME":
        if high < 0:
            return "Case 1 has a more negative ME; no automatic advantage"
        if low > 0:
            return "Case 1 has a more positive ME; no automatic advantage"
        return "No resolved difference in mean signed error"
    if high < 0:
        return "Advantage Case 1"
    if low > 0:
        return "Advantage Case 2"
    return "No clear difference at the 95% level"


def evaluate_gp_exports(exports, experiment, reference, test_frame, *, test_identity=None):
    """Score fixed latent GPs on the same held-out targets and MSLL reference."""
    if set(exports) != {"Case 1", "Case 2"}:
        raise ValueError("Exactly Case 1 and Case 2 export mappings are required")
    seeds1, seeds2 = set(exports["Case 1"]), set(exports["Case 2"])
    if not seeds1 or seeds1 != seeds2:
        raise ValueError(f"{experiment}: GP seeds must be complete and paired")
    reference_mean, reference_variance = float(reference["mean"]), float(reference["variance"])
    if not np.isfinite([reference_mean, reference_variance]).all() or reference_variance <= 0:
        raise ValueError("MSLL reference must have a finite mean and positive variance")
    if int(reference["n"]) < 2:
        raise ValueError("MSLL reference requires at least two training observations")
    target = test_frame[gp_test_target_column(test_frame)].to_numpy(dtype=float)
    baseline_nlpd = gaussian_nlpd(target, reference_mean, reference_variance)
    frames, audit = [], []
    for seed in sorted(seeds1):
        pair = load_gp_pair(exports, seed)
        metadata = pair["Case 1"]["metadata"]
        for field in ("parameter_names", "lower_bounds", "upper_bounds", "reference_parameters"):
            if metadata[field] != reference["metadata"][field]:
                raise ValueError(f"{experiment}, GP seed {seed}: reference domain differs in {field}")
        lower = np.asarray(metadata["lower_bounds"], dtype=float)
        upper = np.asarray(metadata["upper_bounds"], dtype=float)
        X_test = (test_frame[GP_PARAMETER_COLUMNS].to_numpy(dtype=float) - lower) / (upper - lower)
        if ((X_test < 0) | (X_test > 1)).any():
            raise ValueError(f"{experiment}, GP seed {seed}: test point outside GP domain")
        for method, gp in pair.items():
            minimum_squared_distance = np.sum(
                (X_test[:, None, :] - gp["X"][None, :, :]) ** 2, axis=2,
            ).min(axis=1)
            overlaps = minimum_squared_distance <= 1e-24
            if overlaps.any():
                evaluations = test_frame.loc[overlaps, gp_test_keys(test_frame)[-1]].tolist()
                raise ValueError(f"{experiment}, {method}, seed {seed}: test/training overlap {evaluations}")
            mean, latent_variance = predict_latent_gp(gp, X_test)
            if (latent_variance <= 0.0).any():
                raise ValueError(
                    f"{experiment}, {method}, seed {seed}: "
                    "non-positive held-out latent variance from the Julia GP"
                )
            label_columns = [column for column in ("mean_distance", "distance", "evaluation", "seed", "master_seed", "source", "selection_group") if column in test_frame and column not in gp_test_keys(test_frame)]
            frame = test_frame[[*gp_test_keys(test_frame), *GP_PARAMETER_COLUMNS, *label_columns]].copy()
            frame["experiment"] = experiment
            frame["gp_seed"] = int(seed)
            frame["method"] = method
            frame["target"] = target
            frame["predictive_mean"] = mean
            # The prior constant belongs to this saved GP, not the common MSLL baseline.
            frame["prior_mean"] = gp["mean_value"]
            frame["prior_mean_distance"] = np.abs(mean - gp["mean_value"])
            frame["latent_variance"] = latent_variance
            frame["score_variance"] = latent_variance
            frame["error"] = mean - target
            frame["absolute_error"] = np.abs(frame["error"])
            frame["nlpd"] = gaussian_nlpd(target, mean, latent_variance)
            frame["crps"] = gaussian_crps(target, mean, latent_variance)
            frame["baseline_nlpd"] = baseline_nlpd
            frame["msll"] = frame["nlpd"] - baseline_nlpd
            frames.append(frame)
            audit.append({
                "Experiment": experiment, "GP seed": int(seed), "Method": method,
                "Training points": len(gp["X"]), "Test points": len(target),
                "Minimum train/test distance": float(np.sqrt(minimum_squared_distance.min())),
                "Overlap count": int(overlaps.sum()), "Export": str(exports[method][seed]),
                "GP reconstruction": gp["reconstruction"],
                "Noise model": gp["noise_model"],
                "Mean value": gp["mean_value"],
                **{
                    f"ell_{name}": float(length_scale)
                    for name, length_scale in zip(
                        GP_PARAMETER_COLUMNS, gp["length_scales"]
                    )
                },
                "signal_variance": gp["signal_variance"],
                # Final training likelihood noise, excluding numerical jitter.
                # Case 2 has no single fitted noise parameter: summarize its
                # supplied variances arithmetically over all final observations.
                "noise_variance": (
                    float(gp["metadata"]["shared_noise_variance"])
                    if gp["noise_model"] == "shared_fitted"
                    else float(gp["training"]["effective_noise_variance"].mean())
                ),
                "Used jitter": gp["gp_jitter"],
                "Reference GP seed": int(reference["seed"]), "Reference points": int(reference["n"]),
            })
    return pd.concat(frames, ignore_index=True), pd.DataFrame(audit)


def standardized_residual_groups(points, test_frame):
    cohort = gp_cohort_info(points)
    for gp_seed in sorted(set.union(*cohort["seeds"].values())):
        aligned, _ = align_gp_test_scores(points, gp_seed, test_frame)
        for method, frame in aligned.items():
            z = (frame["target"].to_numpy(dtype=float) -
                 frame["predictive_mean"].to_numpy(dtype=float)) / np.sqrt(
                     frame["score_variance"].to_numpy(dtype=float)
                 )
            yield int(gp_seed), method, frame, z


def read_live_csv(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    last_newline = raw.rfind(b"\n")
    if last_newline < 0:
        raise ValueError(f"CSV does not contain a complete line yet: {path}")
    complete_rows = raw[: last_newline + 1]
    return pd.read_csv(
        BytesIO(complete_rows), encoding="utf-8-sig", float_precision="round_trip",
    )


def validate_bobyqa_export_metadata(metadata, directory, case, seed):
    """Require the fresh study's fitted model settings, without refitting it."""
    directory = Path(directory)
    fit = DESIGN["hyperparameters"]
    expected = {
        "case": case, "seed": int(seed), "n_observations": DESIGN["final_gp_observations"],
        "hyperparameter_optimization": "wide_bounds_log_space_bobyqa",
        "hyperparameter_optimizer": fit["optimizer"], "hyperparameter_starts": fit["starts"],
        "hyperparameter_maxeval": fit["maxeval_per_start"],
        "hyperparameter_refit_interval": fit["refit_interval"],
        "hyperparameter_seed": int(seed),
        "hyperparameter_start_rng": "mersenne_twister_run_seed_observation_count_v1",
        "hyperparameter_initialization": "fresh_initial_data_then_same_run_incumbent",
        "hyperparameter_initial_step": fit["initial_step"],
        "hyperparameter_xtol_rel": fit["xtol_rel"], "hyperparameter_ftol_rel": fit["ftol_rel"],
        "noise_model": "shared_fitted" if case == "case1" else "per_observation",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Unexpected {key}: {directory}; expected {value!r}")
    bounds = tuple(metadata.get("hyperparameter_bounds", ()))
    if bounds != tuple(fit["bounds"]):
        raise ValueError(f"Unexpected fitting bounds {bounds}: {directory}")
    parameters = list(metadata["length_scales"]) + [metadata["signal_variance"]]
    if case == "case1":
        parameters.append(metadata["shared_noise_variance"])
    parameters = np.asarray(parameters, dtype=float)
    if (not np.isfinite(parameters).all()
            or np.any(parameters < bounds[0] * (1 - 1e-12))
            or np.any(parameters > bounds[1] * (1 + 1e-12))):
        raise ValueError(f"Optimized GP parameters lie outside their fitting bounds: {directory}")
    snapshot_hash = metadata.get("snapshot_sha256", "")
    if re.fullmatch(r"[0-9a-f]{64}", snapshot_hash) is None:
        raise ValueError(f"Missing or invalid GP snapshot checksum: {directory}")
    # Portable exports also work without Julia binaries. If a downloaded
    # snapshot is present, verify that it belongs to these exported data.
    snapshot = directory.parent / f"{case}_{int(seed)}_final_gp.bin"
    if snapshot.is_file():
        import hashlib
        with snapshot.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != snapshot_hash:
                raise ValueError(f"Snapshot checksum disagrees with the GP export: {snapshot}")


REQUIRED_NUMERIC_COLUMNS = {
    "master_seed", "seed", "evaluation", "distance", "mean_distance",
    "best_mean_distance", "best_distance", "incumbent_mean_distance", "distance_variance",
}


def load_method_study(
    method: str, directory: Path, bo_gp_seeds, *, evaluations=DESIGN["final_gp_observations"]
) -> pd.DataFrame:
    """Load one complete CSV per seeded GP and verify the recorded incumbents."""
    prefix = method.lower().replace(" ", "")
    directory = Path(directory)
    frames = []
    for seed in sorted(set(bo_gp_seeds)):
        path = directory / f"{prefix}_{seed}.csv"
        frame = read_live_csv(path)
        if len(frame) != evaluations:
            raise ValueError(f"Expected {evaluations} completed evaluations: {path}")
        missing = (REQUIRED_NUMERIC_COLUMNS | {"phase"}).difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for column in REQUIRED_NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[list(REQUIRED_NUMERIC_COLUMNS)].to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: non-finite CSV values")
        if not frame["seed"].eq(int(seed)).all() or frame["master_seed"].nunique() != 1:
            raise ValueError(f"{path}: unexpected seed or mixed master seeds")
        if not np.array_equal(frame["evaluation"].to_numpy(), np.arange(1, evaluations + 1)):
            raise ValueError(f"{path}: missing, duplicated, or unordered evaluations")
        frame["method"] = method
        frame["source_file"] = str(path)
        frame["_mtime_ns"] = path.stat().st_mtime_ns
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No study CSV files found: {directory}")
    result = pd.concat(frames, ignore_index=True)
    result[["master_seed", "seed", "evaluation"]] = result[
        ["master_seed", "seed", "evaluation"]
    ].astype("int64")
    # Reconstruct both metrics from the evaluated rows, including the earliest
    # observation in a tie, and check that the CSV incumbents agree.
    for run_key, run in result.groupby(["master_seed", "seed"], sort=False):
        observed = run["distance"].to_numpy(dtype=float)
        mean_distance = run["mean_distance"].to_numpy(dtype=float)
        if (observed < 0).any() or (mean_distance < 0).any() or (run["distance_variance"] < 0).any():
            raise ValueError(f"{method}, run {run_key}: negative distances/variances")
        best_found = np.minimum.accumulate(mean_distance)
        previous_best = np.r_[np.inf, np.minimum.accumulate(observed)[:-1]]
        is_record = observed < previous_best
        chosen_index = np.maximum.accumulate(np.where(is_record, np.arange(len(run)), 0))
        chosen_mean = mean_distance[chosen_index]
        for column, reconstructed in (
            ("best_mean_distance", best_found),
            ("best_distance", np.minimum.accumulate(observed)),
            ("incumbent_mean_distance", chosen_mean),
        ):
            if not np.allclose(run[column], reconstructed, rtol=1e-9, atol=1e-12):
                raise ValueError(f"{method}, run {run_key}: inconsistent column {column}")
            result.loc[run.index, column] = reconstructed
    result["selection_gap"] = result["incumbent_mean_distance"] - result["best_mean_distance"]
    return result


def validate_study_design(study_root):
    """Match the saved run settings against the corresponding study design fields."""
    path = Path(study_root) / "repeat_settings.toml"
    with path.open("rb") as stream:
        saved = tomllib.load(stream)

    # Archived studies can omit newer fields such as the random-search settings.
    required = {
        None: ("study", "fresh_candidate_observations", "imported_gp_states",
               "n_initial", "n_iterations"),
        "hyperparameters": ("optimizer", "starts", "maxeval_per_start"),
        "acquisition": ("keep_best_unmodified_sobol",),
    }
    for section, keys in required.items():
        expected = DESIGN if section is None else DESIGN[section]
        actual = saved if section is None else saved.get(section)
        if not isinstance(actual, dict):
            raise ValueError(f"{path}: missing or invalid [{section}] section")
        for key in keys:
            value = actual.get(key)
            if value != expected[key] or type(value) is not type(expected[key]):
                field = f"{section}.{key}" if section else key
                raise ValueError(f"{path}: expected {field}={expected[key]!r}, found {value!r}")
    return saved


def prepare_study(config):
    GP_STUDY_ROOT = Path(config.study_root)
    DENSITY = config.density
    VARIANCE_SEED = config.variance_seed
    validate_study_design(GP_STUDY_ROOT)
    STUDY_DIRECTORIES = {method: GP_STUDY_ROOT / method.lower().replace(' ', '') / DENSITY for method in METHODS}
    BO_EXPORT_DIRECTORIES = STUDY_DIRECTORIES
    BO_GP_EXPORTS = {method: discover_bo_exports(method.lower().replace(' ', ''), directory) for method, directory in BO_EXPORT_DIRECTORIES.items()}
    bo_gp_seeds = sorted(set(BO_GP_EXPORTS['Case 1']) & set(BO_GP_EXPORTS['Case 2']))
    if not bo_gp_seeds:
        raise ValueError(f'No paired completed GP exports found in {GP_STUDY_ROOT}.')
    planned_runs = DESIGN["runs_per_case_and_mesh"]
    if len(bo_gp_seeds) > planned_runs:
        raise ValueError(f"Found more than {planned_runs} paired runs in {GP_STUDY_ROOT}.")
    unpaired_count = len(set(BO_GP_EXPORTS['Case 1']) ^ set(BO_GP_EXPORTS['Case 2']))
    BO_GP_EXPORTS = {method: {seed: exports[seed] for seed in bo_gp_seeds} for method, exports in BO_GP_EXPORTS.items()}
    BO_GP_METADATA = {}
    for method, exports in BO_GP_EXPORTS.items():
        case = method.lower().replace(' ', '')
        for seed, directory in exports.items():
            metadata = tomllib.loads((directory / 'metadata.toml').read_text(encoding='utf-8'))
            validate_bobyqa_export_metadata(metadata, directory, case, seed)
            csv_file = BO_EXPORT_DIRECTORIES[method] / f'{case}_{seed}.csv'
            if not csv_file.is_file():
                raise FileNotFoundError(f'Download the completed run CSV alongside its GP: {csv_file}')
            BO_GP_METADATA[method, seed] = metadata
    KERNEL_FIT_BOUNDS = tuple(next(iter(BO_GP_METADATA.values()))['hyperparameter_bounds'])
    if VARIANCE_SEED is None:
        VARIANCE_SEED = bo_gp_seeds[0]
    if VARIANCE_SEED not in bo_gp_seeds:
        raise ValueError(f'Diagnostic seed {VARIANCE_SEED} is not among the downloaded paired GPs.')
    study_data = pd.concat([load_method_study(method, directory, bo_gp_seeds) for method, directory in STUDY_DIRECTORIES.items()], ignore_index=True)
    run_presence = study_data.groupby(RUN_KEYS, observed=True)['method'].nunique()
    paired_run_keys = run_presence[run_presence.eq(len(STUDY_DIRECTORIES))].index.to_frame(index=False)
    if paired_run_keys.empty:
        raise ValueError('No paired Case 1 / Case 2 runs found.')
    paired_data = study_data.merge(paired_run_keys, on=RUN_KEYS, how='inner')
    n_paired_runs = len(paired_run_keys)
    run_end = paired_data.groupby(['method', *RUN_KEYS], observed=True)['evaluation'].max().unstack('method')
    common_budget = int(run_end.min(axis=1).min())
    paired_data = paired_data.loc[paired_data['evaluation'] <= common_budget].copy()
    expected_coverage_index = pd.MultiIndex.from_product([list(STUDY_DIRECTORIES), range(1, common_budget + 1)], names=['method', 'evaluation'])
    coverage = paired_data.groupby(['method', 'evaluation'], observed=True).size().reindex(expected_coverage_index, fill_value=0)
    if not coverage.eq(n_paired_runs).all():
        raise ValueError('The paired run cohort is not constant across the shared budget.')
    phase_by_evaluation = paired_data.groupby('evaluation')['phase']
    if not phase_by_evaluation.nunique(dropna=False).eq(1).all():
        raise ValueError('The paired runs have different BO start points.')
    phases = phase_by_evaluation.first().reindex(range(1, common_budget + 1))
    if not phases.isin(['initial', 'bo']).all():
        raise ValueError('Unknown optimization phase in the study CSV files.')
    initial_count = int(phases.eq('initial').sum())
    if not (phases.iloc[:initial_count].eq('initial').all() and phases.iloc[initial_count:].eq('bo').all()):
        raise ValueError('The initial design must precede adaptive BO.')
    bo_start = initial_count + 1 if initial_count < common_budget else None
    study_overview = pd.DataFrame({'paired runs': n_paired_runs, 'Evaluations': common_budget, 'Mesh': DENSITY}, index=pd.Index(STUDY_DIRECTORIES, name='Method'))
    locals_snapshot = locals().copy()
    return {name: locals_snapshot[name] for name in ('BO_GP_EXPORTS','BO_GP_METADATA','KERNEL_FIT_BOUNDS','VARIANCE_SEED','STUDY_DIRECTORIES','BO_EXPORT_DIRECTORIES','bo_gp_seeds','unpaired_count','study_data','paired_run_keys','paired_data','n_paired_runs','common_budget','initial_count','bo_start','study_overview')}


def load_msll_reference(config):
    MSLL_REFERENCE_SEED = config.msll_reference_seed
    MSLL_REFERENCE_DIRECTORIES = {method: config.reference_root / method.lower().replace(' ', '') / config.density for method in METHODS}
    reference_exports = {method: {MSLL_REFERENCE_SEED: directory / f"{method.lower().replace(' ', '')}_{MSLL_REFERENCE_SEED}_gp_export"} for method, directory in MSLL_REFERENCE_DIRECTORIES.items()}
    for method, directory in MSLL_REFERENCE_DIRECTORIES.items():
        case = method.lower().replace(' ', '')
        required_reference_files = (directory / f'{case}_{MSLL_REFERENCE_SEED}.csv', reference_exports[method][MSLL_REFERENCE_SEED] / 'metadata.toml', reference_exports[method][MSLL_REFERENCE_SEED] / 'training.csv')
        for path in required_reference_files:
            if not path.is_file():
                raise FileNotFoundError(f'Original fixed MSLL baseline file missing: {path}')
    reference_models = load_gp_pair(reference_exports, MSLL_REFERENCE_SEED)
    reference_csvs = {method: read_live_csv(directory / f"{method.lower().replace(' ', '')}_{MSLL_REFERENCE_SEED}.csv") for method, directory in MSLL_REFERENCE_DIRECTORIES.items()}
    reference_initial_count = int(reference_csvs['Case 1']['phase'].eq('initial').sum())
    if reference_initial_count < 2:
        raise ValueError('At least two initial BO points are required for the MSLL reference.')
    for method, model in reference_models.items():
        source = reference_csvs[method].sort_values('evaluation')
        if not (source.iloc[:reference_initial_count]['phase'].eq('initial').all() and source.iloc[reference_initial_count:]['phase'].eq('bo').all()):
            raise ValueError(f'{method}: unexpected initial/BO phase sequence.')
        if len(source) != len(model['training']):
            raise ValueError(f'{method}: BO CSV does not match the final GP training count.')
        lower = np.asarray(model['metadata']['lower_bounds'], dtype=float)
        upper = np.asarray(model['metadata']['upper_bounds'], dtype=float)
        np.testing.assert_allclose((source[GP_PARAMETER_COLUMNS].to_numpy(dtype=float) - lower) / (upper - lower), model['X'], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(source['distance'], model['training']['value'], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(reference_models['Case 1']['X'][:reference_initial_count], reference_models['Case 2']['X'][:reference_initial_count], rtol=0.0, atol=1e-14)
    reference_values = reference_models['Case 1']['training']['value'].to_numpy()[:reference_initial_count]
    MSLL_REFERENCE = {'mean': float(reference_values.mean()), 'variance': float(reference_values.var(ddof=1)), 'n': reference_initial_count, 'seed': MSLL_REFERENCE_SEED, 'metadata': reference_models['Case 1']['metadata']}
    if not np.isfinite(MSLL_REFERENCE['variance']) or MSLL_REFERENCE['variance'] <= 0:
        raise ValueError('The common MSLL reference needs finite positive variance.')
    return MSLL_REFERENCE


def summarize_gp_scores(points, test_frame, experiment='BO', test_identity=None):
    test_identity = {'Test set': 'All test set'} if test_identity is None else test_identity
    if len(test_frame) < 2:
        raise ValueError('At least two selected test points are required.')
    if 'experiment' in points and set(points['experiment']) != {experiment}:
        raise ValueError('Score report must contain exactly the requested experiment')
    cohort = gp_cohort_info(points)
    common_gp_seeds = cohort['paired_seeds']
    if not common_gp_seeds:
        raise ValueError('At least one paired GP seed is required for paired score differences.')
    seed_score_rows, seed_difference_rows, pairing_checks = ([], [], [])
    for gp_seed in sorted(set.union(*cohort['seeds'].values())):
        aligned, audit = align_gp_test_scores(points, gp_seed, test_frame)
        audit['Experiment'] = experiment
        if gp_seed in common_gp_seeds:
            pairing_checks.append(audit)
        method_scores = {}
        for method, frame in aligned.items():
            row = {'Experiment': experiment, 'GP seed': int(gp_seed), **test_identity, 'Method': method, 'Test points': len(frame)}
            method_scores[method] = {}
            for column, label, _ in GP_SCORE_METRICS:
                score = float(frame[column].mean())
                row[label] = score
                method_scores[method][label] = score
            seed_score_rows.append(row)
        if gp_seed not in common_gp_seeds:
            continue
        for _, label, _ in GP_DIFFERENCE_METRICS:
            case1_score = method_scores['Case 1'][label]
            case2_score = method_scores['Case 2'][label]
            seed_difference_rows.append({'Experiment': experiment, 'GP seed': int(gp_seed), **test_identity, 'Metric': label, 'Case 1': case1_score, 'Case 2': case2_score, 'Case 1 - Case 2': case1_score - case2_score, 'Test points': len(aligned['Case 1'])})
    seed_scores = pd.DataFrame(seed_score_rows).sort_values(['GP seed', 'Method']).reset_index(drop=True)
    seed_differences = pd.DataFrame(seed_difference_rows).sort_values(['Metric', 'GP seed']).reset_index(drop=True)
    pairing = pd.DataFrame(pairing_checks)
    np.testing.assert_allclose(seed_differences.loc[seed_differences['Metric'].eq('MSLL'), 'Case 1 - Case 2'], seed_differences.loc[seed_differences['Metric'].eq('NLPD'), 'Case 1 - Case 2'], rtol=1e-11, atol=1e-12)
    summary_rows = []
    for method in METHODS:
        selected = seed_scores.loc[seed_scores['Method'].eq(method)]
        row = {'Experiment': experiment, 'Method': method, 'GP seeds': len(selected), **test_identity, 'Test points': int(selected['Test points'].iloc[0])}
        for _, label, _ in GP_SCORE_METRICS:
            mean, low, high = student_t_mean_interval(selected[label].to_numpy())
            row[label] = float(mean)
            row[f'{label} CI low'] = float(low)
            row[f'{label} CI high'] = float(high)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    difference_rows = []
    for _, label, _ in GP_DIFFERENCE_METRICS:
        selected = seed_differences.loc[seed_differences['Metric'].eq(label)]
        mean, low, high = student_t_mean_interval(selected['Case 1 - Case 2'].to_numpy())
        difference_rows.append({'Experiment': experiment, 'GP seeds': len(selected), **test_identity, 'Metric': label, 'Case 1': float(selected['Case 1'].mean()), 'Case 2': float(selected['Case 2'].mean()), 'Case 1 - Case 2': float(mean), '95% CI low': float(low), '95% CI high': float(high), 'Interpretation': interpret_gp_difference(label, float(low), float(high)), 'Test points': int(selected['Test points'].iloc[0])})
    differences = pd.DataFrame(difference_rows)
    if not pairing['Keys / coordinates / targets / reference'].eq('all matched').all():
        raise ValueError(f'{experiment}: at least one GP seed pair did not match')
    exports = {'points': points, 'seed_scores': seed_scores, 'summary': summary, 'seed_differences': seed_differences, 'differences': differences, 'pairing': pairing}
    exports["cohort"] = cohort
    return exports


def filter_gp_plot_cohort(points, audit, exclusions=frozenset()):
    """Keep BO runs intact while selecting saved fits for surrogate diagnostics."""
    excluded = {(method, int(seed)) for method, seed in exclusions}
    score_included = np.array([
        (method, int(seed)) not in excluded
        for method, seed in zip(points["method"], points["gp_seed"])
    ], dtype=bool)
    audit_included = np.array([
        (method, int(seed)) not in excluded
        for method, seed in zip(audit["Method"], audit["GP seed"])
    ], dtype=bool)
    retained_points = points.loc[score_included].copy()
    retained_audit = audit.loc[audit_included].copy()
    manifest = audit[["GP seed", "Method"]].copy()
    manifest["Included in GP plots"] = audit_included
    return {
        "bo_gp_score_points": retained_points,
        "bo_gp_audit": retained_audit,
        "bo_gp_plot_cohort": gp_cohort_info(retained_points),
        "plot_cohort_manifest": manifest,
        "excluded_fits": manifest.loc[~manifest["Included in GP plots"]].copy(),
    }


def training_counts(audit):
    """Summarize training budgets for score/bias tables."""
    return audit.groupby(["Experiment", "Method"], as_index=False).agg(**{
        "Training points": ("Training points", "mean"),
        "Minimum training points": ("Training points", "min"),
        "Maximum training points": ("Training points", "max"),
    })


def summarize_bo_convergence(study, *, bootstrap_replicates=2000, bootstrap_seed=20261003):
    """Bootstrap paired BO curves and current-point gaps over complete runs."""
    data = study["paired_data"]
    keys = list(study["paired_run_keys"].itertuples(index=False, name=None))
    evaluations = np.arange(1, study["common_budget"] + 1, dtype=int)
    count = len(keys)
    weights = np.random.default_rng(bootstrap_seed).multinomial(
        count, np.full(count, 1.0 / count), size=bootstrap_replicates,
    )

    def matrix(method, metric):
        method_data = data.loc[data["method"].eq(method)]
        rows = []
        for master_seed, seed in keys:
            run = method_data.loc[
                method_data["master_seed"].eq(master_seed) & method_data["seed"].eq(seed)
            ].set_index("evaluation")
            values = run.reindex(evaluations)[metric].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete shared evaluation prefix: {method}, seed {seed}")
            rows.append(values)
        return np.stack(rows)

    def summarize(values, method, metric):
        mean = values.mean(axis=0)
        low, high = np.quantile(weights @ values / count, [0.025, 0.975], axis=0)
        return pd.DataFrame({
            "method": method, "evaluation": evaluations, "metric": metric,
            "mean": mean, "ci_low": low, "ci_high": high, "n": count,
        })

    curves, gaps = [], []
    for metric, _ in BO_METRICS:
        for method in METHODS:
            curves.append(summarize(matrix(method, metric), method, metric))
    for method in METHODS:
        current = matrix(method, "mean_distance")
        best = np.minimum.accumulate(current, axis=1)
        if not np.allclose(best, matrix(method, "best_mean_distance"), rtol=1e-9, atol=1e-12):
            raise ValueError(f"{method}: logged best values exclude the current evaluation.")
        gaps.append(summarize(np.abs(current - best), method, "current_mean_distance_gap"))
    return {
        "mean_curves": pd.concat(curves, ignore_index=True),
        "gap_curves": pd.concat(gaps, ignore_index=True),
        "evaluations": evaluations,
    }


def rank_gp_nlpd_predictions(points, *, best=False, count=5):
    """Return individual predictions and a human-readable ranking table."""
    keys = gp_test_keys(points)
    predictions = pd.concat([
        points.loc[points["method"].eq(method)].sort_values(
            ["nlpd", "gp_seed", *keys],
            ascending=[best, True, *([True] * len(keys))],
        ).head(count) for method in METHODS
    ], ignore_index=True).copy()
    predictions["rank"] = predictions.groupby("method", sort=False).cumcount() + 1
    predictions["predictive_std"] = np.sqrt(predictions["score_variance"])
    predictions["standardized_residual"] = (
        predictions["target"] - predictions["predictive_mean"]
    ) / predictions["predictive_std"]
    identity = "point_index" if "point_index" in predictions else "evaluation"
    table = pd.DataFrame({
        "Method": predictions["method"].map(METHOD_DISPLAY_NAMES),
        "Rank": predictions["rank"],
        "GP seed": predictions["gp_seed"].astype(int),
        "Test point": predictions[identity].astype(int),
        "E [GPa]": predictions["E"] / 1e9,
        "nu": predictions["nu"],
        "h [mm]": predictions["h"] * 1e3,
        "rho [kg/m^3]": predictions["rho"],
        "f1": predictions["target"],
        "mu": predictions["predictive_mean"],
        "s": predictions["predictive_std"],
        "z = (f1 - mu) / s": predictions["standardized_residual"],
        "NLPD [nats]": predictions["nlpd"],
    })
    if "seed" in points and points["seed"].nunique() > 1:
        table.insert(3, "Test run seed", predictions["seed"].astype(int))
    if "source" in predictions:
        table.insert(3, "Test source", predictions["source"])
    return predictions, table


def summarize_gp_coverage(points, test_frame, experiment='BO', levels=None):
    cohort = gp_cohort_info(points)
    levels = np.linspace(0.05, 0.99, 48) if levels is None else np.asarray(levels, dtype=float)
    if levels.ndim != 1 or len(levels) < 2 or (not ((levels > 0) & (levels < 1)).all()):
        raise ValueError('Coverage levels must be a one-dimensional array inside (0, 1).')
    rows = []
    for gp_seed, method, frame, z in standardized_residual_groups(points, test_frame):
        for level in levels:
            threshold = NormalDist().inv_cdf((1.0 + float(level)) / 2.0)
            rows.append({'Experiment': experiment, 'GP seed': int(gp_seed), 'Method': method, 'Nominal coverage': float(level), 'Empirical coverage': float(np.mean(np.abs(z) <= threshold)), 'Test points': len(frame)})
    seed_coverage = pd.DataFrame(rows)
    summary_rows = []
    for (method, level), group in seed_coverage.groupby(['Method', 'Nominal coverage'], sort=True):
        mean, low, high = student_t_mean_interval(group['Empirical coverage'].to_numpy())
        summary_rows.append({'Experiment': experiment, 'Method': method, 'Nominal coverage': float(level), 'Mean empirical coverage': float(mean), '95% CI low': float(low), '95% CI high': float(high), 'GP seeds': group['GP seed'].nunique(), 'Test points per seed': int(group['Test points'].iloc[0])})
    summary = pd.DataFrame(summary_rows)
    return {"seed_coverage": seed_coverage, "summary": summary, "cohort": cohort}


def summarize_standardized_residuals(points, test_frame, experiment='BO', probabilities=None):
    cohort = gp_cohort_info(points)
    probabilities = np.linspace(0.02, 0.98, 49) if probabilities is None else np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or len(probabilities) < 2 or (not ((probabilities > 0) & (probabilities < 1)).all()):
        raise ValueError('Residual probabilities must be a one-dimensional array inside (0, 1).')
    theoretical = np.array([NormalDist().inv_cdf(float(p)) for p in probabilities])
    quantile_rows, statistic_rows = ([], [])
    for gp_seed, method, frame, z in standardized_residual_groups(points, test_frame):
        empirical = np.quantile(z, probabilities)
        for probability, normal_quantile, residual_quantile in zip(probabilities, theoretical, empirical):
            quantile_rows.append({'Experiment': experiment, 'GP seed': int(gp_seed), 'Method': method, 'Probability': float(probability), 'Normal quantile': float(normal_quantile), 'Residual quantile': float(residual_quantile), 'Test points': len(frame)})
        statistic_rows.append({'Experiment': experiment, 'GP seed': int(gp_seed), 'Method': method, 'Mean z': float(np.mean(z)), 'SD z': float(np.std(z, ddof=1)), '68.3% coverage': float(np.mean(np.abs(z) <= 1.0)), '95.4% coverage': float(np.mean(np.abs(z) <= 2.0)), 'Test points': len(frame)})
    seed_quantiles = pd.DataFrame(quantile_rows)
    seed_statistics = pd.DataFrame(statistic_rows)
    quantile_summary_rows = []
    for (method, probability), group in seed_quantiles.groupby(['Method', 'Probability'], sort=True):
        mean, low, high = student_t_mean_interval(group['Residual quantile'].to_numpy())
        quantile_summary_rows.append({'Experiment': experiment, 'Method': method, 'Probability': float(probability), 'Normal quantile': float(group['Normal quantile'].iloc[0]), 'Mean residual quantile': float(mean), '95% CI low': float(low), '95% CI high': float(high), 'GP seeds': group['GP seed'].nunique()})
    quantile_summary = pd.DataFrame(quantile_summary_rows)
    statistic_summary_rows = []
    statistic_columns = ('Mean z', 'SD z', '68.3% coverage', '95.4% coverage')
    for method in METHODS:
        selected = seed_statistics.loc[seed_statistics['Method'].eq(method)]
        for statistic in statistic_columns:
            mean, low, high = student_t_mean_interval(selected[statistic].to_numpy())
            statistic_summary_rows.append({'Experiment': experiment, 'Method': method, 'Statistic': statistic, 'Mean': float(mean), '95% CI low': float(low), '95% CI high': float(high), 'GP seeds': len(selected)})
    statistic_summary = pd.DataFrame(statistic_summary_rows)
    return {"seed_quantiles": seed_quantiles, "quantile_summary": quantile_summary, "seed_statistics": seed_statistics, "statistic_summary": statistic_summary, "theoretical": theoretical, "cohort": cohort}


KERNEL_PARAMETER_SPECS = (
    ("ell_E", r"$\ell_E$", "ARD length scale for E", "length_scale"),
    ("ell_nu", r"$\ell_\nu$", "ARD length scale for nu", "length_scale"),
    ("ell_h", r"$\ell_h$", "ARD length scale for h", "length_scale"),
    ("ell_rho", r"$\ell_\rho$", "ARD length scale for rho", "length_scale"),
    ("signal_variance", r"$\sigma_f^2$", "Kernel signal variance", "signal_variance"),
    ("noise_variance", r"$\sigma_n^2$", "Final observation-noise variance (Case 2: mean over observations)", "noise_variance"),
)


def summarize_kernel_parameters(audit, cohort, fit_bounds):
    bo_gp_audit = audit
    bo_gp_plot_cohort = cohort
    KERNEL_FIT_BOUNDS = fit_bounds
    required_kernel_columns = {'GP seed', 'Method', *[spec[0] for spec in KERNEL_PARAMETER_SPECS]}
    missing = required_kernel_columns.difference(bo_gp_audit.columns)
    if missing:
        raise ValueError(f'Missing exported GP parameter summaries: {sorted(missing)}')
    kernel_rows = []
    for _, audit_row in bo_gp_audit.iterrows():
        for order, (parameter, label, description, kind) in enumerate(KERNEL_PARAMETER_SPECS):
            kernel_rows.append({'GP seed': int(audit_row['GP seed']), 'Method': audit_row['Method'], 'Parameter': parameter, 'Label': label, 'Description': description, 'Kind': kind, 'Order': order, 'Value': float(audit_row[parameter])})
    bo_kernel_parameters = pd.DataFrame(kernel_rows)
    if (bo_kernel_parameters['Value'] <= 0).any():
        raise ValueError('Kernel parameters and noise summaries must be strictly positive for logarithmic summaries.')
    def geometric_mean_interval(values):
        mean, low, high = student_t_mean_interval(np.log(np.asarray(values, dtype=float)))
        return np.exp([mean, low, high])
    method_summary_rows = []
    for (method, parameter), group in bo_kernel_parameters.groupby(['Method', 'Parameter'], sort=False):
        geometric_mean, ci_low, ci_high = geometric_mean_interval(group['Value'])
        first = group.iloc[0]
        method_summary_rows.append({'Method': method, 'Parameter': parameter, 'Label': first['Label'], 'Description': first['Description'], 'Kind': first['Kind'], 'Order': int(first['Order']), 'GP seeds': group['GP seed'].nunique(), 'Geometric mean': geometric_mean, '95% CI low': ci_low, '95% CI high': ci_high, 'Median': group['Value'].median(), 'Q1': group['Value'].quantile(0.25), 'Q3': group['Value'].quantile(0.75), 'Near upper length-scale bound': int(group['Value'].ge(0.95 * KERNEL_FIT_BOUNDS[1]).sum()) if first['Kind'] == 'length_scale' else np.nan})
    bo_kernel_method_summary = pd.DataFrame(method_summary_rows).sort_values(['Order', 'Method']).reset_index(drop=True)
    kernel_paired_seeds = bo_gp_plot_cohort['paired_seeds']
    paired_rows, ratio_summary_rows = ([], [])
    for order, (parameter, label, description, kind) in enumerate(KERNEL_PARAMETER_SPECS):
        paired = bo_kernel_parameters.loc[bo_kernel_parameters['Parameter'].eq(parameter)].pivot(index='GP seed', columns='Method', values='Value').sort_index()
        if set(paired.columns) != set(METHODS):
            raise ValueError(f'Missing method for kernel parameter {parameter}')
        paired = paired.reindex(index=kernel_paired_seeds, columns=METHODS)
        if paired.empty or paired.isna().any().any():
            raise ValueError(f'Incomplete paired kernel parameters for {parameter}')
        log_ratio = np.log(paired['Case 2']) - np.log(paired['Case 1'])
        mean_log_ratio, low_log_ratio, high_log_ratio = student_t_mean_interval(log_ratio)
        for seed in paired.index:
            paired_rows.append({'GP seed': int(seed), 'Parameter': parameter, 'Standard BO': paired.loc[seed, 'Case 1'], 'Our Method': paired.loc[seed, 'Case 2'], 'Our Method / Standard BO': np.exp(log_ratio.loc[seed]), 'Log ratio': log_ratio.loc[seed]})
        ratio_summary_rows.append({'Parameter': parameter, 'Label': label, 'Description': description, 'Kind': kind, 'Order': order, 'GP seeds': len(log_ratio), 'Geometric mean ratio': np.exp(mean_log_ratio), '95% CI low': np.exp(low_log_ratio), '95% CI high': np.exp(high_log_ratio)})
    bo_kernel_paired_ratios = pd.DataFrame(paired_rows)
    bo_kernel_ratio_summary = pd.DataFrame(ratio_summary_rows)
    comparison_rows = []
    for parameter, label, _, kind in KERNEL_PARAMETER_SPECS:
        standard = bo_kernel_method_summary.loc[bo_kernel_method_summary['Parameter'].eq(parameter) & bo_kernel_method_summary['Method'].eq('Case 1')].iloc[0]
        proposed = bo_kernel_method_summary.loc[bo_kernel_method_summary['Parameter'].eq(parameter) & bo_kernel_method_summary['Method'].eq('Case 2')].iloc[0]
        ratio = bo_kernel_ratio_summary.loc[bo_kernel_ratio_summary['Parameter'].eq(parameter)].iloc[0]
        comparison_rows.append({'Parameter': label, 'Standard BO geometric mean': standard['Geometric mean'], 'Our Method geometric mean': proposed['Geometric mean'], 'Our / Standard': ratio['Geometric mean ratio'], 'Ratio 95% CI low': ratio['95% CI low'], 'Ratio 95% CI high': ratio['95% CI high'], 'Standard near upper bound': standard['Near upper length-scale bound'], 'Our Method near upper bound': proposed['Near upper length-scale bound']})
    bo_kernel_comparison = pd.DataFrame(comparison_rows)
    return {"parameters": bo_kernel_parameters, "method_summary": bo_kernel_method_summary, "paired_ratios": bo_kernel_paired_ratios, "ratio_summary": bo_kernel_ratio_summary, "comparison": bo_kernel_comparison}



# Geometry and observation-neighborhood diagnostics.

def summarize_spatial_coverage_curves(frame, groups, column):
    """Aggregate equal-radius curves over fitted GP seeds with pointwise CIs."""
    rows = []
    for group_key, selected in frame.groupby(groups, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        values = selected.pivot(index="gp_seed", columns="radius", values=column)
        if values.isna().any().any():
            raise ValueError("Spatial curves need identical radius grids for every included seed.")
        mean, low, high = student_t_mean_interval(values.to_numpy(), axis=0)
        for index, radius in enumerate(values.columns):
            rows.append({
                **dict(zip(groups, group_key)), "radius": float(radius),
                "n_gp_seeds": len(values), "mean": float(mean[index]),
                "ci_low": float(low[index]), "ci_high": float(high[index]),
            })
    return pd.DataFrame(rows)

def prepare_spatial_diagnostics(
    exports, score_points, test_frame, parameter_columns, *,
    grid_points_per_axis=16, classification_radius=0.15, radii=None,
    training_neighbor_zoom_radius=0.05,
):
    """Prepare geometry and adaptive-neighbor diagnostics for the entire test set.

    The equal-volume reference grid describes the normalized domain. The second
    population contains every supplied test point, without a target threshold.
    Forward solutions and fitted GP parameters remain unchanged.
    """
    names = list(parameter_columns)
    domain_diagonal = float(np.sqrt(len(names)))
    training_neighbor_zoom_radius = float(training_neighbor_zoom_radius)
    if (not np.isfinite(training_neighbor_zoom_radius)
            or not 0 < training_neighbor_zoom_radius <= domain_diagonal):
        raise ValueError("The training-neighbor zoom radius must lie within the unit-domain diameter.")
    if radii is None:
        radii = np.unique(np.r_[np.linspace(0.0, domain_diagonal, 201), classification_radius])
    else:
        radii = np.asarray(radii, dtype=float)
    spatial_coverage = analyze_spatial_coverage(
        exports, score_points, test_frame, names, radii, classification_radius,
        grid_points_per_axis=grid_points_per_axis, test_population="all_test_points",
    )
    spatial_curve_summary = summarize_spatial_coverage_curves(
        spatial_coverage["curves"], ["method", "population", "variant"], "fraction_uncovered",
    )
    spatial_initial_contribution = summarize_spatial_coverage_curves(
        spatial_coverage["contributions"], ["method", "population"], "fraction_initial_only_near",
    )
    spatial_classification_summary = (
        spatial_coverage["classification"]
        .groupby(["method", "population", "radius", "category"], sort=False)
        .agg(n_gp_seeds=("gp_seed", "nunique"), mean_fraction=("fraction", "mean"))
        .reset_index()
    )
    spatial_distance_summary = (
        spatial_coverage["summary"]
        .groupby(["method", "population", "variant"], sort=False)
        .agg(
            n_gp_seeds=("gp_seed", "nunique"), n_query_points=("n_query_points", "first"),
            n_initial=("n_initial", "first"), n_adaptive=("n_adaptive", "first"),
            mean_of_median_distances=("median_distance", "mean"),
            mean_of_p95_distances=("p95_distance", "mean"),
            mean_of_p99_distances=("p99_distance", "mean"),
            mean_of_sample_maxima=("max_distance", "mean"),
        ).reset_index()
    )

    training_neighbor_radii = np.unique(np.r_[
        np.linspace(0.0, domain_diagonal, 401),
        np.linspace(0.0, training_neighbor_zoom_radius, 201),
    ])
    # Adaptive BO observations are both query centers and eligible neighbors;
    # the upstream distance excludes each center itself by observation identity.
    adaptive_neighbor_points = spatial_coverage["training_neighbor_distances"].loc[
        lambda frame: frame["phase"].eq("bo")
    ].copy()
    query_counts = adaptive_neighbor_points.groupby(["method", "gp_seed"]).size()
    if query_counts.empty or query_counts.nunique() != 1:
        raise ValueError("The plot requires equal, nonempty adaptive budgets across the included fits.")
    n_adaptive_centers = int(query_counts.iloc[0])
    maximum_neighbor_distance = adaptive_neighbor_points["distance_adaptive_other"].max()
    adaptive_neighbor_full_limit = min(
        domain_diagonal,
        max(training_neighbor_zoom_radius, np.ceil((maximum_neighbor_distance + 0.02) * 10) / 10),
    )
    curve_frames, seed_summaries = [], []
    for (method, seed), points in adaptive_neighbor_points.groupby(["method", "gp_seed"], sort=False):
        distances = np.sort(points["distance_adaptive_other"].to_numpy(dtype=float))
        fractions = np.searchsorted(distances, training_neighbor_radii, side="right") / len(distances)
        curve_frames.append(pd.DataFrame({
            "method": method, "gp_seed": int(seed), "radius": training_neighbor_radii,
            "fraction_with_neighbor": fractions, "n_query_points": len(distances),
            "n_neighbor_candidates": len(distances) - 1,
        }))
        seed_summaries.append({
            "method": method, "gp_seed": int(seed), "n_query_points": len(distances),
            "minimum_distance": float(distances.min()),
            "median_distance": float(np.median(distances)),
            "mean_distance": float(distances.mean()),
            "fraction_zero_distance": float(np.mean(distances == 0)),
        })
    adaptive_neighbor_curves = pd.concat(curve_frames, ignore_index=True)
    adaptive_neighbor_curve_summary = summarize_spatial_coverage_curves(
        adaptive_neighbor_curves, ["method"], "fraction_with_neighbor",
    )
    adaptive_neighbor_seed_summary = pd.DataFrame(seed_summaries)
    adaptive_neighbor_method_summary = (
        adaptive_neighbor_seed_summary.groupby("method", sort=False)
        .agg(
            n_gp_seeds=("gp_seed", "nunique"), n_query_points=("n_query_points", "first"),
            smallest_observed_distance=("minimum_distance", "min"),
            mean_of_seed_medians=("median_distance", "mean"),
            mean_distance=("mean_distance", "mean"),
            mean_fraction_zero_distance=("fraction_zero_distance", "mean"),
        ).reset_index()
    )
    return {
        "spatial_coverage": spatial_coverage,
        "spatial_curve_summary": spatial_curve_summary,
        "spatial_initial_contribution": spatial_initial_contribution,
        "spatial_classification_summary": spatial_classification_summary,
        "spatial_distance_summary": spatial_distance_summary,
        "adaptive_neighbor_points": adaptive_neighbor_points,
        "adaptive_neighbor_curves": adaptive_neighbor_curves,
        "adaptive_neighbor_curve_summary": adaptive_neighbor_curve_summary,
        "adaptive_neighbor_seed_summary": adaptive_neighbor_seed_summary,
        "adaptive_neighbor_method_summary": adaptive_neighbor_method_summary,
        "n_adaptive_centers": n_adaptive_centers,
        "adaptive_neighbor_full_limit": float(adaptive_neighbor_full_limit),
        "training_neighbor_radii": training_neighbor_radii,
        "training_neighbor_zoom_radius": training_neighbor_zoom_radius,
        "spatial_coverage_radii": radii,
        "spatial_coverage_grid_points_per_axis": int(grid_points_per_axis),
        "spatial_coverage_classification_radius": float(classification_radius),
        "spatial_population_titles": {
            "uniform_reference": "Normalized parameter domain", "all_test_points": "All test points",
        },
    }


def save_analysis_tables(directory, tables):
    """Save named full-precision tables without mixing computation and plotting."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            table.to_csv(directory / f"{name}.csv", index=False)


def save_spatial_diagnostics(diagnostics, directory, *, test_description, save_distance_fields=False):
    """Export the complete geometric audit and its configuration."""
    import json
    directory = Path(directory)
    coverage = diagnostics["spatial_coverage"]
    tables = {name: coverage[name] for name in (
        "curves", "contributions", "summary", "classification", "test_distances",
        "hole_candidates", "provenance", "reference_fit_keys",
    )}
    tables.update({name.removeprefix("spatial_"): diagnostics[name] for name in (
        "spatial_curve_summary", "spatial_initial_contribution",
        "spatial_classification_summary", "spatial_distance_summary",
    )})
    save_analysis_tables(directory, tables)
    arrays = {"unit_reference_points": coverage["reference_points"]}
    if save_distance_fields:
        arrays.update(distance_all=coverage["reference_distances_all"],
                      distance_adaptive=coverage["reference_distances_adaptive"])
    np.savez_compressed(directory / "reference_geometry.npz", **arrays)
    (directory / "configuration.json").write_text(json.dumps({
        "test_set": test_description, "test_population": "all_test_points",
        "target_column": "mean_distance", "target_threshold": None,
        "reference_layout": "cartesian_cell_midpoints",
        "grid_points_per_axis": diagnostics["spatial_coverage_grid_points_per_axis"],
        "classification_radius": diagnostics["spatial_coverage_classification_radius"],
        "radii": diagnostics["spatial_coverage_radii"].tolist(),
        "reference_distance_fields_saved": bool(save_distance_fields),
        "metric": "Euclidean distance in shared fixed unit coordinates", "gp_refitted": False,
    }, indent=2) + "\n", encoding="utf-8")
    neighbor_directory = directory / "training_neighbors"
    save_analysis_tables(neighbor_directory, {name: diagnostics[key] for name, key in (
        ("adaptive_point_distances", "adaptive_neighbor_points"),
        ("adaptive_seed_summary", "adaptive_neighbor_seed_summary"),
        ("adaptive_method_summary", "adaptive_neighbor_method_summary"),
        ("adaptive_cdf_curves", "adaptive_neighbor_curves"),
        ("adaptive_cdf_summary", "adaptive_neighbor_curve_summary"),
    )})
    (neighbor_directory / "configuration.json").write_text(json.dumps({
        "query_centers": "adaptive BO observations only",
        "eligible_neighbors": "other adaptive BO observations; initial observations and self excluded",
        "self_observations_excluded_by_identity": True,
        "plot_quantity": "fraction with another adaptive observation at distance <= r",
        "display": "empirical CDF and pointwise 95% Student-t interval across fitted seeds",
        "zoom_radius": diagnostics["training_neighbor_zoom_radius"],
        "radii": diagnostics["training_neighbor_radii"].tolist(),
        "n_query_points_per_fit": diagnostics["n_adaptive_centers"],
        "n_neighbor_candidates_per_query": diagnostics["n_adaptive_centers"] - 1,
        "zoom_renormalized": False,
    }, indent=2) + "\n", encoding="utf-8")
