"""Read Julia's portable ARD-RBF exports and predict without refitting."""

from pathlib import Path
import re
import tomllib

import numpy as np
import pandas as pd

GP_PARAMETER_COLUMNS = ["E", "nu", "h", "rho"]


def ard_rbf_covariance(left, right, length_scales, signal_variance):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    length_scales = np.asarray(length_scales, dtype=float)
    scaled_difference = (
        left[:, np.newaxis, :] - right[np.newaxis, :, :]
    ) / length_scales
    squared_distance = np.einsum("ijk,ijk->ij", scaled_difference, scaled_difference)
    return float(signal_variance) * np.exp(-0.5 * squared_distance)


def load_portable_gp(directory: Path):
    """Reconstruct the exported ARD-RBF posterior, including fitted jitter if used."""
    directory = Path(directory)
    with (directory / "metadata.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    if int(metadata.get("format_version", -1)) != 1 or metadata.get("kernel") != "ard_rbf":
        raise ValueError(f"{directory}: expected format 1 ARD-RBF export")
    if metadata.get("noise_model") not in {"shared_fitted", "per_observation"}:
        raise ValueError(f"{directory}: unsupported noise model")
    training = pd.read_csv(
        directory / "training.csv", float_precision="round_trip"
    )
    names = list(metadata["parameter_names"])
    if names != GP_PARAMETER_COLUMNS:
        raise ValueError(f"{directory}: unexpected parameter order {names}")
    x_columns = [f"x_{name}" for name in names]
    required = {*x_columns, "value", "value_variance", "effective_noise_variance"}
    missing = required.difference(training.columns)
    if missing:
        raise ValueError(f"{directory}: missing columns {sorted(missing)}")

    X = training[x_columns].to_numpy(dtype=float)
    y = training["value"].to_numpy(dtype=float)
    value_variance = training["value_variance"].to_numpy(dtype=float)
    noise = training["effective_noise_variance"].to_numpy(dtype=float)
    length_scales = np.asarray(metadata["length_scales"], dtype=float)
    signal_variance = float(metadata["signal_variance"])
    jitter = float(metadata["gp_jitter"])
    if X.ndim != 2 or X.shape[1] != len(names) or len(y) < 2:
        raise ValueError(f"{directory}: invalid training shape")
    if length_scales.shape != (len(names),) or not np.isfinite(length_scales).all():
        raise ValueError(f"{directory}: invalid length scales")
    if not np.isfinite([signal_variance, jitter, float(metadata["mean_value"])]).all():
        raise ValueError(f"{directory}: non-finite GP hyperparameters")
    if ((X < -1e-12) | (X > 1.0 + 1e-12)).any():
        raise ValueError(f"{directory}: training points outside unit bounds")
    if len(training) != int(metadata["n_observations"]):
        raise ValueError(f"{directory}: inconsistent number of observations")
    if not (np.isfinite(X).all() and np.isfinite(y).all()
            and np.isfinite(value_variance).all() and np.isfinite(noise).all()):
        raise ValueError(f"{directory}: non-finite GP export values")
    if ((length_scales <= 0).any() or signal_variance <= 0
            or (value_variance < 0).any() or (noise < 0).any() or jitter < 0):
        raise ValueError(f"{directory}: invalid GP hyperparameters")

    # Enforce the exact noise mapping used by Julia `_gp_noise_variances`.
    noise_model = metadata["noise_model"]
    if noise_model == "shared_fitted":
        if "shared_noise_variance" not in metadata:
            raise ValueError(f"{directory}: shared noise value is missing")
        shared_noise = float(metadata["shared_noise_variance"])
        if not np.isfinite(shared_noise) or shared_noise < 0:
            raise ValueError(f"{directory}: invalid shared noise variance")
        np.testing.assert_allclose(noise, shared_noise, rtol=2e-15, atol=0.0)
    else:
        np.testing.assert_allclose(noise, value_variance, rtol=2e-15, atol=0.0)

    covariance = ard_rbf_covariance(X, X, length_scales, signal_variance)
    covariance[np.diag_indices_from(covariance)] += noise
    if jitter > 0.0:
        covariance[np.diag_indices_from(covariance)] += jitter
    cholesky = np.linalg.cholesky(covariance)
    mean_value = float(metadata["mean_value"])
    np.testing.assert_allclose(mean_value, y.mean(), rtol=1e-13, atol=1e-14)
    alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, y - mean_value))
    return {
        "metadata": metadata,
        "training": training,
        "X": X,
        "mean_value": mean_value,
        "length_scales": length_scales,
        "signal_variance": signal_variance,
        "gp_jitter": jitter,
        "noise_model": noise_model,
        "reconstruction": "Julia FunctionGP (no Python refit)",
        "cholesky": cholesky,
        "alpha": alpha,
    }


def predict_latent_gp(gp, X_test):
    X_test = np.asarray(X_test, dtype=float)
    cross_covariance = ard_rbf_covariance(
        gp["X"], X_test, gp["length_scales"], gp["signal_variance"]
    )
    mean = gp["mean_value"] + cross_covariance.T @ gp["alpha"]
    solved = np.linalg.solve(gp["cholesky"], cross_covariance)
    variance = gp["signal_variance"] - np.einsum("ij,ij->j", solved, solved)
    tolerance = 1e-10 * gp["signal_variance"]
    if (variance < -tolerance).any():
        raise ValueError("Substantially negative latent GP variance.")
    return mean, np.maximum(variance, 0.0)


def discover_bo_exports(case, directory):
    """Discover exports only in the explicitly selected BO experiment directory."""
    if case not in {"case1", "case2"}:
        raise ValueError(f"Unknown case: {case}")
    directory = Path(directory)
    pattern = re.compile(rf"{re.escape(case)}_(\d+)_gp_export$")
    exports = {}
    for candidate in sorted(directory.glob(f"{case}_*_gp_export")):
        match = pattern.fullmatch(candidate.name)
        if match is None or not candidate.is_dir():
            continue
        if not all((candidate / name).is_file() for name in ("metadata.toml", "training.csv")):
            raise FileNotFoundError(f"Incomplete GP export: {candidate}")
        seed = int(match.group(1))
        if seed in exports:
            raise ValueError(f"Repeated {case} GP export for seed {seed}: {directory}")
        exports[seed] = candidate
    if not exports:
        raise FileNotFoundError(f"No {case} GP exports found in {directory}")
    return exports


def load_gp_pair(exports, seed):
    """Load one explicit Case-1/Case-2 pair and validate its numerical domain."""
    if set(exports) != {"Case 1", "Case 2"}:
        raise ValueError("Exactly Case 1 and Case 2 export mappings are required")
    pair = {}
    for method, case in (("Case 1", "case1"), ("Case 2", "case2")):
        if seed not in exports[method]:
            raise ValueError(f"Missing {method} GP export for seed {seed}")
        directory = Path(exports[method][seed])
        gp = load_portable_gp(directory)
        metadata = gp["metadata"]
        if metadata.get("case") != case or int(metadata.get("seed", -1)) != int(seed):
            raise ValueError(f"GP case/seed mismatch: {directory}")
        if directory.name != f"{case}_{int(seed)}_gp_export":
            raise ValueError(f"GP directory name disagrees with metadata: {directory}")
        lower = np.asarray(metadata["lower_bounds"], dtype=float)
        upper = np.asarray(metadata["upper_bounds"], dtype=float)
        if lower.shape != (len(GP_PARAMETER_COLUMNS),) or upper.shape != lower.shape:
            raise ValueError(f"Invalid GP domain shape: {directory}")
        if not np.isfinite([lower, upper]).all() or (upper <= lower).any():
            raise ValueError(f"Invalid GP domain bounds: {directory}")
        for field in ("reference_parameters", "reference_unit_parameters"):
            values = np.asarray(metadata[field], dtype=float)
            if values.shape != lower.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {field}: {directory}")
        np.testing.assert_allclose(
            (np.asarray(metadata["reference_parameters"]) - lower) / (upper - lower),
            metadata["reference_unit_parameters"], rtol=0.0, atol=1e-12,
        )
        pair[method] = gp
    for field in ("parameter_names", "lower_bounds", "upper_bounds", "reference_parameters"):
        if pair["Case 1"]["metadata"][field] != pair["Case 2"]["metadata"][field]:
            raise ValueError(f"GP seed {seed}: Case 1 and Case 2 differ in {field}")
    return pair
