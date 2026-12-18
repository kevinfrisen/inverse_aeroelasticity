"""Geometric observation coverage in a fixed, normalized parameter domain.

The regular Cartesian reference grid contains equal-volume cell centers, never training data and
never evaluated by the simulator. Removing the initial design changes only the
distance diagnostic; no GP is refitted and no posterior uncertainty is inferred.
"""

from itertools import product
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def regular_reference_grid(dimension, points_per_axis=16):
    """Return the Cartesian product of equally spaced unit-cell midpoints.

    Each point represents the same volume. Domain endpoints are not grid nodes;
    corners are examined separately when searching for large empty neighborhoods.
    """
    if (isinstance(dimension, bool) or int(dimension) != dimension or dimension < 1
            or isinstance(points_per_axis, bool) or int(points_per_axis) != points_per_axis
            or points_per_axis < 2):
        raise ValueError("Grid dimension must be positive and points_per_axis an integer >= 2")
    dimension, points_per_axis = int(dimension), int(points_per_axis)
    if points_per_axis ** dimension > 2 ** 22:
        raise ValueError("Reference grid exceeds the supported 2**22 positions")
    axis = (np.arange(points_per_axis, dtype=float) + 0.5) / points_per_axis
    return np.stack(np.meshgrid(*([axis] * dimension), indexing="ij"), axis=-1).reshape(-1, dimension)


def _unit_points(values, lower, upper, label):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(lower):
        raise ValueError(f"{label}: invalid coordinate shape")
    unit = (values - lower) / (upper - lower)
    if not np.isfinite(unit).all() or ((unit < -1e-12) | (unit > 1 + 1e-12)).any():
        raise ValueError(f"{label}: non-finite or out-of-domain coordinates")
    return np.clip(unit, 0.0, 1.0)


def _load_design(directory, method, seed, names):
    """Read geometry and phase identities without reconstructing the posterior."""
    directory = Path(directory)
    metadata = tomllib.loads((directory / "metadata.toml").read_text(encoding="utf-8"))
    if list(metadata["parameter_names"]) != names:
        raise ValueError(f"{directory}: parameter names/order differ")
    case = metadata["case"]
    expected_cases = {"Case 1": "case1", "Case 2": "case2"}
    if method in expected_cases and case != expected_cases[method]:
        raise ValueError(f"{directory}: method/case mismatch")
    if int(metadata["seed"]) != seed or directory.name != f"{case}_{seed}_gp_export":
        raise ValueError(f"{directory}: GP seed or export name mismatch")
    lower = np.asarray(metadata["lower_bounds"], dtype=float)
    upper = np.asarray(metadata["upper_bounds"], dtype=float)
    if (lower.shape != (len(names),) or upper.shape != lower.shape
            or not np.isfinite([lower, upper]).all() or (upper <= lower).any()):
        raise ValueError(f"{directory}: invalid normalization bounds")

    training = pd.read_csv(directory / "training.csv", float_precision="round_trip")
    x = training[[f"x_{name}" for name in names]].to_numpy(dtype=float)
    if (not np.isfinite(x).all() or ((x < -1e-12) | (x > 1 + 1e-12)).any()
            or len(training) != int(metadata["n_observations"])):
        raise ValueError(f"{directory}: invalid exported training geometry/count")
    source_path = directory.parent / f"{case}_{seed}.csv"
    source = pd.read_csv(source_path, float_precision="round_trip").sort_values(
        "evaluation", kind="stable"
    ).reset_index(drop=True)
    if len(source) != len(training) or len(source) < 2:
        raise ValueError(f"{source_path}: source/export training count mismatch")
    evaluations = source["evaluation"].to_numpy(dtype=float)
    if not np.array_equal(evaluations, np.arange(1, len(source) + 1)):
        raise ValueError(f"{source_path}: expected consecutive evaluation IDs from 1")
    if "seed" not in source or not source["seed"].eq(seed).all():
        raise ValueError(f"{source_path}: inconsistent training seed")
    if "master_seed" in source and source["master_seed"].nunique(dropna=False) != 1:
        raise ValueError(f"{source_path}: multiple training master seeds")
    phases = source["phase"]
    if not phases.isin(["initial", "bo"]).all():
        raise ValueError(f"{source_path}: unknown training phase")
    n_initial = int(phases.eq("initial").sum())
    if (not 0 < n_initial < len(source)
            or not phases.iloc[:n_initial].eq("initial").all()
            or not phases.iloc[n_initial:].eq("bo").all()):
        raise ValueError(f"{source_path}: expected initial design followed by adaptive BO")
    source_x = _unit_points(source[names], lower, upper, str(source_path))
    np.testing.assert_allclose(source_x, x, rtol=0.0, atol=1e-14,
                               err_msg=f"{source_path}: source/export positions differ")
    np.testing.assert_allclose(source["distance"], training["value"], rtol=1e-12,
                               atol=1e-14, err_msg="source/export targets differ")
    if not np.isfinite(training["value"].to_numpy(dtype=float)).all():
        raise ValueError(f"{directory}: non-finite training targets")
    return x, source, lower, upper, n_initial, source_path


def _uncovered(distances, radii):
    """P(d > r), retaining equality as covered (d <= r)."""
    ordered = np.sort(distances)
    return (len(ordered) - np.searchsorted(ordered, radii, side="right")) / len(ordered)


def _categories(all_distance, adaptive_distance, radius):
    return np.where(
        adaptive_distance <= radius, "adaptive_near",
        np.where(all_distance <= radius, "initial_only_near", "no_observation_near"),
    )


def nearest_other_training_neighbors(x, n_initial):
    """Find other observations nearest to every training query point.

    Returns ``(distance_all, index_all, distance_adaptive, index_adaptive)``.
    All four arrays have one entry for each row of ``x`` and both
    index arrays refer to rows of the full ``x`` array. The source row is
    excluded by index, so a *different* observation at the same coordinates is
    a valid zero-distance neighbor, including when a tree tie lists self second.
    Initial queries may use any adaptive observation; adaptive queries exclude
    their own row from both candidate sets.
    """
    x = np.asarray(x, dtype=float)
    if (x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all()
            or ((x < -1e-12) | (x > 1 + 1e-12)).any()):
        raise ValueError("Training points must be a finite 2D array in the unit domain")
    if (isinstance(n_initial, (bool, np.bool_)) or not np.isscalar(n_initial)
            or not np.isfinite(n_initial) or int(n_initial) != n_initial
            or not 0 <= n_initial <= len(x)):
        raise ValueError("n_initial must be an integer between 0 and the training count")
    n_initial = int(n_initial)
    if len(x) - n_initial < 2:
        raise ValueError("At least two adaptive training points are required for other-neighbor distances")
    adaptive = x[n_initial:]
    source_indices = np.arange(len(x))

    def query_other(candidates, index_offset):
        distances, indices = cKDTree(candidates).query(x, k=2)
        global_indices = indices + index_offset
        allowed_distances = np.where(global_indices != source_indices[:, None], distances, np.inf)
        selected = np.argmin(allowed_distances, axis=1)
        rows = np.arange(len(x))
        return allowed_distances[rows, selected], global_indices[rows, selected]

    distance_all, index_all = query_other(x, 0)
    distance_adaptive, index_adaptive = query_other(adaptive, n_initial)
    if (not np.isfinite([distance_all, distance_adaptive]).all()
            or (distance_all > distance_adaptive + 1e-13).any()
            or np.any(index_all == source_indices) or np.any(index_adaptive == source_indices)):
        raise AssertionError("Other-neighbor distances must exclude self and respect the candidate subsets")
    return distance_all, index_all, distance_adaptive, index_adaptive


def analyze_spatial_coverage(
    exports, included_fits, test_frame, parameter_names, radii,
    classification_radius, grid_points_per_axis=16, *, test_population="good_test_points",
):
    """Compare all-observation and adaptive-only nearest-neighbor distances.

    ``exports`` maps method -> integer seed -> portable GP-export directory.
    ``included_fits`` is a DataFrame containing method/gp_seed (point-level score
    tables are accepted), or an iterable of (method, seed) pairs. ``test_frame``
    contains physical coordinates and unique ``point_index`` identities or
    legacy source-aware collector identities. ``test_population`` labels this
    finite population; its default preserves the existing good-region reports.

    Returned curve fractions concern two different populations: equal-volume
    Cartesian cell midpoints, and the finite held-out good-region test pool. Only the
    former estimates normalized domain volume. Maxima are lower bounds on fill
    distance, using reference positions plus domain corners as hole candidates.
    Arrays are aligned by ``reference_fit_keys``; reference points exclude the
    corners so that corners receive no artificial weight in volume estimates.
    Training-neighbor tables compare all training source rows against all
    other observations and against other adaptive observations, excluding self
    by row identity. Their curves are increasing fractions with a neighbor at
    distance <= r, whereas the coverage curves are decreasing uncovered fractions.
    """
    names = list(parameter_names)
    if not names or len(names) != len(set(names)):
        raise ValueError("Parameter names must be non-empty and unique")
    if (not isinstance(test_population, str) or not test_population.strip()
            or test_population == "uniform_reference"):
        raise ValueError("Test population needs a nonempty label distinct from uniform_reference")
    radii = np.asarray(radii, dtype=float)
    if (radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all()
            or (radii < 0).any() or not (np.diff(radii) > 0).all()):
        raise ValueError("Radii must be finite, nonnegative, and strictly increasing")
    classification_radius = float(classification_radius)
    if not np.isfinite(classification_radius) or classification_radius < 0:
        raise ValueError("Classification radius must be finite and nonnegative")
    reference = regular_reference_grid(len(names), grid_points_per_axis)
    grid_points_per_axis = int(grid_points_per_axis)
    if isinstance(included_fits, pd.DataFrame):
        fit_keys = included_fits[["method", "gp_seed"]].drop_duplicates().copy()
    else:
        fit_keys = pd.DataFrame(list(included_fits), columns=["method", "gp_seed"])
        if fit_keys.duplicated().any():
            raise ValueError("Duplicate included fits")
    if fit_keys.empty or fit_keys.isna().any().any():
        raise ValueError("At least one completely identified fit is required")
    raw_seeds = fit_keys["gp_seed"].to_numpy(dtype=float)
    if not np.isfinite(raw_seeds).all() or not np.equal(raw_seeds, np.floor(raw_seeds)).all():
        raise ValueError("GP seeds must be finite integers")
    fit_keys["gp_seed"] = raw_seeds.astype(np.int64)
    fit_keys = fit_keys.sort_values(["method", "gp_seed"]).reset_index(drop=True)
    keys = (["source"] if "source" in test_frame else []) + (
        ["point_index"] if "point_index" in test_frame else ["master_seed", "seed", "evaluation"]
    )
    if (test_frame.empty or not set(keys).issubset(test_frame.columns)
            or test_frame[keys].isna().any().any()
            or test_frame.duplicated(keys).any()):
        raise ValueError("Test points need non-empty, complete, unique point identities")
    target_column = "mean_distance" if "mean_distance" in test_frame else "distance"
    if not np.isfinite(test_frame[target_column].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite test targets")
    retained_columns = list(dict.fromkeys([
        *keys, *names, *[col for col in ("distance", "mean_distance") if col in test_frame],
    ]))
    test_base = test_frame[retained_columns].reset_index(drop=True).copy()
    test_base["target"] = test_frame[target_column].to_numpy(dtype=float)
    corners = np.asarray(list(product((0.0, 1.0), repeat=len(names))))
    all_reference_distances, adaptive_reference_distances = [], []
    curve_rows, contribution_rows, summary_rows = [], [], []
    classification_rows, point_frames, hole_rows, provenance_rows = [], [], [], []
    training_neighbor_frames, training_neighbor_curve_rows, training_neighbor_summary_rows = [], [], []
    common_lower = common_upper = None

    for method, seed in fit_keys.itertuples(index=False, name=None):
        seed = int(seed)
        if method not in exports or seed not in exports[method]:
            raise ValueError(f"Missing export for {method}, seed {seed}")
        directory = Path(exports[method][seed])
        x, source, lower, upper, n_initial, source_path = _load_design(directory, method, seed, names)
        if common_lower is None:
            common_lower, common_upper = lower, upper
        elif not (np.array_equal(common_lower, lower) and np.array_equal(common_upper, upper)):
            raise ValueError("All fits must use identical fixed physical normalization bounds")
        test = _unit_points(test_base[names], lower, upper, "test points")
        all_tree, adaptive_tree = cKDTree(x), cKDTree(x[n_initial:])
        ref_all, nearest_ref_all = all_tree.query(reference, k=1)
        ref_adaptive, _ = adaptive_tree.query(reference, k=1)
        test_all, nearest_all = all_tree.query(test, k=1)
        test_adaptive, nearest_adaptive = adaptive_tree.query(test, k=1)
        nearest_adaptive += n_initial
        all_reference_distances.append(ref_all)
        adaptive_reference_distances.append(ref_adaptive)
        identity = {"method": method, "gp_seed": seed}
        neighbor_all, index_neighbor_all, neighbor_adaptive, index_neighbor_adaptive = (
            nearest_other_training_neighbors(x, n_initial)
        )
        neighbor_columns = ["evaluation", "phase", *names]
        if "bo_iteration" in source:
            neighbor_columns.append("bo_iteration")
        neighbor_frame = source[neighbor_columns].reset_index(drop=True).copy()
        neighbor_frame["method"], neighbor_frame["gp_seed"] = method, seed
        for column in ("master_seed", "seed"):
            if column in source:
                neighbor_frame[f"training_{column}"] = source[column].to_numpy()
        for j, name in enumerate(names):
            neighbor_frame[f"unit_{name}"] = x[:, j]
        neighbor_frame["distance_all_other"] = neighbor_all
        neighbor_frame["distance_adaptive_other"] = neighbor_adaptive
        neighbor_frame["distance_increase"] = np.maximum(neighbor_adaptive - neighbor_all, 0.0)
        evaluations = source["evaluation"].to_numpy()
        neighbor_frame["nearest_all_other_evaluation"] = evaluations[index_neighbor_all]
        neighbor_frame["nearest_all_other_phase"] = source["phase"].to_numpy()[index_neighbor_all]
        neighbor_frame["nearest_adaptive_other_evaluation"] = evaluations[index_neighbor_adaptive]
        training_neighbor_frames.append(neighbor_frame)
        fraction_nearest_initial = float(np.mean(index_neighbor_all < n_initial))
        neighbor_curves = []
        for variant, distances in (("all", neighbor_all), ("adaptive", neighbor_adaptive)):
            fractions = 1.0 - _uncovered(distances, radii)
            if (np.diff(fractions) < -1e-14).any():
                raise AssertionError("Fraction with another training neighbor must increase with radius")
            neighbor_curves.append(fractions)
            training_neighbor_curve_rows.extend({
                **identity, "variant": variant, "radius": float(radius),
                "fraction_with_neighbor": float(fraction), "n_query_points": len(distances),
            } for radius, fraction in zip(radii, fractions))
            training_neighbor_summary_rows.append({
                **identity, "variant": variant, "n_query_points": len(distances),
                "n_query_initial": n_initial, "n_query_adaptive": len(x) - n_initial,
                "n_distance_observations_min": (len(x) if variant == "all" else len(x) - n_initial) - 1,
                "n_distance_observations_max": (len(x) - 1 if variant == "all" or n_initial == 0
                                                else len(x) - n_initial),
                "n_training": len(x), "n_initial": n_initial, "n_adaptive": len(x) - n_initial,
                "minimum_distance": float(np.min(distances)),
                "p10_distance": float(np.quantile(distances, 0.10)),
                "median_distance": float(np.median(distances)),
                "mean_distance": float(np.mean(distances)),
                "fraction_zero_distance": float(np.mean(distances == 0.0)),
                "fraction_nearest_all_initial": fraction_nearest_initial,
                "mean_distance_increase": float(np.mean(neighbor_adaptive - neighbor_all)),
            })
        if (neighbor_curves[0] < neighbor_curves[1] - 1e-14).any():
            raise AssertionError("All-other neighbor CDF must dominate the adaptive-other neighbor CDF")
        for population, distances_all, distances_adaptive in (
            ("uniform_reference", ref_all, ref_adaptive),
            (test_population, test_all, test_adaptive),
        ):
            if (not np.isfinite([distances_all, distances_adaptive]).all()
                    or (distances_all > distances_adaptive + 1e-13).any()):
                raise AssertionError("All-observation distance must not exceed adaptive-only distance")
            uncovered_all = _uncovered(distances_all, radii)
            uncovered_adaptive = _uncovered(distances_adaptive, radii)
            initial_only = uncovered_adaptive - uncovered_all
            if (initial_only < -1e-14).any():
                raise AssertionError("Initial-only coverage contribution cannot be negative")
            nearest_indices = nearest_ref_all if population == "uniform_reference" else nearest_all
            nearest_initial_fraction = float(np.mean(nearest_indices < n_initial))
            for variant, distances, fractions in (
                ("all", distances_all, uncovered_all),
                ("adaptive", distances_adaptive, uncovered_adaptive),
            ):
                if (np.diff(fractions) > 1e-14).any():
                    raise AssertionError("Uncovered fraction must decrease with radius")
                curve_rows.extend({**identity, "population": population, "variant": variant,
                                   "radius": float(radius), "fraction_uncovered": float(fraction)}
                                  for radius, fraction in zip(radii, fractions))
                summary_rows.append({
                    **identity, "population": population, "variant": variant,
                    "n_query_points": len(distances),
                    "n_distance_observations": len(x) if variant == "all" else len(x) - n_initial,
                    "n_training": len(x), "n_initial": n_initial, "n_adaptive": len(x) - n_initial,
                    "mean_distance": float(np.mean(distances)),
                    "median_distance": float(np.median(distances)),
                    "p95_distance": float(np.quantile(distances, 0.95)),
                    "p99_distance": float(np.quantile(distances, 0.99)),
                    "max_distance": float(np.max(distances)),
                    "fraction_nearest_all_initial": nearest_initial_fraction,
                    "mean_distance_increase": float(np.mean(distances_adaptive - distances_all)),
                })
            contribution_rows.extend({
                **identity, "population": population, "radius": float(radius),
                "fraction_adaptive_near": float(1.0 - ua),
                "fraction_initial_only_near": float(delta),
                "fraction_no_observation_near": float(uf),
            } for radius, ua, delta, uf in zip(radii, uncovered_adaptive, initial_only, uncovered_all))
            categories = _categories(distances_all, distances_adaptive, classification_radius)
            counts = {category: int(np.count_nonzero(categories == category)) for category in (
                "adaptive_near", "initial_only_near", "no_observation_near",
            )}
            if sum(counts.values()) != len(categories):
                raise AssertionError("Radius categories must be disjoint and exhaustive")
            classification_rows.extend({
                **identity, "population": population, "radius": classification_radius,
                "category": category, "count": count, "fraction": count / len(categories),
                "n_query_points": len(categories),
            } for category, count in counts.items())

        point_frame = test_base.copy()
        point_frame["method"], point_frame["gp_seed"] = method, seed
        for j, name in enumerate(names):
            point_frame[f"unit_{name}"] = test[:, j]
        point_frame["distance_all"] = test_all
        point_frame["distance_adaptive"] = test_adaptive
        point_frame["distance_increase"] = np.maximum(test_adaptive - test_all, 0.0)
        point_frame["nearest_all_phase"] = source["phase"].to_numpy()[nearest_all]
        point_frame["nearest_all_evaluation"] = source["evaluation"].to_numpy()[nearest_all]
        point_frame["nearest_adaptive_evaluation"] = source["evaluation"].to_numpy()[nearest_adaptive]
        for column in ("master_seed", "seed"):
            if column in source:
                point_frame[f"nearest_training_{column}"] = source[column].iloc[0]
        point_frame["classification_radius"] = classification_radius
        point_frame["category"] = _categories(test_all, test_adaptive, classification_radius)
        point_frames.append(point_frame)
        for variant, tree, distances in (("all", all_tree, ref_all), ("adaptive", adaptive_tree, ref_adaptive)):
            corner_distances, _ = tree.query(corners, k=1)
            index = int(np.argmax(distances))
            candidate, distance, location = reference[index], float(distances[index]), "grid_reference"
            corner_index = int(np.argmax(corner_distances))
            if corner_distances[corner_index] > distance:
                candidate, distance, location = corners[corner_index], float(corner_distances[corner_index]), "domain_corner"
            row = {**identity, "variant": variant, "max_lower_bound": distance,
                   "reference_max_distance": float(np.max(distances)), "candidate_source": location}
            for j, name in enumerate(names):
                row[f"unit_{name}"] = float(candidate[j])
                row[name] = float(lower[j] + candidate[j] * (upper[j] - lower[j]))
            hole_rows.append(row)
        provenance_rows.append({
            **identity, "export_directory": str(directory), "training_source_csv": str(source_path),
            "n_training": len(x), "n_initial": n_initial, "n_adaptive": len(x) - n_initial,
            "reference_points": len(reference), "reference_layout": "cartesian_cell_midpoints",
            "grid_points_per_axis": grid_points_per_axis, "grid_spacing": 1.0 / grid_points_per_axis,
            "classification_radius": classification_radius,
            "test_population": test_population,
            "target_column": target_column, "distance_metric": "Euclidean in fixed normalized domain",
            "training_validated_against_source": True, "gp_refitted": False,
            **{f"lower_{name}": float(lower[j]) for j, name in enumerate(names)},
            **{f"upper_{name}": float(upper[j]) for j, name in enumerate(names)},
        })

    return {
        "curves": pd.DataFrame(curve_rows), "contributions": pd.DataFrame(contribution_rows),
        "summary": pd.DataFrame(summary_rows), "classification": pd.DataFrame(classification_rows),
        "test_distances": pd.concat(point_frames, ignore_index=True),
        "hole_candidates": pd.DataFrame(hole_rows), "provenance": pd.DataFrame(provenance_rows),
        "reference_fit_keys": fit_keys, "reference_points": reference,
        "reference_distances_all": np.stack(all_reference_distances),
        "reference_distances_adaptive": np.stack(adaptive_reference_distances),
        "training_neighbor_distances": pd.concat(training_neighbor_frames, ignore_index=True),
        "training_neighbor_curves": pd.DataFrame(training_neighbor_curve_rows),
        "training_neighbor_summary": pd.DataFrame(training_neighbor_summary_rows),
    }
