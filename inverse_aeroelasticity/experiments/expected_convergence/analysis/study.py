"""Study settings and validation shared by the expected convergence analyses."""

import csv
import hashlib
import math
from pathlib import Path
import tomllib


EXPERIMENT = Path(__file__).resolve().parents[1]
PROJECT = EXPERIMENT.parents[1]
RESULTS_DIR = Path("results") / EXPERIMENT.name
RESULTS = PROJECT / RESULTS_DIR
with (EXPERIMENT / "study_design.toml").open("rb") as stream:
    SETTINGS = tomllib.load(stream)
STUDY_NAME = SETTINGS["study"]
BO_ROOT = RESULTS / STUDY_NAME
RANDOM_ROOT = RESULTS / SETTINGS["random_search_study"]
EVALUATIONS = SETTINGS["n_initial"] + SETTINGS["n_iterations"]
MESHES = tuple(SETTINGS["meshes"])
METHODS = tuple(SETTINGS["methods"])
CASES = ("case1", "case2")


class CollectionError(ValueError):
    """A requested study or one of its result files is inconsistent."""


def parse_meshes(values):
    if values is None:
        return MESHES
    requested = [mesh.strip() for value in values for mesh in value.split(",")]
    meshes = tuple(mesh for mesh in MESHES if mesh in requested)
    if not meshes or len(meshes) != len(requested):
        raise CollectionError(f"Select distinct meshes from {MESHES}")
    return meshes


def experiment_seeds(master_seed, n_runs):
    """Mirror expected_convergence/src/seeds.jl, including collision handling."""
    seeds = []
    for index in range(1, n_runs + 1):
        attempt = 0
        while True:
            key = f"aeroelasticity-run-seed-v1:{master_seed}:{index}:{attempt}"
            raw = hashlib.sha256(key.encode()).digest()[:8]
            seed = int.from_bytes(raw, "big") % (2**31 - 1) + 1
            if seed not in seeds:
                seeds.append(seed)
                break
            attempt += 1
    return seeds


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_completed_history(path):
    """Check the history against the digest saved by Julia's publish_run."""
    done = path.with_suffix(".done.bin")
    if (not done.is_file() or path.with_suffix(".lock").exists()
            or path.with_suffix(".partial.csv").exists()):
        raise CollectionError(f"{path}: incomplete or active run")
    # Julia Serialization stores the field name and the hex string verbatim.
    # Avoid deserializing a binary object just to check the CSV checksum.
    marker = done.read_bytes()
    if (not marker.startswith(b"7JL") or b"csv_sha256" not in marker
            or sha256_file(path).encode("ascii") not in marker):
        raise CollectionError(f"{path}: invalid completion marker or CSV checksum mismatch")


def csv_rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(columns):
            raise CollectionError(f"{path}: unexpected CSV header")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise CollectionError(f"{path}: malformed CSV row")
    return rows


def check_seed_manifest(path, master_seed, seeds):
    expected = [dict(run_index=str(i), master_seed=str(master_seed), seed=str(seed))
                for i, seed in enumerate(seeds, start=1)]
    if csv_rows(path, ("run_index", "master_seed", "seed")) != expected:
        raise CollectionError(f"{path}: unexpected seeds or run order")


def check_fields(source, actual, expected):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise CollectionError(f"{source}: expected {key} = {value!r}")


def check_number(source, actual, expected):
    if not math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-15):
        raise CollectionError(f"{source}: expected {expected}, found {actual}")
