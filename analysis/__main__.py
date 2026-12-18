"""Inspect the current aeroelasticity results without running a simulation."""

import argparse
from pathlib import Path

from .deformation_and_flow import ReferenceGridMismatch, load_fields, reference_distance
from .expected_convergence import load_convergence, read_summary
from .paths import ARCHIVE_DATA, DEFAULT_FIELDS, DEFAULT_RANDOM, DEFAULT_STUDY, DESIGN, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=("overview", "fields", "convergence", "archive"), default="overview")
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS, help="Single deformation and flow run")
    parser.add_argument("--bo-root", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--random-root", type=Path, default=DEFAULT_RANDOM)
    parser.add_argument("--summary", type=Path, help="Read an existing expected_convergence.csv instead of runs")
    parser.add_argument("--meshes", nargs="+", choices=study.MESHES, default=["very_low"])
    parser.add_argument("--runs", type=int, default=DESIGN["runs_per_case_and_mesh"])
    parser.add_argument("--evaluations", type=int, default=study.EVALUATIONS)
    args = parser.parse_args()
    try:
        if args.task == "archive":
            if not ARCHIVE_DATA.is_dir():
                parser.error("The optional archive is missing. Supply the tables in analysis/data/archive/.")
            from . import archived
            print("Historical low-mesh study, 50 runs per method")
            print(archived.load_convergence().groupby("method").tail(1).to_string(index=False))
            print(archived.load_gp_scores()["summary"].to_string(index=False))
            print(archived.load_regret()["summary"].to_string(index=False))
            return
        if args.task in ("fields", "overview"):
            if args.task == "overview" and not args.fields.exists():
                print(f"No field results at {args.fields}")
            else:
                fields = load_fields(args.fields)
                print(f"Fields at {args.fields}")
                print(f"{len(fields.metadata['time_values'])} time steps, "
                      f"{len(fields.deformation)} plate observations, "
                      f"{len(fields.flow)} cell and {len(fields.pressure)} facet records")
                print(f"Peak absolute mean displacement: {1000 * fields.deformation.w_mean.abs().max():.4f} mm")
                try:
                    print(f"Relative L1 distance to reference: {reference_distance(fields):.6g}")
                except (FileNotFoundError, ReferenceGridMismatch) as error:
                    print(f"Skipping reference comparison. {error}")
        if args.task in ("convergence", "overview"):
            if args.summary:
                frame = read_summary(args.summary)
            elif args.task == "overview" and not (args.bo_root.exists() and args.random_root.exists()):
                print("Current convergence runs unavailable.")
                if ARCHIVE_DATA.is_dir():
                    print("Use 'python -m analysis archive' for archived results.")
                return
            else:
                frame = load_convergence(args.bo_root, args.random_root, meshes=args.meshes,
                                         runs=args.runs, evaluations=args.evaluations)
            print(frame.groupby(["mesh", "method"]).tail(1).to_string(index=False))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
