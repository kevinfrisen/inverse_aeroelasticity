#!/usr/bin/env python3
"""BO or Random-Search progress and best values by seed, as a snapshot or live view."""

import argparse
import csv
import datetime
import math
from pathlib import Path
import sys
import time
from typing import NamedTuple, Optional

if __package__:
    from .study import BO_ROOT, CASES, EVALUATIONS, MESHES, RANDOM_ROOT, SETTINGS
else:
    from study import BO_ROOT, CASES, EVALUATIONS, MESHES, RANDOM_ROOT, SETTINGS


class BestPoint(NamedTuple):
    value: float
    evaluation: int
    phase: str
    bo_iteration: int
    elapsed_seconds: Optional[float]


class Progress(NamedTuple):
    initial: int = 0
    bo: int = 0
    evaluations: int = 0
    status: str = "--"
    best_objective: Optional[BestPoint] = None
    best_mean: Optional[BestPoint] = None


def finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def update_best(previous, value, evaluation, phase, bo_iteration, elapsed):
    # Strict comparison preserves the first occurrence of an equal best value.
    if value is not None and (previous is None or value < previous.value):
        return BestPoint(value, evaluation, phase, bo_iteration, elapsed)
    return previous


def complete_rows(path):
    # The writer flushes each CSV record. Ignore a trailing record still being written.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(line for line in stream if line.endswith("\n"))


def read_progress(directory, case, seed, budget):
    is_random = case == "random_search"
    stem = directory / (case + "_" + str(seed))
    final = Path(str(stem) + ".csv")
    partial = Path(str(stem) + ".partial.csv")
    marker = Path(str(stem) + ".done.bin")
    for attempt in range(2):
        path = final if final.is_file() and marker.is_file() else (
            partial if partial.is_file() else final
        )
        initial = bo = evaluations = 0
        best_objective = best_mean = None
        if not path.is_file():
            return Progress()
        try:
            for row in complete_rows(path):
                if None in row or any(value is None for value in row.values()):
                    continue
                try:
                    evaluation = int(row["evaluation"])
                    phase = "random" if is_random else row["phase"]
                    bo_iteration = 0 if is_random else int(row["bo_iteration"])
                    if int(row["seed"]) != seed or evaluation != evaluations + 1:
                        continue
                    if phase not in (("random",) if is_random else ("initial", "bo")):
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                initial += phase == "initial"
                bo += phase == "bo"
                evaluations = evaluation
                elapsed = finite_number(row.get("elapsed_seconds"))
                best_objective = update_best(
                    best_objective, finite_number(row.get("distance")),
                    evaluation, phase, bo_iteration, elapsed,
                )
                best_mean = update_best(
                    best_mean, finite_number(row.get("distance" if is_random else "mean_distance")),
                    evaluation, phase, bo_iteration, elapsed,
                )
            done = path == final and marker.is_file() and evaluations == budget
            status = "fertig" if done else ("Teil" if path == partial else "CSV")
            return Progress(initial, bo, evaluations, status, best_objective, best_mean)
        except FileNotFoundError:
            # A worker may have just renamed .partial.csv to the final CSV.
            continue
        except (OSError, UnicodeError, csv.Error):
            return Progress(status="Fehler")
    return Progress(status="Wechsel")


def best_columns(point):
    if point is None:
        return "{:>14s} {:>10s} {:>9s}".format("--", "--", "--")
    if point.phase == "random":
        step = "R{}".format(point.evaluation)
    else:
        step = "S{}".format(point.evaluation) if point.phase == "initial" else (
            "B{}".format(point.bo_iteration)
        )
    found = "E{}/{}".format(point.evaluation, step)
    elapsed = "--"
    if point.elapsed_seconds is not None and point.elapsed_seconds >= 0:
        hours, rest = divmod(int(point.elapsed_seconds), 3600)
        minutes, seconds = divmod(rest, 60)
        elapsed = "{:02d}:{:02d}:{:02d}".format(hours, minutes, seconds)
    return "{:14.7g} {:>10s} {:>9s}".format(point.value, found, elapsed)


def render(args):
    study = Path(args.study).resolve()
    is_random = getattr(args, "method", "bo") == "random_search"
    budget = args.iterations if is_random else args.initial + args.iterations
    selected_case = getattr(args, "case", "both")
    cases = (("random_search",) if is_random else
             CASES if selected_case == "both" else (selected_case,))
    labels = {"case1": "Case 1", "case2": "Case 2", "random_search": "Baseline"}
    seeds = []
    seed_error = None
    try:
        for row in complete_rows(study / "seeds.csv"):
            seed = int(row["seed"])
            if seed not in seeds:
                seeds.append(seed)
            if len(seeds) == args.runs:
                break
    except FileNotFoundError:
        seed_error = "seeds.csv noch nicht vorhanden; noch kein Seed-Fortschritt lesbar."
    except (OSError, UnicodeError, csv.Error, KeyError, TypeError, ValueError) as error:
        seed_error = "seeds.csv nicht lesbar: " + str(error)

    states = {
        case: [read_progress(study / case / args.density, case, seed, budget)
               for seed in seeds]
        for case in cases
    }
    lines = [
        ("Random-Search-Fortschritt | " if is_random else "BO-Fortschritt | ")
        + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        str(study),
        ("Netz: {} | {} Seeds x {} Zufallsauswertungen".format(
            args.density, args.runs, budget) if is_random else
         "Netz: {} | je Case {} Seeds x ({} Sobol + {} BO)".format(
            args.density, args.runs, args.initial, args.iterations)),
    ]
    if seed_error:
        lines.append(seed_error)
    elif len(seeds) < args.runs:
        lines.append("Erst {} von {} Seeds im Seed-Manifest vorhanden.".format(len(seeds), args.runs))
    lines.append("")
    for case, rows in states.items():
        total = sum(row.evaluations for row in rows)
        done = sum(row.status == "fertig" for row in rows)
        target = args.runs * budget
        lines.append(
            "{}: {:2d}/{:2d} fertig | {:4d}/{:4d} Auswertungen ({:5.1f}%)".format(
                labels[case], done, args.runs,
                total, target, 100 * total / target))
    for index, seed in enumerate(seeds):
        if is_random:
            row = states["random_search"][index]
            lines.extend([
                "",
                "Seed {} | Lauf {}/{}".format(seed, index + 1, args.runs),
                "{:8s} | {:11s} {:>6s} {:7s} | {:>14s} {:>10s} {:>9s}".format(
                    "Methode", "Auswertungen", "%", "Status", "best_distance", "gefunden", "nach"),
                "{:8s} | {:5d}/{:<5d} {:5.1f}% {:7s} | {}".format(
                    "Baseline", row.evaluations, budget, 100 * row.evaluations / budget,
                    row.status, best_columns(row.best_objective)),
            ])
            continue
        lines.extend([
            "",
            "Seed {} | Lauf {}/{}".format(seed, index + 1, args.runs),
            "{:6s} | {:5s} {:7s} {:>6s} {:7s} | {:>14s} {:>10s} {:>9s} | {:>14s} {:>10s} {:>9s}".format(
                "Case", "Sobol", "BO", "%", "Status", "best_objective", "gefunden", "nach",
                "best_mean", "gefunden", "nach"),
        ])
        for case, rows in states.items():
            row = rows[index]
            lines.append("{:6s} | {:2d}/{:<2d} {:3d}/{:<3d} {:5.1f}% {:7s} | {} | {}".format(
                case.replace("case", "Case "), row.initial, args.initial, row.bo, args.iterations,
                100 * row.evaluations / budget, row.status,
                best_columns(row.best_objective), best_columns(row.best_mean)))
    if is_random:
        lines.extend([
            "",
            "best_distance = min(distance) des Joint-Mittelwerts.",
            "gefunden: E = Auswertung, R = Zufallspunkt; erster Fund bei Gleichstand.",
            "nach: protokollierte Zeit HH:MM:SS seit Random-Search-Start; ohne Solveraufbau/Wartezeit.",
        ])
    else:
        lines.extend([
            "",
            "best_objective = min(distance); best_mean = min(mean_distance) des Joint-Mittelwerts.",
            "gefunden: E = Auswertung, S = Sobol-Punkt, B = BO-Iteration; erster Fund bei Gleichstand.",
            "nach: protokollierte Zeit HH:MM:SS seit BO-Start inkl. Sobol; ohne Solveraufbau/Wartezeit.",
        ])
    lines.extend([
        "Teil = Teil-CSV (auch unterbrochen moeglich); -- = keine CSV; CSV = Abschlussdatei fehlt.",
        "fertig = volle CSV + Abschlussdatei. Prozent zaehlt Auswertungen, nicht Laufzeit.",
    ])
    return "\n".join(lines)


def live_view(args, curses):
    def run(screen):
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        screen.keypad(True)
        screen.timeout(200)
        top = left = 0
        next_refresh = 0
        lines = []
        while True:
            if time.monotonic() >= next_refresh:
                lines = render(args).splitlines()
                next_refresh = time.monotonic() + args.watch
            height, width = screen.getmaxyx()
            visible = max(1, height - 2)
            top = max(0, min(top, len(lines) - visible))
            left = max(0, min(left, max(map(len, lines), default=0) - max(1, width - 1)))
            screen.erase()
            for index, line in enumerate(lines[top:top + visible]):
                try:
                    screen.addnstr(index, 0, line[left:], max(0, width - 1))
                except curses.error:
                    pass
            footer = "{}s | Pfeile: scrollen | Bild auf/ab | r: neu laden | q: Ende | Zeile {}/{}".format(
                args.watch, top + 1, len(lines))
            try:
                screen.addnstr(height - 1, 0, footer, max(0, width - 1), curses.A_REVERSE)
            except curses.error:
                pass
            screen.refresh()
            key = screen.getch()
            if key in (ord("q"), ord("Q"), 27):
                return
            if key in (ord("r"), ord("R")):
                next_refresh = 0
            elif key == curses.KEY_DOWN:
                top += 1
            elif key == curses.KEY_UP:
                top -= 1
            elif key == curses.KEY_NPAGE:
                top += visible
            elif key == curses.KEY_PPAGE:
                top -= visible
            elif key == curses.KEY_RIGHT:
                left += 8
            elif key == curses.KEY_LEFT:
                left -= 8
            elif key == curses.KEY_HOME:
                top = left = 0
            elif key == curses.KEY_END:
                top = len(lines)
    curses.wrapper(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", type=Path,
                        help="Override the result directory for the selected method")
    parser.add_argument("--method", choices=("bo", "random_search"), default="bo",
                        help="bo: paired Case 1/2 view; random_search: baseline view")
    parser.add_argument("--case", choices=("both", *CASES), default="both",
                        help="Show both BO cases or only one (ignored for random_search)")
    parser.add_argument("--density", default=MESHES[0])
    parser.add_argument("--runs", type=int, default=SETTINGS["runs_per_case_and_mesh"])
    parser.add_argument("--initial", type=int, default=SETTINGS["n_initial"],
                        help="Initial BO evaluations (ignored for random_search)")
    parser.add_argument("--iterations", type=int,
                        help="BO iterations or total random-search evaluations per seed")
    parser.add_argument("--watch", type=float, metavar="SECONDS",
                        help="Scrollable live view; arrows/PageUp/PageDown scroll, q exits")
    args = parser.parse_args()
    is_random = args.method == "random_search"
    if args.study is None:
        args.study = RANDOM_ROOT if is_random else BO_ROOT
    if args.iterations is None:
        args.iterations = EVALUATIONS if is_random else SETTINGS["n_iterations"]
    if args.runs < 1 or args.initial < 0 or args.iterations < 0:
        parser.error("runs must be positive; initial/iterations must be nonnegative")
    if args.method == "bo" and args.initial < 1:
        parser.error("BO needs a positive initial count")
    if args.method == "random_search" and args.iterations < 1:
        parser.error("Random search needs a positive iteration count")
    if args.watch is not None:
        if not math.isfinite(args.watch) or args.watch <= 0:
            parser.error("--watch must be a finite positive interval")
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            parser.error("--watch needs an interactive terminal; omit it for a snapshot")
        try:
            import curses
        except ImportError:
            parser.error("Live view needs Python curses; omit --watch for a snapshot")
        try:
            live_view(args, curses)
        except KeyboardInterrupt:
            pass
    else:
        print(render(args))


if __name__ == "__main__":
    main()
