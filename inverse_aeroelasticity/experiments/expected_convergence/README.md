# Expected convergence

This study compares **Case 1, Case 2, and Random Search** on four meshes
(`very_low`, `low`, `low_mid`, and `medium`). All three methods use the same
50 seeds generated from master seed 2026 and the same reference deformation.

For each seed, Bayesian optimization (BO) starts with 25 Sobol points and
evaluates 100 additional candidates. Each BO run uses fresh observations
and a new Gaussian process (GP). Random Search draws 125 independent
candidates per seed. See [study_design.toml](study_design.toml) for the
study settings. The file records the standard study. Solver and acquisition
defaults are defined in [forward_model.jl](../shared/forward_model.jl) and
[configuration.jl](src/configuration.jl).

## Local reference

Run these commands from the Julia project directory `inverse_aeroelasticity`.
The repository includes the meshes. Reference data and study results stay
local. To check the five meshes without running a simulation, use

```powershell
julia --project=. experiments/expected_convergence/check_setup.jl --meshes-only
```

For the full study, place a verified `reference_deformation.bin` in
`results/expected_convergence/reference/`. If you need to generate it,
the following command runs the expensive dense-mesh simulation. Use an
empty reference directory and the Julia version from `Manifest.toml`.

```powershell
julia --project=. experiments/expected_convergence/run_method.jl reference --output results/expected_convergence/reference
```

Run `check_setup.jl` without options to verify the binary against the
study checksum and mesh. A different numerical environment can yield a
different checksum. In that case the standard study stops to prevent
mixing references. The optional `--export-json` flag writes the verified
observation points, times and deformation to `reference_data.json` for
Python. It preserves any existing export.

```powershell
julia --project=. experiments/expected_convergence/check_setup.jl
julia --project=. experiments/expected_convergence/check_setup.jl --export-json
```

## Run locally

The first command previews the planned runs for one mesh. The second runs
all three methods. Change `--density` to select another mesh.

```powershell
julia --project=. experiments/expected_convergence/run.jl --density very_low --dry-run
julia --project=. experiments/expected_convergence/run.jl --density very_low
```

The script verifies the reference in `results/expected_convergence/reference`
and copies it into both output directories. A reference supplied in
`inputs/` takes precedence and must match the study checksum.

- To try two seeds per method, pass `--runs 2` to `run.jl`. Use the same
  option with `summarize.py` and `progress.py`. The optional collector
  expects all 50 seeds. The copied `repeat_settings.toml` describes the
  full study. The actual list of seeds is in `seeds.csv`.
- `--workers` and `--blas-threads` each default to 1.
- `--output` sets the base directory for both output directories. It defaults
  to `results/expected_convergence`.

BO counts the 25 initial points separately from its 100 iterations.
Random Search counts all 125 candidates as iterations. The study keeps
their results in separate directories to reflect this difference.

When you restart the study, the runner skips completed seeds. See
[Individual methods and CSV columns](methods.md) for settings and details
on resuming runs. The study manifest includes a checksum of the Julia source
files. If an existing study used an older version of the code, choose a new
base directory with `--output` for new runs. You can still analyze the
existing CSV files.

## Analyze results

Use Python 3.11 or later. The optional first command checks that the BO
histories and GP exports are complete for all 50 seeds. The second command
compares the smallest distance achieved so far between the mean deformation
and the reference (`best_mean_distance` for BO and `best_distance` for
Random Search). Both scripts check each CSV against its Julia completion
marker. Copy the original files without converting line endings.

For each mesh, method, and evaluation index, the summary reports the mean
across seeds, the sample standard deviation, and a pointwise 95% confidence
interval. The default output file is `<bo-root>/expected_convergence.csv`.

```powershell
python experiments/expected_convergence/analysis/collect_results.py --meshes very_low
python experiments/expected_convergence/analysis/summarize.py --meshes very_low
```

Both scripts accept `--meshes very_low low` or `--meshes very_low,low`.
Omit `--meshes` to process all four meshes.

- For `collect_results.py`, use `--study-dir DIR` to select another BO
  directory and `--archive FILE.tar.gz` to create a verified archive.
- For `summarize.py`, use `--bo-root results/expected_convergence/gp_bobyqa_sobol_keep_50`
  and `--random-root results/expected_convergence/random_search_125` to specify the input
  directories. The comparison defaults to `--runs 50 --evaluations 125 --master-seed 2026`.
  Use `--output PATH` to set the output file.

## Monitor progress

```powershell
python experiments/expected_convergence/analysis/progress.py --density very_low
python experiments/expected_convergence/analysis/progress.py --method random_search --density very_low
```
