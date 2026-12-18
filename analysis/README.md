# Aeroelasticity analysis

Start with [overview.ipynb](notebooks/overview.ipynb). The first plot shows plate displacement, plate velocity, flow speed and pressure jump. Its bands span one posterior standard deviation. The second plot compares Case 1, Case 2 and Random Search.

Simulation results, numeric reference data and optional archived tables stay local. On a fresh checkout the notebooks describe the missing inputs and skip their plots. No notebook runs a solver or fits a Gaussian process (GP).

## Running the analysis

Use Python 3.11 or newer. Run these commands from `inverse_struct` and select the same Python environment in your notebook editor.

```powershell
python -m pip install -r analysis/requirements.txt
python -m analysis
python -m unittest analysis.test_analysis
```

The analysis command checks the current result directories and reports missing studies. Tests with synthetic inputs always run. Integration checks use local results when available.

## Current experiments

Paths are relative to `inverse_aeroelasticity/results/`. Follow the [field experiment guide](../inverse_aeroelasticity/experiments/deformation_and_flow/README.md) to generate the field tables. The [expected convergence guide](../inverse_aeroelasticity/experiments/expected_convergence/README.md) covers the study names, meshes, seed sequence and evaluation budget.

| Input | Default directory | Checks |
|---|---|---|
| Single coupled solve | `deformation_and_flow/very_low` | Convergence, time steps, IDs, coordinates, standard deviations and pressure consistency between cells and facets |
| Reference | `expected_convergence/reference` | Match observation points and times to `reference_data.json` before computing the relative L1 distance |
| BO | `expected_convergence/gp_bobyqa_sobol_keep_50` | Paired seeds, reference checksum, completion markers and best-so-far mean distance |
| Random Search | `expected_convergence/random_search_125` | Same seeds, reference and budget as BO |

The field plots always use the selected simulation. The reference comparison is optional. To create a missing `reference_data.json` from the verified [local binary reference](../inverse_aeroelasticity/experiments/expected_convergence/README.md#local-reference), run the following command from `inverse_struct/inverse_aeroelasticity`.

```powershell
julia --project=. experiments/expected_convergence/check_setup.jl --export-json
```

Return to `inverse_struct` for the Python commands.

```powershell
python -m analysis fields --fields inverse_aeroelasticity/results/deformation_and_flow/very_low
python -m analysis convergence --meshes very_low --runs 50 --evaluations 125
python -m analysis convergence --summary path/to/expected_convergence.csv
```

The second command requires complete runs for the selected mesh. Use `--bo-root` and `--random-root` for alternative locations, or set `AERO_BO_ROOT` and `AERO_RANDOM_ROOT` before starting Python. The third command checks an existing summary. A summary alone cannot verify seed pairing or reference identity.

For convergence and Bayesian optimization (BO), set `USE_ARCHIVE = False` in the relevant notebook to use new runs. In the overview, select the mesh, run count and budget to match the study. The raw-data analysis uses pointwise 95% Student-t intervals. A single run has no confidence interval.

## BO notebooks

- [GP prediction and exploration](notebooks/gp_prediction_and_exploration.ipynb) compares local and best-observation scores, measures proximity to earlier points and plots the distance distribution around each recommendation.
- [Recommendation regret](notebooks/bo_recommendation_regret.ipynb) computes approximate simple regret and the paired difference by seed. The zero baseline refers to the reference objective. The exact optimum on the validation mesh is unknown.

In raw-data mode these two notebooks can write tables and figures under the selected study's `analysis/plots/low` directory. They expect a low-mesh design with 25 initial and 100 adaptive evaluations per run. Recomputing GP scores requires the portable GP exports and the corresponding validation results and manifests. The validation mesh called `7000` has 7,016 nodes.

The [bo](bo/) package reads histories and GP exports, computes diagnostics and draws the figures. The [validation](validation/) package prepares or checks high-fidelity inputs. Its preparation scripts need a full study and the original mesh, configurable with `AERO_TEST_MESH`. They only prepare inputs. Use `--help` to inspect the options.

```powershell
python -m analysis.validation.prepare_test_set --help
python -m analysis.validation.prepare_local_test_set --help
python -m analysis.validation.prepare_regret_evaluations --help
```

## Optional local archive

The default notebook setting `USE_ARCHIVE = True` reads low-mesh exports from `analysis/data/archive/`. Git ignores `analysis/data/`. With a local archive, run `python -m analysis archive` to print the convergence endpoints, local GP metrics and approximate simple regret.

The [archive reader](archived.py) checks the per-run GP and regret tables against the corresponding method summaries. Best-point scores retain the precision of the original displayed values. The saved convergence bands use bootstrap intervals. The [exploration reader](bo/archived_trajectories.py) loads the saved curves at fixed radii. Changing the radii, checking individual trajectories or ranking observations requires the original BO runs.

Before sharing notebooks, clear their outputs so that local results and file paths stay private.
