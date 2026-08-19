# InverseStruct

Julia package for the structural plate model, its Matérn-SPDE uncertainty
model, and the two supplied gradient-enhanced Bayesian-optimization cases.

## Setup

From the `inverse_struct` directory:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
Pkg.test()
```

`GaussianMarkovRandomFields` is pinned to a Git revision in `Manifest.toml`,
so setup does not depend on a sibling checkout.

## Bayesian-optimization cases

The executable configurations for the two supplied BO cases are stored in the
package root:

- `inverse_struct_case_1.jl`
- `inverse_struct_case_2.jl`

Common BO functions are loaded from `src/bo/shared.jl`. Case-specific methods
are loaded from `src/case1` and the active `bo_*.jl` files in `src/case2`.
Separate namespaces allow both cases to retain methods with the same names:

```julia
using InverseStruct

case1 = InverseStruct.BayesianOptimizationCase1
case2 = InverseStruct.BayesianOptimizationCase2

case1.main(0)
case2.main(0)
```

The original implementations of `log_expected_improvement` and
`maximize_ei_sobol_multistart` from case 2 are used by both cases. Case 1 adds
its interior weight in `find_next_sample`.

## Parallel case-2 seed experiment

The experiment runner uses `Xoshiro` to draw `N` distinct random seeds and
runs the unchanged case-2 BO methods in separate Julia processes:

```powershell
julia --project=. experiments/run_case2_parallel.jl 8
```

The experiment-specific `main` does not calculate a predicted minimum and does
not create posterior plots. Its default outputs are written below
`results/case2_parallel`:

- `iteration_statistics.csv`: mean and population standard deviation of the
  sampled objective and the incumbent-best objective for every BO iteration
- `iteration_statistics_seeds.csv`: selected seeds and paths of their outputs
- `runs/seed_<seed>_history.csv`: unchanged case-2 convergence history per run
- `runs/seed_<seed>.log`: console output per run

Use `--master-seed=S` to reproduce the selected seeds and `--workers=K` to set
the number of parallel worker processes. During execution, the main process
reports worker starts, completed or failed runs, active seeds, elapsed time,
progress, and an estimated remaining time. The heartbeat interval defaults to
30 seconds and can be changed with `--status-interval=SECONDS`. Run with
`--help` for all options.

## Parallel case-1 seed experiment

Case 1 has an equivalent Xoshiro-seeded parallel runner:

```powershell
julia --project=. experiments/run_case1_parallel.jl 8 --workers=4
```

It uses the unchanged case-1 BO configuration but intentionally skips the
predicted-minimum calculation and posterior plots. Status messages and output
files follow the same structure as case 2 and are written below
`results/case1_parallel`. The heartbeat interval can be changed with
`--status-interval=SECONDS`.

## Source layout

- `src/structural`: finite-element plate model and observations
- `src/spde`: structural SPDE, precision construction, and sampling
- `src/bo/embedded_cases.jl`: isolated namespaces for the two BO scripts
- `src/bo/shared.jl`: common functions extracted from both BO scripts
- `src/bo/parameter_space.jl`: shared parameter transformations
- `src/bo/acquisition.jl`: shared case-2 acquisition implementation
- `src/bo/optimization.jl`: shared gradient-GP construction and batch prediction
- `src/bo/structural_helpers.jl`: shared observation-point construction
- `src/bo/kernel.jl`: gradient-GP support used by both scripts
- `src/bo/objective.jl`: trajectory objective support used by both scripts
- `src/bo/regulations.jl`: regularization support used by case 2
- `src/case1`: unchanged case-1 model, objective, optimization, and output methods
- `src/case2/bo_*.jl`: unchanged active case-2 methods
- `src/visualization`: posterior plotting support used by both scripts
