# Experiments

Run the commands below from the Julia project directory `inverse_aeroelasticity`.
Both studies use `run.jl` as their entry point. Add `--help` to list the available options.

## [Expected convergence](expected_convergence/README.md)

Case 1, Case 2, and Random Search use the same evaluation budget. The study
tracks the smallest distance to the reference deformation that each method
has achieved so far.

The first command previews the runs for one mesh. Prepare the
[local reference](expected_convergence/README.md#local-reference) before
removing `--dry-run` to run all three methods. Once the runs finish, use
the second command to summarize the results.

```powershell
julia --project=. experiments/expected_convergence/run.jl --density very_low --dry-run
python experiments/expected_convergence/analysis/summarize.py --meshes very_low
```

By default, the study stores its reference and runs under `results/expected_convergence/`.
You can also run [individual methods](expected_convergence/methods.md).

## [Deformation and flow](deformation_and_flow/README.md)

A single coupled solve computes means and standard deviations for one set
of material parameters. The outputs cover plate deformation, plate velocity,
flow velocity, pressure, and the pressure jump across the plate.

```powershell
julia --project=. experiments/deformation_and_flow/run.jl --E 70e9 --nu 0.33 --h 0.035 --rho 2700
```

This command creates `results/deformation_and_flow/very_low/` with
`deformation.csv`, `flow.csv`, `pressure.csv`, and `metadata.toml`.
Use a new `--output` directory for each additional run. Git excludes these generated results.

## Shared model

[shared/forward_model.jl](shared/forward_model.jl) defines the meshes,
Matérn priors, residual weights, and solver settings for both studies.
