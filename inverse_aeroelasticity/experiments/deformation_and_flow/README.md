# Deformation, velocity, and pressure for one set of material parameters

Each run solves the coupled model once on a single mesh. All fields come
from the same joint posterior distribution over time. Run the commands
below from the `inverse_aeroelasticity` directory.

```powershell
julia --project=. experiments/deformation_and_flow/run.jl
```

On a fresh checkout, this command generates the files for the analysis in
`results/deformation_and_flow/very_low/`. If that directory already contains
results, choose a new directory with `--output`.
The default run uses the `very_low` mesh, the reference material parameters,
and ten time steps of 0.01 s each. You can change each material parameter
independently. This example sets the plate thickness to 30 mm and keeps
the other material parameters at their default values.

```powershell
julia --project=. experiments/deformation_and_flow/run.jl --h 0.030 --output results/deformation_and_flow/h30
```

| Argument | Default | Description |
|---|---:|---|
| `--E` | `70e9` | Young’s modulus in Pa |
| `--nu` | `0.33` | Poisson’s ratio |
| `--h` | `0.035` | Plate thickness in m |
| `--rho` | `2700` | Plate density in kg/m³ |
| `--density` | `very_low` | [Candidate mesh](../../meshes/README.md) for the flow solver |
| `--time-steps`, `--time-step-size` | `10`, `0.01` | Number of time steps and step size in s |
| `--samples`, `--seed` | `256`, `2026` | Number of posterior samples and random seed |

## Results

The default output directory is `results/deformation_and_flow/<density>/`.
The script preserves existing results. To run again on the same mesh,
use `--output` to select a new directory. The script writes `metadata.toml`
last. It records the material parameters, mesh, time steps, and sample count.

| File | Evaluation points | Quantities with `_mean` and `_std` columns |
|---|---|---|
| `deformation.csv` | 11 × 21 points on the plate at each time step | Vertical displacement `w` in m and vertical plate velocity `plate_velocity` in m/s |
| `flow.csv` | Center of each fluid cell | Velocity components `vx`, `vy`, `vz` and magnitude `speed` in m/s, static pressure `pressure` in Pa |
| `pressure.csv` | Each pair of opposing plate faces | Pressure on the lower and upper surfaces (`p_lower`, `p_upper`) and pressure jump `delta_p` in Pa |

All three CSV files include the time step index, time in seconds, and
coordinates in meters. The `lower_cell` and `upper_cell` columns refer to
`cell_id` in `flow.csv` at the same time step. A positive pressure jump
acts in the direction of positive displacement.

The deformation mean and standard deviation come directly from the joint
Gaussian approximation. The projection onto the observation points accounts
for covariances between degrees of freedom. The mean state also gives the
mean flow velocity components and the mean vertical plate velocity.

The solver uses joint samples of entire trajectories to estimate the standard
deviations of the velocity components and the means and standard deviations
of speed and pressure. The unsteady pressure calculation accounts for the
time derivative of the velocity potential. Computing the pressure jump as
`p_lower - p_upper` for each sample preserves the correlation between the
two sides of the plate. Sample standard deviations use `samples - 1` as
the denominator in the variance calculation.

## Access results from Julia

```julia
include("experiments/deformation_and_flow/run.jl")
D = DeformationAndFlow
result = D.run_experiment(D.options(E=75e9, output="results/deformation_and_flow/E75"))
result.deformation.mean
result.deformation.standard_deviation
result.flow.fields      # (vx, vy, vz, speed, pressure) × cell × time step
result.flow.fields_std
result.flow.jump
result.flow.jump_std
```
