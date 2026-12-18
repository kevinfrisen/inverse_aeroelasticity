# InverseAeroelasticity

InverseAeroelasticity is a Julia package for estimating a plate’s material properties
from its deformation in airflow. It couples a flexible plate model with unsteady
potential flow and quantifies uncertainty in both.

<p align="center">
  <a href="inverse_aeroelasticity/docs/images/aeroelastic_coupling.png">
    <img src="inverse_aeroelasticity/docs/images/aeroelastic_coupling.png" width="550" alt="Aeroelastic coupling diagram showing how pressure loads the plate and plate motion changes the airflow">
  </a>
</p>

## Installation

Install [Juliaup](https://github.com/JuliaLang/juliaup#installation), then run these
commands from the repository root.

```sh
cd inverse_aeroelasticity
juliaup add 1.10.11
julia +1.10.11 --project=. -e "using Pkg; Pkg.instantiate()"
```

## Run a deformation experiment

Run this command from the `inverse_aeroelasticity` directory.

```sh
julia +1.10.11 --project=. experiments/deformation_and_flow/run.jl
```

The default run computes means and standard deviations for plate deformation,
velocity, and pressure over ten time steps. It writes the results as CSV files
in `results/deformation_and_flow/very_low/`.

If results already exist, choose a new directory with
`--output results/deformation_and_flow/run2`. See the
[experiment options](inverse_aeroelasticity/experiments/deformation_and_flow/README.md) to change the
material properties or mesh.

## How airflow and plate motion interact

The animations show the same ten time steps from **0.01 to 0.10 s**. Compare
the time labels across views. The white line marks the plate in the flow views,
and σ denotes the posterior standard deviation.

### 1. The plate disturbs the flow

The gradient of the perturbation potential φ gives the change in velocity
relative to the incoming flow. As the disturbance spreads downstream, uncertainty
in φ is greatest along the wake behind the plate.

![Perturbation potential and its standard deviation in the wake](inverse_aeroelasticity/docs/images/perturbation_potential_uncertainty.gif)

### 2. A pressure difference lifts the plate

The solver uses the flow speed and the rate of change of φ to compute pressure.
Near the leading edge, the air above the plate moves faster and has lower
pressure than the air below. The pressure difference pushes the plate upward.

![Flow speed and pressure around the plate over time](inverse_aeroelasticity/docs/images/pressure_velocity.gif)

View [velocity](inverse_aeroelasticity/docs/images/velocity.gif) or [pressure](inverse_aeroelasticity/docs/images/pressure.gif) separately.

### 3. The plate bends and changes the flow

The clamped root stays fixed. The free tip rises, peaks around **0.06–0.07 s**,
then starts to fall. Displacement uncertainty is greatest at the tip. The longer
simulation in Figure 4.3 of the thesis shows how each successive oscillation gets smaller.

![Plate bending upward and starting to return, with displacement uncertainty highest at the free tip](inverse_aeroelasticity/docs/images/plate_deformation.gif)

At the surface, the air and the plate must have the same normal velocity.
The plate’s motion therefore changes the flow and the pressure acting on it.

The model and interpretation follow *Aeroelastic Structural Optimization under
Solver Uncertainty*, sections 3.1.2–3.1.3 (pp. 22–26), 4.2 (pp. 35–38), and
A.2 (pp. 52–55).
