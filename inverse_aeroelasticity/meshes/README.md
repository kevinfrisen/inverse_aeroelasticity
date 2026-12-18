# Aerodynamic meshes

The experiments read the six candidate meshes and one reference mesh from
the supplied `.msh` files. They leave the meshes unchanged. The optional
[mesh generator](generation/generate_candidate_mesh.jl) can reproduce
`very_low`, `low_mid`, and `high_mid` locally.

| Density | File | Nodes | Tetrahedra |
|---|---|---:|---:|
| `very_low` | `wind_candidates_very_low.msh` | 1,659 | 6,364 |
| `low` | `wind_candidates_low.msh` | 3,317 | 13,355 |
| `low_mid` | `wind_candidates_low_mid.msh` | 4,443 | 18,464 |
| `medium` | `wind_candidates_medium.msh` | 5,568 | 23,513 |
| `high_mid` | `wind_candidates_high_mid.msh` | 9,277 | 40,664 |
| `high` | `wind_candidates_high.msh` | 12,985 | 58,296 |
| Reference | `wing_reference.msh` | 20,291 | 92,373 |

Both studies default to `very_low` when launched with `run.jl`. Running a
single method with `run_method.jl` defaults to `low`. To select `low_mid` in
either optimization case, pass `--density low_mid` on the command line or
`density = :low_mid` in Julia.

The [solver test](../test/solver.jl) runs one coupled time step on `very_low`.
Use [`check_setup.jl`](../experiments/expected_convergence/check_setup.jl)
to check the four candidate meshes used in the convergence study.

## Geometry

All meshes use a plate with a 1 m chord and a 2 m span. The flow domain
extends over `x = [-2.5, 6]`, `y = [0, 4]`, and `z = [-2, 2]` in meters.
The two sides of the plate and wake interface have separate nodes, except
along the leading edge and the spanwise tip, where they remain joined.
All files use the same 21 physical group names, including `FLUID`,
`PLATE_PLUS`, `PLATE_MINUS`, `WAKE_PLUS`, and `WAKE_MINUS`.

## Mesh generation

All meshes were generated with [`build_wing_mesh`](generation/build_wing_mesh.jl).
The package includes the standalone function without the original script’s
automatic example call. The experiments only need the supplied mesh files.

The generation settings were Gmsh 4.13.1, a refinement distance of 1 m,
random seed 1, and MSH format 4.1. To use a single meshing thread, the
generator sets `General.NumThreads`, `Mesh.MaxNumThreads1D`,
`Mesh.MaxNumThreads2D`, and `Mesh.MaxNumThreads3D` to 1.
These settings apply only during mesh generation.

### Reproduce the intermediate and coarse meshes

Gmsh controls local edge lengths. The generator uses the calibrated values
below to reach each target node count. Counts include the duplicate nodes
on the two sides of the interface. Each target rounds up to the next integer.

| Density | Target node count | `h_near` | `h_far` |
|---|---|---:|---:|
| `very_low` | `ceil(3317 / 2) = 1659` | 0.2 | 0.951 |
| `low_mid` | `ceil((3317 + 5568) / 2) = 4443` | 0.11 | 0.7733 |
| `high_mid` | `ceil((5568 + 12985) / 2) = 9277` | 0.0765 | 0.605735 |

Run the following commands from the `inverse_aeroelasticity` directory
using Julia 1.10.11 and the supplied `Manifest.toml`.

```bash
julia --project=. meshes/generation/generate_candidate_mesh.jl very_low very_low_reproduced.msh
julia --project=. meshes/generation/generate_candidate_mesh.jl low_mid low_mid_reproduced.msh
julia --project=. meshes/generation/generate_candidate_mesh.jl high_mid high_mid_reproduced.msh
```

The generator requires Gmsh 4.13.1 and checks the node count before copying
the mesh to the requested path. It refuses to overwrite an existing file.
If you omit the output path, it uses `meshes/wind_candidates_<density>.msh`,
which already exists in the package.

Separate runs reproduced all three files byte for byte. The `low_mid` mesh
reached 4,443 nodes and 18,464 tetrahedra without adding or removing nodes
after meshing. Numerical details can vary across platforms. Use the supplied
files to reproduce the studies exactly.

| Density | SHA-256 of the supplied mesh |
|---|---|
| `very_low` | `20538fc265c1dc429c41b93530553727490e6857bacf0a55c7dea5240012ccbe` |
| `low_mid` | `9982b086a5c2420631dec33dfad321207d402f114f009d8a87913be3513894dc` |
| `high_mid` | `effc15720ff744e885d15fffa442e6d3dadf186d21db26be35422da02abf8559` |

### Origin of the low and high meshes

The `low` and `high` meshes were first generated with an unchanged copy of
the original meshing function. The `low` mesh used `h_near = 0.13` and
`h_far = 0.90`. The `high` mesh used `h_near = 0.065` and `h_far = 0.55`.

On September 9, 2026, the original function reproduced both meshes in a
temporary directory. Both outputs matched the supplied files byte for byte.
The check left all four mesh files present at the time unchanged. It skipped
the automatic example call to preserve any existing `wing.msh`.

The SHA-256 digest of the original script used for that check was
`7967d6e5deeb9a84805d58bc49947b1b35ca10bb62abe90d3f2bb7fd794bf9e4`.
