#--------------------------------------------------------------------------
# Cell flow
#--------------------------------------------------------------------------

function allocate_cell_flow(
    potential,
    disc::AerodynamicDiscretization,
    parameters::FullPotentialParameters,
)
    T = eltype(potential)
    n_cells = getncells(disc.grid)

    return (
        velocity = fill(
            parameters.v_inf * zero(T),
            n_cells,
        ),
        potential_t = similar(potential, n_cells),
        rho = similar(potential, n_cells),
    )
end
