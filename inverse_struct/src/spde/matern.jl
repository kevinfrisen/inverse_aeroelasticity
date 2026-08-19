function assemble_matern_precision(
    plate::PlateDiscretization,
    tau::Real,
    matern_range::Real,
    smoothness::Integer,
)
    primal_value(tau) > 0 ||
        throw(ArgumentError("tau must be positive."))
    primal_value(matern_range) > 0 ||
        throw(ArgumentError("matern_range must be positive."))
    smoothness >= 1 ||
        throw(ArgumentError("smoothness must be at least one."))

    discretization = FEMDiscretization(
        plate.grid,
        plate.interpolation,
        plate.qr_bending,
    )
    model =
        MaternModel(discretization; smoothness=Int(smoothness))
    scalar_precision = sparse(
        precision_matrix(
            model;
            τ=tau,
            range=matern_range,
        ),
    )

    field_dofs = field_dof_indices(plate.dh)
    n_scalar = size(scalar_precision, 1)
    all(dofs -> length(dofs) == n_scalar, field_dofs) ||
        throw(DimensionMismatch(
            "The scalar Matérn precision does not match the " *
            "three structural field dimensions.",
        ))

    T = eltype(scalar_precision)
    precision =
        spzeros(T, ndofs(plate.dh), ndofs(plate.dh))
    for dofs in field_dofs
        precision[dofs, dofs] = scalar_precision
    end
    return Symmetric(precision)
end

function MaternPrior(
    plate::PlateDiscretization,
    tau::Real,
    matern_range::Real,
    smoothness::Integer,
)
    T = promote_type(
        typeof(tau),
        typeof(matern_range),
        Float64,
    )
    tau_T = convert(T, tau)
    range_T = convert(T, matern_range)
    precision = assemble_matern_precision(
        plate,
        tau_T,
        range_T,
        smoothness,
    )
    return MaternPrior(
        tau_T,
        range_T,
        Int(smoothness),
        precision,
    )
end
