"""
Dimensionless scaling of the reduced stochastic state.
"""
struct StateScaling{T<:Real,V<:AbstractVector{T}}
    displacement::V
    velocity::V
    time::T
end

"""
Matérn prior and its assembled spatial precision matrix.
"""
struct MaternPrior{T<:Real,Q}
    tau::T
    range::T
    smoothness::Int
    precision::Q
end

"""
Composition of a deterministic structural model, a spatial Matérn prior, and
the scaling used for the dimensionless stochastic state.
"""
struct StructuralSPDEModel{SM,P,S}
    structural::SM
    prior::P
    scaling::S
end

function build_state_scaling(
    structural::StructuralModel;
    w_scale::Real=1.0e-3,
    theta1_scale::Real=
        w_scale / structural.plate.length,
    theta2_scale::Real=
        w_scale / structural.plate.width,
    time_scale::Real=structural.Δt,
)
    for (name, value) in (
        (:w_scale, w_scale),
        (:theta1_scale, theta1_scale),
        (:theta2_scale, theta2_scale),
        (:time_scale, time_scale),
    )
        primal_value(value) > 0 ||
            throw(ArgumentError("$name must be positive."))
    end

    T = promote_type(
        typeof(w_scale),
        typeof(theta1_scale),
        typeof(theta2_scale),
        typeof(time_scale),
        Float64,
    )
    plate = structural.plate
    n_dofs = ndofs(plate.dh)
    full_scale = zeros(T, n_dofs)
    w_dofs, theta1_dofs, theta2_dofs =
        field_dof_indices(plate.dh)
    full_scale[w_dofs] .= convert(T, w_scale)
    full_scale[theta1_dofs] .=
        convert(T, theta1_scale)
    full_scale[theta2_dofs] .=
        convert(T, theta2_scale)

    displacement = restrict_field_to_free_dofs(
        full_scale,
        structural.free_dofs,
    )
    time_T = convert(T, time_scale)
    velocity = displacement ./ time_T
    return StateScaling(displacement, velocity, time_T)
end

function StructuralSPDEModel(
    structural::StructuralModel;
    tau::Real,
    matern_range::Real,
    smoothness::Integer,
    w_scale::Real=1.0e-3,
    theta1_scale::Real=
        w_scale / structural.plate.length,
    theta2_scale::Real=
        w_scale / structural.plate.width,
    time_scale::Real=structural.Δt,
)
    prior = MaternPrior(
        structural.plate,
        tau,
        matern_range,
        smoothness,
    )
    scaling = build_state_scaling(
        structural;
        w_scale=w_scale,
        theta1_scale=theta1_scale,
        theta2_scale=theta2_scale,
        time_scale=time_scale,
    )
    return StructuralSPDEModel(
        structural,
        prior,
        scaling,
    )
end

spatial_state_dimension(model::StructuralSPDEModel) =
    2 * length(model.structural.free_dofs)
