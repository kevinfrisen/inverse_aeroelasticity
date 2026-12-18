# These consts are fixed. Changing these requires changing the mesh
SPAN = 2.0
CHORD = 1.0

#--------------------------------------------------------------------------
# Container for the parameters of the full potential flow problem.
#--------------------------------------------------------------------------

struct FullPotentialParameters{T, V}
    rho_inf::T
    a_inf::T
    gamma::T
    v_inf::V
    v_inf2::T
end

function FullPotentialParameters(attack_deg::Real, mach_inf::Real, a_inf::Real, rho_inf::Real, gamma::Real)
    isfinite(a_inf) && a_inf > 0 || throw(ArgumentError(
        "The freestream speed of sound must be finite and positive.",
    ))
    alpha = deg2rad(attack_deg)
    speed_inf = mach_inf * a_inf
    v_inf = Vec{3}((
        speed_inf * cos(alpha),
        0.0,
        speed_inf * sin(alpha),
    ))
    return FullPotentialParameters(
        rho_inf,
        a_inf,
        gamma,
        v_inf,
        v_inf ⋅ v_inf,
    )
end

#--------------------------------------------------------------------------
# Define physical quantities for the full potential flow problem.
#--------------------------------------------------------------------------

# Unsteady density
# with velocity = ∇ϕ and potential_t = ∂ₜϕ the time derivative
function density(velocity, potential_t, params::FullPotentialParameters)
    base = 1 -
        (params.gamma - 1) / (2 * params.a_inf^2) *
        (
            2 * potential_t +
            velocity ⋅ velocity -
            params.v_inf2
        )
        exponent = 1 / (params.gamma - 1)
    return params.rho_inf * base^exponent
end

# Static pressure obtained from the isentropic relation. Only pressure
# differences enter the structural load, so no separate gauge pressure is
# required.
function pressure(rho, parameters::FullPotentialParameters)
    pressure_inf =
        parameters.rho_inf * parameters.a_inf^2 / parameters.gamma

    return pressure_inf *
           (rho / parameters.rho_inf)^parameters.gamma
end

# Computes the mass flux at the farfield
function mass_flux(normal, parameters::FullPotentialParameters)
    return parameters.rho_inf *
           (parameters.v_inf ⋅ normal)
end
