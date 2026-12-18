# Definition of the structural material
#--------------------------------------------------------------------------

# Material parameters of the linear elastic model of the structural problem.
# SI units: m, N, Pa
struct Material{T<:Real}
    E::T                        # Young's modulus [Pa = N/m²]
    nu::T                       # Poisson ratio [-]
    h::T                        # plate thickness [m]
    shear_correction::T         # shear correction factor [-]
    rho::T                      # mass density [kg/m³]
    D::T                        # bending stiffness [N·m]
    G::T                        # shear modulus [Pa]
    Iᵣ::T

    function Material(E::Real, nu::Real, h::Real, rho::Real)
        T = promote_type(typeof(E), typeof(nu), typeof(h), typeof(rho), Float64)
        E = convert(T, E)
        nu = convert(T, nu)
        h = convert(T, h)
        rho = convert(T, rho)

        shear_correction  = convert(T, 5 / 6)
        G  = E / (2 * (1 + nu))
        D  = E * h^3 / (12 * (1 - nu^2))
        Iᵣ = h^3 / 12
        new{T}(E, nu, h, shear_correction, rho, D, G, Iᵣ)
    end
end
