"""
    Material(E, nu, h, rho; shear_correction=5 / 6)

Isotropic Mindlin-Reissner plate material. All inputs are promoted to one
scalar type so material parameters may carry `ForwardDiff.Dual` values.
"""
struct Material{T<:Real}
    E::T
    nu::T
    h::T
    shear_correction::T
    rho::T
    D::T
    G::T
    Iᵣ::T

    function Material(
        E::Real,
        nu::Real,
        h::Real,
        rho::Real;
        shear_correction::Real=5 / 6,
    )
        T = promote_type(
            typeof(E),
            typeof(nu),
            typeof(h),
            typeof(rho),
            typeof(shear_correction),
            Float64,
        )
        E_T = convert(T, E)
        nu_T = convert(T, nu)
        h_T = convert(T, h)
        rho_T = convert(T, rho)
        shear_T = convert(T, shear_correction)

        E_T > zero(T) ||
            throw(ArgumentError("Young's modulus E must be positive."))
        -one(T) < nu_T < convert(T, 0.5) ||
            throw(ArgumentError("Poisson ratio nu must lie in (-1, 0.5)."))
        h_T > zero(T) ||
            throw(ArgumentError("Plate thickness h must be positive."))
        rho_T > zero(T) ||
            throw(ArgumentError("Mass density rho must be positive."))
        shear_T > zero(T) ||
            throw(ArgumentError("shear_correction must be positive."))

        G = E_T / (2 * (one(T) + nu_T))
        D = E_T * h_T^3 /
            (12 * (one(T) - nu_T^2))
        Iᵣ = h_T^3 / 12

        return new{T}(
            E_T,
            nu_T,
            h_T,
            shear_T,
            rho_T,
            D,
            G,
            Iᵣ,
        )
    end
end

function bending_constitutive_matrix(material::Material)
    T = typeof(material.D)
    ν = material.nu

    return material.D * T[
        one(T)  ν       zero(T)
        ν       one(T)  zero(T)
        zero(T) zero(T) (one(T) - ν) / 2
    ]
end

function shear_constitutive_matrix(material::Material)
    T = typeof(material.G)
    factor =
        material.shear_correction *
        material.G *
        material.h

    return factor * T[
        one(T)  zero(T)
        zero(T) one(T)
    ]
end
