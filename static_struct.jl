using Ferrite, FerriteGmsh, SparseArrays, BlockArrays
using Ferrite: VTKGridFile

# Finite element mesh of the 2D computational domain.
# All unknowns of the structural model are discretized on this grid.
grid = generate_grid(Triangle, (40, 20), Vec((0.0, 0.0)), Vec((2.0, 1.0)))

# Boundary facet sets used later for Dirichlet or Neumann conditions.
# The names should reflect the physical meaning of the boundary parts.
addfacetset!(grid, "top_plate", x -> x[2] ≈ 1.0)
addfacetset!(grid, "left_plate", x -> abs(x[1]) < 1.0e-6)
addfacetset!(grid, "right_plate", x -> x[1] ≈ 2.0)
addfacetset!(grid, "bottom_plate", x -> abs(x[2]) < 1.0e-6);

# Discrete approximation spaces for the structural unknowns:
# w      = vertical displacement
# theta  = rotation variable
# alpha  = auxiliary field introduced in the weak formulation
ip_w = Lagrange{RefTriangle, 1}()
ip_θ₁ = Lagrange{RefTriangle, 1}()
ip_θ₂ = Lagrange{RefTriangle, 1}()
ip_alpha₁₁ = Lagrange{RefTriangle, 1}()
ip_alpha₁₂ = Lagrange{RefTriangle, 1}()
ip_alpha₂₁ = Lagrange{RefTriangle, 1}()
ip_alpha₂₂ = Lagrange{RefTriangle, 1}();

# The DofHandler distributes the global degrees of freedom on the mesh.
# The order of add! defines the local block structure of the discrete system:
# first w, then theta, then alpha.
dh = DofHandler(grid)
add!(dh, :w, ip_w)
add!(dh, :theta_1, ip_θ₁)
add!(dh, :theta_2, ip_θ₂)
add!(dh, :alpha_11, ip_alpha₁₁)
add!(dh, :alpha_12, ip_alpha₁₂)
add!(dh, :alpha_21, ip_alpha₂₁)
add!(dh, :alpha_22, ip_alpha₂₂)
close!(dh);

# Quadrature rule for the cell integrals in the weak form.
# The order should be chosen high enough for the polynomial degree of the integrand.
qr = QuadratureRule{RefTriangle}(2);

# CellValues store shape functions, gradients, and integration weights
# needed to assemble the element contributions for each field.
cv_w = CellValues(qr, ip_w)
cv_θ₁ = CellValues(qr, ip_θ₁)
cv_θ₂ = CellValues(qr, ip_θ₂)
cv_alpha₁₁ = CellValues(qr, ip_alpha₁₁);
cv_alpha₁₂ = CellValues(qr, ip_alpha₁₂);
cv_alpha₂₁ = CellValues(qr, ip_alpha₂₁);
cv_alpha₂₂ = CellValues(qr, ip_alpha₂₂);

# Constraint handler for essential boundary conditions.
# Each condition should match one physical constraint from the derivation.
ch = ConstraintHandler(dh)
# θ₁ = θ₂ = w = 0 at the left side => mounted on the wall
add!(ch, Dirichlet(:w, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
add!(ch, Dirichlet(:theta_1, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
add!(ch, Dirichlet(:theta_2, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
close!(ch);

# Material parameters of the linear elastic model of the structural problem.
E = 200.0e3                          # Young's modulus [MPa]
nu = 0.3                             # Poisson's ratio [-]
h = 0.1                              # Mindlin plate tickness [m]
κ = 5 / 6                            # Shear correction factor [-]
D = E * h^3 / (12 * (1 - nu^2))      # Bending stiffness [force * length]
G = E / (2 * (1 + nu))               # Shear mudulus
Iᵣ = h^3 / 12                        # Rotational inertia / second moment through the thickness [m^3]


# Assemble the local element matrix contributions associated with the first PDE.
# This routine fills the blocks that appear in Eq. 1 on the current finite element.
function assemble_cell_Eq1!(cellvalues_w::CellValues,
                            cellvalues_alpha₁₁::CellValues,
                            cellvalues_alpha₂₂::CellValues,
                            Mₑ)
    # Number of local basis functions per field
    n_w   = getnbasefunctions(cellvalues_w)
    n_alpha11 = getnbasefunctions(cellvalues_alpha₁₁)
    n_alpha22 = getnbasefunctions(cellvalues_alpha₂₂)
    # Block id for readability
    w_block, alpha₁₁_block, alpha₂₂_block = 1, 4, 7

    
    for q_point in 1:getnquadpoints(cellvalues_w)
        dΩ = getdetJdV(cellvalues_w, q_point)

        for i in 1:n_w
            ∇ψᵢ = shape_gradient(cellvalues_w, q_point, i)
            ψᵢ  = shape_value(cellvalues_w, q_point, i)

            # The stiffness matrix of w
            for j in 1:n_w
                ∇ϕⱼ = shape_gradient(cellvalues_w, q_point, j)
                Mₑ[BlockIndex((w_block, w_block), (i, j))] += (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
            end

            # The mass matrix of alpha₁₁
            for j in 1:n_alpha11
                ϕⱼ = shape_value(cellvalues_alpha₁₁, q_point, j)
                Mₑ[BlockIndex((w_block, alpha₁₁_block), (i, j))] += (ψᵢ * ϕⱼ) * dΩ
            end

            # The mass matrix of alpha₂₂
            for j in 1:n_alpha22
                ϕⱼ = shape_value(cellvalues_alpha₂₂, q_point, j)
                Mₑ[BlockIndex((w_block, alpha₂₂_block), (i, j))] += (ψᵢ * ϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end


# Assemble the local element matrix contributions associated with the second PDE.
# This routine fills the blocks that appear in Eq. 2 on the current finite element.
function assemble_cell_Eq2!(cellvalues_θ₁::CellValues,
                            cellvalues_alpha₁₁::CellValues,
                            cellvalues_alpha₂₂::CellValues,
                            Mₑ)
    # Number of local basis functions per field
    n_θ1  = getnbasefunctions(cellvalues_θ₁)
    n_alpha11 = getnbasefunctions(cellvalues_alpha₁₁)
    n_alpha22 = getnbasefunctions(cellvalues_alpha₂₂)
    # Block id for readability
    θ₁_block, alpha₁₁_block, alpha₂₂_block = 2, 4, 7

    
    for q_point in 1:getnquadpoints(cellvalues_θ₁)
        dΩ = getdetJdV(cellvalues_θ₁, q_point)

        for i in 1:n_θ1
            ∇ψᵢ = shape_gradient(cellvalues_θ₁, q_point, i)

            # The stiffness matrix of alpha₁₁
            for j in 1:n_alpha11
                ∇ϕⱼ = shape_gradient(cellvalues_alpha₁₁, q_point, j)
                Mₑ[BlockIndex((θ₁_block, alpha₁₁_block), (i, j))] -= D * (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
            end

            # The stiffness matrix of alpha₂₂
            for j in 1:n_alpha22
                ∇ϕⱼ = shape_gradient(cellvalues_alpha₂₂, q_point, j)
                Mₑ[BlockIndex((θ₁_block, alpha₂₂_block), (i, j))] -= D * (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end


# Assemble the local element matrix contributions associated with the third PDE.
# This routine fills the blocks that appear in Eq. 3 on the current finite element.
function assemble_cell_Eq3!(cellvalues_θ₂::CellValues,
                            cellvalues_alpha₁₂::CellValues,
                            cellvalues_alpha₂₁::CellValues,
                            Mₑ)
    # Number of local basis functions per field
    n_θ₂ = getnbasefunctions(cellvalues_θ₂)
    n_alpha₁₂ = getnbasefunctions(cellvalues_alpha₁₂)
    n_alpha₂₁ = getnbasefunctions(cellvalues_alpha₂₁)
    # Block id for readability
    θ₂_block, alpha₁₂_block, alpha₂₁_block = 3, 5, 6

    coef = 2 * κ * G * h / (D * (1 - nu))
    
    for q_point in 1:getnquadpoints(cellvalues_θ₂)
        dΩ = getdetJdV(cellvalues_θ₂, q_point)

        for i in 1:n_θ₂
            ψᵢ  = shape_value(cellvalues_θ₂, q_point, i)
            ∇ψᵢ = shape_gradient(cellvalues_θ₂, q_point, i)

            # The stiffness and mass matrix of alpha₁₂
            for j in 1:n_alpha₁₂
                ϕⱼ = shape_value(cellvalues_alpha₁₂, q_point, j)
                ∇ϕⱼ = shape_gradient(cellvalues_alpha₁₂, q_point, j)
                # stiffness matrix
                Mₑ[BlockIndex((θ₂_block, alpha₁₂_block), (i, j))] -= (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
                # scaled mass matrix
                Mₑ[BlockIndex((θ₂_block, alpha₁₂_block), (i, j))] -= coef * (ψᵢ * ϕⱼ) * dΩ
            end

            # The stiffness and mass matrix of alpha₂₁
            for j in 1:n_alpha₂₁
                ϕⱼ = shape_value(cellvalues_alpha₂₁, q_point, j)
                ∇ϕⱼ = shape_gradient(cellvalues_alpha₂₁, q_point, j)
                # stiffness matrix
                Mₑ[BlockIndex((θ₂_block, alpha₂₁_block), (i, j))] += (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
                # scaled mass matrix
                Mₑ[BlockIndex((θ₂_block, alpha₂₁_block), (i, j))] += coef * (ψᵢ * ϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_11.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha11!(
    cellvalues_θ₁::CellValues,
    cellvalues_alpha₁₁::CellValues,
    Mₑ)
        # Number of local basis functions per field
    n_θ₁ = getnbasefunctions(cellvalues_θ₁)
    n_alpha₁₁ = getnbasefunctions(cellvalues_alpha₁₁)
    # Block id for readability
    θ₁_block, alpha₁₁_block = 2, 4

    for q_point in 1:getnquadpoints(cellvalues_θ₁)
        dΩ = getdetJdV(cellvalues_θ₁, q_point)
        for i in 1:n_alpha₁₁
            ϕᵢ = shape_value(cellvalues_alpha₁₁, q_point, i)

            ###  the equation for alpha₁₁ = θ₁,₁ = ∂θ₁/∂x₁

            # the mass matrix of alpha₁₁
            for j in 1:n_alpha₁₁
                ϕⱼ = shape_value(cellvalues_alpha₁₁, q_point, j)
                Mₑ[BlockIndex((alpha₁₁_block, alpha₁₁_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            end
            
            # the coupling matrix B of θ₁,₁ and alpha₁₁
            for j in 1:n_θ₁
                ∂ₓϕⱼ = shape_gradient(cellvalues_θ₁, q_point, j)[1]
                Mₑ[BlockIndex((alpha₁₁_block, θ₁_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_12.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha12!(
    cellvalues_θ₁::CellValues,
    cellvalues_alpha₁₂::CellValues,
    Mₑ)
        # Number of local basis functions per field
    n_θ₁ = getnbasefunctions(cellvalues_θ₁)
    n_alpha₁₂ = getnbasefunctions(cellvalues_alpha₁₂)
    # Block id for readability
    θ₁_block, alpha₁₂_block = 2, 5

    for q_point in 1:getnquadpoints(cellvalues_θ₁)
        dΩ = getdetJdV(cellvalues_θ₁, q_point)
        for i in 1:n_alpha₁₂
            ϕᵢ = shape_value(cellvalues_alpha₁₂, q_point, i)

            ###  the equation for alpha₁₂ = θ₁,₂ = ∂θ₁/∂x₂

            # the mass matrix of alpha₁₂
            for j in 1:n_alpha₁₂
                ϕⱼ = shape_value(cellvalues_alpha₁₂, q_point, j)
                Mₑ[BlockIndex((alpha₁₂_block, alpha₁₂_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            end
            
            # the coupling matrix B of θ₁,₂ and alpha₁₂
            for j in 1:n_θ₁
                ∂ₓϕⱼ = shape_gradient(cellvalues_θ₁, q_point, j)[2]
                Mₑ[BlockIndex((alpha₁₂_block, θ₁_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_21.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha21!(
    cellvalues_θ₂::CellValues,
    cellvalues_alpha₂₁::CellValues,
    Mₑ)
    # Number of local basis functions per field
    n_θ₂ = getnbasefunctions(cellvalues_θ₂)
    n_alpha₂₁ = getnbasefunctions(cellvalues_alpha₂₁)
    # Block id for readability
    θ₂_block, alpha₂₁_block = 3, 6

    for q_point in 1:getnquadpoints(cellvalues_θ₂)
        dΩ = getdetJdV(cellvalues_θ₂, q_point)
        for i in 1:n_alpha₂₁
            ϕᵢ = shape_value(cellvalues_alpha₂₁, q_point, i)

            ###  the equation for alpha₂₁ = θ₂,₁ = ∂θ₂/∂x₁

            # the mass matrix of alpha₂₁
            for j in 1:n_alpha₂₁
                ϕⱼ = shape_value(cellvalues_alpha₂₁, q_point, j)
                Mₑ[BlockIndex((alpha₂₁_block, alpha₂₁_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            end
            
            # the coupling matrix B of θ₂,₁ and alpha₂₁
            for j in 1:n_θ₂
                ∂ₓϕⱼ = shape_gradient(cellvalues_θ₂, q_point, j)[1]
                Mₑ[BlockIndex((alpha₂₁_block, θ₂_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_22.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha22!(
    cellvalues_θ₂::CellValues,
    cellvalues_alpha₂₂::CellValues,
    Mₑ)
    # Number of local basis functions per field
    n_θ₂ = getnbasefunctions(cellvalues_θ₂)
    n_alpha₂₂ = getnbasefunctions(cellvalues_alpha₂₂)
    # Block id for readability
    θ₂_block, alpha₂₂_block = 3, 7

    for q_point in 1:getnquadpoints(cellvalues_θ₂)
        dΩ = getdetJdV(cellvalues_θ₂, q_point)
        for i in 1:n_alpha₂₂
            ϕᵢ = shape_value(cellvalues_alpha₂₂, q_point, i)

            ###  the equation for alpha₂₂ = θ₂,₂ = ∂θ₂/∂x₂

            # the mass matrix of alpha₂₂
            for j in 1:n_alpha₂₂
                ϕⱼ = shape_value(cellvalues_alpha₂₂, q_point, j)
                Mₑ[BlockIndex((alpha₂₂_block, alpha₂₂_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            end
            
            # the coupling matrix B of θ₂,₂ and alpha₂₂
            for j in 1:n_θ₂
                ∂ₓϕⱼ = shape_gradient(cellvalues_θ₂, q_point, j)[2]
                Mₑ[BlockIndex((alpha₂₂_block, θ₂_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local boundary contribution on the current facet for the first PDE.
# This routine computes the element-level load contribution associated with boundary terms.
function assemble_cell_bounadry_Eq1!(
        facetvalues_w::FacetValues,
        Mₑ)
    # Number of local basis functions per field
    n_w   = getnbasefunctions(facetvalues_w)
    # Block id for readability
    w_block = 1
    
    for q_point in 1:getnquadpoints(facetvalues_w)
        dΓ = getdetJdV(facetvalues_w, q_point)
        n  = getnormal(facetvalues_w, q_point)

        for i in 1:n_w
            ψᵢ  = shape_value(facetvalues_w, q_point, i)

            for j in 1:n_w
                ∇ϕⱼ = shape_gradient(facetvalues_w, q_point, j)
                Mₑ[BlockIndex((w_block, w_block), (i, j))] -= ψᵢ * (∇ϕⱼ ⋅ n) * dΓ
            end
        end
    end;
    return Mₑ
end

# Assemble the local boundary contribution on the current facet for the first PDE.
# This routine computes the element-level load contribution associated with boundary terms.
function assemble_cell_bounadry_Eq2!(
        facetvalues_θ₁::FacetValues,
        facetvalues_alpha₁₁::FacetValues,
        facetvalues_alpha₂₂::FacetValues,
        Mₑ)
    # Number of local basis functions per field
    n_θ₁   = getnbasefunctions(facetvalues_θ₁)
    n_alpha₁₁   = getnbasefunctions(facetvalues_alpha₁₁)
    n_alpha₂₂   = getnbasefunctions(facetvalues_alpha₂₂)
    # Block id for readability
    θ₁_block, alpha₁₁_block, alpha₂₂_block = 2, 4, 7
    
    for q_point in 1:getnquadpoints(facetvalues_θ₁)
        dΓ = getdetJdV(facetvalues_θ₁, q_point)
        n  = getnormal(facetvalues_θ₁, q_point)

        for i in 1:n_θ₁
            ψᵢ  = shape_value(facetvalues_θ₁, q_point, i)

            for j in 1:n_alpha₁₁
                ∇ϕⱼ = shape_gradient(facetvalues_alpha₁₁, q_point, j)
                Mₑ[BlockIndex((θ₁_block, alpha₁₁_block), (i, j))] += ψᵢ * (∇ϕⱼ ⋅ n) * dΓ
            end

            for j in 1:n_alpha₂₂
                ∇ϕⱼ = shape_gradient(facetvalues_alpha₂₂, q_point, j)
                Mₑ[BlockIndex((θ₁_block, alpha₂₂_block), (i, j))] += ψᵢ * (∇ϕⱼ ⋅ n) * dΓ
            end
        end
    end;
    return Mₑ
end

# Assemble the global finite element system.
# This routine loops over all cells and facets, computes the local contributions,
# and inserts them into the global matrix.
function assemble_global!(
    M,
    dh::DofHandler,
    cellvalues_w::CellValues,
    cellvalues_θ₁::CellValues,
    cellvalues_θ₂::CellValues,
    cellvalues_alpha₁₁::CellValues,
    cellvalues_alpha₁₂::CellValues,
    cellvalues_alpha₂₁::CellValues,
    cellvalues_alpha₂₂::CellValues)

    n_w   = getnbasefunctions(cellvalues_w)
    n_θ1  = getnbasefunctions(cellvalues_θ₁)
    n_θ2  = getnbasefunctions(cellvalues_θ₂)
    n_alpha11 = getnbasefunctions(cellvalues_alpha₁₁)
    n_alpha12 = getnbasefunctions(cellvalues_alpha₁₂)
    n_alpha21 = getnbasefunctions(cellvalues_alpha₂₁)
    n_alpha22 = getnbasefunctions(cellvalues_alpha₂₂)

    # Calculate the total number of base functions
    n = n_w + n_θ1 + n_θ2 + n_alpha11 + n_alpha12 + n_alpha21 + n_alpha22

    # Initialize a matrix for a single element
    Mₑ = BlockedArray(
        zeros(n, n),
        [n_w, n_θ1, n_θ2, n_alpha11, n_alpha12, n_alpha21, n_alpha22],
        [n_w, n_θ1, n_θ2, n_alpha11, n_alpha12, n_alpha21, n_alpha22],
    )

    assembler = start_assemble(M)
    for cell in CellIterator(dh)
        # Initialize the matrix for a new element
        fill!(Mₑ, 0.0)

        reinit!(cellvalues_w, cell)
        reinit!(cellvalues_θ₁, cell)
        reinit!(cellvalues_θ₂, cell)
        reinit!(cellvalues_alpha₁₁, cell)
        reinit!(cellvalues_alpha₁₂, cell)
        reinit!(cellvalues_alpha₂₁, cell)
        reinit!(cellvalues_alpha₂₂, cell)

        assemble_cell_Eq1!(cellvalues_w, cellvalues_alpha₁₁, cellvalues_alpha₂₂, Mₑ)
        assemble_cell_Eq2!(cellvalues_θ₁, cellvalues_alpha₁₁, cellvalues_alpha₂₂, Mₑ)
        assemble_cell_Eq3!(cellvalues_θ₂, cellvalues_alpha₁₂, cellvalues_alpha₂₁, Mₑ)

        assemble_cell_Eq_for_alpha11!(cellvalues_θ₁, cellvalues_alpha₁₁, Mₑ)
        assemble_cell_Eq_for_alpha12!(cellvalues_θ₁, cellvalues_alpha₁₂, Mₑ)
        assemble_cell_Eq_for_alpha21!(cellvalues_θ₂, cellvalues_alpha₂₁, Mₑ)
        assemble_cell_Eq_for_alpha22!(cellvalues_θ₂, cellvalues_alpha₂₂, Mₑ)

        assemble!(assembler, celldofs(cell), Mₑ)
    end
    return M
end

# Assemble a constant transverse pressure over the entire plate surface.
# In this plate model the pressure enters as a domain load in the equation for w.
function assemble_pressure_load!(
    f,
    dh::DofHandler,
    cellvalues_w::CellValues,
    cellvalues_θ₁::CellValues,
    pressure
)
    n_w  = getnbasefunctions(cellvalues_w)
    n_θ₁ = getnbasefunctions(cellvalues_θ₁)

    for cell in CellIterator(dh)
        reinit!(cellvalues_w, cell)
        reinit!(cellvalues_θ₁, cell)

        dofs = celldofs(cell)

        # Offsets im lokalen DOF-Vektor
        offset_w  = 0
        offset_θ₁ = n_w

        for q in 1:getnquadpoints(cellvalues_w)
            dΩ = getdetJdV(cellvalues_w, q)

            # Presure term for Eq 1
            for i in 1:n_w
                ϕᵢ = shape_value(cellvalues_w, q, i)
                global_dof = dofs[offset_w + i]
                f[global_dof] -= pressure * ϕᵢ * dΩ
            end

            # Presure term for Eq 2
            for i in 1:n_θ₁
                ϕᵢ = shape_value(cellvalues_θ₁, q, i)
                global_dof = dofs[offset_θ₁ + i]
                f[global_dof] -= pressure * ϕᵢ * dΩ
            end
        end
    end

    return f
end

# Here begins the actual solving of the system

# construct the system matrix
M = allocate_matrix(dh)
assemble_global!(M, dh, cv_w, cv_θ₁, cv_θ₂, cv_alpha₁₁, cv_alpha₁₂, cv_alpha₂₁, cv_alpha₂₂)

# Constant pressure on the whole plate surface.
# Use a negative sign here if your convention is "downward pressure".
pressure = 5.0

# Assemble the global load vector
f = zeros(ndofs(dh))
assemble_pressure_load!(f, dh, cv_w, cv_θ₁, pressure)

apply!(M, f, ch)

# solve the linear system 
# solution contains the discrete values of w and theta at the nodes of the mesh
solution = M \ f


# Export the discrete solution in VTK format.
# Ferrite writes all fields stored in the DofHandler automatically.
VTKGridFile("static_struct_v1", dh) do vtk
    write_solution(vtk, dh, solution)
end
