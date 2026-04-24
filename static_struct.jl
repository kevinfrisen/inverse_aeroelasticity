using Ferrite, FerriteGmsh, SparseArrays, BlockArrays
using Ferrite: VTKGridFile

# Finite element mesh of the 2D computational domain.
# All unknowns of the structural model are discretized on this grid.
grid = generate_grid(Triangle, (20, 10), Vec((0.0, 0.0)), Vec((2.0, 1.0)))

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

# Define the interpolation scheme
ip = Lagrange{RefTriangle, 1}()

# The DofHandler distributes the global degrees of freedom on the mesh.
# The order of add! defines the local block structure of the discrete system:
# first w, then theta, then alpha.
dh = DofHandler(grid)
add!(dh, :w, ip)
add!(dh, :theta_1, ip)
add!(dh, :theta_2, ip)
add!(dh, :alpha_11, ip)
add!(dh, :alpha_12, ip)
add!(dh, :alpha_21, ip)
add!(dh, :alpha_22, ip)
close!(dh);

# Quadrature rule for the cell integrals in the weak form.
# The order should be chosen high enough for the polynomial degree of the integrand.
qr = QuadratureRule{RefTriangle}(2);

# CellValues store shape functions, gradients, and integration weights
# needed to assemble the element contributions for each field.
cv = CellValues(qr, ip)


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
G = E / (2 * (1 + nu))               # Shear modulus
Iᵣ = h^3 / 12                        # Rotational inertia / second moment through the thickness [m^3]

# Block id for readability
w_block, θ₁_block, θ₂_block, alpha₁₁_block, alpha₁₂_block, alpha₂₁_block, alpha₂₂_block = 1, 2, 3, 4, 5, 6, 7

# Assemble the local element matrix contributions associated with the first PDE.
# This routine fills the blocks that appear in Eq. 1 on the current finite element.
function assemble_cell_Eq1!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)
    
    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i in 1:n_basefuncs
            ∇ψᵢ = shape_gradient(cellvalues, q_point, i)
            ψᵢ  = shape_value(cellvalues, q_point, i)

            
            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)
                ϕⱼ = shape_value(cellvalues, q_point, j)
                mass = (ψᵢ * ϕⱼ) * dΩ

                # The stiffness matrix of w
                Mₑ[BlockIndex((w_block, w_block), (i, j))] += (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ

                # The mass matrix of alpha₁₁
                Mₑ[BlockIndex((w_block, alpha₁₁_block), (i, j))] += mass

                # The mass matrix of alpha₂₂
                Mₑ[BlockIndex((w_block, alpha₂₂_block), (i, j))] += mass
            end
        end
    end;
    return Mₑ
end


# Assemble the local element matrix contributions associated with the second PDE.
# This routine fills the blocks that appear in Eq. 2 on the current finite element.
function assemble_cell_Eq2!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs  = getnbasefunctions(cellvalues)
    
    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i in 1:n_basefuncs
            ∇ψᵢ = shape_gradient(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)
                stiffness = D * (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
                
                # The stiffness matrix of alpha₁₁
                Mₑ[BlockIndex((θ₁_block, alpha₁₁_block), (i, j))] -= stiffness

                # The stiffness matrix of alpha₂₂
                Mₑ[BlockIndex((θ₁_block, alpha₂₂_block), (i, j))] -= stiffness
            end
        end
    end;
    return Mₑ
end


# Assemble the local element matrix contributions associated with the third PDE.
# This routine fills the blocks that appear in Eq. 3 on the current finite element.
function assemble_cell_Eq3!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)

    coef = 2 * κ * G * h / (D * (1 - nu))
    
    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i in 1:n_basefuncs
            ψᵢ  = shape_value(cellvalues, q_point, i)
            ∇ψᵢ = shape_gradient(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ϕⱼ = shape_value(cellvalues, q_point, j)
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)
                stiffness = (∇ψᵢ ⋅ ∇ϕⱼ) * dΩ
                mass = coef * (ψᵢ * ϕⱼ) * dΩ

                # The stiffness and mass matrix of alpha₁₂
                Mₑ[BlockIndex((θ₂_block, alpha₁₂_block), (i, j))] -= stiffness
                Mₑ[BlockIndex((θ₂_block, alpha₁₂_block), (i, j))] -= mass

                # The stiffness and mass matrix of alpha₂₁
                Mₑ[BlockIndex((θ₂_block, alpha₂₁_block), (i, j))] += stiffness
                Mₑ[BlockIndex((θ₂_block, alpha₂₁_block), (i, j))] += mass
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_11.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha11!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)

    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)
        for i in 1:n_basefuncs
            ϕᵢ = shape_value(cellvalues, q_point, i)

            ###  the equation for alpha₁₁ = θ₁,₁ = ∂θ₁/∂x₁

            for j in 1:n_basefuncs
                # the mass matrix of alpha₁₁
                ϕⱼ = shape_value(cellvalues, q_point, j)
                Mₑ[BlockIndex((alpha₁₁_block, alpha₁₁_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            
                # the coupling matrix B of θ₁,₁ and alpha₁₁
                ∂ₓϕⱼ = shape_gradient(cellvalues, q_point, j)[1]
                Mₑ[BlockIndex((alpha₁₁_block, θ₁_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_12.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha12!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)

    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)
        for i in 1:n_basefuncs
            ϕᵢ = shape_value(cellvalues, q_point, i)

            ###  the equation for alpha₁₂ = θ₁,₂ = ∂θ₁/∂x₂

            for j in 1:n_basefuncs
                # the mass matrix of alpha₁₂
                ϕⱼ = shape_value(cellvalues, q_point, j)
                Mₑ[BlockIndex((alpha₁₂_block, alpha₁₂_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            
                # the coupling matrix B of θ₁,₂ and alpha₁₂
                ∂ₓϕⱼ = shape_gradient(cellvalues, q_point, j)[2]
                Mₑ[BlockIndex((alpha₁₂_block, θ₁_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_21.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha21!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)

    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)
        for i in 1:n_basefuncs
            ϕᵢ = shape_value(cellvalues, q_point, i)

            ###  the equation for alpha₂₁ = θ₂,₁ = ∂θ₂/∂x₁

            for j in 1:n_basefuncs
                # the mass matrix of alpha₂₁
                ϕⱼ = shape_value(cellvalues, q_point, j)
                Mₑ[BlockIndex((alpha₂₁_block, alpha₂₁_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            
                # the coupling matrix B of θ₂,₁ and alpha₂₁
                ∂ₓϕⱼ = shape_gradient(cellvalues, q_point, j)[1]
                Mₑ[BlockIndex((alpha₂₁_block, θ₂_block), (i, j))] -= (ϕᵢ * ∂ₓϕⱼ) * dΩ
            end
        end
    end;
    return Mₑ
end

# Assemble the local element matrix contributions associated with alpha_22.
# This routine fills the blocks that appear in the Eq. for the alphas on the current finite element.
function assemble_cell_Eq_for_alpha22!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)

    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)
        for i in 1:n_basefuncs
            ϕᵢ = shape_value(cellvalues, q_point, i)

            ###  the equation for alpha₂₂ = θ₂,₂ = ∂θ₂/∂x₂

            for j in 1:n_basefuncs
                # the mass matrix of alpha₂₂
                ϕⱼ = shape_value(cellvalues, q_point, j)
                Mₑ[BlockIndex((alpha₂₂_block, alpha₂₂_block), (i, j))] += (ϕᵢ * ϕⱼ) * dΩ
            
                # the coupling matrix B of θ₂,₂ and alpha₂₂
                ∂ₓϕⱼ = shape_gradient(cellvalues, q_point, j)[2]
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
function assemble_global!(M, dh::DofHandler, cellvalues::CellValues)
    # number of basis functions per field
    n = getnbasefunctions(cellvalues)
    total_n = 7 * n # 7 fields in total

    # Initialize a matrix for a single element
    # with defined blocks for each
    Mₑ = BlockedArray(
        zeros(total_n, total_n),
        [n, n, n, n, n, n, n],
        [n, n, n, n, n, n, n],
    )

    assembler = start_assemble(M)
    for cell in CellIterator(dh)
        # Initialize the matrix for a new element
        fill!(Mₑ, 0.0)

        reinit!(cellvalues, cell)

        assemble_cell_Eq1!(cellvalues, Mₑ)
        assemble_cell_Eq2!(cellvalues, Mₑ)
        assemble_cell_Eq3!(cellvalues, Mₑ)

        assemble_cell_Eq_for_alpha11!(cellvalues, Mₑ)
        assemble_cell_Eq_for_alpha12!(cellvalues, Mₑ)
        assemble_cell_Eq_for_alpha21!(cellvalues, Mₑ)
        assemble_cell_Eq_for_alpha22!(cellvalues, Mₑ)

        assemble!(assembler, celldofs(cell), Mₑ)
    end
    return M
end

# Assemble a constant transverse pressure over the entire plate surface.
# In this plate model the pressure enters as a domain load in the equation for w.
function assemble_pressure_load!(f, dh::DofHandler, cellvalues::CellValues, pressure)
    # number of basis funcsions
    n_basefuncs  = getnbasefunctions(cellvalues)

    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)

        dofs = celldofs(cell)

        # offsets in the local DOF vector
        offset_w  = 0
        offset_θ₁ = n_basefuncs

        for q in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q)

            for i in 1:n_basefuncs
                ϕᵢ = shape_value(cellvalues, q, i)
                p_term = pressure * ϕᵢ * dΩ
                
                # Presure term for Eq 1
                global_dof = dofs[offset_w + i]
                f[global_dof] -= p_term

                # Presure term for Eq 2
                global_dof = dofs[offset_θ₁ + i]
                f[global_dof] -= p_term
            end
        end
    end

    return f
end

# Here begins the actual solving of the system

# construct the system matrix
M = allocate_matrix(dh)
assemble_global!(M, dh, cv)

# Constant pressure on the whole plate surface.
# Use a negative sign here if your convention is "downward pressure".
pressure = -2.0

# Assemble the global load vector
f = zeros(ndofs(dh))
assemble_pressure_load!(f, dh, cv, pressure)

apply!(M, f, ch)

# solve the linear system 
# solution contains the discrete values of w and theta at the nodes of the mesh
solution = M \ f


# Export the discrete solution in VTK format.
# Ferrite writes all fields stored in the DofHandler automatically.
VTKGridFile("static_struct_v1", dh) do vtk
    write_solution(vtk, dh, solution)
end
