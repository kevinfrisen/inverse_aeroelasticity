using Ferrite, FerriteGmsh, SparseArrays, BlockArrays, LinearAlgebra
using GaussianMarkovRandomFields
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
# theta  = rotation variable = (θ₁, θ₂)
# s      = div(theta) = ∂θ₁/∂x₁ + ∂θ₂/∂x₂
# r      = curl(theta) = ∂θ₂/∂x₁ - ∂θ₁/∂x₂
# We use s and r für for solving a simpler PDE system and reconstruct theta in post-processing.

# Define the interpolation scheme
ip = Lagrange{RefTriangle, 2}()

# Quadrature rule for the cell integrals in the weak form.
qr = QuadratureRule{RefTriangle}(3);
qr_face = FacetQuadratureRule{RefTriangle}(3)

# Constraints for essential boundary conditions.
# Each condition should match one physical constraint from the derivation.
# s = r = w = 0 at the left side => mounted on the wall
boundary_constraints =  [
    (Dirichlet(:w, getfacetset(grid, "left_plate"), (x, t) -> 0.0), 1e-10),
    (Dirichlet(:s, getfacetset(grid, "left_plate"), (x, t) -> 0.0), 1e-10),
    (Dirichlet(:r, getfacetset(grid, "left_plate"), (x, t) -> 0.0), 1e-10)
]

# The FEMDiscretization struct contains all the information needed to discretize the PDE system.
# Here we specify the fields for the structural problem
disc = FEMDiscretization(grid, ip, qr,
    [
        (:w, nothing), 
        (:s, nothing),
        (:r, nothing)
    ],
    boundary_constraints
)

# CellValues store shape functions, gradients, and integration weights
# needed to assemble the element contributions for each field.
cv = CellValues(disc.quadrature_rule, disc.interpolation)
fv = FacetValues(qr_face, disc.interpolation)

# solving the static problem for s and r gives us a Poisson-type system for theta = (theta_1, theta_2)
# We use a separate discretization for theta to avoid coupling the PDEs for s and r with the reconstruction of theta.
boundary_conditions_θ = [
    (Dirichlet(:theta_1, getfacetset(grid, "left_plate"), (x, t) -> 0.0), 1e-8),
    (Dirichlet(:theta_2, getfacetset(grid, "left_plate"), (x, t) -> 0.0), 1e-8),
]

disc_θ = FEMDiscretization(
    grid,
    ip,
    qr,
    [
        (:theta_1, nothing),
        (:theta_2, nothing),
    ],
    boundary_conditions_θ,
)

dh_θ = disc_θ.dof_handler
ch_θ = disc_θ.constraint_handler
cv_θ = CellValues(disc_θ.quadrature_rule, disc_θ.interpolation)


# Material parameters of the linear elastic model of the structural problem.
# SI units: m, N, Pa
E  = 70.0e9          # Young's modulus aluminium [Pa = N/m²]
nu = 0.33            # Poisson ratio aluminium [-]
h  = 0.05            # plate thickness [m] = 100 mm
κ  = 5 / 6           # shear correction factor [-]

G  = E / (2 * (1 + nu))
D  = E * h^3 / (12 * (1 - nu^2))
Iᵣ = h^3 / 12

# Block id for readability
w_block, s_block, r_block = 1, 2, 3

# Assemble the local element matrix contributions associated with the first PDE.
# This routine fills the blocks that appear in Eq. 1 on the current finite element.
function assemble_cell_Eq1!(cellvalues::CellValues, Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(cellvalues)
    
    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i in 1:n_basefuncs
            ∇ϕᵢ = shape_gradient(cellvalues, q_point, i)
            ϕᵢ  = shape_value(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)
                ϕⱼ  = shape_value(cellvalues, q_point, j)

                # The stiffness matrix of w
                Mₑ[BlockIndex(( 1, w_block), (i, j))] += dot(∇ϕᵢ, ∇ϕⱼ) * dΩ

                # The matrix of s
                Mₑ[BlockIndex(( 1, s_block), (i, j))] += ϕᵢ * ϕⱼ * dΩ
            end
        end
    end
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
            ∇ϕᵢ = shape_gradient(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)
                
                # The matrix of s
                Mₑ[BlockIndex(( 2, s_block), (i, j))] += D * dot(∇ϕᵢ, ∇ϕⱼ) * dΩ
            end
        end
    end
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
            ϕᵢ  = shape_value(cellvalues, q_point, i)
            ∇ϕᵢ = shape_gradient(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ϕⱼ = shape_value(cellvalues, q_point, j)
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)

                # The matrices of r
                Mₑ[BlockIndex(( 3, r_block), (i, j))] += dot(∇ϕᵢ, ∇ϕⱼ) * dΩ
                Mₑ[BlockIndex(( 3, r_block), (i, j))] += coef * (ϕᵢ ⋅ ϕⱼ) * dΩ
            end
        end
    end
    return Mₑ
end

# Assemble the local boundary contribution on the current facet for the first PDE.
# This routine computes the element-level load contribution associated with boundary terms.
function assemble_cell_bounadry_Eq1!(
        facetvalues::FacetValues,
        Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(facetvalues)
    
    for q_point in 1:getnquadpoints(facetvalues)
        dΓ = getdetJdV(facetvalues, q_point)
        n  = getnormal(facetvalues, q_point)

        for i in 1:n_basefuncs
            ϕᵢ  = shape_value(facetvalues, q_point, i)

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(facetvalues, q_point, j)
                Mₑ[BlockIndex(( 1, w_block), (i, j))] -= ϕᵢ * (∇ϕⱼ ⋅ n) * dΓ
            end
        end
    end
    return Mₑ
end

# Assemble the local boundary contribution on the current facet for the first PDE.
# This routine computes the element-level load contribution associated with boundary terms.
function assemble_cell_bounadry_Eq2!(
        facetvalues::FacetValues,
        Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(facetvalues)
    
    for q_point in 1:getnquadpoints(facetvalues)
        dΓ = getdetJdV(facetvalues, q_point)
        n  = getnormal(facetvalues, q_point)

        for i in 1:n_basefuncs
            ϕᵢ = shape_value(facetvalues, q_point, i)            

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(facetvalues, q_point, j)

                Mₑ[BlockIndex(( 2, s_block), (i, j))] -= D * ϕᵢ * (∇ϕⱼ ⋅ n) * dΓ
            end
        end
    end
    return Mₑ
end

# Assemble the local boundary contribution on the current facet for the first PDE.
# This routine computes the element-level load contribution associated with boundary terms.
function assemble_cell_bounadry_Eq3!(
        facetvalues::FacetValues,
        Mₑ)
    # Number of local basis functions per field
    n_basefuncs = getnbasefunctions(facetvalues)
    
    for q_point in 1:getnquadpoints(facetvalues)
        dΓ = getdetJdV(facetvalues, q_point)
        n  = getnormal(facetvalues, q_point)

        for i in 1:n_basefuncs
            ϕᵢ = shape_value(facetvalues, q_point, i)            

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(facetvalues, q_point, j)

                Mₑ[BlockIndex(( 3, r_block), (i, j))] += D * ϕᵢ * (∇ϕⱼ ⋅ n) * dΓ
            end
        end
    end
    return Mₑ
end



# Assemble the global finite element system.
# This routine loops over all cells and facets, computes the local contributions,
# and inserts them into the global matrix.
function assemble_global!(M, dh::DofHandler, cellvalues::CellValues, facetvalues::FacetValues)
    # number of basis functions per field
    n = getnbasefunctions(cellvalues)
    total_n = 3 * n # 3 fields in total

    # Initialize a matrix for a single element
    # with defined blocks for each field
    Mₑ = BlockedArray(
        zeros(total_n, total_n),
        [n, n, n],
        [n, n, n],
    )

    assembler = start_assemble(M)

    # Assemble volume contributions from the PDEs
    for cell in CellIterator(dh)
        # Initialize the matrix for a new element
        fill!(Mₑ, 0.0)
        Ferrite.reinit!(cellvalues, cell)

        assemble_cell_Eq1!(cellvalues, Mₑ)
        assemble_cell_Eq2!(cellvalues, Mₑ)
        assemble_cell_Eq3!(cellvalues, Mₑ)

        assemble!(assembler, celldofs(cell), Mₑ)
    end

    boundary_facets = union(
        getfacetset(grid, "left_plate"),
        getfacetset(grid, "right_plate"),
        getfacetset(grid, "top_plate"),
        getfacetset(grid, "bottom_plate")
    )

    # Assemble boundary contributions from the PDEs
    #for facet in FacetIterator(dh, boundary_facets)
    #    fill!(Mₑ, 0.0)
    #    Ferrite.reinit!(facetvalues, facet)

    #    assemble_cell_bounadry_Eq1!(facetvalues, Mₑ)
    #    assemble_cell_bounadry_Eq2!(facetvalues, Mₑ)
    #    assemble_cell_bounadry_Eq3!(facetvalues, Mₑ)

    #    assemble!(assembler, celldofs(facet), Mₑ)
    #end

    return M
end

# Assemble a constant transverse pressure over the entire plate surface.
# In this plate model the pressure enters as a domain load in the equation for w.
function assemble_pressure_load!(f, dh::DofHandler, cellvalues::CellValues, pressure)
    # number of basis funcsions
    n_basefuncs  = getnbasefunctions(cellvalues)

    for cell in CellIterator(dh)
        Ferrite.reinit!(cellvalues, cell)

        dofs = celldofs(cell)

        # offsets in the local DOF vector
        offset_w  = 0
        offset_s = n_basefuncs

        for q in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q)

            for i in 1:n_basefuncs
                ϕᵢ = shape_value(cellvalues, q, i)
                p_term = pressure * ϕᵢ * dΩ
                
                # Presure term for Eq 1
                global_dof = dofs[offset_w + i]
                f[global_dof] += p_term / (κ * G * h)

                # Presure term for Eq 2
                global_dof = dofs[offset_s + i]
                f[global_dof] += p_term
            end
        end
    end
    return f
end

# Assemble the Poisson-type reconstruction system for theta = (theta_1, theta_2)
# from the already computed scalar fields s = div(theta) and r = curl(theta).
# The routine builds the linear system whose weak form corresponds to
#   Δtheta_1 = ∂s/∂x_1 - ∂r/∂x_2
#   Δtheta_2 = ∂s/∂x_2 + ∂r/∂x_1
# with Dirichlet conditions for theta on the clamped boundary.
function assemble_theta_system!(M_θ, f_θ, dh_θ, cv_θ, dh_sr, cv_sr, solution_sr)
    n_θ = getnbasefunctions(cv_θ)
    n_sr = getnbasefunctions(cv_sr)

    Me = BlockedArray(zeros(
        2 * n_θ, 2 * n_θ),
        [n_θ, n_θ],
        [n_θ, n_θ]
    )
    fe = zeros(2 * n_θ)

    assembler = start_assemble(M_θ)

    for (cell_θ, cell_sr) in zip(CellIterator(dh_θ), CellIterator(dh_sr))
        fill!(Me, 0.0)
        fill!(fe, 0.0)

        Ferrite.reinit!(cv_θ, cell_θ)
        Ferrite.reinit!(cv_sr, cell_sr)

        dofs_θ = celldofs(cell_θ)
        dofs_sr = celldofs(cell_sr)

        offset_s = n_sr
        offset_r = 2 * n_sr

        for q_point in 1:getnquadpoints(cv_θ)
            dΩ = getdetJdV(cv_θ, q_point)

            # calculate the values of s and r at the quadrature point
            # by evaluating the shape functions
            # Note: s_q = ∑ ϕₖ * sₖ and r_q = ∑ ϕₖ * rₖ
            s_q = 0.0
            r_q = 0.0
            for k in 1:n_sr
                ϕₖ = shape_value(cv_sr, q_point, k)
                s_q += solution_sr[dofs_sr[offset_s + k]] * ϕₖ
                r_q += solution_sr[dofs_sr[offset_r + k]] * ϕₖ
            end

            # assemble the local contributions to the theta system
            # using the values of s and r at the quadrature point
            for i in 1:n_θ
                ∇ψᵢ = shape_gradient(cv_θ, q_point, i)

                for j in 1:n_θ
                    ∇ϕⱼ = shape_gradient(cv_θ, q_point, j)
                    Me[BlockIndex((1, 1), (i, j))] += dot(∇ψᵢ, ∇ϕⱼ) * dΩ
                    Me[BlockIndex((2, 2), (i, j))] += dot(∇ψᵢ, ∇ϕⱼ) * dΩ
                end

                fe[i] += (s_q * ∇ψᵢ[1] - r_q * ∇ψᵢ[2]) * dΩ
                fe[n_θ + i] += (s_q * ∇ψᵢ[2] + r_q * ∇ψᵢ[1]) * dΩ
            end
        end

        assemble!(assembler, dofs_θ, Me)
        f_θ[dofs_θ] .+= fe
    end
end

# Here begins the actual solving of the system

# construct the system matrix
M = allocate_matrix(disc.dof_handler)
assemble_global!(M, disc.dof_handler, cv, fv)

# Constant pressure on the whole plate surface.
pressure = 10.0     # Pressure in [N/m²] = [Pa]

# Assemble the global load vector
f = zeros(ndofs(disc.dof_handler))
assemble_pressure_load!(f, disc.dof_handler, cv, pressure)


# solve the linear system 
# solution contains the discrete values of w and theta at the nodes of the mesh
apply!(M, f, disc.constraint_handler)

solution = M \ f

apply!(solution, disc.constraint_handler)

println("norm f = ", norm(f))
println("rank estimate = ", rank(Matrix(M)))
println("ndofs = ", ndofs(disc.dof_handler))
println("cond = ", cond(Matrix(M)))
println("max |solution| in meter = ", maximum(abs.(solution)))


# Solve  the Poisson-type system for theta = (theta_1, theta_2)
# using the already computed solution for s and r.
M_θ = allocate_matrix(dh_θ)
f_θ = zeros(ndofs(dh_θ))

assemble_theta_system!(M_θ, f_θ, dh_θ, cv_θ, disc.dof_handler, cv, solution)

apply!(M_θ, f_θ, ch_θ)
theta_solution = M_θ \ f_θ
apply!(theta_solution, ch_θ)

# Export the discrete solution in VTK format.
# Ferrite writes all fields stored in the DofHandler automatically.
VTKGridFile("static_struct_v1", grid) do vtk
    write_solution(vtk, disc.dof_handler, solution)
end

# Export the reconstructed theta solution in VTK format.
VTKGridFile("theta_reconstruction", grid) do vtk
    write_solution(vtk, dh_θ, theta_solution)
end
