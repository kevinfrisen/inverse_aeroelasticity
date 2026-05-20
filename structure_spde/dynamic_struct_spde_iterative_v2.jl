using Ferrite, FerriteGmsh, SparseArrays, BlockArrays, LinearAlgebra, Random
using GaussianMarkovRandomFields
using Ferrite: VTKGridFile

# Finite element mesh of the 2D computational domain.
# All unknowns of the structural model are discretized on this grid.
grid = generate_grid(Quadrilateral, (40, 20), Vec((0.0, 0.0)), Vec((2.0, 1.0)))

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
ip = Lagrange{RefQuadrilateral, 1}()
ip_theta = Lagrange{RefQuadrilateral, 1}()

# Quadrature rule for the cell integrals in the weak form.
qr = QuadratureRule{RefQuadrilateral}(2);

# CellValues store shape functions, gradients, and integration weights
# needed to assemble the element contributions for each field.
cv = CellValues(qr, ip)
cv_theta = CellValues(qr, ip_theta)

# Number of degrees of freedom for each field
n_w = getnbasefunctions(cv)
n_θ = getnbasefunctions(cv_theta)

dh = DofHandler(grid)
add!(dh, :w, ip)
add!(dh, :s, ip)
add!(dh, :r, ip)
add!(dh, :θ1, ip_theta)
add!(dh, :θ2, ip_theta)
close!(dh);


# Constraints for essential boundary conditions.
# Each condition should match one physical constraint from the derivation.
# θ = w = 0 at the left side => mounted on the wall
ch = ConstraintHandler(dh);
add!(ch, Dirichlet(:w,  getfacetset(grid, "left_plate"), (x, t) -> 0.0))
add!(ch, Dirichlet(:s, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
add!(ch, Dirichlet(:r, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
add!(ch, Dirichlet(:θ1, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
add!(ch, Dirichlet(:θ2, getfacetset(grid, "left_plate"), (x, t) -> 0.0))
close!(ch)
update!(ch, 0.0)

# Parameters for the noise process
global κ_matern = 2.0     # range parameter of the Matérn covariance kernel
global τ = 5 * 1e2        # noise scale 
global Δt = 0.05          # time step size

# Material parameters of the linear elastic model of the structural problem.
# SI units: m, N, Pa
global E  = 70.0e9          # Young's modulus aluminium [Pa = N/m²]
global nu = 0.33            # Poisson ratio aluminium [-]
global h  = 0.05            # plate thickness [m] = 50 mm
global κ  = 5 / 6           # shear correction factor [-]
global rho = 2700.0         # mass density of aluminium [kg/m³]

global G  = E / (2 * (1 + nu))
global D  = E * h^3 / (12 * (1 - nu^2))
global Iᵣ = h^3 / 12

# Constant pressure on the whole plate surface.
global pressure = 100.0     # Pressure in [N/m²] = [Pa] ≈ 10.2 kg/m²

# Block id for readability
global w_block = 1
global s_block = 2
global r_block = 3
global θ1_block = 4
global θ2_block = 5

# Assemble the element matrices for the contruction of the actual system matrix.
# The function returns the stuffness matrix for a single element
function assemble_mass!(Mₑ, cellvalues::CellValues)
    # number of basis funcsions
    n_basefuncs  = getnbasefunctions(cellvalues)

    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i in 1:n_basefuncs
            ϕᵢ  = shape_value(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ϕⱼ = shape_value(cellvalues, q_point, j)

                Mₑ[i, j] += ϕᵢ * ϕⱼ * dΩ
            end
        end
    end
    return Mₑ
end

# Assemble the element matrices for the contruction of the actual system matrix.
# The function returns the stiffness matrix for a single element
function assemble_stiffness!(Kₑ, cellvalues::CellValues)
    # number of basis funcsions
    n_basefuncs  = getnbasefunctions(cellvalues)

    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i in 1:n_basefuncs
            ∇ϕᵢ = shape_gradient(cellvalues, q_point, i)

            for j in 1:n_basefuncs
                ∇ϕⱼ = shape_gradient(cellvalues, q_point, j)

                Kₑ[i, j] += dot(∇ϕᵢ, ∇ϕⱼ) * dΩ
            end
        end
    end
    return Kₑ
end

# Assemble the local element matrix contributions associated with the first PDE.
# This routine fills the blocks that appear in Eq. 1 on the current finite element.
function assemble_cell_Eq1!(Mₑ, mass, stiffness)

    # The stiffness matrix of w
    Mₑ[Block( 1, w_block)] .+= stiffness
    Mₑ[Block( 1, w_block)] .+= rho / (κ * G * Δt^2) * mass

    # The matrix of s
    Mₑ[Block( 1, s_block)] .+= mass
    return Mₑ
end


# Assemble the local element matrix contributions associated with the second PDE.
# This routine fills the blocks that appear in Eq. 2 on the current finite element.
function assemble_cell_Eq2!(Mₑ, mass, stiffness)

    # The stiffness matrix of w
    Mₑ[Block( 2, w_block)] .+= (rho * h / Δt^2)  * mass

    # The matrix of s
    Mₑ[Block( 2, s_block)] .+= D * stiffness
    Mₑ[Block( 2, s_block)] .+= (Iᵣ / Δt^2) * mass
    return Mₑ
end


# Assemble the local element matrix contributions associated with the third PDE.
# This routine fills the blocks that appear in Eq. 3 on the current finite element.
function assemble_cell_Eq3!(Mₑ, mass, stiffness)

    coef1 = 2 * κ * G * h / (D * (1 - nu))
    coef2 = 2 * Iᵣ / (D * (1 - nu))
    
    # The matrices of r
    Mₑ[Block( 3, r_block)] .+= stiffness
    Mₑ[Block( 3, r_block)] .+= coef1 * mass
    Mₑ[Block( 3, r_block)] .+= (coef2 / Δt^2) * mass

    return Mₑ
end

 # Assemble the weak relation s - div(θ) = 0
function assemble_s_theta_relation!(Mₑ, cellvalues_s::CellValues, cellvalues_θ::CellValues)

    for q_point in 1:getnquadpoints(cellvalues_θ)
        dΩ = getdetJdV(cellvalues_θ, q_point)

        for i in 1:n_θ
            ϕᵢ = shape_value(cellvalues_θ, q_point, i)

            for j in 1:n_w
                ϕⱼ = shape_value(cellvalues_s, q_point, j)

                Mₑ[BlockIndex((θ1_block, s_block), (i, j))] += ϕᵢ * ϕⱼ * dΩ
            end

            for j in 1:n_θ
                ∇ϕⱼ = shape_gradient(cellvalues_θ, q_point, j)

                Mₑ[BlockIndex((θ1_block, θ1_block), (i, j))] -= ϕᵢ * ∇ϕⱼ[1] * dΩ

                Mₑ[BlockIndex((θ1_block, θ2_block), (i, j))] -= ϕᵢ * ∇ϕⱼ[2] * dΩ
            end
        end
    end

    return Mₑ
end

 # Assemble the weak relation r - curl(θ) = 0
function assemble_r_theta_relation!(Mₑ, cellvalues_r::CellValues, cellvalues_θ::CellValues)

    for q_point in 1:getnquadpoints(cellvalues_θ)
        dΩ = getdetJdV(cellvalues_θ, q_point)

        for i in 1:n_θ
            ϕᵢ = shape_value(cellvalues_θ, q_point, i)

            for j in 1:n_w
                ϕⱼ = shape_value(cellvalues_r, q_point, j)

                Mₑ[BlockIndex((θ2_block, r_block), (i, j))] += ϕᵢ * ϕⱼ * dΩ
            end

            for j in 1:n_θ
                ∇ϕⱼ = shape_gradient(cellvalues_θ, q_point, j)

                # r - (∂θ2/∂x - ∂θ1/∂y) = 0
                Mₑ[BlockIndex((θ2_block, θ2_block), (i, j))] -= ϕᵢ * ∇ϕⱼ[1] * dΩ

                Mₑ[BlockIndex((θ2_block, θ1_block), (i, j))] += ϕᵢ * ∇ϕⱼ[2] * dΩ
            end
        end
    end

    return Mₑ
end


# Assemble the global finite element system.
# This routine loops over all cells and facets, computes the local contributions,
# and inserts them into the global matrix.
function assemble_global!(M::SparseMatrixCSC, dh::DofHandler, cellvalues::CellValues, cellvalues_θ::CellValues)
    # number of basis functions per field
    total_n = 3 * n_w + 2 * n_θ 

    # Initialize a matrix for a single element
    # with defined blocks for each field
    Mₑ = BlockedArray(
        zeros(total_n, total_n),
        [n_w, n_w, n_w, n_θ, n_θ],
        [n_w, n_w, n_w, n_θ, n_θ],
    )

    assembler = start_assemble(M)

    # precompute the element matrices for the mass and stiffness contributions
    #  for a single variable and element. These are used in the assembly of all three PDEs.
    mass =  BlockedArray(zeros(n_w, n_w), [n_w], [n_w])
    stiffness = BlockedArray(zeros(n_w, n_w), [n_w], [n_w])

    # Assemble volume contributions from the PDEs
    for cell in CellIterator(dh)
        # Initialize the matrix for a new element
        fill!(Mₑ, 0.0)
        fill!(mass, 0.0)
        fill!(stiffness, 0.0)
        Ferrite.reinit!(cellvalues, cell)
        Ferrite.reinit!(cellvalues_θ, cell)

        assemble_mass!(mass, cellvalues) # Trigger precompilation
        assemble_stiffness!(stiffness, cellvalues) # Trigger precompilation

        assemble_cell_Eq1!(Mₑ, mass, stiffness)
        assemble_cell_Eq2!(Mₑ, mass, stiffness)
        assemble_cell_Eq3!(Mₑ, mass, stiffness)

        assemble_r_theta_relation!(Mₑ, cellvalues, cellvalues_θ)
        assemble_s_theta_relation!(Mₑ, cellvalues, cellvalues_θ)

        assemble!(assembler, celldofs(cell), Mₑ)
    end

    return M
end

# Assemble the time coulpling matrices for the time stepping scheme.
# These matrices K_last and K_curr contribute to the rhs
function assemble_time_coupling_matrices!(K_curr, K_last, dh::DofHandler, cellvalues::CellValues)
    # number of basis funcsions
    total_n = 3 * n_w + 2 * n_θ 

    c₁ = rho / (κ * G * Δt^2)
    c₂ = rho * h / Δt^2
    c₃ = Iᵣ / Δt^2
    c₄ = 2 * Iᵣ / (D * (1 - nu) * Δt^2)

    Kₑ_curr = BlockedArray(zeros(total_n, total_n), [n_w, n_w, n_w, n_θ, n_θ], [n_w, n_w, n_w, n_θ, n_θ])
    Kₑ_last = BlockedArray(zeros(total_n, total_n), [n_w, n_w, n_w, n_θ, n_θ], [n_w, n_w, n_w, n_θ, n_θ])
    mass = zeros(n_w, n_w)

    assembler_curr = start_assemble(K_curr)
    assembler_last = start_assemble(K_last)

    for cell in CellIterator(dh)
        fill!(Kₑ_curr, 0.0)
        fill!(Kₑ_last, 0.0)
        fill!(mass, 0.0)
        Ferrite.reinit!(cellvalues, cell)
        assemble_mass!(mass, cellvalues)

        # Assemble the current K
        Kₑ_curr[Block( 1, w_block)] .+= 2 * c₁ * mass
        Kₑ_curr[Block( 2, w_block)] .+= 2 * c₂ * mass
        Kₑ_curr[Block( 2, s_block)] .+= 2 * c₃ * mass
        Kₑ_curr[Block( 3, r_block)] .+= 2 * c₄ * mass

        # Assemble the last K
        Kₑ_last[Block( 1, w_block)] .-= c₁ * mass
        Kₑ_last[Block( 2, w_block)] .-= c₂ * mass
        Kₑ_last[Block( 2, s_block)] .-= c₃ * mass
        Kₑ_last[Block( 3, r_block)] .-= c₄ * mass

        assemble!(assembler_curr, celldofs(cell), Kₑ_curr)
        assemble!(assembler_last, celldofs(cell), Kₑ_last)
    end
    return K_curr, K_last
end

# Assemble a constant pressure over the entire plate surface.
# In this plate model the pressure enters as a domain load in the equation for w.
function assemble_load!(f, dh::DofHandler, cellvalues::CellValues, pressure)

    for cell in CellIterator(dh)
        Ferrite.reinit!(cellvalues, cell)

        dofs = celldofs(cell)

        # offsets in the local DOF vector
        offset_w  = 0
        offset_s = n_w

        for q in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q)

            for i in 1:n_w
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

# Returns the 2 x bandwidth diagonal matrix
function band_matrix(A::AbstractMatrix, bandwidth::Integer)
    return spdiagm((k => diag(A, k) for k in -bandwidth:bandwidth)...)
end

# Assemble the global precision matrix of a block-diagonal Matérn prior
# for the structural state variables (w, s, r).
# The routine first builds the global block mass matrix C and block stiffness
# matrix G by placing the standard scalar FE mass/stiffness matrices on the
# diagonal blocks of all three fields. It then forms the discrete Matérn
# operator K = κ^2 C + G and returns the corresponding precision matrix
# Q = K' * C^{-1} * K.
function assemble_matern_precision(dh::DofHandler, cellvalues::CellValues, cellvalues_θ::CellValues, κ_matern::Real)
    # number of basis funcsions
    total_n = 3 * n_w + 2 * n_θ 

    Cₑ = BlockedArray(zeros(total_n, total_n),[n_w, n_w, n_w, n_θ, n_θ],[n_w, n_w, n_w, n_θ, n_θ])
    Gₑ = BlockedArray(zeros(total_n, total_n),[n_w, n_w, n_w, n_θ, n_θ],[n_w, n_w, n_w, n_θ, n_θ])

    # precomputed mass and stiffness matrices for a single element
    mass = zeros(n_w, n_w)
    stiffness = zeros(n_w, n_w)
    mass_θ = zeros(n_θ, n_θ)
    stiffness_θ = zeros(n_θ, n_θ)

    C = allocate_matrix(dh)
    G = allocate_matrix(dh)

    C_assembler = start_assemble(C)
    G_assembler = start_assemble(G)

    for cell in CellIterator(dh)
        fill!(Cₑ, 0.0)
        fill!(Gₑ, 0.0)
        fill!(mass, 0.0)
        fill!(stiffness, 0.0)
        fill!(mass_θ, 0.0)
        fill!(stiffness_θ, 0.0)

        Ferrite.reinit!(cellvalues, cell)
        Ferrite.reinit!(cellvalues_θ, cell)

        assemble_mass!(mass, cellvalues)
        assemble_stiffness!(stiffness, cellvalues)

        assemble_mass!(mass_θ, cellvalues_θ)
        assemble_stiffness!(stiffness_θ, cellvalues_θ)

        # Assemble the block mass matrix
        Cₑ[Block(1, 1)] .+= mass
        Cₑ[Block(2, 2)] .+= mass
        Cₑ[Block(3, 3)] .+= mass
        Cₑ[Block(4, 4)] .+= mass_θ
        Cₑ[Block(5, 5)] .+= mass_θ

        # Assemble the block stiffness matrix
        Gₑ[Block(1, 1)] .+= stiffness
        Gₑ[Block(2, 2)] .+= stiffness
        Gₑ[Block(3, 3)] .+= stiffness
        Gₑ[Block(4, 4)] .+= stiffness_θ
        Gₑ[Block(5, 5)] .+= stiffness_θ
        
        assemble!(C_assembler, celldofs(cell), Cₑ)
        assemble!(G_assembler, celldofs(cell), Gₑ)
    end
    # C_lumped is a band diagonal mass matrix
    C_lumped = sparse(band_matrix(C, 3))
    n = size(C_lumped, 1)
    C_inv = sparse(cholesky(Symmetric(C_lumped)) \ SparseMatrixCSC{Float64}(I, n, n))
    # discrete Matérn operator
    K = κ_matern^2 * C_lumped + G
    # precision matrix of the discretized Matérn field
    Q = Symmetric(K' * C_inv * K)
    return Q, C_inv
end


########################################################################
# Here begins the actual solving of the system
########################################################################

# construct the system matrix
function construct_prior(
        dh::DofHandler, 
        cellvalues::CellValues, 
        cellvalues_θ::CellValues,
        K_next, 
        K_curr, 
        K_last, 
        μ_last, 
        μ_curr, 
        pressure
    )
    # Assemble the global load vector
    f_next = zeros(ndofs(dh))
    @time "Assemble load vector" begin
        assemble_load!(f_next, dh, cellvalues, pressure)
        f_next .+= K_last * μ_last
        f_next .+= K_curr * μ_curr
    end 

    @time "Solve linear system" begin
        apply!(K_next, f_next, ch)
        μx = lu(K_next) \ f_next
    end

    # Assemble the global precision matrix
    @time "Assemble Matérn precision matrix" begin
        Q_matern, C_inv_matern = assemble_matern_precision(dh, cellvalues, cellvalues_θ, κ_matern)
        Qx = τ * (K_next' * C_inv_matern' * Q_matern * C_inv_matern * K_next)
        Qx = Symmetric(sparse(Qx))
    end 

    @time "Create GMRF" x_prior = GMRF(μx, Qx)
    return x_prior
end

K_next = allocate_matrix(dh)
K_curr = allocate_matrix(dh)
K_last = allocate_matrix(dh)

μ_last = zeros(ndofs(dh))
μ_curr = zeros(ndofs(dh))

# construct the system matrix
@time "Assemble global matrix" assemble_global!(K_next, dh, cv, cv_theta)

# Assemble the the coupling matrices for the time stepping scheme
@time "Assemble time coupling matrices" begin
    assemble_time_coupling_matrices!(K_curr, K_last, dh, cv)
end

@time "Total computation time" begin
    x_prior = construct_prior(dh, cv, cv_theta, K_next, K_curr, K_last, μ_last, μ_curr, pressure)
end

@time "Compute mean" x_mean = mean(x_prior)
@time "Compute standard deviation" begin
    x_std = std(x_prior) 
end  

# Export the discrete solution in VTK format.
# Ferrite writes w fields stored in the DofHandler automatically.
VTKGridFile("dynamic_struct_mean", grid) do vtk
    write_solution(vtk, dh, x_mean)
end

VTKGridFile("dynamic_struct_std", grid) do vtk
    write_solution(vtk, dh, x_std)
end
