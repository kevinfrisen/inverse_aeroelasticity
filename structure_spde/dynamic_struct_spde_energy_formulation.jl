using Ferrite
using SparseArrays
using LinearAlgebra
using Ferrite: VTKGridFile
using GaussianMarkovRandomFields

###########################################################################
# Parameters for the SPDE prior
###########################################################################
κ_matern = 2.0     # range parameter of the Matérn covariance kernel
τ = 1 * 1e-1        # noise scale 

# Constant pressure on the whole plate surface.
pressure_max = -1000.0     # Pressure in [N/m²] = [Pa] ≈ 10.2 kg/m²

# Define a spatially varying pressure load that is highest
# at the top right corner and decreases towards the left bottom corner
function pressure(x)
    corner = Vec((2.0, 1.0))          # right upper corner of the plate
    r = norm(x - corner)              # distance from the corner
    r_max = norm(Vec((0.0, 0.0)) - corner)

    return pressure_max
    #return pressure_max * max(0.0, 1.0 - r / r_max)
end

###########################################################################
# Material
###########################################################################

# Material parameters of the linear elastic model of the structural problem.
# SI units: m, N, Pa
struct Material
    E::Float64                  # Young's modulus [Pa = N/m²] 
    nu::Float64                 # Poisson ratio [-]
    h::Float64                  # plate thickness [m]
    shear_correction::Float64   # shear correction factor [-]
    rho::Float64                # mass density [kg/m³]
    D::Float64                  # bending stiffness [N·m]
    G::Float64                  # shear modulus [Pa]
    Iᵣ::Float64

    function Material(E, nu, h, rho)
        shear_correction  = 5 / 6
        G  = E / (2 * (1 + nu))
        D  = E * h^3 / (12 * (1 - nu^2))
        Iᵣ = h^3 / 12
        new(E, nu, h, shear_correction, rho, D, G, Iᵣ)
    end
end

###########################################################################
# Geometry
###########################################################################

# Defines a structure to hold the geometric and discretization information of the plate problem.
struct PlateDiscretization
    length::Float64
    width::Float64
    grid::Grid
    interpolation::Lagrange
    qr_shear::QuadratureRule
    qr_bending::QuadratureRule
    cellvalues_bending::CellValues
    cellvalues_shear::CellValues
    dh::DofHandler
    ch::ConstraintHandler

    function PlateDiscretization(length::Float64, width::Float64)
        # Finite element mesh of the 2D computational domain.
        # All unknowns of the structural model are discretized on this grid.
        grid = generate_grid(Quadrilateral, (40, 20), Vec((0.0, 0.0)), Vec((2.0, 1.0)))

        # Interpolation and quadrature
        interpolation = Lagrange{RefQuadrilateral, 1}()

        # Full integration for bending
        qr_bending = QuadratureRule{RefQuadrilateral}(2)

        # Reduced integration for shear, helps against shear locking
        qr_shear = QuadratureRule{RefQuadrilateral}(1)

        cellvalues_bending = CellValues(qr_bending, interpolation)
        cellvalues_shear = CellValues(qr_shear, interpolation)

        # Discrete approximation spaces for the structural unknowns:
        # w      = vertical displacement
        # theta  = rotation variable = (θ₁, θ₂)
        dh = DofHandler(grid)

        add!(dh, :w,  interpolation)
        add!(dh, :theta1, interpolation)
        add!(dh, :theta2, interpolation)

        close!(dh)

        # Constraints for essential boundary conditions.
        # Each condition should match one physical constraint from the derivation.
        # θ = w = 0 at the left side => mounted on the wall
        ch = ConstraintHandler(dh)

        left = getfacetset(grid, "left")

        add!(ch, Dirichlet(:w,  left, (x, t) -> 0.0))
        add!(ch, Dirichlet(:theta1, left, (x, t) -> 0.0))
        add!(ch, Dirichlet(:theta2, left, (x, t) -> 0.0))

        close!(ch)
        update!(ch, 0.0)

        new(length, width, grid, interpolation, qr_shear, qr_bending, cellvalues_bending, cellvalues_shear, dh, ch)
    end
end

###########################################################################
# Definition of the assembler routines for the dynamic structural problem
###########################################################################

# Assemble the B matrices for bending and shear
# The B matrices map the nodal dofs to the shear strains of the quadrature point,
# which is needed for the energy formulation.
function build_shear_mapping_matrices(dh, cellvalues, q_point)
    n_basefuncs = getnbasefunctions(cellvalues)
    n_cell_dofs = ndofs_per_cell(dh)

    B_shear = zeros(2, n_cell_dofs)

    w_range  = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for i in 1:n_basefuncs
        Ni  = shape_value(cellvalues, q_point, i)
        ∇Ni = shape_gradient(cellvalues, q_point, i)

        Ni_x = ∇Ni[1]
        Ni_y = ∇Ni[2]

        iw  = w_range[i]
        itheta1 = theta1_range[i]
        itheta2 = theta2_range[i]

        # Assemble mapping of the shear:
        B_shear[1, iw]  = Ni_x
        B_shear[1, itheta1] = -Ni

        B_shear[2, iw]  = Ni_y
        B_shear[2, itheta2] = -Ni
    end

    return B_shear
end

# Assemble the B matrices for bending and shear
# The B matrices map the nodal dofs  to the bending strains of the quadrature point,
# which is needed for the energy formulation.
function build_bending_mapping_matrices(dh, cellvalues, q_point)
    n_basefuncs = getnbasefunctions(cellvalues)
    n_cell_dofs = ndofs_per_cell(dh)

    B_bending = zeros(3, n_cell_dofs)

    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for i in 1:n_basefuncs
        ∇Ni = shape_gradient(cellvalues, q_point, i)

        Ni_x = ∇Ni[1]
        Ni_y = ∇Ni[2]

        itheta1 = theta1_range[i]
        itheta2 = theta2_range[i]

        # Bending:
        B_bending[1, itheta1] = Ni_x
        B_bending[2, itheta2] = Ni_y
        B_bending[3, itheta1] = Ni_y
        B_bending[3, itheta2] = Ni_x
    end

    return B_bending
end

# Assemble the consistent global mass matrix of the Mindlin plate.
# The translational inertia of w is weighted by rho * h, while the rotational
# inertias of theta1 and theta2 are weighted by rho * h^3 / 12.
# This is a block diagonal mass matrix
function assemble_kinetic_energy_matrix(dh, cellvalues, material)
    M = allocate_matrix(dh)
    assembler = start_assemble(M)

    n_cell_dofs = ndofs_per_cell(dh)
    Mₑ = zeros(n_cell_dofs, n_cell_dofs)

    w_range      = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    translational_mass = material.rho * material.h
    rotational_mass    = material.rho * material.h^3 / 12

    for cell in CellIterator(dh)
        fill!(Mₑ, 0.0)
        reinit!(cellvalues, cell)

        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)

            for i in 1:getnbasefunctions(cellvalues)
                Ni = shape_value(cellvalues, q_point, i)

                iw  = w_range[i]
                it1 = theta1_range[i]
                it2 = theta2_range[i]

                for j in 1:getnbasefunctions(cellvalues)
                    Nj = shape_value(cellvalues, q_point, j)

                    jw  = w_range[j]
                    jt1 = theta1_range[j]
                    jt2 = theta2_range[j]

                    Mₑ[iw,  jw]  += translational_mass * Ni * Nj * dΩ
                    Mₑ[it1, jt1] += rotational_mass    * Ni * Nj * dΩ
                    Mₑ[it2, jt2] += rotational_mass    * Ni * Nj * dΩ
                end
            end
        end

        assemble!(assembler, celldofs(cell), Mₑ)
    end

    return M
end


# assemble the global stiffness matrix and load vector for the Mindlin plate problem
function assemble_internal_energy(
    dh, cellvalues_b, cellvalues_s, E_bending, E_shear)

    # Allocate the system matrix K
    K = allocate_matrix(dh)
    assembler = start_assemble(K)

    # Initialiue the system matrix for a single cell
    n_cell_dofs = ndofs_per_cell(dh)
    Kₑ = zeros(n_cell_dofs, n_cell_dofs)

    for cell in CellIterator(dh)
        fill!(Kₑ, 0.0)
        reinit!(cellvalues_s, cell)
        reinit!(cellvalues_b, cell)

        # Assemble the bending term
        for q_point in 1:getnquadpoints(cellvalues_b)
            dΩ = getdetJdV(cellvalues_b, q_point)

            B_bending = build_bending_mapping_matrices(dh, cellvalues_b, q_point)

            Kₑ .+= (B_bending' * E_bending * B_bending) * dΩ
        end

        # Assemble the shear term
        for q_point in 1:getnquadpoints(cellvalues_s)
            dΩ = getdetJdV(cellvalues_s, q_point)

            B_shear = build_shear_mapping_matrices(dh, cellvalues_s, q_point)

            Kₑ .+= (B_shear' * E_shear * B_shear) * dΩ
        end
        assemble!(assembler, celldofs(cell), Kₑ)
    end
    return K
end

# Assemble the load vector for the Mindlin plate problem
function assemble_load(dh, cellvalues)

    # Allocate the load vector f
    f = zeros(ndofs(dh))
    w_range = dof_range(dh, :w)

    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)
        dofs = celldofs(cell)
        cell_coordinates = getcoordinates(cell)

        # Load vector: pressure acts only on w
        for q_point in 1:getnquadpoints(cellvalues)
            x = spatial_coordinate(cellvalues, q_point, cell_coordinates)
            p = pressure(x)
            dΩ = getdetJdV(cellvalues, q_point)

            for i in 1:getnbasefunctions(cellvalues)
                Ni = shape_value(cellvalues, q_point, i)
                iw = w_range[i]

                f[dofs[iw]] += Ni * p * dΩ
            end
        end
    end
    return f
end

###########################################################################
# Assemble the stochasticity matrices for the SPDE prior
###########################################################################

# Assemble the global precision matrix of a Matérn prior
# for the structural state variables (w, theta1, theta2).
# The routine first builds the global mass matrix C and stiffness
# matrix G.
# It then forms the discrete Matérn operator K = κ^2 C + G 
# and returns the corresponding precision matrix
# Q = K' * C^{-1} * K.
function assemble_matern_precision(dh::DofHandler, cellvalues::CellValues, κ_matern::Real)
    # number of basis funcsions
    n_basefuncs = getnbasefunctions(cellvalues)
    n_cell_dofs = ndofs_per_cell(dh)

    C = allocate_matrix(dh)
    G = allocate_matrix(dh)

    C_assembler = start_assemble(C)
    G_assembler = start_assemble(G)

    Cₑ = zeros(n_cell_dofs, n_cell_dofs)
    Gₑ = zeros(n_cell_dofs, n_cell_dofs)

    w_range      = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)
    field_ranges = (w_range, theta1_range, theta2_range)

    for cell in CellIterator(dh)
        fill!(Cₑ, 0.0)
        fill!(Gₑ, 0.0)
        reinit!(cellvalues, cell)

        for q in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q)

            for i in 1:n_basefuncs
                Ni = shape_value(cellvalues, q, i)
                ∇Ni = shape_gradient(cellvalues, q, i)

                for j in 1:n_basefuncs
                    Nj = shape_value(cellvalues, q, j)
                    ∇Nj = shape_gradient(cellvalues, q, j)

                    mass_ij = Ni * Nj * dΩ
                    stiff_ij = dot(∇Ni, ∇Nj) * dΩ

                    for field_range in field_ranges
                        row = field_range[i]
                        col = field_range[j]

                        Cₑ[row, col] += mass_ij
                        Gₑ[row, col] += stiff_ij
                    end
                end
            end
        end

        assemble!(C_assembler, celldofs(cell), Cₑ)
        assemble!(G_assembler, celldofs(cell), Gₑ)
    end
    # C_lumped is a diagonal mass matrix
    lumped_diag = vec(sum(C, dims=2))
    C_lumped = spdiagm(0 => lumped_diag)
    C_inv = spdiagm(0 => 1.0 ./ lumped_diag)
    C_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(lumped_diag))

    # discrete Matérn operator
    K = κ_matern^2 * C_lumped + G
    #Q = Symmetric(K' * C_inv * K)
    return C_inv, K, C_inv_sqrt
end


###########################################################################
# Solve
###########################################################################

function precision_sanitiy_check(Q, mu)
    # Sanity check for the precision matrix
    is_symmetric = issymmetric(Q)
    λ = eigvals(Symmetric(Matrix(Q)))

    all_positive = all(λ .> 0)
    min_eigenvalue = minimum(λ)

    println("symmetric: ", is_symmetric)
    println("all eigenvalues > 0: ", all_positive)
    println("smallest eigenvalue: ", min_eigenvalue)

    gmrf = GMRF(mu, Q)
    var = GaussianMarkovRandomFields.var(gmrf)
    print("Min prior variance: ", minimum(var), "\n")
    
end


function solve_dynamic_problem(plate::PlateDiscretization, material::Material, Δt::Real)

    # Bending stiffness matrix
    E_bending = material.D * [
        1.0         material.nu 0.0
        material.nu 1.0         0.0
        0.0         0.0         (1 - material.nu) / 2
    ]

    # Shear stiffness matrix
    E_shear = material.shear_correction * material.G * material.h * [
        1.0  0.0
        0.0  1.0
    ]

    @time "Build system matrices" begin
        K = assemble_internal_energy(plate.dh, plate.cellvalues_bending, plate.cellvalues_shear, E_bending, E_shear)
        M = 1 / Δt^2 .* assemble_kinetic_energy_matrix(plate.dh, plate.cellvalues_bending, material)
    end

    @time "Build Matern matrices" begin
        C_inv_matern, K_matern, C_inv_sqrt = assemble_matern_precision(plate.dh, plate.cellvalues_bending, κ_matern)
    end 

    # Build the matrix for the next time step
    LHS = M + K
    A = copy(LHS)
    apply!(A, plate.ch)

    # Compute the precision
    B = abs(τ) * C_inv_sqrt * K_matern * C_inv_matern * A
    Qu = Symmetric(B' * B)

    # Check if Qu is not positive definite, and if not, add jitter to the diagonal
    if !isposdef(Qu)
        λ = eigvals(Symmetric(Matrix(Qu)))
        λ_min = minimum(λ)
        λ_max = maximum(abs.(λ))
        jitter = max(0.0, -λ_min) + 1e-14 * λ_max

        Qu = Symmetric(sparse(Qu) + jitter * I)
    end

    # Initial conditions: start at rest
    u_last = zeros(ndofs(plate.dh))
    u_current = zeros(ndofs(plate.dh))

    u_prior = nothing
    @time "Solve the dynamic problem" begin
        for i in 1:10
            println("Time step $i")

            f_next = assemble_load(plate.dh, plate.cellvalues_bending)
            rhs = f_next + M * (2 * u_current - u_last)
            apply!(rhs, plate.ch)

            # Comupte the mean
            u_next = A \ rhs

            u_prior = GMRF(u_next, Qu)

            u_last = copy(u_current)
            u_current = copy(u_next)

            # Save the mean and standard deviation for visualization
            #=
            @time "  Compute mean" u_mean = mean(u_prior)
            @time "  Compute standard deviation" begin
                u_std = GaussianMarkovRandomFields.std(u_prior)
            end

            VTKGridFile("results/dynamic_mindlin_plate_mean_$i", grid) do vtk
                write_solution(vtk, dh, u_mean)
            end

            VTKGridFile("results/dynamic_mindlin_plate_std_$i", grid) do vtk
                write_solution(vtk, dh, u_std)
            end
            =#
        end
    end

    return u_prior
end


Δt = 0.01          # time step size
h = 0.035
aluminium = Material(70.0e9, 0.33, h, 2700.0)
plate = PlateDiscretization(2.0, 1.0)

# Start the dynamic simulation
solve_dynamic_problem(
    plate,
    aluminium,
    Δt,
)

