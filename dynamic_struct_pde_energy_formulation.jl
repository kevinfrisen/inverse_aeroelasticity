using Ferrite
using SparseArrays
using LinearAlgebra
using Ferrite: VTKGridFile

# ------------------------------------------------------------
# Physical parameters
# ------------------------------------------------------------
global κ_matern = 2.0     # range parameter of the Matérn covariance kernel
global τ = 1 * 1e-2        # noise scale 
global Δt = 0.05          # time step size

# Material parameters of the linear elastic model of the structural problem.
# SI units: m, N, Pa
global E  = 70.0e9          # Young's modulus aluminium [Pa = N/m²]
global nu = 0.33            # Poisson ratio aluminium [-]
global h  = 0.05            # plate thickness [m] = 50 mm
global shear_correction  = 5 / 6           # shear correction factor [-]
global rho = 2700.0         # mass density of aluminium [kg/m³]

global G  = E / (2 * (1 + nu))
global D  = E * h^3 / (12 * (1 - nu^2))
global Iᵣ = h^3 / 12

# Bending stiffness matrix
global E_bending = D * [
    1.0  nu   0.0
    nu   1.0  0.0
    0.0  0.0  (1 - nu) / 2
]

# Shear stiffness matrix
global E_shear = shear_correction * G * h * [
    1.0  0.0
    0.0  1.0
]

# Constant pressure on the whole plate surface.
global pressure_max = -100.0     # Pressure in [N/m²] = [Pa] ≈ 10.2 kg/m²
# linearly increasing pressure over time
function pressure_load(t)
    return pressure_max * t
end

# Geometry
# Finite element mesh of the 2D computational domain.
# All unknowns of the structural model are discretized on this grid.
grid = generate_grid(Quadrilateral, (40, 20), Vec((0.0, 0.0)), Vec((2.0, 1.0)))

# Interpolation and quadrature
ip = Lagrange{RefQuadrilateral, 1}()

# Full integration for bending
qr_b = QuadratureRule{RefQuadrilateral}(2)

# Reduced integration for shear, helps against shear locking
qr_s = QuadratureRule{RefQuadrilateral}(1)

cv_b = CellValues(qr_b, ip)
cv_s = CellValues(qr_s, ip)

# Discrete approximation spaces for the structural unknowns:
# w      = vertical displacement
# theta  = rotation variable = (θ₁, θ₂)
dh = DofHandler(grid)

add!(dh, :w,  ip)
add!(dh, :theta1, ip)
add!(dh, :theta2, ip)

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
function assemble_kinetic_energy_matrix(dh, cellvalues, rho, h)
    M = allocate_matrix(dh)
    assembler = start_assemble(M)

    n_cell_dofs = ndofs_per_cell(dh)
    Mₑ = zeros(n_cell_dofs, n_cell_dofs)

    w_range      = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    translational_mass = rho * h
    rotational_mass    = rho * h^3 / 12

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
function assemble_load(
    dh, cellvalues, pressure)

    # Allocate the load vector f
    f = zeros(ndofs(dh))
    w_range = dof_range(dh, :w)

    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)
        dofs = celldofs(cell)

        # Load vector: pressure acts only on w
        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)

            for i in 1:getnbasefunctions(cellvalues)
                Ni = shape_value(cellvalues, q_point, i)
                iw = w_range[i]

                f[dofs[iw]] += Ni * pressure * dΩ
            end
        end
    end
    return f
end


###########################################################################
# Solve
###########################################################################

function solve_dynamic_problem(dh, cv_b, cv_s, E_bending, E_shear, rho, h, pressure, Δt, ch, grid)
    K = assemble_internal_energy(dh, cv_b, cv_s, E_bending, E_shear)
    M = 1 / Δt^2 .* assemble_kinetic_energy_matrix(dh, cv_b, rho, h)

    u_last = zeros(ndofs(dh))
    u_current = zeros(ndofs(dh))

    LHS = M + K

    for i in 1:10
        println("Time step $i")

        #f_next = assemble_load(dh, cv_b, pressure_load(i * Δt))
        f_next = assemble_load(dh, cv_b, pressure_max)
        rhs = f_next + M * (2 * u_current - u_last)

        A = copy(LHS)
        apply!(A, rhs, ch)

        u_next = A \ rhs

        u_last = copy(u_current)
        u_current = copy(u_next)

        VTKGridFile("results/dynamic_mindlin_plate_$i", grid) do vtk
            write_solution(vtk, dh, u_next)
        end
    end
end

solve_dynamic_problem(
    dh, cv_b, cv_s, E_bending, E_shear,
    rho, h, pressure, Δt, ch, grid
)
