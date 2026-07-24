using ForwardDiff
using LinearAlgebra
using Test

include(
    joinpath(
        @__DIR__,
        "..",
        "src",
        "structural",
        "structural.jl",
    ),
)

@testset "Structural material and discretization" begin
    material = Material(70.0e9, 0.33, 0.035, 2700.0)
    @test material.G ≈ material.E / (2 * (1 + material.nu))
    @test material.D > 0
    @test size(bending_constitutive_matrix(material)) == (3, 3)
    @test size(shear_constitutive_matrix(material)) == (2, 2)
    @test_throws ArgumentError Material(-1.0, 0.3, 0.1, 1.0)

    plate = PlateDiscretization(2.0, 1.0; elements=(2, 1))
    w_dofs, theta1_dofs, theta2_dofs =
        field_dof_indices(plate.dh)
    @test length(w_dofs) == length(theta1_dofs) ==
          length(theta2_dofs)
    @test !isempty(Ferrite.free_dofs(plate.ch))
    @test length(state_constrained_dofs(plate)) ==
          2 * length(plate.ch.prescribed_dofs)
end

@testset "Structural model and dynamics" begin
    plate = PlateDiscretization(2.0, 1.0; elements=(2, 1))
    material = Material(70.0e9, 0.33, 0.035, 2700.0)
    model = StructuralModel(
        plate,
        material,
        0.01;
        load=constant_pressure(-1000.0),
    )

    n_dofs = ndofs(plate.dh)
    @test size(model.K) == (n_dofs, n_dofs)
    @test size(model.M) == (n_dofs, n_dofs)
    @test size(model.A) == (2 * n_dofs, 2 * n_dofs)
    @test state_dimension(model) == 2 * n_dofs

    state = StructuralState(model)
    first_state = copy(solve_time_step!(state, model))
    @test state.step == 1
    @test state.time ≈ model.Δt
    @test all(isfinite, first_state)
    @test all(
        iszero,
        first_state[model.constrained_state_dofs],
    )

    reset!(state, model)
    @test state.step == 0
    @test iszero(state.time)
    @test all(iszero, state.current)

    trajectory1 = solve_trajectory(model, 2)
    trajectory2 = solve_trajectory(model, 2)
    @test trajectory1 ≈ trajectory2

    zero_model = StructuralModel(
        plate,
        material,
        0.01;
        load=constant_pressure(0.0),
    )
    zero_trajectory = solve_trajectory(zero_model, 2)
    @test all(state_vector -> all(iszero, state_vector), zero_trajectory)
end

@testset "ForwardDiff structural trajectory" begin
    plate = PlateDiscretization(2.0, 1.0; elements=(1, 1))

    function terminal_displacement(parameters)
        material = Material(
            parameters[1],
            parameters[2],
            0.035,
            2700.0,
        )
        model = StructuralModel(
            plate,
            material,
            0.01;
            load=constant_pressure(-1000.0),
        )
        trajectory = solve_trajectory(model, 1)
        displacement =
            displacement_view(last(trajectory), plate)
        return sum(abs2, displacement)
    end

    parameters = [70.0e9, 0.33]
    gradient =
        ForwardDiff.gradient(terminal_displacement, parameters)
    hessian =
        ForwardDiff.hessian(terminal_displacement, parameters)

    @test all(isfinite, gradient)
    @test all(isfinite, hessian)
    @test hessian ≈ hessian' atol=1.0e-12
end
