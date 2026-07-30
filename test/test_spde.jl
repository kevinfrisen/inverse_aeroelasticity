using ForwardDiff
using InverseStruct
using LinearAlgebra
using Random
using SparseArrays
using Test

function small_spde_model(; E=70.0e9, nu=0.33)
    plate = PlateDiscretization(
        2.0,
        1.0;
        elements=(1, 1),
    )
    material = Material(E, nu, 0.035, 2700.0)
    structural = StructuralModel(
        plate,
        material,
        0.01;
        load=constant_pressure(-1000.0),
    )
    return StructuralSPDEModel(
        structural;
        tau=1.0e6,
        matern_range=0.6,
        smoothness=1,
    )
end

@testset "SPDE construction and precision root" begin
    model = small_spde_model()
    block_size = spatial_state_dimension(model)
    @test block_size ==
          2 * length(model.structural.free_dofs)
    @test size(model.prior.precision) ==
          size(model.structural.M)
    @test length(model.scaling.displacement) ==
          length(model.structural.free_dofs)
    @test all(>(0), model.scaling.displacement)
    @test all(>(0), model.scaling.velocity)

    initial_precision =
        initial_state_precision(model; scale=1.0e8)
    mean = solve_spde_mean(model, 2)
    mean_displacements =
        mean_displacement_trajectory(mean, model)
    structural_trajectory =
        solve_trajectory(model.structural, 2)
    expected_mean_displacements = hcat([
        displacement_view(
            state,
            model.structural.plate,
        )
        for state in structural_trajectory
    ]...)
    precision_root = solve_spde_precision(
        model,
        2,
        initial_precision,
    )
    @test length(mean) == 2 * block_size
    @test size(mean_displacements) == (
        spatial_dimension(model.structural),
        2,
    )
    @test all(isfinite, mean_displacements)
    @test mean_displacements ≈
          expected_mean_displacements
    @test all(
        iszero,
        mean_displacements[
            model.structural.plate.ch.prescribed_dofs,
            :,
        ],
    )
    @test size(precision_root) ==
          (2 * block_size, 2 * block_size)
    @test all(isfinite, mean)
    @test all(isfinite, precision_root.nzval)

    scaling_map = precision_scaling(
        model;
        w=4.0,
        theta1=4.0,
        theta2=4.0,
    )
    @test sparse(scaling_map) ≈
          2.0 * sparse(I, block_size ÷ 2, block_size ÷ 2)

    fieldwise_map = precision_scaling(
        model;
        w=4.0,
        theta1=9.0,
        theta2=0.25,
    )
    field_dofs =
        field_dof_indices(model.structural.plate.dh)
    expected_factors = [
        full_dof in field_dofs[1] ? 2.0 :
        full_dof in field_dofs[2] ? 3.0 : 0.5
        for full_dof in model.structural.free_dofs
    ]
    @test diag(sparse(fieldwise_map)) ≈ expected_factors

    scaled_root = solve_spde_precision(
        model,
        2,
        initial_precision;
        precision_scales=(
            w=4.0,
            theta1=4.0,
            theta2=4.0,
        ),
    )
    first_block = 1:block_size
    dynamic_block = (block_size + 1):(2 * block_size)
    @test scaled_root[first_block, first_block] ≈
          precision_root[first_block, first_block]
    @test scaled_root[dynamic_block, :] ≈
          2.0 .* precision_root[dynamic_block, :]
    @test_throws ArgumentError precision_scaling(
        model;
        w=0.0,
    )
end

@testset "SPDE sampling and marginal statistics" begin
    model = small_spde_model()
    block_size = spatial_state_dimension(model)
    mean = solve_spde_mean(model, 2)
    precision_root = solve_spde_precision(model, 2)

    samples = sample_displacement_trajectory(
        mean,
        precision_root,
        model,
        4;
        rng=MersenneTwister(1234),
        batch_size=2,
    )
    @test size(samples) == (
        spatial_dimension(model.structural),
        2,
        4,
    )
    @test all(isfinite, samples)
    @test all(
        iszero,
        samples[
            model.structural.plate.ch.prescribed_dofs,
            :,
            :,
        ],
    )

    innovations = randn(
        MersenneTwister(4321),
        block_size,
        2,
        2,
    )
    fixed_samples_1 =
        sample_displacement_trajectory(
            mean,
            precision_root,
            model,
            innovations,
        )
    fixed_samples_2 =
        sample_displacement_trajectory(
            mean,
            precision_root,
            model,
            innovations,
        )
    @test fixed_samples_1 ≈ fixed_samples_2

    marginal_std = marginal_std_from_square_root(
        precision_root,
        block_size,
        2;
        samples=8,
        batch_size=4,
        rng=MersenneTwister(99),
    )
    @test length(marginal_std) == 2 * block_size
    @test all(isfinite, marginal_std)
    @test all(>=(0), marginal_std)
end

@testset "ForwardDiff SPDE mean" begin
    function objective(parameters)
        model = small_spde_model(
            E=parameters[1],
            nu=parameters[2],
        )
        mean = solve_spde_mean(model, 1)
        return sum(abs2, mean)
    end

    parameters = [70.0e9, 0.33]
    gradient = ForwardDiff.gradient(objective, parameters)
    hessian = ForwardDiff.hessian(objective, parameters)
    @test all(isfinite, gradient)
    @test all(isfinite, hessian)
    @test hessian ≈ hessian' atol=1.0e-10
end

@testset "ForwardDiff reparameterized SPDE sample" begin
    reference_model = small_spde_model()
    innovations = randn(
        MersenneTwister(7),
        spatial_state_dimension(reference_model),
        2,
        1,
    )

    function sample_objective(parameters)
        model = small_spde_model(
            E=parameters[1],
            nu=parameters[2],
        )
        mean = solve_spde_mean(model, 2)
        precision_root = solve_spde_precision(model, 2)
        sample = sample_displacement_trajectory(
            mean,
            precision_root,
            model,
            innovations,
        )
        return sum(abs2, sample)
    end

    parameters = [70.0e9, 0.33]
    gradient =
        ForwardDiff.gradient(sample_objective, parameters)
    hessian =
        ForwardDiff.hessian(sample_objective, parameters)
    @test all(isfinite, gradient)
    @test all(isfinite, hessian)
    @test hessian ≈ hessian' atol=1.0e-10
end
