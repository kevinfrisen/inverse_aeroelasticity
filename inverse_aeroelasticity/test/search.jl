@testset "Bayesian optimization" begin
    case1 = IA.BayesianOptimizationCase1
    case2 = IA.BayesianOptimizationCase2
    reference = [1.0 -3.0; 2.0 -4.0]
    for method in (case1, case2)
        @test method.trajectory_deformation_distance([2.0 -3.0; 2.0 -6.0], reference) ≈ 0.3
    end

    # Both cases use the same synthetic loss. Case 2 observes the first sample
    # and estimates its noise variance from all three samples.
    loss(x) = sum(abs2, x .- 0.3)
    deterministic(x) = (value = loss(x),)
    sampled(x) = case2.sample_objective_statistics(loss(x) .+ [0.0, 0.001, 0.002])
    options = (
        n_initial = 2, n_iterations = 1, hyperparameter_maxeval = 1,
        acquisition_sobol_points = 4, acquisition_starts = 1,
        acquisition_local_iterations = 1,
        convergence_csv_path = nothing, checkpoint_file = nothing,
    )
    first_run = case1.run_bayesian_optimization(deterministic; options...)
    second_run = case2.run_aeroelastic_bayesian_optimization(sampled; options...)
    @test second_run.observation_variances ≈ fill(1e-6, 3)
    for (method, result) in ((case1, first_run), (case2, second_run))
        @test size(result.X) == (4, 3)
        @test all(0 .<= result.X .<= 1)
        @test result.observations ≈ loss.(eachcol(result.X))
        @test result.y_best == minimum(result.observations)
        @test method.scale_material_parameters(result.x_best) ≈ result.X[:, argmin(result.observations)]
        @test isfinite(method.gp_mean(result.gp, result.x_best_scaled))
    end
end

@testset "Seeded random search" begin
    search = IA.RandomSearch
    case1 = IA.BayesianOptimizationCase1
    objective(material) = sum(abs2, case1.scale_material_parameters(material) .- 0.3)
    result = search.run_random_search(objective; n_iterations = 5, seed = 491)
    @test result.physical_parameters == search.sample_parameters(5; seed = 491).physical_parameters
    @test all(case1.LOWER_BOUNDS .<= result.physical_parameters .<= case1.UPPER_BOUNDS)
    expected = [sum(abs2, x .- 0.3) for x in eachcol(result.unit_parameters)]
    @test result.values ≈ expected
    @test result.best_values ≈ accumulate(min, expected)
    @test result.x_best == result.physical_parameters[:, argmin(expected)]
    @test_throws ArgumentError search.run_random_search(_ -> NaN; n_iterations = 1)
end
