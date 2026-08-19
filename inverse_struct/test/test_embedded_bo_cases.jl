using InverseStruct
using Test

@testset "Embedded Bayesian-optimization scripts" begin
    case1 = InverseStruct.BayesianOptimizationCase1
    case2 = InverseStruct.BayesianOptimizationCase2
    method_file(case, name) =
        string(first(methods(getfield(case, name))).file)

    for case in (case1, case2)
        @test isdefined(case, :run_bayesian_optimization)
        @test isdefined(case, :find_next_sample)
        @test isdefined(case, :find_predicted_minimum)
        @test isdefined(case, :main)
    end

    @test case1.unscale(zeros(4)) == case1.lowerBounds
    @test case1.unscale(ones(4)) == case1.upperBounds
    @test case2.unscale(zeros(4)) == case2.lowerBounds
    @test case2.unscale(ones(4)) == case2.upperBounds

    @test case1.run_bayesian_optimization !==
          case2.run_bayesian_optimization

    shared_sources = (
        unscale="parameter_space.jl",
        scale_params="parameter_space.jl",
        physical_parameter_gradient="parameter_space.jl",
        observation_points="structural_helpers.jl",
        log_h="acquisition.jl",
        log_expected_improvement="acquisition.jl",
        maximize_ei_sobol_multistart="acquisition.jl",
        build_gp="optimization.jl",
        gradient_gp_batch_mean_and_var="optimization.jl",
    )
    for case in (case1, case2)
        for (name, source) in pairs(shared_sources)
            @test endswith(method_file(case, name), source)
        end
    end

    case1_sources = (
        solve_struct_problem="model.jl",
        deterministic_distance_objective="objective.jl",
        run_bayesian_optimization="optimization.jl",
        write_case1_convergence_csv="output.jl",
    )
    for (name, source) in pairs(case1_sources)
        @test endswith(method_file(case1, name), source)
    end

    case2_sources = (
        build_structural_spde_model="bo_model.jl",
        sampled_distance="bo_objective.jl",
        run_bayesian_optimization="bo_optimization.jl",
        write_case2_convergence_csv="bo_output.jl",
    )
    for (name, source) in pairs(case2_sources)
        @test endswith(method_file(case2, name), source)
    end

    @test endswith(
        method_file(case1, :main),
        "inverse_struct_case_1.jl",
    )
    @test endswith(
        method_file(case2, :main),
        "inverse_struct_case_2.jl",
    )

    inputs = [
        0.2 0.8
        0.3 0.7
        0.4 0.6
        0.5 0.9
    ]
    values = [0.4, 0.1]
    gradients = [
        0.3 -0.2
        0.1 -0.1
        0.2 -0.3
        0.4 -0.1
    ]
    gps = Any[]
    for case in (case1, case2)
        gp = case.build_gp(
            inputs,
            values,
            gradients,
            fill(0.4, 4),
            1.0,
            fill(1.0e-8, 2),
            fill(1.0e-8, 4, 2),
        )
        posterior_mean, posterior_variance =
            case.gradient_gp_mean_and_var(gp, fill(0.5, 4))
        @test isfinite(posterior_mean)
        @test posterior_variance >= 0.0
        push!(gps, gp)
    end

    query = fill(0.5, 4)
    log_ei_case1 =
        case1.log_expected_improvement(gps[1], query, minimum(values))
    log_ei_case2 =
        case2.log_expected_improvement(gps[2], query, minimum(values))
    @test log_ei_case1 ≈ log_ei_case2

    acquisition_loss(x) = sum(abs2, x .- 0.4)
    function acquisition_gradient!(storage, x)
        storage .= 2.0 .* (x .- 0.4)
        return nothing
    end
    for case in (case1, case2)
        result = case.maximize_ei_sobol_multistart(
            acquisition_loss,
            acquisition_gradient!,
            zeros(2),
            ones(2);
            n_sobol=16,
            nstarts=2,
            iterations=20,
        )
        @test hasproperty(result, :ei)
        @test length(result.x) == 2
        @test all(value -> 0.0 <= value <= 1.0, result.x)
    end
end
