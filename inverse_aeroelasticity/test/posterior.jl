import GaussianMarkovRandomFields as GMRF
using SparseArrays

@testset "Gauss-Newton step acceptance" begin
    # The first full step is -0.5 for every curvature. Only the merit of
    # the proposed state tells us whether that step can be accepted.
    function solve_scalar(curvature, report; max_iter = 10)
        residual(x) = [1 + x[1] + curvature * x[1]^2]
        prior = GMRF.WorkspaceGMRF(zeros(1), spdiagm(ones(1)))
        model = GMRF.NonlinearLeastSquaresModel(residual, 1)
        pattern = spdiagm([true])
        IA.set_sparsity_pattern!(model, pattern, pattern)
        likelihood = IA.CachedNonlinearLeastSquaresLikelihood(
            model(zeros(1); σ = 1.0), zeros(1), pattern, pattern,
        )
        return only(IA._equilibrated_gaussian_approximation(
            prior, likelihood; max_iter, convergence_report = report, mean_only = true,
        ))
    end

    report = Ref{Any}(nothing)
    @test solve_scalar(1e10, report) == 0.0
    @test !report[].converged && report[].reason == :line_search_failed
    @test_throws ErrorException solve_scalar(1e10, nothing)

    # A heavily damped step decreases the objective but is still far from stationary.
    @test solve_scalar(1.5e4, report; max_iter = 1) ≈ -5e-5
    @test !report[].converged && report[].reason == :maximum_iterations
    @test solve_scalar(0.0, report) ≈ -0.5
    @test report[].converged
end

@testset "Structural posterior marginals" begin
    solver = (
        structural_observation = (H_w = spdiagm(ones(2)), w_reference = [0.1, 0.3]),
        state = (zero = zeros(3), layout = (displacement = 2:3,)),
        settings = (n_time_steps = 2,),
    )
    midpoint = [0.5 0.5]
    joint_mean = [9.0, 1.0, 3.0, 8.0, -1.0, 0.0]
    precision = sparse([1.0 0 0; 0 2 -1; 0 -1 2])
    posterior = GMRF.WorkspaceGMRF(joint_mean, kron(spdiagm([1.0, 4.0]), precision))
    result = structural_observation_marginals(solver, posterior, midpoint)

    # The displacement covariance is [2 1; 1 2] / 3 at step one and a quarter of that at step two.
    @test result.mean ≈ [2.2 -0.3]
    @test result.standard_deviation ≈ sqrt.([0.5 0.125])

    # Selected inversion requires the off-diagonal entries for the midpoint.
    diagonal = GMRF.WorkspaceGMRF(joint_mean, spdiagm(ones(6)))
    @test_throws ArgumentError structural_observation_marginals(solver, diagonal, midpoint)
end

@testset "Residual weights across time steps" begin
    layout = (aerodynamic = 1:2, structure_kinematic = 3:3, structure_dynamic = 4:4)
    state = (zero = zeros(4), residual_layout = layout)
    sigmas = (aerodynamic = 0.3, structure_dynamic = 2.0)
    @test IA._joint_residual_sigma_vector(state, 2, sigmas) == repeat([0.3, 0.3, 1.0, 2.0], 2)
    @test_throws ArgumentError IA._joint_residual_sigma_vector(state, 2, (aerodynamic = 0.0,))
end
