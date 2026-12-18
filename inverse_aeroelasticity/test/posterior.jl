import GaussianMarkovRandomFields as GMRF
using SparseArrays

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
