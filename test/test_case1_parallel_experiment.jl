using Test

include(
    joinpath(
        @__DIR__,
        "..",
        "experiments",
        "run_case1_parallel.jl",
    ),
)

using .Case1ParallelExperiment

@testset "Parallel case-1 experiment helpers" begin
    parsed = Case1ParallelExperiment._parse_cli([
        "4",
        "--workers=2",
        "--status-interval=15",
    ])

    @test parsed.n_runs == 4
    @test parsed.n_workers == 2
    @test parsed.status_interval_seconds == 15.0
    @test Case1ParallelExperiment.DEFAULT_N_INITIAL == 50
    @test Case1ParallelExperiment.DEFAULT_N_ITER == 100
    @test Case1ParallelExperiment.DEFAULT_MAXEVAL == 2_000
end
