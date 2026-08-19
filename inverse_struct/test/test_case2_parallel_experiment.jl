using Test

include(
    joinpath(
        @__DIR__,
        "..",
        "experiments",
        "run_case2_parallel.jl",
    ),
)

using .Case2ParallelExperiment

@testset "Parallel case-2 experiment helpers" begin
    seeds_1 = Case2ParallelExperiment.draw_unique_seeds(
        20;
        master_seed=7,
    )
    seeds_2 = Case2ParallelExperiment.draw_unique_seeds(
        20;
        master_seed=7,
    )

    @test seeds_1 == seeds_2
    @test length(unique(seeds_1)) == 20

    results = [
        (
            objective_values=[1.0, 4.0],
            best_objective_values=[1.0, 1.0],
        ),
        (
            objective_values=[3.0, 2.0],
            best_objective_values=[3.0, 2.0],
        ),
    ]
    statistics =
        Case2ParallelExperiment.aggregate_iteration_statistics(results)

    @test length(statistics) == 2
    @test statistics[1].objective_mean == 2.0
    @test statistics[1].objective_std == 1.0
    @test statistics[2].best_objective_mean == 1.5
    @test statistics[2].best_objective_std == 0.5

    @test Case2ParallelExperiment.format_duration(0) == "00:00:00"
    @test Case2ParallelExperiment.format_duration(65) == "00:01:05"
    @test Case2ParallelExperiment.format_duration(3661) == "01:01:01"

    parsed = Case2ParallelExperiment._parse_cli([
        "3",
        "--workers=2",
        "--status-interval=12.5",
    ])
    @test parsed.n_runs == 3
    @test parsed.n_workers == 2
    @test parsed.status_interval_seconds == 12.5
end
