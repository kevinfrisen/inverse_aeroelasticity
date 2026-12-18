function run_candidate_search(case, settings, seed, reference_file, ordering_directory, callback)
    reference = read_reference(reference_file)
    points = CASE1.observation_point_grid(settings.observation_elements)
    material = CASE1.material_named_tuple(settings.initial_material_parameters)
    solver = init_candidate_solver(settings, material, ordering_directory)
    discretization = (
        aerodynamic_nodes = length(solver.discretization.aerodynamic.grid.nodes),
        aerodynamic_cells = length(solver.discretization.aerodynamic.grid.cells),
        aerodynamic_reduced_dofs = size(solver.discretization.aerodynamic.constraint_matrix, 2),
        structural_cells = length(solver.discretization.structure.grid.cells),
        structural_reduced_dofs = size(solver.discretization.structure.constraint_matrix, 2),
        space_time_dofs = length(solver.state.zero) * settings.n_time_steps,
    )
    println("Candidate discretization: ", discretization)
    local bo
    try
        observation_operator = CASE1.deformation_observation_operator(solver, points)
        solve_options = solver_options(settings)
        if case == :random_search
            InverseAeroelasticity.RandomSearch.run_random_search(
                solver, observation_operator, reference.deformation;
                n_iterations = settings.n_iterations, seed = seed,
                evaluation_callback = callback, solve_options...,
            )
            return (discretization = discretization, bo = nothing)
        end
        bo_options = (
            n_initial = settings.n_initial,
            initial_unit_parameters = initial_design(seed, settings.n_initial),
            evaluation_callback = callback,
            n_iterations = settings.n_iterations,
            exploration_weight = settings.exploration_weight,
            prior_regularization_weight = settings.prior_regularization_weight,
            hyperparameter_refit_interval = settings.hyperparameter_refit_interval,
            hyperparameter_maxeval = settings.hyperparameter_maxeval,
            wide_hyperparameter_bounds = settings.wide_hyperparameter_bounds,
            hyperparameter_starts = settings.hyperparameter_starts,
            hyperparameter_seed = seed,
            hyperparameter_initial_step = settings.hyperparameter_initial_step,
            hyperparameter_xtol_rel = settings.hyperparameter_xtol_rel,
            hyperparameter_ftol_rel = settings.hyperparameter_ftol_rel,
            acquisition_sobol_points = settings.acquisition_sobol_points,
            acquisition_starts = settings.acquisition_starts,
            acquisition_local_iterations = settings.acquisition_local_iterations,
            convergence_csv_path = nothing, checkpoint_file = nothing,
        )
        bo = if case == :case1
            objective = CASE1.define_deterministic_objective(
                solver, observation_operator, reference.deformation; solve_options...,
            )
            CASE1.run_bayesian_optimization(
                objective; bo_options..., x_prior = settings.prior_parameters,
                noise = settings.function_noise_variance,
                optimize_noise = settings.case1_optimize_noise,
            )
        else
            objective = CASE2.define_aeroelastic_spde_objective(
                solver, observation_operator, reference.deformation;
                solve_options..., n_samples = settings.distance_samples,
                rng = MersenneTwister(seed), include_mean_distance = true,
            )
            CASE2.run_aeroelastic_bayesian_optimization(
                objective; bo_options..., prior_parameters = settings.prior_parameters,
            )
        end
    finally
        close_aeroelastic_solver!(solver; garbage_collect = true)
    end
    # Keep only the small surrogate after releasing the physical solver.
    return (discretization = discretization, bo = bo)
end

function execute_run(job)
    (; case, settings, seed, reference_file, directory, signature) = job
    paths = run_paths(directory, case, seed)
    n_evaluations = evaluation_count(case, settings)
    try
        return with_directory_lock(paths.lock) do
            if completed_run(paths, signature, seed, n_evaluations)
                settings.write_final_gp && export_saved_gp(paths.final_gp, paths.gp_export)
                return (seed = seed, status = :skipped, csv = paths.csv, message = "")
            end
            open(paths.log, "w") do log
                redirect_stdout(log) do
                    redirect_stderr(log) do
                        try
                            BLAS.set_num_threads(settings.blas_threads)
                            Random.seed!(seed)
                            println("Case: $case; mesh: $(settings.candidate_mesh_file); seed: $seed")
                            println("Reference: $reference_file")
                            println("Candidate Matern prior: ", settings.candidate_matern_prior_parameters)
                            println("Candidate Joint residual sigmas: ", settings.candidate_residual_sigmas)
                            if case in (:case1, :case2)
                                println("GP hyperparameter fit: ",
                                    settings.wide_hyperparameter_bounds ?
                                        "wide-bounds log-space " : "bounded log-space ",
                                    settings.hyperparameter_optimizer,
                                    "; maxeval=", settings.hyperparameter_maxeval,
                                    "; starts=", settings.hyperparameter_starts,
                                    "; start RNG seed=", seed,
                                    "; refit interval=", settings.hyperparameter_refit_interval)
                            end
                            runtime = (
                                julia_threads = Threads.nthreads(),
                                blas_threads = BLAS.get_num_threads(),
                                process_id = getpid(), started_at = string(now(UTC)),
                            )
                            println("Runtime: ", runtime)
                            search = open(paths.partial, "w") do io
                                writer = evaluation_writer(case, io, settings, seed)
                                result = run_candidate_search(case, settings, seed, reference_file, paths.ordering, writer.callback)
                                writer.count[] == n_evaluations || error("Incomplete $case evaluation history.")
                                return result
                            end
                            if settings.write_final_gp
                                save_final_gp(
                                    paths.final_gp, case, seed, search.bo;
                                    reference_parameters = settings.reference_parameters,
                                    hyperparameter_maxeval = settings.hyperparameter_maxeval,
                                    hyperparameter_starts = settings.hyperparameter_starts,
                                    hyperparameter_seed = seed,
                                    hyperparameter_initial_step = settings.hyperparameter_initial_step,
                                    hyperparameter_xtol_rel = settings.hyperparameter_xtol_rel,
                                    hyperparameter_ftol_rel = settings.hyperparameter_ftol_rel,
                                    hyperparameter_refit_interval = settings.hyperparameter_refit_interval,
                                    hyperparameter_bounds = settings.wide_hyperparameter_bounds ?
                                        (1.0e-12, 1.0e5) : nothing,
                                )
                                println("Final GP saved: ", paths.final_gp)
                            end
                            publish_run(paths, signature, seed, n_evaluations;
                                runtime = merge(runtime, (discretization = search.discretization,)))
                            # Publish first so a failed portable export can be retried from the snapshot.
                            settings.write_final_gp && export_saved_gp(paths.final_gp, paths.gp_export)
                            println("Completed: ", paths.csv)
                        catch exception
                            showerror(log, exception, catch_backtrace())
                            println(log)
                            rethrow()
                        end
                    end
                end
            end
            return (seed = seed, status = :completed, csv = paths.csv, message = "")
        end
    catch exception
        exception isa InterruptException && rethrow()
        return (
            seed = seed, status = :failed, csv = isfile(paths.csv) ? paths.csv : paths.partial,
            message = sprint(showerror, exception) * " (log: $(paths.log))",
        )
    end
end

function run_pending(jobs, n_workers)
    # Each process owns its solver and Gmsh state.
    isempty(jobs) && return NamedTuple[]
    worker_ids = addprocs(
        min(n_workers, length(jobs));
        exeflags = `--project=$(PROJECT_DIRECTORY) --startup-file=no --threads=1`,
    )
    try
        module_file = joinpath(@__DIR__, "ExpectedConvergence.jl")
        @sync for worker_id in worker_ids
            @async remotecall_wait(Base.include, worker_id, Main, module_file)
        end
        return pmap(execute_run, WorkerPool(worker_ids), jobs; batch_size = 1)
    finally
        rmprocs(worker_ids)
    end
end

"""
    run_experiment(:case1; density=:low, n_runs=20, n_workers=1, blas_threads=1, kwargs...)

Run or extend a paired mesh study. `n_runs` is the total target, not the number
of additional runs. Completed matching seeds are skipped; interrupted seeds
restart from their first candidate. `:random_search` evaluates exactly
`n_iterations` independent random candidates and does not use `n_initial`.
Only the aerodynamic mesh varies.
"""
function run_experiment(case::Symbol; selected_seed::Union{Nothing,Integer} = nothing, kwargs...)
    settings = experiment_settings(; method = case, kwargs...)
    signature = ensure_study(settings)
    available_seeds = ensure_seed_manifest(settings)
    seeds = if selected_seed === nothing
        available_seeds
    else
        seed = Int(selected_seed)
        seed in available_seeds || throw(ArgumentError(
            "Selected seed $seed is not among the first $(settings.n_runs) " *
            "seeds for master seed $(settings.master_seed). Increase n_runs " *
            "or choose a seed listed in seeds.csv.",
        ))
        [seed]
    end
    mesh = prepare_mesh_directory(case, settings, signature)
    n_evaluations = evaluation_count(case, settings)
    pending = filter(seeds) do seed
        settings.write_final_gp ||
            !completed_run(run_paths(mesh.directory, case, seed), mesh.signature, seed, n_evaluations)
    end
    skipped = length(seeds) - length(pending)
    println("$case / $(settings.mesh_id): $(length(pending)) pending, $skipped complete; ",
        "$(settings.n_workers) workers, $(settings.blas_threads) BLAS threads per worker.")
    results = NamedTuple[]
    if !isempty(pending)
        reference_file = joinpath(settings.output_directory, "reference_deformation.bin")
        needs_reference = any(pending) do seed
            !completed_run(run_paths(mesh.directory, case, seed), mesh.signature, seed, n_evaluations)
        end
        if needs_reference
            previous_blas_threads = BLAS.get_num_threads()
            reference_file = try
                BLAS.set_num_threads(settings.blas_threads)
                ensure_reference(settings)
            finally
                BLAS.set_num_threads(previous_blas_threads)
            end
        end
        jobs = [(
            case = case, settings = settings, seed = seed, reference_file = reference_file,
            directory = mesh.directory, signature = mesh.signature,
        ) for seed in pending]
        append!(results, run_pending(jobs, settings.n_workers))
    end
    failed = filter(result -> result.status == :failed, results)
    for failure in failed
        @error "Experiment run failed" method=case seed=failure.seed error=failure.message
    end
    completed = count(result -> result.status == :completed, results)
    skipped += count(result -> result.status == :skipped, results)
    println("$case / $(settings.mesh_id): $completed completed, $skipped skipped, $(length(failed)) failed.")
    return (
        case = case, density = settings.density,
        mesh_id = settings.mesh_id, output_directory = mesh.directory,
        seeds = seeds, completed = completed, skipped = skipped, failed = failed,
        runs = results,
    )
end
