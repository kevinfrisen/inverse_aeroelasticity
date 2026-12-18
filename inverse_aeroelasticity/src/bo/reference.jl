"""Return the regular `(x,y)` observation grid used by both BO cases."""
function observation_point_grid(elements::NTuple{2,Int})
    x_values = range(0.0, CHORD; length = elements[1] + 1)
    y_values = range(0.0, SPAN; length = elements[2] + 1)
    points = Matrix{Float64}(
        undef,
        length(x_values) * length(y_values),
        2,
    )
    point_index = 1
    for y in y_values, x in x_values
        points[point_index, 1] = x
        points[point_index, 2] = y
        point_index += 1
    end
    return points
end

"""Build the sparse interpolation operator for plate displacement at the requested points."""
function structural_field_evaluation_matrix(
    structure,
    points::AbstractMatrix,
)
    evaluation_points = [
        Vec(Tuple(points[point_index, :]))
        for point_index in axes(points, 1)
    ]
    point_handler = PointEvalHandler(structure.grid, evaluation_points)
    missing_point = findfirst(isnothing, point_handler.cells)
    missing_point === nothing || throw(DomainError(
        collect(@view points[missing_point, :]),
        "Observation point $missing_point lies outside the structural mesh.",
    ))
    missing_coordinate = findfirst(isnothing, point_handler.local_coords)
    missing_coordinate === nothing || throw(DomainError(
        collect(@view points[missing_coordinate, :]),
        "No reference coordinate was found for observation point " *
        "$missing_coordinate.",
    ))
    cell_cache = CellCache(structure.dh)
    local_field_dofs = dof_range(structure.dh, :w)
    n_basis_functions = getnbasefunctions(structure.interpolation)

    rows = Int[]
    columns = Int[]
    values = Float64[]
    sizehint!(rows, length(evaluation_points) * n_basis_functions)
    sizehint!(columns, length(evaluation_points) * n_basis_functions)
    sizehint!(values, length(evaluation_points) * n_basis_functions)
    for point_index in eachindex(point_handler.cells)
        Ferrite.reinit!(cell_cache, point_handler.cells[point_index])
        global_field_dofs = celldofs(cell_cache)[local_field_dofs]
        local_coordinate = point_handler.local_coords[point_index]
        for basis_index in 1:n_basis_functions
            push!(rows, point_index)
            push!(columns, global_field_dofs[basis_index])
            push!(values, Ferrite.reference_shape_value(
                structure.interpolation,
                local_coordinate,
                basis_index,
            ))
        end
    end
    return sparse(
        rows,
        columns,
        values,
        length(evaluation_points),
        ndofs(structure.dh),
    )
end

function deformation_observation_operator(solver, points)
    full_operator = structural_field_evaluation_matrix(
        solver.discretization.structure,
        points,
    )
    w_dofs = solver.structural_observation.full_w_dofs
    return sparse(full_operator[:, w_dofs])
end

function _trajectory_reference_norm(reference)
    return sum(
        norm(@view(reference[:, time_step]), 1)
        for time_step in axes(reference, 2)
    )
end

function _trajectory_deformation_distance(
    deformation,
    reference,
    reference_norm,
)
    numerator = sum(
        norm(
            @view(deformation[:, time_step]) .-
            @view(reference[:, time_step]),
            1,
        )
        for time_step in axes(deformation, 2)
    )
    return numerator / reference_norm
end

"""Relative time-integrated L1 distance of two deformation trajectories."""
function trajectory_deformation_distance(
    deformation::AbstractMatrix,
    reference::AbstractMatrix,
)
    size(deformation) == size(reference) ||
        throw(DimensionMismatch(
            "Deformation and reference trajectories must have equal sizes.",
        ))
    reference_norm = _trajectory_reference_norm(reference)
    reference_norm > 0 || throw(ArgumentError(
        "The reference deformation has zero L1 norm.",
    ))
    return _trajectory_deformation_distance(
        deformation,
        reference,
        reference_norm,
    )
end

function _canonical_flow_parameters(parameters)
    return (
        attack_deg = Float64(parameters.attack_deg),
        mach_inf = Float64(parameters.mach_inf),
        a_inf = Float64(parameters.a_inf),
        rho_inf = Float64(parameters.rho_inf),
        gamma = Float64(parameters.gamma),
    )
end

function _canonical_matern_parameters(parameters)
    canonical(block) = (
        tau = Float64(block.tau),
        range = Float64(block.range),
        smoothness = Int(block.smoothness),
    )
    return (
        aerodynamic = canonical(parameters.aerodynamic),
        displacement = canonical(parameters.displacement),
        velocity = canonical(parameters.velocity),
    )
end

function _reference_signature(
    observation_points;
    reference_mesh_identifier,
    reference_parameters,
    reference_structure_elements,
    n_time_steps,
    time_step_size,
    k_kutta,
    solver_regularization,
    flow_parameters,
    matern_prior_parameters,
    nonlinear_max_iterations,
    joint_max_iterations,
    newton_dec_tol,
    mean_change_tol,
)
    return (
        version = REFERENCE_CACHE_VERSION,
        solver = REFERENCE_SOLVER_ID,
        reference_mesh_identifier = String(reference_mesh_identifier),
        reference_parameters = collect(Float64, reference_parameters),
        reference_structure_elements = reference_structure_elements,
        observation_points = Matrix{Float64}(observation_points),
        n_time_steps = Int(n_time_steps),
        time_step_size = Float64(time_step_size),
        k_kutta = Float64(k_kutta),
        solver_regularization = Float64(solver_regularization),
        flow_parameters = _canonical_flow_parameters(flow_parameters),
        matern_prior_parameters =
            _canonical_matern_parameters(matern_prior_parameters),
        nonlinear_max_iterations = Int(nonlinear_max_iterations),
        joint_max_iterations = Int(joint_max_iterations),
        newton_dec_tol = Float64(newton_dec_tol),
        mean_change_tol = Float64(mean_change_tol),
    )
end

function mesh_sha256(path::AbstractString)
    return open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

function _load_reference_cache(
    cache_file::AbstractString,
    expected_signature;
    reference_mesh_file::AbstractString,
)
    payload = open(deserialize, cache_file)
    payload isa NamedTuple || error(
        "Reference cache $cache_file has an unsupported format.",
    )
    for property in (:signature, :mesh_sha256, :time_values, :deformation)
        hasproperty(payload, property) || error(
            "Reference cache $cache_file is missing $property.",
        )
    end
    isequal(payload.signature, expected_signature) || error(
        "Reference cache $cache_file does not match the requested solver, " *
        "time, material, or observation settings. Rebuild the cache.",
    )
    expected_size = (
        size(expected_signature.observation_points, 1),
        expected_signature.n_time_steps,
    )
    size(payload.deformation) == expected_size ||
        throw(DimensionMismatch(
            "Cached reference deformation has size " *
            "$(size(payload.deformation)); expected $expected_size.",
        ))
    length(payload.time_values) == expected_signature.n_time_steps ||
        throw(DimensionMismatch(
            "Cached reference time vector has the wrong length.",
        ))
    expected_time_values = expected_signature.time_step_size .* collect(
        1:expected_signature.n_time_steps,
    )
    all(isapprox.(
        payload.time_values,
        expected_time_values;
        rtol = 100 * eps(Float64),
        atol = 100 * eps(Float64),
    )) || error(
        "Cached reference time values do not match the requested time grid.",
    )
    all(isfinite, payload.deformation) || error(
        "Cached reference deformation contains non-finite values.",
    )
    if isfile(reference_mesh_file)
        current_digest = mesh_sha256(reference_mesh_file)
        current_digest == payload.mesh_sha256 || error(
            "The dense reference mesh differs from the mesh used for the " *
            "cache. Rebuild the reference cache.",
        )
    end
    return (
        deformation = Matrix{Float64}(payload.deformation),
        time_values = collect(Float64, payload.time_values),
        source = :cache,
        cache_file = abspath(cache_file),
    )
end

"""
    prepare_reference_deformation(; kwargs...)

Load the validated dense-mesh reference or build its causal trajectory followed
by the joint mean, as in the candidate solve. A missing dense mesh is never silently
replaced by the candidate mesh.
"""
function prepare_reference_deformation(;
    observation_points,
    reference_mesh_file::AbstractString,
    reference_cache_file::AbstractString,
    rebuild_reference::Bool = false,
    reference_parameters = REFERENCE_PARAMETERS,
    reference_structure_elements::NTuple{2,Int} = (20, 40),
    n_time_steps::Integer = 10,
    time_step_size::Real = 0.01,
    k_kutta::Real = 100.0,
    solver_regularization::Real = 1.0e-10,
    flow_parameters = (
        attack_deg = 10.0,
        mach_inf = 0.3,
        a_inf = 340.29,
        rho_inf = 1.225,
        gamma = 1.4,
    ),
    matern_prior_parameters = DEFAULT_MATERN_PRIOR_PARAMETERS,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 30,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    joint_factorization_ordering::Symbol = :auto,
    joint_ordering_cache_directory = REFERENCE_ORDERING_CACHE_DIRECTORY,
    joint_cholmod_postorder::Union{Nothing,Bool} = nothing,
    verbose::Bool = false,
)
    cache_path = abspath(reference_cache_file)
    mesh_path = abspath(reference_mesh_file)
    signature = _reference_signature(
        observation_points;
        reference_mesh_identifier = basename(mesh_path),
        reference_parameters = reference_parameters,
        reference_structure_elements = reference_structure_elements,
        n_time_steps = n_time_steps,
        time_step_size = time_step_size,
        k_kutta = k_kutta,
        solver_regularization = solver_regularization,
        flow_parameters = flow_parameters,
        matern_prior_parameters = matern_prior_parameters,
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
    )
    if !rebuild_reference && isfile(cache_path)
        return _load_reference_cache(
            cache_path,
            signature;
            reference_mesh_file = mesh_path,
        )
    end
    isfile(mesh_path) || error(
        "The dense reference mesh does not exist at $mesh_path and no " *
        "usable reference cache exists at $cache_path. Create the dense " *
        "mesh or provide an already generated cache.",
    )

    reference_solver = init_aeroelastic_solver(
        mesh_file = mesh_path,
        structure_elements = reference_structure_elements,
        n_time_steps = n_time_steps,
        time_step_size = time_step_size,
        k_kutta = k_kutta,
        solver_regularization = solver_regularization,
        flow_parameters = flow_parameters,
        initial_material = _material_named_tuple(reference_parameters),
        matern_prior_parameters = matern_prior_parameters,
        joint_factorization_ordering = joint_factorization_ordering,
        joint_ordering_cache_directory = joint_ordering_cache_directory,
        joint_cholmod_postorder = joint_cholmod_postorder,
        init_joint = true,
    )
    try
        result = solve_aeroelasticity!(
            reference_solver,
            reference_parameters;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            return_joint_posterior = false,
            verbose = verbose,
        )
        result.finite || error(
            "The dense reference solve produced a non-finite result.",
        )
        observation_operator = deformation_observation_operator(
            reference_solver,
            observation_points,
        )
        observed_deformation = observation_operator * result.structural_w
        payload = (
            signature = signature,
            mesh_sha256 = mesh_sha256(mesh_path),
            time_values = result.time_values,
            deformation = Matrix{Float64}(observed_deformation),
        )
        _write_serialized_atomic(cache_path, payload)
        return (
            deformation = payload.deformation,
            time_values = collect(Float64, payload.time_values),
            source = :dense_solve,
            cache_file = cache_path,
        )
    finally
        close_aeroelastic_solver!(reference_solver; garbage_collect = true)
    end
end
