function joint_ordering_algorithm(ordering::Symbol)
    ordering === :default && return nothing
    ordering === :metis && return CliqueTrees.METIS(seed = 1)
    throw(ArgumentError(
        "The resolved joint ordering must be :default or :metis.",
    ))
end

function resolve_joint_ordering(ordering::Symbol, n_unknowns::Integer)
    ordering === :auto && return n_unknowns >= 50_000 ? :metis : :default
    ordering in (:default, :metis) && return ordering
    throw(ArgumentError(
        "joint_factorization_ordering must be :auto, :default or :metis.",
    ))
end

function sparse_pattern_digest(pattern::SparseMatrixCSC)
    context = SHA.SHA2_256_CTX()
    metadata = Int64[
        size(pattern, 1),
        size(pattern, 2),
        nnz(pattern),
        sizeof(eltype(pattern.colptr)),
        sizeof(eltype(pattern.rowval)),
    ]
    SHA.update!(context, reinterpret(UInt8, metadata))
    SHA.update!(context, reinterpret(UInt8, pattern.colptr))
    SHA.update!(context, reinterpret(UInt8, pattern.rowval))
    return bytes2hex(SHA.digest!(context))
end

function cached_joint_ordering_permutation(
    pattern::SparseMatrixCSC,
    algorithm,
    ordering::Symbol;
    cache_directory::Union{Nothing,AbstractString} = nothing,
)
    if cache_directory === nothing
        permutation = run_timed("joint $ordering ordering") do
            GaussianMarkovRandomFields.ordering_permutation(
                pattern,
                algorithm,
            )
        end
        return (
            permutation = permutation,
            cache_hit = false,
            pattern_digest = nothing,
            cache_file = nothing,
        )
    end

    pattern_digest = run_timed("joint sparsity-pattern digest") do
        sparse_pattern_digest(pattern)
    end
    cache_file = joinpath(
        cache_directory,
        "joint_ordering_$(ordering)_$(pattern_digest).bin",
    )

    if isfile(cache_file)
        try
            record = open(cache_file, "r") do io
                deserialize(io)
            end
            record.schema_version == 1 || error(
                "unsupported ordering-cache schema",
            )
            record.ordering == ordering || error(
                "ordering-cache algorithm mismatch",
            )
            record.pattern_digest == pattern_digest || error(
                "ordering-cache pattern mismatch",
            )
            permutation = Vector{Int}(record.permutation)
            length(permutation) == size(pattern, 1) || error(
                "ordering-cache dimension mismatch",
            )
            isperm(permutation) || error(
                "ordering-cache entry is not a permutation",
            )
            println("Joint ordering cache hit: ", cache_file)
            return (
                permutation = permutation,
                cache_hit = true,
                pattern_digest = pattern_digest,
                cache_file = cache_file,
            )
        catch caught_exception
            @warn "Ignoring invalid joint ordering cache" cache_file exception = (
                caught_exception,
                catch_backtrace(),
            )
        end
    end

    permutation = run_timed("joint $ordering ordering") do
        GaussianMarkovRandomFields.ordering_permutation(
            pattern,
            algorithm,
        )
    end
    temporary_file = cache_file * ".tmp.$(getpid())"
    try
        mkpath(cache_directory)
        open(temporary_file, "w") do io
            serialize(
                io,
                (
                    schema_version = 1,
                    ordering = ordering,
                    pattern_digest = pattern_digest,
                    permutation = Vector{Int}(permutation),
                ),
            )
        end
        mv(temporary_file, cache_file; force = true)
        println("Stored joint ordering cache: ", cache_file)
    catch caught_exception
        @warn "Could not persist joint ordering cache; continuing " *
              "without it" cache_file exception = (
            caught_exception,
            catch_backtrace(),
        )
    finally
        try
            isfile(temporary_file) && rm(temporary_file; force = true)
        catch cleanup_exception
            @warn "Could not remove temporary ordering-cache file" temporary_file exception = (
                cleanup_exception,
                catch_backtrace(),
            )
        end
    end

    return (
        permutation = permutation,
        cache_hit = false,
        pattern_digest = pattern_digest,
        cache_file = cache_file,
    )
end

"""
Create a CHOLMOD workspace with symbolic analysis only.

`GMRFWorkspace(Q)` immediately factorizes `Q`. In a nonlinear Gaussian
approximation that factor is discarded at the first Gauss-Newton update, when
`Q + J'J` replaces it. Deferring the numeric phase preserves the identical
symbolic factor and performs the first numeric factorization only for the
matrix that is actually solved.
"""
function init_symbolic_gmrf_workspace(
    precision::SparseMatrixCSC{T,Int};
    permutation::Union{Nothing,AbstractVector{<:Integer}} = nothing,
    postorder::Union{Nothing,Bool} = nothing,
) where {T<:Real}
    size(precision, 1) == size(precision, 2) || throw(
        DimensionMismatch("The workspace precision must be square."),
    )
    if permutation !== nothing
        length(permutation) == size(precision, 1) || throw(
            DimensionMismatch(
                "The factorization permutation has the wrong length.",
            ),
        )
        isperm(permutation) || throw(ArgumentError(
            "The factorization ordering is not a permutation.",
        ))
    end

    precision_buffer = copy(precision)
    cholmod_matrix = SparseArrays.CHOLMOD.Sparse(
        Symmetric(precision_buffer),
    )
    factor = if permutation === nothing && postorder === nothing
        SparseArrays.CHOLMOD.symbolic(cholmod_matrix)
    elseif permutation === nothing
        SparseArrays.CHOLMOD.symbolic(
            cholmod_matrix;
            postorder = postorder,
        )
    else
        resolved_postorder = something(postorder, false)
        SparseArrays.CHOLMOD.symbolic(
            cholmod_matrix;
            perm = permutation,
            postorder = resolved_postorder,
            userperm_only = !resolved_postorder,
        )
    end
    backend = CHOLMODBackend{T}(
        factor,
        cholmod_matrix,
        nothing,
        nothing,
        nothing,
    )
    n = size(precision, 1)
    return GMRFWorkspace{T,typeof(backend)}(
        precision_buffer,
        backend,
        zeros(T, n),
        zeros(T, n),
        false,
        false,
        false,
        zero(T),
        1,
        0,
    )
end

function init_joint_prior_workspace(
    prior_mean::AbstractVector,
    prior_precision::SparseMatrixCSC,
    hessian_pattern::SparseMatrixCSC;
    factorization_ordering::Symbol = :auto,
    ordering_cache_directory::Union{Nothing,AbstractString} =
        _default_joint_ordering_cache_directory(),
    cholmod_postorder::Union{Nothing,Bool} = nothing,
)
    n_unknowns = length(prior_mean)
    resolved_ordering = resolve_joint_ordering(
        factorization_ordering,
        n_unknowns,
    )
    ordering_algorithm = joint_ordering_algorithm(resolved_ordering)

    workspace_pattern = run_timed("joint posterior sparsity union") do
        union_sparsity_pattern(hessian_pattern, prior_precision)
    end
    workspace_precision_nnz = nnz(workspace_pattern)
    println(
        "Joint workspace precision pattern: ",
        size(workspace_pattern, 1),
        " x ",
        size(workspace_pattern, 2),
        ", nnz = ",
        workspace_precision_nnz,
    )
    workspace_prior_precision = run_timed(
        "joint prior embedding in posterior pattern",
    ) do
        embed_sparse_values(workspace_pattern, prior_precision)
    end

    ordering_result = if ordering_algorithm === nothing
        (
            permutation = nothing,
            cache_hit = false,
            pattern_digest = nothing,
            cache_file = nothing,
        )
    else
        cached_joint_ordering_permutation(
            workspace_pattern,
            ordering_algorithm,
            resolved_ordering;
            cache_directory = ordering_cache_directory,
        )
    end

    resolved_cholmod_postorder = cholmod_postorder === nothing ?
        ordering_result.permutation === nothing : cholmod_postorder
    workspace = run_timed(
        "joint symbolic CHOLMOD workspace setup " *
        "($resolved_ordering ordering, " *
        "postorder=$resolved_cholmod_postorder)",
    ) do
        init_symbolic_gmrf_workspace(
            workspace_prior_precision;
            permutation = ordering_result.permutation,
            postorder = cholmod_postorder,
        )
    end
    prior = WorkspaceGMRF(
        copy(prior_mean),
        workspace_prior_precision,
        workspace,
    )

    # workspace_pattern is intentionally not returned. Its values are only a
    # symbolic construction aid; letting this function barrier release it
    # lowers the live memory set before the first large numeric factorization.
    return (
        prior = prior,
        resolved_ordering = resolved_ordering,
        workspace_precision_nnz = workspace_precision_nnz,
        ordering_cache_hit = ordering_result.cache_hit,
        ordering_pattern_digest = ordering_result.pattern_digest,
        ordering_cache_file = ordering_result.cache_file,
        cholmod_postorder = resolved_cholmod_postorder,
    )
end
