function normal_equation_pattern(
    jacobian_pattern::SparseMatrixCSC,
)
    numeric_pattern = Float64.(jacobian_pattern)
    pattern = sparse(transpose(numeric_pattern) * numeric_pattern)
    fill!(pattern.nzval, true)
    return SparseMatrixCSC{Bool, Int}(pattern)
end

"""Return the union of two CSC sparsity patterns without numeric arithmetic."""
function union_sparsity_pattern(
    first_matrix::SparseMatrixCSC,
    second_matrix::SparseMatrixCSC,
)
    size(first_matrix) == size(second_matrix) || throw(DimensionMismatch(
        "Cannot combine sparsity patterns with different dimensions.",
    ))

    n_rows, n_columns = size(first_matrix)
    column_pointers = Vector{Int}(undef, n_columns + 1)
    column_pointers[1] = 1

    for column in 1:n_columns
        first_range = nzrange(first_matrix, column)
        second_range = nzrange(second_matrix, column)
        first_index = first(first_range)
        second_index = first(second_range)
        first_end = last(first_range)
        second_end = last(second_range)
        count = 0

        while first_index <= first_end || second_index <= second_end
            first_row = first_index <= first_end ?
                first_matrix.rowval[first_index] : typemax(Int)
            second_row = second_index <= second_end ?
                second_matrix.rowval[second_index] : typemax(Int)
            count += 1
            first_row <= second_row && (first_index += 1)
            second_row <= first_row && (second_index += 1)
        end
        column_pointers[column + 1] = column_pointers[column] + count
    end

    row_indices = Vector{Int}(undef, column_pointers[end] - 1)
    output_index = 1
    for column in 1:n_columns
        first_range = nzrange(first_matrix, column)
        second_range = nzrange(second_matrix, column)
        first_index = first(first_range)
        second_index = first(second_range)
        first_end = last(first_range)
        second_end = last(second_range)

        while first_index <= first_end || second_index <= second_end
            first_row = first_index <= first_end ?
                first_matrix.rowval[first_index] : typemax(Int)
            second_row = second_index <= second_end ?
                second_matrix.rowval[second_index] : typemax(Int)
            row_indices[output_index] = min(first_row, second_row)
            output_index += 1
            first_row <= second_row && (first_index += 1)
            second_row <= first_row && (second_index += 1)
        end
    end

    return SparseMatrixCSC(
        n_rows,
        n_columns,
        column_pointers,
        row_indices,
        fill(true, length(row_indices)),
    )
end

"""Embed sparse values in a fixed superset pattern, retaining explicit zeros."""
function embed_sparse_values(
    pattern::SparseMatrixCSC,
    source::SparseMatrixCSC,
)
    size(pattern) == size(source) || throw(DimensionMismatch(
        "The sparse source and target pattern dimensions differ.",
    ))

    embedded = SparseMatrixCSC{eltype(source),Int}(pattern)
    fill!(embedded.nzval, zero(eltype(embedded)))
    pattern_rows = rowvals(embedded)
    source_rows = rowvals(source)

    for column in axes(source, 2)
        target_index = first(nzrange(embedded, column))
        target_end = last(nzrange(embedded, column))
        for source_index in nzrange(source, column)
            source_row = source_rows[source_index]
            while target_index <= target_end &&
                    pattern_rows[target_index] < source_row
                target_index += 1
            end
            target_index <= target_end &&
                pattern_rows[target_index] == source_row || error(
                    "The target pattern does not contain ($source_row, $column).",
                )
            embedded.nzval[target_index] = source.nzval[source_index]
        end
    end
    return embedded
end

function copy_sparse_values_to_pattern!(
    target::SparseMatrixCSC,
    source::SparseMatrixCSC,
)
    size(target) == size(source) || throw(DimensionMismatch(
        "The sparse source and target dimensions differ.",
    ))
    fill!(target.nzval, zero(eltype(target)))
    target_rows = rowvals(target)
    source_rows = rowvals(source)

    for column in axes(source, 2)
        target_index = first(nzrange(target, column))
        target_end = last(nzrange(target, column))
        for source_index in nzrange(source, column)
            source_row = source_rows[source_index]
            while target_index <= target_end &&
                    target_rows[target_index] < source_row
                target_index += 1
            end
            target_index <= target_end &&
                target_rows[target_index] == source_row || error(
                    "The target pattern does not contain ($source_row, $column).",
                )
            target.nzval[target_index] = source.nzval[source_index]
        end
    end
    return target
end


function patterned_diagonal_precision(
    pattern::SparseMatrixCSC,
    diagonal_values::AbstractVector,
)
    size(pattern, 1) == size(pattern, 2) ||
        throw(DimensionMismatch("The precision pattern must be square."))
    length(diagonal_values) == size(pattern, 1) || throw(
        DimensionMismatch(
            "Expected $(size(pattern, 1)) diagonal values, got " *
            "$(length(diagonal_values)).",
        ),
    )

    T = promote_type(eltype(diagonal_values), Float64)
    precision = SparseMatrixCSC{T, Int}(pattern)
    fill!(precision.nzval, zero(T))

    rows = rowvals(precision)
    for column in axes(precision, 2)
        diagonal_found = false
        for index in nzrange(precision, column)
            if rows[index] == column
                precision.nzval[index] =
                    convert(T, diagonal_values[column])
                diagonal_found = true
                break
            end
        end
        diagonal_found || error(
            "The normal-equation pattern has no diagonal at column $column.",
        )
    end
    return precision
end

function patterned_diagonal_precision(
    pattern::SparseMatrixCSC,
    diagonal_value::Real,
)
    return patterned_diagonal_precision(
        pattern,
        fill(diagonal_value, size(pattern, 1)),
    )
end
