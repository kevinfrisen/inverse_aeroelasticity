"""
Namespace for case 1. The executable configuration and `main` live in
`inverse_struct_case_1.jl`; its methods are included from `src/case1`.
"""
module BayesianOptimizationCase1

include(
    joinpath(
        @__DIR__,
        "..",
        "..",
        "inverse_struct_case_1.jl",
    ),
)

end

"""
Namespace for case 2. The executable configuration and `main` live in
`inverse_struct_case_2.jl`; its active methods are included
from the `bo_*.jl` files under `src/case2`.
"""
module BayesianOptimizationCase2

include(
    joinpath(
        @__DIR__,
        "..",
        "..",
        "inverse_struct_case_2.jl",
    ),
)

end
