# Common, package-local BO implementation. This file is included separately in
# both case namespaces, so neither case depends on the other one.
include("parameter_space.jl")
include("solver_adapter.jl")
include("kernel.jl")
include("regulations.jl")
include("acquisition.jl")
include("optimization.jl")
include("reference.jl")
