# Load the same module in Main on the coordinator and distributed workers.
if !isdefined(@__MODULE__, :ExpectedConvergence)
    include("src/ExpectedConvergence.jl")
end

if abspath(PROGRAM_FILE) == @__FILE__
    ExpectedConvergence.main()
end
