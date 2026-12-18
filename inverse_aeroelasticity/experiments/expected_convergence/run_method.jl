include("run.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    ExpectedConvergence.method_main()
end
