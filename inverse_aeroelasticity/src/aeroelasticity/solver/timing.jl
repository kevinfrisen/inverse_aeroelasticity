#--------------------------------------------------------------------------
# Timing and solve-orchestration helpers
#--------------------------------------------------------------------------

function run_timed(f, label::AbstractString)
    measurement = @timed f()
    allocated_mib = measurement.bytes / 1024^2

    println(
        "Timing ",
        label,
        ": ",
        round(measurement.time; digits = 3),
        " s, allocations = ",
        round(allocated_mib; digits = 2),
        " MiB, GC = ",
        round(measurement.gctime; digits = 3),
        " s",
    )

    return measurement.value
end
