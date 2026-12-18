"""Content digest; paths themselves never identify a scientific input."""
file_digest(path::AbstractString) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

function fingerprint(value)
    buffer = IOBuffer()
    serialize(buffer, value)
    return bytes2hex(SHA.sha256(take!(buffer)))
end

function _atomic_write(writer, path::AbstractString)
    destination = abspath(path)
    mkpath(dirname(destination))
    temporary_path, io = mktemp(dirname(destination))
    try
        writer(io)
        close(io)
        # Both files live on the same filesystem. rename replaces a previous
        # manifest without exposing a partly written version to another job.
        Base.Filesystem.rename(temporary_path, destination)
    finally
        isopen(io) && close(io)
        isfile(temporary_path) && rm(temporary_path)
    end
    return destination
end

atomic_serialize(path::AbstractString, payload) =
    _atomic_write(io -> serialize(io, payload), path)

"""
Run `f()` while holding an atomic directory lock shared by independent jobs.
A killed owner leaves the lock behind deliberately: its owner.txt must be
checked before manual removal. Locks are never silently declared stale.
"""
function with_directory_lock(f, path::AbstractString; timeout::Real = Inf)
    lock_path = abspath(path)
    mkpath(dirname(lock_path))
    started = time_ns()
    waiting_reported = false
    while true
        try
            mkdir(lock_path)
            break
        catch
            isdir(lock_path) || rethrow()
            if !waiting_reported
                @info "Waiting for experiment lock; check owner.txt after a killed job" lock=lock_path
                waiting_reported = true
            end
            (time_ns() - started) / 1.0e9 < timeout || error(
                "Timed out waiting for $lock_path. Check owner.txt and whether " *
                "the owning job is still running before removing a stale lock.",
            )
            sleep(0.1)
        end
    end
    owner_path = joinpath(lock_path, "owner.txt")
    try
        open(owner_path, "w") do io
            println(io, "pid=", getpid())
            println(io, "host=", get(ENV, "HOSTNAME", get(ENV, "COMPUTERNAME", "unknown")))
            println(io, "created=", now())
        end
        return f()
    finally
        # Delete only the file and directory created by this invocation, never
        # recursively remove an arbitrary directory supplied by a caller.
        isfile(owner_path) && rm(owner_path)
        if isdir(lock_path) && isempty(readdir(lock_path))
            rm(lock_path)
        end
    end
end
