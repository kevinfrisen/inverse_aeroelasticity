# Case-2 paths, reference-cache identity, and sampling defaults.
const INVERSE_AEROELASTICITY_ROOT =
    normpath(joinpath(@__DIR__, "..", ".."))

const BO_SOURCE_DIRECTORY = normpath(joinpath(@__DIR__, "..", "bo"))

const REFERENCE_CACHE_VERSION = 6
const REFERENCE_SOLVER_ID = :unsteady_aeroelastic_spde_v1
const REFERENCE_ORDERING_CACHE_DIRECTORY = joinpath(
    INVERSE_AEROELASTICITY_ROOT,
    ".aeroelasticity_cache_v1_reference",
)
const DEFAULT_DISTANCE_SAMPLES = 10
