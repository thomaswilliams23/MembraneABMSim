# Legacy compatibility: reading configs written for older versions of the code.
#
# Everything here is temporary and can be removed once the current config layout is stable
# (along with test/fast/test_legacy.jl). Each piece is hooked into the rest of the code in one
# place, listed here, so removal means deleting this file and those calls:
#
#   - Old flat force layout (force.mu_rep, force.mu_attr_OMP_OMP / _OMP_LPS / _LPS_LPS), replaced
#     by one force law per pair class (force.OMP_OMP / OMP_LPS / LPS_LPS):
#       * `has_legacy_force_layout` / `upgrade_legacy_force_layout!`, called in `parse_config`
#         (src/file_io.jl)
#       * `translate_legacy_sweep_path`, called in `make_config_this_sim` (src/sweep.jl)


#pair classes, and the force keys of the old flat layout
const LEGACY_FORCE_PAIRS = ("OMP_OMP", "OMP_LPS", "LPS_LPS")
const LEGACY_FORCE_KEYS = ("mu_rep", "mu_attr_OMP_OMP", "mu_attr_OMP_LPS", "mu_attr_LPS_LPS")


"""
    has_legacy_force_layout(raw_config::AbstractDict) :: Bool

Whether a raw (parsed JSON, string keys) simulation config uses the old flat force layout, i.e.
its `force` section has any of `mu_rep`, `mu_attr_OMP_OMP`, `mu_attr_OMP_LPS`, `mu_attr_LPS_LPS`.
"""
function has_legacy_force_layout(raw_config::AbstractDict) :: Bool
    force_config = get(raw_config, "force", nothing)
    return force_config isa AbstractDict && any(haskey(force_config, key) for key in LEGACY_FORCE_KEYS)
end


"""
    upgrade_legacy_force_layout!(raw_config::AbstractDict, source::String)

Converts the `force` section of a raw simulation config from the old flat layout to per-pair force
laws, in place, and warns that the old layout is deprecated. The old layout had a single law, so
each pair class becomes `{"type": "attraction_repulsion", "mu_attr": mu_attr_<PAIR>, "mu_rep": mu_rep}`;
all other force keys are kept. `source` (e.g. the file path) is used in messages. Errors if the
section mixes the two layouts or is missing one of the old keys.
"""
function upgrade_legacy_force_layout!(raw_config::AbstractDict, source::String)

    force_config = raw_config["force"]

    #reject a mix of the two layouts, or an incomplete old layout
    mixed_keys = [pair for pair in LEGACY_FORCE_PAIRS if haskey(force_config, pair)]
    if !isempty(mixed_keys)
        error("Config $source mixes the old flat force layout (force.mu_rep, force.mu_attr_*) with per-pair force laws ($(join(mixed_keys, ", "))). Use only the per-pair layout.")
    end
    missing_keys = [key for key in LEGACY_FORCE_KEYS if !haskey(force_config, key)]
    if !isempty(missing_keys)
        error("Config $source uses the old flat force layout but is missing force.$(join(missing_keys, ", force.")).")
    end

    #build the per-pair force laws and remove the old keys
    for pair in LEGACY_FORCE_PAIRS
        force_config[pair] = Dict{String, Any}(
            "type" => "attraction_repulsion",
            "mu_attr" => force_config["mu_attr_$pair"],
            "mu_rep" => force_config["mu_rep"],
        )
    end
    for key in LEGACY_FORCE_KEYS
        delete!(force_config, key)
    end

    #(warned once per session, as postprocessing re-reads the config copies of old runs many times)
    @warn "Config $source uses the old flat force layout (force.mu_rep, force.mu_attr_*), which is deprecated. It has been converted to per-pair force laws (force.OMP_OMP / OMP_LPS / LPS_LPS, all attraction_repulsion); please update the config (see docs/docs.md)." maxlog=1

    return raw_config
end


"""
    translate_legacy_sweep_path(param_path::String) :: Vector{String}

The parameter path(s) that a sweep parameter path refers to in the current config layout, warning
if it is deprecated: `"force/mu_attr_<PAIR>"` becomes `["force/<PAIR>/mu_attr"]`, and `"force/mu_rep"`
(shared by all pair classes in the old layout) becomes the `mu_rep` path of every pair class. Any
other path is returned unchanged.
"""
function translate_legacy_sweep_path(param_path::String) :: Vector{String}
    if param_path == "force/mu_rep"
        new_paths = ["force/$pair/mu_rep" for pair in LEGACY_FORCE_PAIRS]
    elseif startswith(param_path, "force/mu_attr_") && param_path[length("force/mu_attr_")+1:end] in LEGACY_FORCE_PAIRS
        new_paths = ["force/$(param_path[length("force/mu_attr_")+1:end])/mu_attr"]
    else
        return [param_path]
    end
    @warn "Sweep parameter path \"$param_path\" is deprecated; using $(join(("\"$p\"" for p in new_paths), ", ")) instead." maxlog=1
    return new_paths
end
