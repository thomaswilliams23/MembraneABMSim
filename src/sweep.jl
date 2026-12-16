

"""
    build_sim_dict(sweep_config::SweepParams)

Helper function to build a dictionary of simulation parameter combinations for a given sweep configuration.
If `sweep_config.continue_from_sweep_config` is set, this sweep continues that earlier sweep: each simulation's
`init/checkpoint_file` is set to the final frame of the matching simulation in the earlier sweep.
"""
function build_sim_dict(sweep_config::SweepParams)

    #calculate number of parameter combinations
    param_array_size = vcat([length(sweep_param.values) for (_,sweep_param) in sweep_config.sweep_params], [sweep_config.num_reps])
    num_param_combs = prod(param_array_size)

    #check if continuing an earlier sweep and that the earlier sweep matches
    continuing_sweep_yn = false
    continued_sweep_config = nothing
    final_ix = nothing
    if !isnothing(sweep_config.continue_from_sweep_config)
        continued_sweep_config = parse_sweep_config(sweep_config.continue_from_sweep_config)

        #check compatibility
        @assert sweep_config.num_reps <= continued_sweep_config.num_reps "Not enough replicates in the sweep being continued"
        @assert length(sweep_config.sweep_params) == length(continued_sweep_config.sweep_params) "Sweep parameters do not match the sweep being continued"
        for (param_key, param_vals) in sweep_config.sweep_params
            @assert haskey(continued_sweep_config.sweep_params, param_key) "Sweep parameters do not match the sweep being continued"
            @assert length(param_vals.values) == length(continued_sweep_config.sweep_params[param_key].values) "Sweep parameter values do not match the sweep being continued"
            for (i, val) in enumerate(param_vals.values)
                if typeof(val)==Float64 || typeof(val)==Float32
                    @assert isapprox(val, continued_sweep_config.sweep_params[param_key].values[i]) "Sweep parameter values do not match the sweep being continued"
                else
                    @assert val == continued_sweep_config.sweep_params[param_key].values[i] "Sweep parameter values do not match the sweep being continued"
                end
            end
        end

        #get the final time index from the default config of the sweep being continued
        def_config = parse_config(continued_sweep_config.default_config)
        final_ix = round(Int, def_config.system.t_max / def_config.system.vis_dt)

        continuing_sweep_yn = true
    end

    #build the simulation dictionary
    cartesian_inds = CartesianIndices(tuple(param_array_size...))
    sim_dict = Dict{String, Dict{String, Any}}()
    for ix=1:num_param_combs

        #construct the sim path name for this sim
        cartesian = cartesian_inds[ix]
        sim_path_name = ""
        for (param_ix, param) in enumerate(sweep_config.sweep_params)
            param_vals = param.second
            #TODO: requires short_name to exist, which not be the case
            sim_path_name *= "$(param_vals.short_name)$(cartesian[param_ix])/"
        end
        sim_path_name *= "rep$(cartesian[length(param_array_size)])"
        
        #make a dictionary of parameter values for this sim
        param_vals_this_sim = Dict{String, Any}()
        for (param_ix, param) in enumerate(sweep_config.sweep_params)
            param_path = param.first
            param_vals = param.second
            param_vals_this_sim[param_path] = param_vals.values[cartesian[param_ix]]
        end

        #also set the random seed to a unique value for each simulation
        #TODO: this assumes the default config has a seed parameter set
        param_vals_this_sim["system/seed"] = ix

        #if continuing an earlier sweep, this sim starts from the final frame of its counterpart in that sweep
        if continuing_sweep_yn
            checkpoint_file_path = joinpath("out", continued_sweep_config.output_base_dir, sim_path_name, "raw_data/sys_data_$(final_ix).jld2")
            param_vals_this_sim["init/checkpoint_file"] = checkpoint_file_path
        end

        #read into the overall dictionary
        sim_dict[sim_path_name] = param_vals_this_sim
    end

    return sim_dict
end


"""
    make_config_this_sim(params::AllParams, sim_param_changes::Dict{String, Any}, output_dir::String)

Helper function to make a config for a specific simulation, given a base parameter set, a dictionary of parameter 
changes for this simulation, and an output directory.
"""
function make_config_this_sim(params::AllParams, sim_param_changes::Dict{String, Any}, output_dir::String)

    for (param_path, param_val) in sim_param_changes
        #(deprecated paths from the old flat force layout are translated, see src/legacy.jl)
        for path in translate_legacy_sweep_path(param_path)
            params = modify_params(params, path, param_val)
        end
    end

    @reset params.system.output_dir = output_dir

    return params
end


"""
    modify_params(params, param_path::String, param_val)

Helper function to modify a parameter in the params structure, given its path as a string (with '/' separators) and the new value.
"""
function modify_params(params, param_path::String, param_val)

    #change the parameter specified by param_path to param_val
    param_branches = split(param_path, "/")
    if length(param_branches)==1
        return change_field(params, String(param_branches[1]), param_val)
    else
        sub_params = getfield(params, Symbol(param_branches[1]))
        return change_field(params, String(param_branches[1]), 
                            modify_params(sub_params, joinpath(param_branches[2:end]), param_val))
    end
end





"""
    _print_sweep_progress!(num_completed::Threads.Atomic{Int}, num_sims::Int)

Counts one more simulation of a sweep as completed and prints how many have completed. The count
is atomic, so this is safe to call from `Threads.@threads` loops.
"""
function _print_sweep_progress!(num_completed::Threads.Atomic{Int}, num_sims::Int)
    n = Threads.atomic_add!(num_completed, 1) + 1
    print("Completed $n of $num_sims simulations\r")
end
