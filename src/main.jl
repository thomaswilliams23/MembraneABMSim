

"""
    run_sim(config_pathname::String)

Main driver function. Given the path of a config JSON file, parses the config, then runs a 
simulation according to the settings given in the config.
"""
function run_sim(config_pathname::String; clear_existing_output::Bool=false, suppress_prints::Bool=false)

    #parse the config and check it
    params = parse_config(config_pathname)
    check_params(params)

    #if specified, set the random seed
    if !isnothing(params.system.seed)
        if !suppress_prints
            println("Running with random seed $(params.system.seed)")
        end
        Random.seed!(params.system.seed)
    end

    #initialise the system (device-specific) - uses the global RNG, so a seeded run is reproducible
    state = initialise_sim(params; rng=Random.default_rng(), clear_existing_output=clear_existing_output, suppress_prints=suppress_prints)

    #add a copy of the config to the output directory
    copy_config_to_output_dir(config_pathname, params.system.output_dir)


    #decide initial time - this might be offset if we are restarting from a checkpoint
    time_ix_offset = isnothing(params.init.checkpoint_time) ? 0 : round(Int, params.init.checkpoint_time/params.system.dt)

    #write out initial state
    output_ix_interval = round(Int, params.system.vis_dt/params.system.dt)
    init_output_ix = round(Int, time_ix_offset/output_ix_interval)
    write_system_state(state.agents, state.grid_size.dims, params.system.output_dir, init_output_ix)


    #main loop
    max_time_ix = round(Int, params.system.t_max/params.system.dt)
    for time_ix in (1:max_time_ix) .+ time_ix_offset

        t = time_ix * params.system.dt

        step!(state, params, t)

        #optionally write out data
        if mod(time_ix, output_ix_interval) == 0
            output_ix = round(Int, time_ix/output_ix_interval)
            write_system_state(state.agents, state.grid_size.dims, params.system.output_dir, output_ix)

            if !suppress_prints
                @printf "Running: t=%5.2f\r" t
            end
        end
    end

    if !suppress_prints
        println("\nSimulation complete.")
    end
    return
end



"""
    step!(state::SimState, params::AllParams, t::Float64)

Advances the simulation by one time step, ending at time `t`:
1. update the BAM and Lpt insertion subsystems,
2. rebuild the grid if agents were added, and pass nascent promotions to the device,
3. update tethering and assembly, then grow the nascent agents,
4. rescale the domain by the area added, and (on a GPU) pass the tethering and nascent growth to the device,
5. rebuild the grid if it has been too long since the last rebuild,
6. apply diffusion and resolve forces.
"""
function step!(state::SimState, params::AllParams, t::Float64)

    #update BAM subsystem
    update_BAM_subsystem!(state.agents, state.grid_size, state.grid, state.flat, params, t; rng=state.rng)

    #update Lpt subsystem
    update_Lpt_subsystem!(state.agents, state.grid_size, state.flat, params, t; rng=state.rng)

    #if we added new agents, need to update grid and flat data structure
    if state.grid_size.num_agents_changed
        sync_grid!(state, params)
    end

    #if any nascent agents have been promoted, need to update flat data structure and pass to gpu
    if state.grid_size.nascent_promoted
        update_flat_data_nascent_agents!(state.agents, state.flat)
        push_nascent_promotion!(state)
        state.grid_size.nascent_promoted = false
    end

    #check for any new tethering or assembly
    newly_tethered_sorted_ixs = update_tethering_and_assembly!(state.agents, state.flat, params; rng=state.rng)

    #update any nascent agents
    update_nascent_agents!(state.agents, state.flat, state.effective_rad_incs, state.ideal_dist_incs)

    #grow the domain by the area this step's insertions added (no growth while a hole is present)
    scale_factor = domain_scale_factor(state, params, t)

    #apply tethering, nascent growth and rescaling to the positions the force step reads
    #(on a GPU these reach the device together, in one kernel launch)
    apply_non_force_updates!(state, newly_tethered_sorted_ixs, scale_factor)

    #if it has been too long since last grid sync, rebuild grid and flat data structures
    if state.steps_since_grid_sync >= state.max_steps_between_grid_sync
        sync_grid!(state, params)
    else
        state.steps_since_grid_sync += 1
    end

    #resolve inter-agent forces and diffusion
    advance_positions!(state, params, t)

    return state
end


"""
    apply_non_force_updates!(state::SimState, newly_tethered_sorted_ixs::Vector{Int}, scale_factor::Float64)

Applies this step's non-force updates (new tethers, nascent growth and domain rescaling by
`scale_factor`, from `domain_scale_factor`) to the positions the force step will read.

On the CPU, `update_tethering_and_assembly!` and `update_nascent_agents!` have already written
to `state.flat`, so this only rescales (when `scale_factor != 1`). On a GPU, the device arrays
receive all three updates in one fused kernel launch, so this runs every step, even when the
domain isn't growing.
"""
function apply_non_force_updates!(state::SimState{SimBackendCPU}, newly_tethered_sorted_ixs::Vector{Int}, scale_factor::Float64)
    if scale_factor != 1.0
        apply_scale_factor!(state.agents, state.flat, state.grid_size, scale_factor)
    end
end
function apply_non_force_updates!(state::SimState{<:SimBackendMetal}, newly_tethered_sorted_ixs::Vector{Int}, scale_factor::Float64)
    b = state.backend
    if !isempty(newly_tethered_sorted_ixs)
        update_newly_tethered_sorted_ixs_metal!(b.all_data, newly_tethered_sorted_ixs)
    end
    compute_non_force_position_changes_metal!(
        b.non_force_position_kernel,
        b.all_data,
        state.grid_size,
        b.grid_size_dev,
        b.effective_rad_incs,
        b.ideal_dist_incs,
        newly_tethered_sorted_ixs,
        scale_factor
    )
end
function apply_non_force_updates!(state::SimState{<:SimBackendCUDA}, newly_tethered_sorted_ixs::Vector{Int}, scale_factor::Float64)
    b = state.backend
    if !isempty(newly_tethered_sorted_ixs)
        update_newly_tethered_sorted_ixs_CUDA!(b.all_data, newly_tethered_sorted_ixs)
    end
    compute_non_force_position_changes_CUDA!(
        b.non_force_position_kernel,
        b.all_data,
        state.grid_size,
        b.grid_size_dev,
        b.effective_rad_incs,
        b.ideal_dist_incs,
        newly_tethered_sorted_ixs,
        scale_factor
    )
end



"""
    run_sweep(sweep_config_pathname::String)

Wrapper around `run_sim` to run a parameter sweep as specified in a sweep config JSON file.
"""
function run_sweep(sweep_config_pathname::String; run_serially_yn::Bool=false)

    #helper for running one of the simulations in the sweep
    function _run_sim_in_sweep(sim_ix::Int, all_sims::Vector{Pair{String, Dict{String, Any}}}, def_params::AllParams)

        #get sim info
        (sim_path, sim_param_changes) = all_sims[sim_ix]
        
        #set up output directory for this sim
        out_path = joinpath(sweep_config.output_base_dir, sim_path)
        set_up_output_directory(out_path; suppress_prints=true)

        #make a config for each
        params_this_sim = make_config_this_sim(def_params, sim_param_changes, out_path)

        #save a copy of the config
        config_fname = joinpath("out", out_path, "config.json")
        open(config_fname, "w") do f
            JSON3.pretty(f, JSON3.write(params_this_sim))
        end

        #run the sim
        run_sim(config_fname; suppress_prints=true)
    end

    #helper for printing progress
    function _print_progress!(completed_sims::Vector{Int}, sim_ix::Int, num_sims::Int)
        completed_sims[sim_ix] = 1
        num_completed = sum(completed_sims)
        print("Completed $num_completed of $num_sims simulations\r")
    end


    #parse sweep config (file_io.jl)
    sweep_config = parse_sweep_config(sweep_config_pathname)

    #build a list of simulations to do with parameter information for each
    sim_dict = build_sim_dict(sweep_config)

    #load in the default parameters
    def_params = parse_config(sweep_config.default_config)

    #iterate through changes to be made as specified in the sweep config (and also reps)
    all_sims = collect(sim_dict)
    completed_sims = zeros(length(all_sims))

    #decide if we can parallelise based on device type
    if def_params.system.device == "cuda" || def_params.system.device == "metal"
        println("Running sweep serially due to GPU device usage")
        run_serially_yn = true
    end

    #run all the simulations
    completed_sims = zeros(Int, length(all_sims))
    if run_serially_yn
        for sim_ix in eachindex(all_sims)
            _run_sim_in_sweep(sim_ix, all_sims, def_params)
            _print_progress!(completed_sims, sim_ix, length(all_sims))
        end
    else
        Threads.@threads for sim_ix in eachindex(all_sims)
            _run_sim_in_sweep(sim_ix, all_sims, def_params)
            _print_progress!(completed_sims, sim_ix, length(all_sims))
        end
    end

end
