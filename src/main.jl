

"""
    run_sim(config_pathname::String)

Main driver function. Given the path of a config JSON file, parses the config, then runs a 
simulation according to the settings given in the config.

The grid is rebuilt (and the membrane rechecked for holes) before every output frame is written,
so a run continued from any frame (`init.method = "from_checkpoint"`) reproduces exactly the frames
this run would have written had it run on.
"""
function run_sim(config_pathname::String; clear_existing_output::Bool=false, suppress_prints::Bool=false)

    #parse the config and check it
    params = parse_config(config_pathname)
    #check_params(params)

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


    #initial time - 0, or the time restored if we are restarting from a checkpoint. The simulation
    #time continues from this, but output frames are always numbered from 0 for this run.
    #Times are computed from the global step count (not t0 + steps*dt), so a run continued from a
    #checkpoint sees exactly the same times as the run that wrote it would have
    t0 = state.t
    step0 = round(Int, t0/params.system.dt)

    #write out initial state
    output_ix_interval = round(Int, params.system.vis_dt/params.system.dt)
    write_system_state(state.agents, state.grid_size.dims, t0, state.rng, params.system.output_dir, 0)


    #main loop
    num_steps = round(Int, params.system.t_max/params.system.dt)
    for step_ix in 1:num_steps

        t = (step0 + step_ix) * params.system.dt

        step!(state, params, t)

        #optionally write out data
        if mod(step_ix, output_ix_interval) == 0

            #rebuild the grid (and recheck for holes) before every output frame, so the run's state
            #after a frame is determined by the frame alone: a run continued from this frame (which
            #rebuilds the grid and checks for holes on loading) then matches this run exactly
            sync_grid!(state, params)

            output_ix = step_ix ÷ output_ix_interval
            write_system_state(state.agents, state.grid_size.dims, t, state.rng, params.system.output_dir, output_ix)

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
3. update tethering and assembly, then grow the nascent agents (and pass both to the device),
4. rescale the domain by the area added,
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

    #on a GPU, mirror the new tethers and nascent growth onto the device (no-op on the CPU)
    push_tethering_and_nascent_growth!(state, newly_tethered_sorted_ixs)

    #grow the domain by the area this step's insertions added (no growth while a hole is present)
    rescale_domain!(state, domain_scale_factor(state, params, t))

    #if it has been too long since last grid sync, rebuild grid and flat data structures
    if state.steps_since_grid_sync >= state.max_steps_between_grid_sync
        sync_grid!(state, params)
    else
        state.steps_since_grid_sync += 1
    end

    #resolve inter-agent forces and diffusion
    advance_positions!(state, params, t)

    state.t = t
    return state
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

    #parse sweep config (file_io.jl)
    sweep_config = parse_sweep_config(sweep_config_pathname)

    #build a list of simulations to do with parameter information for each
    sim_dict = build_sim_dict(sweep_config)

    #load in the default parameters
    def_params = parse_config(sweep_config.default_config)

    #iterate through changes to be made as specified in the sweep config (and also reps)
    all_sims = collect(sim_dict)

    #decide if we can parallelise based on device type
    if resolve_device(def_params; suppress_prints=true) != "cpu"
        println("Running sweep serially due to GPU device usage")
        run_serially_yn = true
    end

    #run all the simulations
    num_completed = Threads.Atomic{Int}(0)
    if run_serially_yn
        for sim_ix in eachindex(all_sims)
            _run_sim_in_sweep(sim_ix, all_sims, def_params)
            _print_sweep_progress!(num_completed, length(all_sims))
        end
    else
        Threads.@threads for sim_ix in eachindex(all_sims)
            _run_sim_in_sweep(sim_ix, all_sims, def_params)
            _print_sweep_progress!(num_completed, length(all_sims))
        end
    end

end
