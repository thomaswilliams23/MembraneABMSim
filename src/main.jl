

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
    continue_sim(config_pathname::String, duration::Real; in_place_yn::Bool=false,
                 output_dir::Union{Nothing, String}=nothing, suppress_prints::Bool=false) :: String

Continues a simulation that has already been run from `config_pathname` for a further `duration`
(a whole number of output intervals `vis_dt`), starting from its final output frame. This runs a
temporary copy of the config with `init.method = "from_checkpoint"`, so the simulation time and
random stream carry on from where the original run stopped. Returns the output directory that
holds the continuation.

- `in_place_yn = false`: the continuation is written to `output_dir` (default
  `"<original output_dir>_continued"`), with frames numbered from 0 (frame 0 is the original final
  frame) and a copy of the temporary config. The original config and output are left untouched.
  `output_dir` must not already hold output, so a second continuation of the same run errors
  unless it is given a different `output_dir` (or the earlier continuation is removed).
- `in_place_yn = true`: the continuation is run into a scratch directory, then its frames are moved
  into the original output directory, numbered on from the original final frame, so the result
  looks like a single longer run. `t_max` is then increased by `duration` in both `config_pathname`
  and the config copy in the output directory, so the config describes the whole run (and can
  itself be continued again).

Only the CPU backend is supported, as the GPU backend can't initialise from a checkpoint.
"""
function continue_sim(config_pathname::String, duration::Real; in_place_yn::Bool=false,
                      output_dir::Union{Nothing, String}=nothing, suppress_prints::Bool=false) :: String

    #parse the original config and check that it can be continued
    (; params, num_new_frames, final_ix, final_frame, orig_raw_data_dir, run_output_dir) =
        _check_continuable(config_pathname, duration; in_place_yn=in_place_yn, output_dir=output_dir)
    orig_output_dir = params.system.output_dir

    #make a temporary config that continues the run from its final frame
    changes = Dict{String, Any}("init/method" => "from_checkpoint",
                                "init/checkpoint_file" => final_frame,
                                "system/t_max" => Float64(duration))
    continuation_params = make_config_this_sim(params, changes, run_output_dir)
    continuation_config = joinpath(mktempdir(), "config.json")
    open(continuation_config, "w") do f
        JSON3.pretty(f, JSON3.write(continuation_params))
    end

    #run it (for an in-place continuation, any existing output is treated as scratch and wiped)
    if in_place_yn
        rm(joinpath("out", run_output_dir); force=true, recursive=true)
    end
    run_sim(continuation_config; suppress_prints=suppress_prints)

    if !in_place_yn
        return run_output_dir
    end

    #move the new frames into the original output, numbered on from its final frame (the
    #continuation's frame 0 is a copy of that final frame, so it is dropped)
    scratch_raw_data_dir = joinpath("out", run_output_dir, "raw_data")
    for k in 1:num_new_frames
        mv(joinpath(scratch_raw_data_dir, "sys_data_$(k).jld2"),
           joinpath(orig_raw_data_dir, "sys_data_$(final_ix + k).jld2"))
    end
    rm(joinpath("out", run_output_dir); recursive=true)

    #extend t_max in the config and in its copy in the output directory (once, if they are the same file)
    new_t_max = params.system.t_max + duration
    config_copy = joinpath("out", orig_output_dir, "config.json")
    for path in unique(realpath.(filter(isfile, [config_pathname, config_copy])))
        set_config_value_in_file!(path, "t_max", new_t_max)
    end

    if !suppress_prints
        println("Continued $orig_output_dir to t_max = $new_t_max.")
    end
    return orig_output_dir
end



"""
    _check_continuable(config_pathname::String, duration::Real; in_place_yn::Bool,
                       output_dir::Union{Nothing, String})

Checks that the run from `config_pathname` can be continued by `continue_sim` for `duration`
(see there), without changing anything, and errors if not. Returns a named tuple with the parsed
`params`, `num_new_frames`, the final frame's index `final_ix` and path `final_frame`, the run's
`orig_raw_data_dir`, and `run_output_dir`, the output directory the continuation is run into.
"""
function _check_continuable(config_pathname::String, duration::Real; in_place_yn::Bool,
                            output_dir::Union{Nothing, String})

    params = parse_config(config_pathname)
    if resolve_device(params; suppress_prints=true) != "cpu"
        error("continue_sim only supports the CPU backend: the GPU backend can't initialise from a checkpoint.")
    end
    if in_place_yn && !isnothing(output_dir)
        error("output_dir can't be given for an in-place continuation.")
    end
    vis_dt = params.system.vis_dt
    duration_error = "The continuation duration must be a positive whole number of output intervals (vis_dt = $vis_dt), got $duration."
    if !(isfinite(duration) && duration > 0)
        error(duration_error)
    end
    num_new_frames = round(Int, duration / vis_dt)
    if num_new_frames < 1 || !isapprox(duration / vis_dt, num_new_frames; atol=1e-8)
        error(duration_error)
    end

    #find the final frame of the original run
    orig_output_dir = params.system.output_dir
    orig_raw_data_dir = joinpath("out", orig_output_dir, "raw_data")
    final_ix = round(Int, params.system.t_max / vis_dt)
    final_frame = joinpath(orig_raw_data_dir, "sys_data_$(final_ix).jld2")
    if !isfile(final_frame)
        error("Can't find the final frame of the run to continue, $final_frame. Has the simulation finished, and does its config still match its output?")
    end
    if in_place_yn
        for ix in final_ix+1:final_ix+num_new_frames
            if isfile(joinpath(orig_raw_data_dir, "sys_data_$(ix).jld2"))
                error("Output frames beyond t_max already exist in $orig_raw_data_dir, so the config doesn't match its output.")
            end
        end
    end

    #the output directory the continuation is run into
    run_output_dir = if in_place_yn
        rstrip(orig_output_dir, '/') * "_continuation_tmp"
    else
        something(output_dir, rstrip(orig_output_dir, '/') * "_continued")
    end
    if !in_place_yn
        run_raw_data_dir = joinpath("out", run_output_dir, "raw_data")
        if isdir(run_raw_data_dir) && !isempty(readdir(run_raw_data_dir))
            error("The continuation's output directory, $run_raw_data_dir, already holds output (a continuation of this run may already exist, or it is the original run's output). Remove it or pass a different output_dir.")
        end
    end

    return (; params, num_new_frames, final_ix, final_frame, orig_raw_data_dir, run_output_dir)
end



"""
    continue_sweep(sweep_config_pathname::String, duration::Real; in_place_yn::Bool=false,
                   output_dir::Union{Nothing, String}=nothing, preserve_default_config_yn::Bool=true,
                   confirm_default_config_bump::Bool=false, run_serially_yn::Bool=false,
                   suppress_prints::Bool=false) :: String

Continues every simulation of a sweep that has already been run from `sweep_config_pathname` for
a further `duration` (a whole number of output intervals `vis_dt`), by calling `continue_sim` on
each simulation's config copy in its output directory. Every simulation is checked before any is
run, so a sweep that can't be continued is left as it was. Simulations are run in parallel across
threads unless `run_serially_yn = true`. Returns the path of the sweep config that describes the
continued output (e.g. for `analyse_sweep`).

- `in_place_yn = false`: each simulation is continued into `<output_dir>/<sim path>` (default
  `output_dir`: `"<output_base_dir>_continued"`), with frames numbered from 0, as for
  `continue_sim`. Two new configs describing the continuation are written next to the originals:
  `<default config>_continuation.json` (the default config, with `init.method = "from_checkpoint"`
  and `t_max = duration`) and `<sweep config>_continuation.json` (the sweep config, with the new
  `output_base_dir`, that default config, and `continue_from_sweep_config` set to the original
  sweep config). If those names are taken, `_continuation2`, `_continuation3`, ... are used. The
  new sweep config's path is returned. The original configs and output are left untouched.
- `in_place_yn = true`: each simulation is extended in place (its config copy's `t_max` is
  increased by `duration`), and the sweep config's path is returned. The sweep's default config
  must then show the new `t_max` too (it gives the final frame to a sweep that continues this one
  through `continue_from_sweep_config`):
  - `preserve_default_config_yn = true`: the default config is left untouched. It is copied to
    `<default config>_continued.json` in the same folder, with `t_max` increased, and the sweep
    config's `default_config` is pointed at the copy. If the default config already ends in
    `_continued.json` (from an earlier `continue_sweep`), you are asked at the command line
    whether to increase `t_max` in it in place, unless `confirm_default_config_bump = true`.
  - `preserve_default_config_yn = false`: `t_max` is increased in the default config itself.

The sweep-level configs are only written once every simulation has been continued. Only the CPU
backend is supported.
"""
function continue_sweep(sweep_config_pathname::String, duration::Real; in_place_yn::Bool=false,
                        output_dir::Union{Nothing, String}=nothing, preserve_default_config_yn::Bool=true,
                        confirm_default_config_bump::Bool=false, run_serially_yn::Bool=false,
                        suppress_prints::Bool=false) :: String

    #parse the sweep config and find its simulations
    sweep_config = parse_sweep_config(sweep_config_pathname)
    sim_paths = sort(collect(keys(build_sim_dict(sweep_config))))
    num_sims = length(sim_paths)
    if in_place_yn && !isnothing(output_dir)
        error("output_dir can't be given for an in-place continuation.")
    end
    base_dir = sweep_config.output_base_dir
    new_base_dir = in_place_yn ? base_dir : something(output_dir, rstrip(base_dir, '/') * "_continued")

    #each simulation's config copy in its output directory, and (if not in place) where its continuation goes
    sim_configs = [joinpath("out", base_dir, sim_path, "config.json") for sim_path in sim_paths]
    sim_output_dirs = Union{Nothing, String}[in_place_yn ? nothing : joinpath(new_base_dir, sim_path)
                                             for sim_path in sim_paths]

    #check that every simulation can be continued before running any of them
    for (sim_config, sim_output_dir) in zip(sim_configs, sim_output_dirs)
        if !isfile(sim_config)
            error("Can't find the config copy of a simulation in the sweep, $sim_config. Has the sweep been run?")
        end
        _check_continuable(sim_config, duration; in_place_yn=in_place_yn, output_dir=sim_output_dir)
    end

    #work out which sweep-level configs will be written, and check that they can be
    default_config = sweep_config.default_config
    def_params = parse_config(default_config)
    if in_place_yn
        if !preserve_default_config_yn
            default_to_bump = default_config
        elseif endswith(default_config, "_continued.json")
            if !confirm_default_config_bump &&
               !ask_yes_no("The sweep's default config, $default_config, looks like it was made by an earlier continue_sweep. Do you want to increase its t_max by $duration? (y/n)";
                           non_interactive_hint="Pass confirm_default_config_bump=true to answer yes.")
                error("Not continuing the sweep. Pass preserve_default_config_yn=false to increase t_max in the default config, or point the sweep config at a different default config.")
            end
            default_to_bump = default_config
        else
            default_to_bump = splitext(default_config)[1] * "_continued.json"
            if ispath(default_to_bump)
                error("Can't copy the sweep's default config to $default_to_bump, as that file already exists (it may belong to another sweep). Remove it, or pass preserve_default_config_yn=false.")
            end
            check_config_value_in_file(sweep_config_pathname, "default_config")
        end
        check_config_value_in_file(default_config, "t_max")
    else
        (new_default_config, new_sweep_config) = _free_continuation_config_paths(default_config, sweep_config_pathname)
    end

    #continue every simulation
    num_completed = Threads.Atomic{Int}(0)
    function _continue_sim_in_sweep(sim_ix::Int)
        continue_sim(sim_configs[sim_ix], duration; in_place_yn=in_place_yn,
                     output_dir=sim_output_dirs[sim_ix], suppress_prints=true)
        if !suppress_prints
            _print_sweep_progress!(num_completed, num_sims)
        end
    end
    if run_serially_yn
        foreach(_continue_sim_in_sweep, 1:num_sims)
    else
        Threads.@threads for sim_ix in 1:num_sims
            _continue_sim_in_sweep(sim_ix)
        end
    end

    #in place: make the sweep's default config show the new t_max
    if in_place_yn
        new_t_max = def_params.system.t_max + duration
        if default_to_bump != default_config
            cp(default_config, default_to_bump)
            set_config_value_in_file!(sweep_config_pathname, "default_config", default_to_bump)
        end
        set_config_value_in_file!(default_to_bump, "t_max", new_t_max)
        if !suppress_prints
            println("\nContinued sweep $base_dir to t_max = $new_t_max.")
        end
        return sweep_config_pathname
    end

    #not in place: write a default config and a sweep config that describe the continuation
    continuation_default = make_config_this_sim(def_params,
        Dict{String, Any}("init/method" => "from_checkpoint", "system/t_max" => Float64(duration)),
        def_params.system.output_dir)
    open(new_default_config, "w") do f
        JSON3.pretty(f, JSON3.write(continuation_default))
    end
    continuation_sweep = SweepParams(sweep_config.sweep_params, sweep_config.num_reps, new_default_config,
                                     new_base_dir, sweep_config_pathname)
    open(new_sweep_config, "w") do f
        JSON3.pretty(f, JSON3.write(continuation_sweep))
    end
    if !suppress_prints
        println("\nContinued sweep $base_dir into $new_base_dir, described by $new_sweep_config.")
    end
    return new_sweep_config
end


"""
    _free_continuation_config_paths(default_config::String, sweep_config::String) :: Tuple{String, String}

Paths for the default config and sweep config describing a (not in place) sweep continuation:
the originals with a `_continuation` suffix, or `_continuation2`, `_continuation3`, ... if a
file with either name already exists.
"""
function _free_continuation_config_paths(default_config::String, sweep_config::String) :: Tuple{String, String}
    for k in Iterators.countfrom(1)
        suffix = k == 1 ? "_continuation" : "_continuation$k"
        paths = (splitext(default_config)[1] * suffix * ".json", splitext(sweep_config)[1] * suffix * ".json")
        if !any(ispath, paths)
            return paths
        end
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
