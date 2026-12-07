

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

