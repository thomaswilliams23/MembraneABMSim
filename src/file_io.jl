


"""
    write_system_state(agents::AllAgents, dims::SVector{2, Float64}, t::Float64, rng::AbstractRNG, output_dir::String, time_ix::Int)

Writes the system state to file using the JLD2 format, under the keys `agents`, `dims`, `t` (the
simulation time) and `rng` (a snapshot of the RNG state, so the random stream can be continued).
"""
function write_system_state(agents::AllAgents, dims::SVector{2, Float64}, t::Float64, rng::AbstractRNG, output_dir::String, time_ix::Int)
    out_fname = joinpath("out", output_dir, "raw_data", "sys_data_$(time_ix).jld2")
    #copy, since a TaskLocalRNG holds no state itself; copying it gives a Xoshiro with the current state
    rng = copy(rng)
    @save out_fname agents dims t rng
end



"""
    parse_config(file_path::String)

Parses a configuration file and populates an `AllParams` struct.
"""
function parse_config(file_path::String) :: AllParams
    
    # confirm that the file_path is an existing JSON file
    if !isfile(file_path)
        error("Configuration file does not exist: $file_path")
    end
    if !endswith(file_path, ".json")
        error("Configuration file must be a JSON file: $file_path")
    end

    #now read the file in
    config_str = read(file_path, String)

    #warn about keys that are no longer used (JSON3 silently ignores unknown keys)
    #(warned once per session, as postprocessing re-reads the config copies of old runs many times)
    raw_config = JSON3.read(config_str, Dict{String, Any})
    init_config = get(raw_config, "init", nothing)
    if init_config isa AbstractDict && haskey(init_config, "checkpoint_time")
        @warn "init.checkpoint_time is no longer used and will be ignored: the time is read from the checkpoint file" maxlog=1
    end

    #convert the deprecated flat force layout, if used (see src/legacy.jl)
    if has_legacy_force_layout(raw_config)
        upgrade_legacy_force_layout!(raw_config, file_path)
        config_str = JSON3.write(raw_config)
    end

    config = JSON3.read(config_str, AllParams)

    return config
end


"""
    checkpoint_end_time_from_config(checkpoint_file::String) :: Union{Nothing, Float64}

For a checkpoint file in the standard output layout (`out/<dir>/raw_data/sys_data_N.jld2`), returns
`system.t_max` from the config copy of the run that wrote it (`out/<dir>/config.json`), or `nothing`
if there is no such config or it has no `system.t_max`. The config is read as raw JSON, so configs
from older versions of the code (which may not match the current `AllParams`) can still be read.
Used as the fallback time for checkpoints written before output frames saved the simulation time.
"""
function checkpoint_end_time_from_config(checkpoint_file::String) :: Union{Nothing, Float64}
    config_path = joinpath(dirname(dirname(abspath(checkpoint_file))), "config.json")
    if !isfile(config_path)
        return nothing
    end
    raw_config = JSON3.read(read(config_path, String))
    system_config = raw_config isa AbstractDict ? get(raw_config, :system, nothing) : nothing
    if !(system_config isa AbstractDict) || !(get(system_config, :t_max, nothing) isa Real)
        return nothing
    end
    return Float64(system_config[:t_max])
end


"""
    parse_sweep_config(file_path::String)

Parses a sweep configuration file and populates a `SweepParams` struct.
"""
function parse_sweep_config(file_path::String) :: SweepParams

    # confirm that the file_path is an existing JSON file
    if !isfile(file_path)
        error("Configuration file does not exist: $file_path")
    end
    if !endswith(file_path, ".json")
        error("Configuration file must be a JSON file: $file_path")
    end

    #now read the file in
    config_str = read(file_path, String)

    #reject the old name of continue_from_sweep_config (JSON3 silently ignores unknown keys, so the
    #sweep would otherwise quietly start afresh instead of continuing)
    raw_config = JSON3.read(config_str)
    if raw_config isa AbstractDict && haskey(raw_config, :checkpoint_sweep_config)
        error("Sweep config key `checkpoint_sweep_config` has been renamed to `continue_from_sweep_config`: $file_path")
    end

    sweep_config = JSON3.read(config_str, SweepParams)

    return sweep_config
end


"""
    function copy_config_to_output_dir(file_path::String, output_dir::String)

Adds a copy of the specified config JSON to the output dir for post-processing.
"""
function copy_config_to_output_dir(file_path::String, output_dir::String)
    out_path = joinpath("out", output_dir)
    if !isdir(out_path)
        mkpath(out_path)
    end
    config_file_copy=joinpath(out_path, "config.json")
    if file_path == config_file_copy
        return
    end
    cp(file_path, config_file_copy, force=true)
end


"""
    config_value_pattern(key::String) :: Regex

Matches a `"key": <value>` entry in JSON text, where the value is a number or a string, and
captures the `"key": ` part.
"""
function config_value_pattern(key::String) :: Regex
    if !occursin(r"^\w+$", key)
        error("Config keys edited as text must be plain words, got \"$key\".")
    end
    return Regex("(\"$key\"\\s*:\\s*)(?:-?\\d+(?:\\.\\d*)?(?:[eE][+-]?\\d+)?|\"(?:[^\"\\\\]|\\\\.)*\")")
end


"""
    check_config_value_in_file(path::String, key::String)

Errors unless the JSON file at `path` has exactly one `"key"` entry with a number or string
value, i.e. unless `set_config_value_in_file!` can edit it.
"""
function check_config_value_in_file(path::String, key::String)
    num_matches = count(_ -> true, eachmatch(config_value_pattern(key), read(path, String)))
    if num_matches != 1
        error("Expected exactly one \"$key\" entry with a number or string value in $path, found $num_matches.")
    end
    return
end


"""
    set_config_value_in_file!(path::String, key::String, value::Union{Real, AbstractString})

Sets the one `"key"` entry in the JSON file at `path` to `value` (e.g. `system.t_max` in a config,
or `default_config` in a sweep config), by editing just that value in the text, so the rest of the
file (formatting, key order, any other keys) is left as it was. Errors unless there is exactly one
such entry with a number or string value.
"""
function set_config_value_in_file!(path::String, key::String, value::Union{Real, AbstractString})
    check_config_value_in_file(path, key)
    pattern = config_value_pattern(key)
    value_json = JSON3.write(value)
    config_str = read(path, String)
    write(path, replace(config_str, pattern => entry -> match(pattern, entry).captures[1] * value_json))
    return
end


"""
    ask_yes_no(question::String; non_interactive_hint::String="") :: Bool

Prints `question` and reads answers from the command line until one is "y" or "n". Returns
whether it is "y". If the session isn't interactive (e.g. a script or batch job, where there may be
nobody to answer), errors instead of asking, adding `non_interactive_hint` (how to proceed without
an answer) to the error message.
"""
function ask_yes_no(question::String; non_interactive_hint::String="") :: Bool
    if !isinteractive()
        error("This needs an answer at the command line, but the session isn't interactive: \"$question\" $non_interactive_hint")
    end
    println(question)
    answer = readline()
    while !(answer in ["y", "n"])
        println("Please enter 'y' or 'n'")
        answer = readline()
    end
    return answer == "y"
end


"""
    set_up_output_directory(out_dir_path::String; clear_existing_output::Bool=false)

Sets up the specified output directory and optionally clears it if there is already data present.
"""
function set_up_output_directory(out_dir_path::String; clear_existing_output::Bool=false, suppress_prints::Bool=false)
    raw_data_dir = joinpath("out", out_dir_path, "raw_data")
    if isdir(raw_data_dir)
        if !isempty(readdir(raw_data_dir))
            if clear_existing_output
                if !suppress_prints
                    println("Clearing existing output directory: $raw_data_dir")
                end
                rm(raw_data_dir; force=true, recursive=true)
                mkpath(raw_data_dir)
                return
            else
                if ask_yes_no("CAUTION: there is already data in the output directory, $raw_data_dir. Do you want to delete this? (y/n)";
                              non_interactive_hint="Pass clear_existing_output=true, or clear or change the output directory.")
                    println("Wiping output directory...")
                    rm(raw_data_dir; force=true, recursive=true)
                    mkpath(raw_data_dir)
                else
                    error("Clear or change the output directory before running the simulation.")
                end
            end
        end
    else
        mkpath(raw_data_dir)
        if !suppress_prints
            println("Created output directory: $raw_data_dir")
        end
    end
end