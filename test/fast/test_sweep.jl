# Parameter sweeps (src/sweep.jl, src/main.jl, src/continue.jl, src/file_io.jl): build_sim_dict,
# make_config_this_sim, parse_sweep_config, run_sweep, continue_sweep
#
# Contracts: a sweep runs every combination of the swept values for every replicate, each with
# its own seed and output directory, and each simulation's saved config carries its overrides. A
# sweep continuing an earlier one starts each simulation from the final frame of its counterpart.
# continue_sweep in place extends every simulation as continue_sim does, and leaves the sweep
# config describing the longer sweep (through a `_continued` copy of the default config, or by
# editing the default config itself); otherwise it continues every simulation into a new output
# directory and writes `_continuation` configs describing that, leaving the original sweep
# untouched. Every simulation is checked first, so a sweep that can't be continued is unchanged.

include(joinpath(@__DIR__, "..", "helpers", "setup.jl"))

# writes a sweep config over `sweep` (path => (short_name, values)) and returns its path
# (plus any `extra` top-level keys)
function write_sweep_config(sweep, num_reps, default_config, output_base_dir; extra=Dict{String, Any}())
    d = Dict{String, Any}("sweep_params" => Dict(k => Dict("short_name" => s, "values" => v) for (k, (s, v)) in sweep),
             "num_reps" => num_reps, "default_config" => default_config, "output_base_dir" => output_base_dir)
    merge!(d, extra)
    path = joinpath(mktempdir(), "sweep.json")
    write(path, JSON3.write(d))
    return path
end

# a tiny sweep (2 swept values x 2 replicates, frames 0:2), run; its default config and sweep
# config each sit in their own temporary directory, so copies made next to them are cleaned up
const TINY_SWEEP = Dict("force/LPS_LPS/mu_rep" => ("murep", [0.04, 0.06]))
function run_tiny_sweep()
    default = params_with(quiet_params();
        init=(method="random", num_OmpA=2, num_OmpCF=1, num_LptD=1, num_BamA=1, num_LPS=10, equilibration_time=0.0),
        system=(t_max=0.002, vis_dt=0.001, seed=1))
    default_path = write_config(default)
    base_dir = mktempdir()
    cfg_path = write_sweep_config(TINY_SWEEP, 2, default_path, base_dir)
    M.run_sweep(cfg_path; run_serially_yn=true)
    sim_paths = sort(collect(keys(M.build_sim_dict(M.parse_sweep_config(cfg_path)))))
    return cfg_path, default_path, base_dir, sim_paths, default
end

with_suffix(path, suffix) = splitext(path)[1] * suffix * ".json"

# everything continue_sweep might change about a run sweep: its configs, and each simulation's
# frames and config copy
sweep_snapshot(cfg, def, base, sims) = (read(cfg, String), read(def, String),
    [(frame_names(joinpath(base, s)), read(joinpath("out", base, s, "config.json"), String)) for s in sims])

# runs f with `answers` (lines) as the command-line input
function with_answers(f, answers::String)
    path = joinpath(mktempdir(), "answers.txt")
    write(path, answers)
    open(path) do io
        redirect_stdin(f, io)
    end
end

@testset "sweep" begin

    @testset "build_sim_dict: every combination, every replicate, unique seeds" begin
        sweep = Dict("force/LPS_LPS/mu_attr" => ("muLL", [0.1, 0.5]), "insertion/attempt_dt" => ("adt", [0.1, 0.2, 0.3]))
        cfg = M.parse_sweep_config(write_sweep_config(sweep, 2, DEMO_CONFIG, mktempdir()))
        sims = M.build_sim_dict(cfg)

        @test length(sims) == 2 * 3 * 2
        combos = [(c["force/LPS_LPS/mu_attr"], c["insertion/attempt_dt"]) for c in values(sims)]
        @test sort(unique(combos)) == sort([(a, b) for a in [0.1, 0.5] for b in [0.1, 0.2, 0.3]])
        @test all(count(==(c), combos) == 2 for c in unique(combos))      # one per replicate
        @test allunique(c["system/seed"] for c in values(sims))

        # each simulation's config applies its overrides and its own output directory
        base = M.parse_config(DEMO_CONFIG)
        for (path, changes) in sims
            q = M.make_config_this_sim(base, changes, joinpath("sweep_out", path))
            @test q.force.LPS_LPS.mu_attr == changes["force/LPS_LPS/mu_attr"]
            @test q.insertion.attempt_dt == changes["insertion/attempt_dt"]
            @test q.system.seed == changes["system/seed"]
            @test q.system.output_dir == joinpath("sweep_out", path)
        end
    end

    @testset "run_sweep runs and saves each simulation" begin
        default = params_with(quiet_params();
            init=(method="random", num_OmpA=2, num_OmpCF=1, num_LptD=1, num_BamA=1, num_LPS=10, equilibration_time=0.0),
            system=(t_max=0.002, vis_dt=0.001, seed=1))
        base_dir = mktempdir()
        sweep = Dict("force/LPS_LPS/mu_rep" => ("murep", [0.04, 0.06]))
        cfg_path = write_sweep_config(sweep, 2, write_config(default), base_dir)
        M.run_sweep(cfg_path; run_serially_yn=true)

        sims = M.build_sim_dict(M.parse_sweep_config(cfg_path))
        @test length(sims) == 4
        for (path, changes) in sims
            sim_out = joinpath(base_dir, path)
            @test num_frames(sim_out) == 3
            saved = M.parse_config(joinpath("out", sim_out, "config.json"))
            @test saved.force.LPS_LPS.mu_rep == changes["force/LPS_LPS/mu_rep"]
            @test saved.system.seed == changes["system/seed"]
        end
    end

    @testset "continuing an earlier sweep" begin
        sweep = Dict("force/LPS_LPS/mu_attr" => ("muLL", [0.1, 0.5]), "insertion/attempt_dt" => ("adt", [0.1, 0.2, 0.3]))
        earlier_default = write_config(params_with(quiet_params(); system=(t_max=2.0, vis_dt=0.5)))
        earlier_base = "earlier_sweep"
        earlier = write_sweep_config(sweep, 3, earlier_default, earlier_base)
        continue_from(sweep, num_reps) = write_sweep_config(sweep, num_reps, DEMO_CONFIG, mktempdir();
                                                            extra=Dict("continue_from_sweep_config" => earlier))

        # every simulation starts from the final frame of the same simulation in the earlier sweep
        sims = M.build_sim_dict(M.parse_sweep_config(continue_from(sweep, 2)))
        @test length(sims) == 2 * 3 * 2
        for (path, changes) in sims
            @test changes["init/checkpoint_file"] == joinpath("out", earlier_base, path, "raw_data/sys_data_4.jld2")
        end

        # the final frame is found even when t_max / vis_dt isn't exact in floating point (0.3 / 0.1)
        inexact_default = write_config(params_with(quiet_params(); system=(t_max=0.3, vis_dt=0.1)))
        inexact = write_sweep_config(sweep, 3, inexact_default, earlier_base)
        inexact_sims = M.build_sim_dict(M.parse_sweep_config(write_sweep_config(sweep, 2, DEMO_CONFIG, mktempdir();
                                                                                 extra=Dict("continue_from_sweep_config" => inexact))))
        for (path, changes) in inexact_sims
            @test changes["init/checkpoint_file"] == joinpath("out", earlier_base, path, "raw_data/sys_data_3.jld2")
        end

        # a sweep without continue_from_sweep_config sets no checkpoint files
        fresh = M.build_sim_dict(M.parse_sweep_config(write_sweep_config(sweep, 2, DEMO_CONFIG, mktempdir())))
        @test !any(haskey(c, "init/checkpoint_file") for c in values(fresh))

        # the continuing sweep must match the earlier one and need no more replicates than it has
        @test_throws AssertionError M.build_sim_dict(M.parse_sweep_config(continue_from(sweep, 4)))
        other_values = Dict("force/LPS_LPS/mu_attr" => ("muLL", [0.1, 0.6]), "insertion/attempt_dt" => ("adt", [0.1, 0.2, 0.3]))
        @test_throws AssertionError M.build_sim_dict(M.parse_sweep_config(continue_from(other_values, 2)))
        other_params = Dict("force/LPS_LPS/mu_attr" => ("muLL", [0.1, 0.5]))
        @test_throws AssertionError M.build_sim_dict(M.parse_sweep_config(continue_from(other_params, 2)))
    end

    @testset "continue_sweep" begin
        vis_dt = 0.001

        # a question that can't be answered (no interactive session) is an error, not an endless loop
        if !isinteractive()
            @test_throws ErrorException M.ask_yes_no("Continue? (y/n)")
        end

        @testset "in place, preserving the default config" begin
            cfg, def, base, sims, default = run_tiny_sweep()
            t_max = default.system.t_max
            def_text = read(def, String)
            before = Dict(s => [load_frame(joinpath(base, s), i) for i in 0:2] for s in sims)

            @test M.continue_sweep(cfg, 2 * vis_dt; in_place_yn=true, suppress_prints=true) == cfg

            # every simulation is extended as continue_sim would extend it
            for s in sims
                o = joinpath(base, s)
                @test frame_names(o) == expected_names(0:4)
                @test all(deep_equal(load_frame(o, i), before[s][i+1]) for i in 0:2)
                @test all(frame_time(o, i) ≈ i * vis_dt for i in 0:4)
                @test M.parse_config(joinpath("out", o, "config.json")).system.t_max ≈ t_max + 2 * vis_dt
                @test !isdir(joinpath("out", o * "_continuation_tmp"))
            end

            # the default config is untouched; the sweep config points at a copy with the new t_max
            @test read(def, String) == def_text
            continued_def = with_suffix(def, "_continued")
            @test M.parse_sweep_config(cfg).default_config == continued_def
            c = M.parse_config(continued_def)
            @test c.system.t_max ≈ t_max + 2 * vis_dt
            @test deep_equal(M.make_config_this_sim(c, Dict{String, Any}("system/t_max" => t_max), c.system.output_dir), default)

            # so a sweep continuing this one starts from the new final frames
            later = M.build_sim_dict(M.parse_sweep_config(write_sweep_config(TINY_SWEEP, 2, DEMO_CONFIG, mktempdir();
                                                                             extra=Dict("continue_from_sweep_config" => cfg))))
            @test all(ch["init/checkpoint_file"] == joinpath("out", base, s, "raw_data/sys_data_4.jld2") for (s, ch) in later)

            # continuing again asks before increasing t_max in the _continued copy: "n" changes nothing
            # (and outside an interactive session, such as Pkg.test, it errors without asking)
            snapshot = sweep_snapshot(cfg, continued_def, base, sims)
            with_answers("maybe\nn\n") do
                @test_throws ErrorException M.continue_sweep(cfg, vis_dt; in_place_yn=true, suppress_prints=true)
            end
            @test sweep_snapshot(cfg, continued_def, base, sims) == snapshot

            # confirm_default_config_bump answers yes: it is increased in place, making no further copies
            M.continue_sweep(cfg, vis_dt; in_place_yn=true, confirm_default_config_bump=true, suppress_prints=true)
            @test all(frame_names(joinpath(base, s)) == expected_names(0:5) for s in sims)
            @test M.parse_sweep_config(cfg).default_config == continued_def
            @test M.parse_config(continued_def).system.t_max ≈ t_max + 3 * vis_dt
            @test !isfile(with_suffix(continued_def, "_continued"))
            @test read(def, String) == def_text
        end

        @testset "in place, editing the default config" begin
            cfg, def, base, sims, default = run_tiny_sweep()
            cfg_text = read(cfg, String)

            M.continue_sweep(cfg, vis_dt; in_place_yn=true, preserve_default_config_yn=false, suppress_prints=true)

            @test all(frame_names(joinpath(base, s)) == expected_names(0:3) for s in sims)
            @test M.parse_config(def).system.t_max ≈ default.system.t_max + vis_dt
            @test read(cfg, String) == cfg_text
            @test !isfile(with_suffix(def, "_continued"))
        end

        @testset "not in place: a separate sweep starting from the final frames" begin
            cfg, def, base, sims, default = run_tiny_sweep()
            snapshot = sweep_snapshot(cfg, def, base, sims)
            final_frames = Dict(s => load_frame(joinpath(base, s), 2) for s in sims)
            new_base = base * "_continued"

            # the default output directory is a sibling of the mktempdir(), so remove it afterwards
            try
                new_cfg = M.continue_sweep(cfg, 2 * vis_dt; suppress_prints=true)

                # the returned sweep config, next to the original, describes the continuation
                @test new_cfg == with_suffix(cfg, "_continuation")
                nc = M.parse_sweep_config(new_cfg)
                @test nc.output_base_dir == new_base
                @test nc.continue_from_sweep_config == cfg
                @test nc.default_config == with_suffix(def, "_continuation")
                nd = M.parse_config(nc.default_config)
                @test nd.init.method == "from_checkpoint"
                @test nd.system.t_max ≈ 2 * vis_dt
                new_sims = M.build_sim_dict(nc)
                @test sort(collect(keys(new_sims))) == sims
                @test all(ch["init/checkpoint_file"] == joinpath("out", base, s, "raw_data/sys_data_2.jld2") for (s, ch) in new_sims)

                # each simulation carries on from its counterpart's final frame
                for s in sims
                    o = joinpath(new_base, s)
                    @test frame_names(o) == expected_names(0:2)
                    @test deep_equal(load_frame(o, 0), final_frames[s])
                    @test all(frame_time(o, k) ≈ (2 + k) * vis_dt for k in 0:2)
                end

                # the original sweep is untouched
                @test sweep_snapshot(cfg, def, base, sims) == snapshot

                # a second continuation into the same output is refused, writing nothing
                @test_throws ErrorException M.continue_sweep(cfg, vis_dt; suppress_prints=true)
                @test all(frame_names(joinpath(new_base, s)) == expected_names(0:2) for s in sims)
                @test !isfile(with_suffix(cfg, "_continuation2"))

                # into a different output directory, the new configs get the next free suffix
                explicit = mktempdir()
                first_pair = (read(new_cfg, String), read(nc.default_config, String))
                @test M.continue_sweep(cfg, vis_dt; output_dir=explicit, suppress_prints=true) == with_suffix(cfg, "_continuation2")
                @test M.parse_sweep_config(with_suffix(cfg, "_continuation2")).output_base_dir == explicit
                @test isfile(with_suffix(def, "_continuation2"))
                @test (read(new_cfg, String), read(nc.default_config, String)) == first_pair
                @test all(frame_names(joinpath(explicit, s)) == expected_names(0:1) for s in sims)
            finally
                rm(joinpath("out", new_base); recursive=true, force=true)
            end
        end

        @testset "errors are found before any simulation is continued" begin
            cfg, def, base, sims, default = run_tiny_sweep()
            snapshot = sweep_snapshot(cfg, def, base, sims)

            # not a positive whole number of output intervals
            for duration in (1.5 * vis_dt, 0.0, -vis_dt, NaN)
                @test_throws ErrorException M.continue_sweep(cfg, duration; in_place_yn=true, suppress_prints=true)
            end
            # output_dir in place, or continuing into the sweep's own output
            @test_throws ErrorException M.continue_sweep(cfg, vis_dt; in_place_yn=true, output_dir=mktempdir(), suppress_prints=true)
            @test_throws ErrorException M.continue_sweep(cfg, vis_dt; output_dir=base, suppress_prints=true)
            # the _continued copy of the default config already exists (e.g. from another sweep)
            write(with_suffix(def, "_continued"), read(def, String))
            @test_throws ErrorException M.continue_sweep(cfg, vis_dt; in_place_yn=true, suppress_prints=true)
            rm(with_suffix(def, "_continued"))
            @test sweep_snapshot(cfg, def, base, sims) == snapshot

            # one simulation is missing its final frame: no other simulation is continued either
            rm(joinpath("out", base, sims[end], "raw_data", "sys_data_2.jld2"))
            snapshot = sweep_snapshot(cfg, def, base, sims)
            @test_throws ErrorException M.continue_sweep(cfg, vis_dt; in_place_yn=true, suppress_prints=true)
            explicit = mktempdir()
            @test_throws ErrorException M.continue_sweep(cfg, vis_dt; output_dir=explicit, suppress_prints=true)
            @test sweep_snapshot(cfg, def, base, sims) == snapshot
            @test isempty(readdir(explicit))
            @test !isfile(with_suffix(def, "_continued")) && !isfile(with_suffix(cfg, "_continuation"))
        end
    end
end
