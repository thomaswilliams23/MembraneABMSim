# Whole simulations through the public entry point (src/main.jl, src/continue.jl, src/file_io.jl): run_sim,
# write_system_state, copy_config_to_output_dir, restarting from a checkpoint, and continue_sim
#
# Contracts: a run writes one loadable frame per output interval plus the initial state, and a
# copy of its config; every frame is a valid system; agents and area never decrease; a seeded
# run is reproducible; a restart from a checkpoint resumes from exactly the saved state, time
# and RNG state, and numbers its own frames from 0; a run continued from a frame is bit-for-bit
# the same as the run that wrote it carried on; a checkpoint without a saved time or RNG
# state still loads with a warning, falling back to the t_max of the run that wrote it (or 0
# without its config) and to the given RNG. continue_sim in place extends a finished run as if it
# had run for longer (frames numbered on, t_max updated in both configs), and otherwise writes a
# separate run starting from the final frame, leaving the original untouched and never writing
# over existing output.

include(joinpath(@__DIR__, "..", "helpers", "setup.jl"))

# a small, short, busy simulation (6 frames). Polypeptides bind at once, so each BamA's first
# insertion attempt (t = 0.01) is certain to start an insertion: the agent count must grow.
tiny_run_params(; sections...) = params_with(busy_params(insertion=(PP_bind_rate=1e9,));
    init=(method="random", num_OmpA=3, num_OmpCF=2, num_LptD=2, num_BamA=2, num_LPS=30, num_PP=3,
          equilibration_time=0.01, complexes_assembled=true),
    system=(t_max=0.05, vis_dt=0.01, seed=3),
    sections...)

t_checkpoint_saved(path) = JLD2.load(path, "t")

function run_tiny(params)
    M.run_sim(write_config(params); suppress_prints=true)
    return params.system.output_dir
end

@testset "integration" begin
    p = tiny_run_params()
    out = run_tiny(p)
    n_frames = round(Int, p.system.t_max / p.system.vis_dt) + 1

    @testset "writes every frame and a copy of the config" begin
        @test num_frames(out) == n_frames
        @test all(isfile(joinpath("out", out, "raw_data", "sys_data_$(i).jld2")) for i in 0:n_frames-1)
        @test deep_equal(M.parse_config(joinpath("out", out, "config.json")), p)
    end

    @testset "every frame is a valid system; agents and area never decrease" begin
        counts, areas = Int[], Float64[]
        for i in 0:n_frames-1
            frame = joinpath("out", out, "raw_data", "sys_data_$(i).jld2")
            state, ps = state_from_frame(p, frame)
            @test consistency_errors(state, ps) == String[]
            push!(counts, state.grid_size.num_agents)
            push!(areas, area(state))
        end
        @test issorted(counts) && issorted(areas)
        @test counts[end] > counts[1]                    # insertions started (certain, see tiny_run_params)
    end

    @testset "every frame records its simulation time" begin
        @test all(frame_time(out, i) ≈ i * p.system.vis_dt for i in 0:n_frames-1)
    end

    @testset "a seeded run is reproducible" begin
        out2 = run_tiny(params_with(p))                   # same params, new output directory
        @test all(deep_equal(load_frame(out, i), load_frame(out2, i)) for i in 0:n_frames-1)
    end

    @testset "restart from a checkpoint" begin
        last_ix = n_frames - 1
        t_checkpoint = last_ix * p.system.vis_dt
        checkpoint = joinpath("out", out, "raw_data", "sys_data_$(last_ix).jld2")
        p2 = params_with(p; init=(method="from_checkpoint", checkpoint_file=checkpoint),
                         system=(t_max=0.03,))
        out2 = run_tiny(p2)

        # resumes from exactly the saved state and time; its own frames are numbered from 0
        @test deep_equal(load_frame(out2, 0), load_frame(out, last_ix))
        @test frame_time(out2, 0) == t_checkpoint_saved(checkpoint)
        @test frame_time(out2, 0) ≈ t_checkpoint
        @test frame_time(out2, 3) ≈ t_checkpoint + 3 * p.system.vis_dt
        @test sort(readdir(joinpath("out", out2, "raw_data"))) == sort(["sys_data_$(i).jld2" for i in 0:3])
        state, ps = state_from_frame(p2, joinpath("out", out2, "raw_data", "sys_data_3.jld2"))
        @test consistency_errors(state, ps) == String[]
    end

    @testset "a continued run is identical to the same run done in one go" begin
        # diffusion on (so the random stream matters), a hole threshold at which growth is blocked
        # and unblocked many times during the run, and grid rebuilds every 7 steps (not lining
        # up with the 100-step output interval), so a continuation has every chance to drift
        q = params_with(p; force=(temperature=1e-3, diffusion_mode="LPS_only"),
                        system=(max_hole_radius=0.1, max_steps_between_grid_sync=7))
        n = round(Int, q.system.t_max / q.system.vis_dt)
        long_run = run_tiny(params_with(q; system=(t_max=2 * q.system.t_max,)))
        cfg = write_config(q)
        M.run_sim(cfg; suppress_prints=true)
        continued = M.continue_sim(cfg, q.system.t_max; output_dir=mktempdir(), suppress_prints=true)

        # every frame of the continuation is bit-for-bit the matching frame of the long run
        frame_data(output_dir, ix) = JLD2.load(joinpath("out", output_dir, "raw_data", "sys_data_$(ix).jld2"))
        for k in 0:n
            a, b = frame_data(continued, k), frame_data(long_run, n + k)
            @test deep_equal(a["agents"], b["agents"])
            @test a["dims"] == b["dims"]
            @test a["t"] == b["t"]
            @test a["rng"] == b["rng"]
        end
    end

    @testset "a checkpoint restores its time and RNG state, and falls back without them" begin
        frame = joinpath("out", out, "raw_data", "sys_data_2.jld2")
        saved = JLD2.load(frame)
        continues_saved_rng(rng) = rand(copy(rng), 5) == rand(copy(saved["rng"]), 5)

        # restored: the time, and an RNG that continues the saved stream (whatever RNG was passed in)
        state, ps = state_from_frame(p, frame; rng=Xoshiro(1))
        @test state.t == saved["t"]
        @test continues_saved_rng(state.rng)
        @test consistency_errors(state, ps) == String[]

        # older checkpoints without a saved time or RNG state: a warning for each missing key. The
        # time falls back to t_max of the run that wrote the checkpoint (from the config.json in its
        # output directory), or to 0 without one; the RNG passed in is left as it was. The
        # checkpoint is written into a fresh run directory, optionally with such a config.
        function checkpoint_without(keys...; run_t_max=nothing)
            run_dir = mktempdir()
            mkpath(joinpath(run_dir, "raw_data"))
            path = joinpath(run_dir, "raw_data", "sys_data_0.jld2")
            jldsave(path; (Symbol(k) => v for (k, v) in saved if !(k in keys))...)
            if !isnothing(run_t_max)
                write(joinpath(run_dir, "config.json"), JSON3.write(Dict("system" => Dict("t_max" => run_t_max))))
            end
            return path
        end

        rng = Xoshiro(1)
        rng_before = copy(rng)
        state, ps = @test_logs (:warn, r"RNG") state_from_frame(p, checkpoint_without("rng"); rng=rng)
        @test state.t == saved["t"]
        @test rand(state.rng, 5) == rand(rng_before, 5)
        @test consistency_errors(state, ps) == String[]

        state, _ = @test_logs (:warn, r"t_max = 0.7") state_from_frame(p, checkpoint_without("t"; run_t_max=0.7))
        @test state.t == 0.7
        @test continues_saved_rng(state.rng)

        state, _ = @test_logs (:warn, r"restart from 0") state_from_frame(p, checkpoint_without("t"))
        @test state.t == 0.0
        @test continues_saved_rng(state.rng)

        rng = Xoshiro(1)
        rng_before = copy(rng)
        state, _ = @test_logs (:warn, r"restart from 0") (:warn, r"RNG") state_from_frame(p, checkpoint_without("t", "rng"); rng=rng)
        @test state.t == 0.0
        @test rand(state.rng, 5) == rand(rng_before, 5)
    end

    @testset "continue_sim" begin
        vis_dt = p.system.vis_dt
        n_final = n_frames - 1

        # a fresh copy of the tiny run (its own output directory), with the config it was run from
        function fresh_run()
            q = params_with(p)
            cfg = write_config(q)
            M.run_sim(cfg; suppress_prints=true)
            return q, cfg, q.system.output_dir
        end

        @testset "in place: the run is extended as if it had been run for longer" begin
            q, cfg, qo = fresh_run()
            before = [load_frame(qo, i) for i in 0:n_final]

            @test M.continue_sim(cfg, 2 * vis_dt; in_place_yn=true, suppress_prints=true) == qo

            # frames number on from the original final frame, which (with all before it) is unchanged
            @test frame_names(qo) == expected_names(0:n_final+2)
            @test all(deep_equal(load_frame(qo, i), before[i+1]) for i in 0:n_final)
            @test all(frame_time(qo, i) ≈ i * vis_dt for i in 0:n_final+2)
            for i in n_final+1:n_final+2
                state, ps = state_from_frame(q, joinpath("out", qo, "raw_data", "sys_data_$(i).jld2"))
                @test consistency_errors(state, ps) == String[]
            end
            @test !isdir(joinpath("out", qo * "_continuation_tmp"))

            # both the config and its copy in the output directory now describe the whole run
            for path in (cfg, joinpath("out", qo, "config.json"))
                c = M.parse_config(path)
                @test c.system.t_max ≈ q.system.t_max + 2 * vis_dt
                @test deep_equal(M.make_config_this_sim(c, Dict{String, Any}("system/t_max" => q.system.t_max), qo), q)
            end

            # so it can be continued again
            M.continue_sim(cfg, vis_dt; in_place_yn=true, suppress_prints=true)
            @test frame_names(qo) == expected_names(0:n_final+3)
            @test frame_time(qo, n_final + 3) ≈ (n_final + 3) * vis_dt
            @test M.parse_config(cfg).system.t_max ≈ q.system.t_max + 3 * vis_dt
        end

        @testset "not in place: a separate run starting from the final frame" begin
            q, cfg, qo = fresh_run()
            cfg_text = read(cfg, String)
            before = [load_frame(qo, i) for i in 0:n_final]

            # the default output directory is a sibling of the mktempdir(), so remove it afterwards
            try
                out_c = M.continue_sim(cfg, 2 * vis_dt; suppress_prints=true)
                @test out_c == qo * "_continued"
                @test frame_names(out_c) == expected_names(0:2)
                @test deep_equal(load_frame(out_c, 0), load_frame(qo, n_final))
                @test all(frame_time(out_c, k) ≈ (n_final + k) * vis_dt for k in 0:2)

                # the original run and its config are untouched
                @test read(cfg, String) == cfg_text
                @test frame_names(qo) == expected_names(0:n_final)
                @test all(deep_equal(load_frame(qo, i), before[i+1]) for i in 0:n_final)

                # a second continuation into the same directory is refused, leaving the first intact
                @test_throws ErrorException M.continue_sim(cfg, vis_dt; suppress_prints=true)
                @test frame_names(out_c) == expected_names(0:2)

                # or into a given output directory (likewise only once)
                explicit = mktempdir()
                @test M.continue_sim(cfg, vis_dt; output_dir=explicit, suppress_prints=true) == explicit
                @test frame_names(explicit) == expected_names(0:1)
                @test_throws ErrorException M.continue_sim(cfg, vis_dt; output_dir=explicit, suppress_prints=true)
                @test frame_names(explicit) == expected_names(0:1)
            finally
                rm(joinpath("out", qo * "_continued"); recursive=true, force=true)
            end
        end

        @testset "errors" begin
            q, cfg, qo = fresh_run()
            # not a whole number of output intervals
            @test_throws ErrorException M.continue_sim(cfg, 1.5 * vis_dt; in_place_yn=true, suppress_prints=true)
            # not positive, not finite, or too short to add a frame
            for duration in (0.0, -vis_dt, 1e-9 * vis_dt, NaN, Inf)
                @test_throws ErrorException M.continue_sim(cfg, duration; in_place_yn=true, suppress_prints=true)
            end
            # not in place, into the original run's own output directory
            @test_throws ErrorException M.continue_sim(cfg, vis_dt; output_dir=qo, suppress_prints=true)
            @test frame_names(qo) == expected_names(0:n_final)
            # a config that no longer matches its output (its final frame doesn't exist)
            longer = write_config(M.make_config_this_sim(q, Dict{String, Any}("system/t_max" => q.system.t_max + vis_dt), qo))
            @test_throws ErrorException M.continue_sim(longer, vis_dt; in_place_yn=true, suppress_prints=true)
            @test frame_names(qo) == expected_names(0:n_final)
        end
    end
end
