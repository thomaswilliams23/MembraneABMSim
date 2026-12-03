# Whole simulations through the public entry point (src/main.jl, src/file_io.jl): run_sim,
# write_system_state, copy_config_to_output_dir, and restarting from a checkpoint
#
# Contracts: a run writes one loadable frame per output interval plus the initial state, and a
# copy of its config; every frame is a valid system; agents and area never decrease; a seeded
# run is reproducible; a restart from a checkpoint resumes from exactly the saved state, time
# and RNG state, and numbers its own frames from 0; a checkpoint without a saved time or RNG
# state still loads with a warning, falling back to the t_max of the run that wrote it (or 0
# without its config) and to the given RNG.

include(joinpath(@__DIR__, "..", "helpers", "setup.jl"))

# a small, short, busy simulation (6 frames). Polypeptides bind at once, so each BamA's first
# insertion attempt (t = 0.01) is certain to start an insertion: the agent count must grow.
tiny_run_params(; sections...) = params_with(busy_params(insertion=(PP_bind_rate=1e9,));
    init=(method="random", num_OmpA=3, num_OmpCF=2, num_LptD=2, num_BamA=2, num_LPS=30, num_PP=3,
          equilibration_time=0.01, complexes_assembled=true),
    system=(t_max=0.05, vis_dt=0.01, seed=3),
    sections...)

t_checkpoint_saved(path) = JLD2.load(path, "t")
frame_time(output_dir, ix) = JLD2.load(joinpath("out", output_dir, "raw_data", "sys_data_$(ix).jld2"), "t")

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
end
