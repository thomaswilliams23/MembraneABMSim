# Configuration and output files (src/file_io.jl, src/initialise.jl, src/utils.jl, src/sweep.jl):
#   parse_config, check_params, change_field, modify_params, max_steps_between_grid_sync,
#   set_up_output_directory, write_system_state
#
# Contracts: configs round-trip through JSON; bad config files are rejected; optional keys can
# be left out; check_params rejects invalid force laws and warns when attraction can overpower
# the repulsion cap; parameter
# editing changes exactly the field asked for; saved states (agents, dims, time and RNG state) load back unchanged.

include(joinpath(@__DIR__, "..", "helpers", "setup.jl"))

@testset "io and config" begin

    @testset "parse_config: demo config, JSON round trip" begin
        p = M.parse_config(DEMO_CONFIG)
        @test p isa M.AllParams

        # optional keys may be left out, and parse as nothing
        d = JSON3.read(read(DEMO_CONFIG, String), Dict{String, Any})
        for (section, key) in (("system", "max_steps_between_grid_sync"), ("system", "max_hole_radius"), ("system", "device"))
            delete!(d[section], key)
        end
        no_optional = joinpath(mktempdir(), "config.json")
        write(no_optional, JSON3.write(d))
        q = M.parse_config(no_optional)
        @test isnothing(q.system.max_steps_between_grid_sync) && isnothing(q.system.max_hole_radius) && isnothing(q.system.device)
        p2 = params_with(force=(temperature=0.5,), system=(max_steps_between_grid_sync=7,))
        @test deep_equal(M.parse_config(write_config(p2)), p2)

        # a pure repulsion law may leave out mu_attr, which parses as nothing and round-trips
        d["force"]["OMP_OMP"] = Dict("type" => "pure_repulsion", "mu_rep" => 0.03)
        pure = joinpath(mktempdir(), "config.json")
        write(pure, JSON3.write(d))
        q = M.parse_config(pure)
        @test q.force.OMP_OMP.type == "pure_repulsion" && isnothing(q.force.OMP_OMP.mu_attr) && q.force.OMP_OMP.mu_rep == 0.03
        @test deep_equal(M.parse_config(write_config(q)), q)
    end

    @testset "parse_config rejects missing and non-JSON files" begin
        @test_throws ErrorException M.parse_config(joinpath(mktempdir(), "missing.json"))
        not_json = joinpath(mktempdir(), "config.txt")
        write(not_json, read(DEMO_CONFIG, String))
        @test_throws ErrorException M.parse_config(not_json)
    end

    @testset "max_steps_between_grid_sync: default and override" begin
        @test M.max_steps_between_grid_sync(params_with()) == M.DEFAULT_MAX_STEPS_BETWEEN_GRID_SYNC
        @test M.max_steps_between_grid_sync(params_with(system=(max_steps_between_grid_sync=3,))) == 3
    end

    @testset "check_params warns when attraction can overpower repulsion" begin
        weak = params_with(force=(OMP_OMP=(mu_attr=1e-4,), OMP_LPS=(mu_attr=1e-4,), LPS_LPS=(mu_attr=1e-4,)))
        @test_logs M.check_params(weak)                                   # weak attraction: no warnings
        for (pair, pattern) in ((:LPS_LPS, r"LPS-LPS"), (:OMP_LPS, r"OMP-LPS"), (:OMP_OMP, r"OMP-OMP"))
            strong = params_with(force=NamedTuple{(pair,)}(((mu_attr=1e3,),)))
            @test_logs (:warn, pattern) match_mode=:any M.check_params(strong)

            # no attraction warning for a pure repulsion law, only that its mu_attr is ignored
            pure = params_with(strong; force=NamedTuple{(pair,)}(((type="pure_repulsion",),)))
            @test_logs (:warn, r"ignored") M.check_params(pure)
            @test_logs M.check_params(params_with(pure; force=NamedTuple{(pair,)}(((mu_attr=nothing,),))))
        end
    end

    @testset "check_params rejects invalid force laws" begin
        @test_throws ErrorException M.check_params(params_with(force=(OMP_LPS=(type="not_a_law",),)))
        @test_throws ErrorException M.check_params(params_with(force=(LPS_LPS=(mu_attr=nothing,),)))
        @test_throws ErrorException M.check_params(params_with(force=(OMP_OMP=(type="pure_repulsion", mu_rep=nothing),)))
    end

    @testset "change_field / modify_params change exactly one field" begin
        p = params_with()
        q = M.change_field(p.force, "rho", 0.9)
        @test q.rho == 0.9
        @test all(deep_equal(getfield(q, f), getfield(p.force, f)) for f in fieldnames(M.ForceParams) if f != :rho)
        @test_throws ErrorException M.change_field(p.force, "not_a_field", 1.0)

        # a nested field, three levels down
        p2 = M.modify_params(p, "force/OMP_OMP/mu_rep", 0.456)
        @test p2.force.OMP_OMP.mu_rep == 0.456
        @test deep_equal(M.change_field(p2.force, "OMP_OMP", p.force.OMP_OMP), p.force)   # other pair classes untouched
        @test deep_equal(M.change_field(p2, "force", p.force), p)                         # nothing else changed
        @test M.modify_params(p, "force/OMP_OMP/type", "pure_repulsion").force.OMP_OMP.type == "pure_repulsion"
        @test M.modify_params(p, "system/seed", 99).system.seed == 99
    end

    @testset "set_up_output_directory" begin
        dir = mktempdir()
        M.set_up_output_directory(dir; suppress_prints=true)
        raw = joinpath("out", dir, "raw_data")
        @test isdir(raw) && isempty(readdir(raw))
        write(joinpath(raw, "old.jld2"), "x")
        M.set_up_output_directory(dir; clear_existing_output=true, suppress_prints=true)
        @test isdir(raw) && isempty(readdir(raw))
    end

    @testset "write_system_state round trip" begin
        state, ps = random_state(busy_params(); OmpA=3, LptD=1, BamA=2, LPS=20, L=1.0, num_PP=2)
        t = step_until!(s -> num_nascent(s) > 0, state, ps)       # include nascent agents
        dir = mktempdir()
        M.set_up_output_directory(dir; suppress_prints=true)
        M.write_system_state(state.agents, state.grid_size.dims, t, state.rng, dir, 4)
        agents, dims = load_frame(dir, 4)
        @test deep_equal(agents, state.agents)
        @test dims == state.grid_size.dims
        saved = JLD2.load(joinpath("out", dir, "raw_data", "sys_data_4.jld2"))
        @test saved["t"] == t
        @test rand(saved["rng"], 5) == rand(copy(state.rng), 5)   # the saved RNG continues the same stream
    end

    @testset "write_system_state snapshots the global RNG" begin
        # the non-spatial control passes the global RNG, so this has to use it: seed it for this
        # test only, and restore the state it had before afterwards
        global_rng_before = copy(Random.default_rng())
        try
            Random.seed!(11)
            state, ps = random_state(quiet_params(); OmpA=2, LPS=5, L=1.0)
            dir = mktempdir()
            M.set_up_output_directory(dir; suppress_prints=true)
            M.write_system_state(state.agents, state.grid_size.dims, 0.0, Random.default_rng(), dir, 0)
            expected = rand(copy(Random.default_rng()), 5)
            saved = JLD2.load(joinpath("out", dir, "raw_data", "sys_data_0.jld2"))
            @test rand(saved["rng"], 5) == expected
        finally
            copy!(Random.default_rng(), global_rng_before)
        end
    end
end
