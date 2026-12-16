# Legacy compatibility (src/legacy.jl): has_legacy_force_layout, upgrade_legacy_force_layout!,
#   translate_legacy_sweep_path, and their hooks in parse_config and make_config_this_sim
#
# Contracts: a config in the old flat force layout parses, with a deprecation warning, to the same
# parameters as the equivalent per-pair config; a current config parses without warnings; mixed or
# incomplete old layouts are rejected; deprecated sweep paths change the same parameters as their
# replacements. Remove this file along with src/legacy.jl.

include(joinpath(@__DIR__, "..", "helpers", "setup.jl"))

# writes `params` as a config in the old flat force layout (needs every pair class to be
# attraction_repulsion with the same mu_rep, which is all the old layout could express)
function write_legacy_config(params::M.AllParams; edit_force=identity)
    d = JSON3.read(read(write_config(params), String), Dict{String, Any})
    force = d["force"]
    @assert all(force[pair]["type"] == "attraction_repulsion" for pair in M.LEGACY_FORCE_PAIRS)
    @assert allequal(force[pair]["mu_rep"] for pair in M.LEGACY_FORCE_PAIRS)
    force["mu_rep"] = force["OMP_OMP"]["mu_rep"]
    for pair in M.LEGACY_FORCE_PAIRS
        force["mu_attr_$pair"] = force[pair]["mu_attr"]
        delete!(force, pair)
    end
    edit_force(force)
    path = joinpath(mktempdir(), "config.json")
    write(path, JSON3.write(d))
    return path
end

# demo parameters with distinct attraction per pair class and a non-default shared repulsion, so
# a mix-up between pair classes would show
legacy_compatible_params() = params_with(force=(OMP_OMP=(mu_attr=0.011, mu_rep=0.07),
                                                OMP_LPS=(mu_attr=0.022, mu_rep=0.07),
                                                LPS_LPS=(mu_attr=0.033, mu_rep=0.07)))

@testset "legacy compatibility" begin

    @testset "old flat force layout parses to the equivalent per-pair config, with a warning" begin
        p = legacy_compatible_params()
        q = @test_logs (:warn, r"deprecated") M.parse_config(write_legacy_config(p))
        @test deep_equal(q, p)
        @test M.has_legacy_force_layout(JSON3.read(read(write_legacy_config(p), String), Dict{String, Any}))

        # a current config parses without warnings
        @test_logs M.parse_config(DEMO_CONFIG)
        @test !M.has_legacy_force_layout(JSON3.read(read(DEMO_CONFIG, String), Dict{String, Any}))
    end

    @testset "mixed or incomplete old layouts are rejected" begin
        p = legacy_compatible_params()
        mixed = write_legacy_config(p; edit_force=f -> (f["OMP_OMP"] = Dict("type" => "pure_repulsion", "mu_rep" => 0.1)))
        @test_throws ErrorException M.parse_config(mixed)
        for key in M.LEGACY_FORCE_KEYS
            incomplete = write_legacy_config(p; edit_force=f -> delete!(f, key))
            @test_throws ErrorException M.parse_config(incomplete)
        end
    end

    @testset "deprecated sweep paths change the same parameters as their replacements" begin
        @test (@test_logs (:warn, r"deprecated") M.translate_legacy_sweep_path("force/mu_attr_OMP_LPS")) == ["force/OMP_LPS/mu_attr"]
        @test (@test_logs (:warn, r"deprecated") M.translate_legacy_sweep_path("force/mu_rep")) ==
              ["force/OMP_OMP/mu_rep", "force/OMP_LPS/mu_rep", "force/LPS_LPS/mu_rep"]
        for path in ("force/LPS_LPS/mu_attr", "force/rho", "system/seed", "force/mu_attr_nonsense")
            @test (@test_logs M.translate_legacy_sweep_path(path)) == [path]
        end

        p = params_with()
        changes = Dict{String, Any}("force/mu_attr_LPS_LPS" => 0.3, "force/mu_rep" => 0.07, "system/seed" => 5)
        q = @test_logs (:warn, r"deprecated") match_mode=:any M.make_config_this_sim(p, changes, "elsewhere")
        expected = params_with(p; force=(OMP_OMP=(mu_rep=0.07,), OMP_LPS=(mu_rep=0.07,), LPS_LPS=(mu_attr=0.3, mu_rep=0.07)),
                                  system=(seed=5, output_dir="elsewhere"))
        @test deep_equal(q, expected)
    end

    @testset "run_sim runs an old-layout config" begin
        p = params_with(quiet_params(); init=(num_OmpA=2, num_OmpCF=1, num_LptD=1, num_BamA=1, num_LPS=10, equilibration_time=0.0),
                        system=(t_max=0.002, vis_dt=0.001, seed=1))
        cfg = write_legacy_config(p)
        @test_logs (:warn, r"deprecated") match_mode=:any M.run_sim(cfg; suppress_prints=true)
        @test num_frames(p.system.output_dir) == 3
    end
end
