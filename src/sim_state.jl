"""
    apply_growth_and_nonforce!(state::SimState, params::AllParams, t::Float64, newly_tethered_agent_ixs::Vector{Int})

Rescales the domain for the area added by insertions (if growth is allowed). On a GPU this also
applies the other non-force position updates (tethering, nascent sizes), so it runs every step.
"""
function apply_growth_and_nonforce!(state::SimState{SimBackendCPU}, params::AllParams, t::Float64, newly_tethered_agent_ixs::Vector{Int})
    if state.allow_membrane_growth
        rescale_domain!(state.agents, state.flat, state.grid_size, params, state.nascent_added_area_lookup, t)
    end
end
function apply_growth_and_nonforce!(state::SimState{<:SimBackendMetal}, params::AllParams, t::Float64, newly_tethered_agent_ixs::Vector{Int})
    b = state.backend
    compute_non_force_position_changes_metal!(
        b.non_force_position_kernel,
        state.agents,
        b.all_data,
        state.grid_size,
        b.grid_size_dev,
        b.effective_rad_incs,
        b.ideal_dist_incs,
        state.nascent_added_area_lookup,
        newly_tethered_agent_ixs,
        params,
        t,
        allow_membrane_growth=state.allow_membrane_growth
    )
end
function apply_growth_and_nonforce!(state::SimState{<:SimBackendCUDA}, params::AllParams, t::Float64, newly_tethered_agent_ixs::Vector{Int})
    b = state.backend
    compute_non_force_position_changes_CUDA!(
        b.non_force_position_kernel,
        state.agents,
        b.all_data,
        state.grid_size,
        b.grid_size_dev,
        b.effective_rad_incs,
        b.ideal_dist_incs,
        state.nascent_added_area_lookup,
        newly_tethered_agent_ixs,
        params,
        t,
        allow_membrane_growth=state.allow_membrane_growth
    )
end
