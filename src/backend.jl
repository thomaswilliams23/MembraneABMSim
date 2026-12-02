"""
    resolve_device(params::AllParams; suppress_prints::Bool=false)

Returns the device to run on ("cpu", "metal" or "cuda") from `params.system.device`, checking
that a requested GPU is available. A missing device defaults to "cpu".
"""
function resolve_device(params::AllParams; suppress_prints::Bool=false)
    if params.system.device == "metal"
        @assert Metal.functional() "Metal device specified but no Metal-compatible GPU found."
        if !suppress_prints
            println("Running on Metal GPU")
        end
        return "metal"
    elseif params.system.device == "cuda"
        @assert CUDA.has_cuda() "CUDA device specified but no CUDA-compatible GPU found."
        if !suppress_prints
            println("Running on CUDA GPU")
        end
        return "cuda"
    elseif params.system.device == "cpu"
        if !suppress_prints
            println("Running on CPU")
        end
        return "cpu"
    elseif !isnothing(params.system.device)
        error("Device type $(params.system.device) not recognised")
    end
    return "cpu"
end


"""
    copy_to_host!(state::SimState)

Copies device data back into the CPU structs and flat arrays (no-op on CPU). On a GPU, any
nascent LPS not yet on the device keeps its offset from its LptD (see
`keeping_new_nascent_LPS_on_LptD`).
"""
copy_to_host!(state::SimState{SimBackendCPU}) = nothing
copy_to_host!(state::SimState{<:SimBackendMetal}) = keeping_new_nascent_LPS_on_LptD(state) do
    copy_data_to_cpu_from_metal!(state.flat, state.agents, state.backend.all_data, state.backend.grid_size_dev)
end
copy_to_host!(state::SimState{<:SimBackendCUDA}) = keeping_new_nascent_LPS_on_LptD(state) do
    copy_data_to_cpu_from_CUDA!(state.flat, state.agents, state.backend.all_data, state.backend.grid_size_dev)
end

"""
    keeping_new_nascent_LPS_on_LptD(copy!::Function, state::SimState)

Runs `copy!` (a device-to-host copy) while keeping each nascent LPS that is not yet on the
device at the same offset from its LptD. Such an LPS was placed relative to the LptD's host
position, which on a GPU may be stale until the copy refreshes it.
"""
function keeping_new_nascent_LPS_on_LptD(copy!::Function, state::SimState)

    #nascent LPS added since the last copy to the device
    num_agents_dev = state.backend.grid_size_dev.num_agents
    new_nascent_LPS = filter(n -> n.index > num_agents_dev, state.agents.nascent.nascent_LPS)
    if isempty(new_nascent_LPS)
        return copy!()
    end

    #record offsets from their LptDs (relative to the stale host positions)
    dims = state.grid_size.dims
    find_LptD(n) = state.agents.OMP.LptD[findfirst(l -> l.index == n.inserting_agent_index, state.agents.OMP.LptD)]
    offsets = [shortest_vec(find_LptD(n).position, n.position, dims) for n in new_nascent_LPS]

    copy!()

    #re-place them relative to the refreshed LptD positions
    for (n, offset) in zip(new_nascent_LPS, offsets)
        n.position = mod.(find_LptD(n).position + offset, dims)
    end
end

"""
    copy_to_device!(state::SimState)

Copies the CPU flat data and grid onto the device (no-op on CPU).
"""
copy_to_device!(state::SimState{SimBackendCPU}) = nothing
copy_to_device!(state::SimState{<:SimBackendMetal}) =
    copy_data_to_metal!(state.backend.all_data, state.backend.grid_size_dev, state.flat, state.grid_size, state.grid)
copy_to_device!(state::SimState{<:SimBackendCUDA}) =
    copy_data_to_CUDA!(state.backend.all_data, state.backend.grid_size_dev, state.flat, state.grid_size, state.grid)

"""
    push_nascent_promotion!(state::SimState)

Sends updated nascent agent information to the device after a promotion (no-op on CPU).
"""
push_nascent_promotion!(state::SimState{SimBackendCPU}) = nothing
push_nascent_promotion!(state::SimState{<:SimBackendMetal}) =
    update_nascent_promotion_metal!(state.backend.all_data, state.flat, state.grid_size)
push_nascent_promotion!(state::SimState{<:SimBackendCUDA}) =
    update_nascent_promotion_CUDA!(state.backend.all_data, state.flat, state.grid_size)

"""
    push_tethering_and_nascent_growth!(state::SimState, newly_tethered_sorted_ixs::Vector{Int})

Mirrors this step's new tethers and nascent growth onto the device (no-op on CPU, where
`update_tethering_and_assembly!` and `update_nascent_agents!` already wrote to `state.flat`).
Skips the kernel launch when there are no new tethers and no nascent agents.
"""
push_tethering_and_nascent_growth!(state::SimState{SimBackendCPU}, newly_tethered_sorted_ixs::Vector{Int}) = nothing
function push_tethering_and_nascent_growth!(state::SimState{<:SimBackendMetal}, newly_tethered_sorted_ixs::Vector{Int})
    _nothing_to_push(state, newly_tethered_sorted_ixs) && return
    b = state.backend
    if !isempty(newly_tethered_sorted_ixs)
        update_newly_tethered_sorted_ixs_metal!(b.all_data, newly_tethered_sorted_ixs)
    end
    update_tethers_and_nascent_metal!(b.tether_and_nascent_kernel, b.all_data, b.grid_size_dev,
                                      b.effective_rad_incs, b.ideal_dist_incs, newly_tethered_sorted_ixs)
end
function push_tethering_and_nascent_growth!(state::SimState{<:SimBackendCUDA}, newly_tethered_sorted_ixs::Vector{Int})
    _nothing_to_push(state, newly_tethered_sorted_ixs) && return
    b = state.backend
    if !isempty(newly_tethered_sorted_ixs)
        update_newly_tethered_sorted_ixs_CUDA!(b.all_data, newly_tethered_sorted_ixs)
    end
    update_tethers_and_nascent_CUDA!(b.tether_and_nascent_kernel, b.all_data, b.grid_size_dev,
                                     b.effective_rad_incs, b.ideal_dist_incs, newly_tethered_sorted_ixs)
end

#no new tethers and no nascent agents to grow
_nothing_to_push(state::SimState, newly_tethered_sorted_ixs::Vector{Int}) =
    isempty(newly_tethered_sorted_ixs) &&
    isempty(state.agents.nascent.nascent_OMP) &&
    isempty(state.agents.nascent.nascent_LPS)


"""
    copy_data_to_cpu_yn(BamA_agents::Vector{BamAAgent}, params::AllParams, t::Float64)

Decides whether to copy data back from the GPU to the CPU this time step: true if the next
step writes visualisation output, or if a stalled BamA will attempt insertion on the next step.
"""
function copy_data_to_cpu_yn(BamA_agents::Vector{BamAAgent}, params::AllParams, t::Float64)

    dt = params.system.dt
    t_next = t + dt

    #visualisation output on the next step
    is_interval_step(t_next, params.system.vis_dt, dt) && return true

    #a stalled BamA will attempt insertion on the next step
    return is_interval_step(t_next, params.insertion.attempt_dt, dt) &&
           any(BamA -> BamA.insertion_state == "stalled", BamA_agents)
end


"""
    float32_scale_factor(scale_residual::Float64, scale_factor::Float64) :: Tuple{Float32, Float64}

Converts this step's domain scale factor to Float32 for a GPU kernel, carrying rounding error
between steps. Per-step growth factors are often within Float32 precision of 1 (they can even
round to exactly 1), so converting each one independently loses growth on the device. Instead,
`scale_residual` (the scaling owed from earlier steps, starting at 1.0) is folded in before
rounding, and whatever the rounding drops is returned as the new residual. The product of the
returned Float32 factors then tracks the product of the Float64 factors to within one Float32
rounding, however many steps are taken.

Returns `(scale_factor_f32, new_scale_residual)`.
"""
function float32_scale_factor(scale_residual::Float64, scale_factor::Float64)
    target_scale_factor = scale_residual * scale_factor
    scale_factor_f32 = Float32(target_scale_factor)
    return (scale_factor_f32, target_scale_factor / Float64(scale_factor_f32))
end
