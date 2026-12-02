"""
    compute_non_force_position_changes_CUDA!(non_force_position_kernel, all_data_CUDA::AllDataCUDA,
                                             grid_size::GridSize, grid_size_CUDA::GridSizeCUDA,
                                             effective_rad_incs_CUDA::SVector{7, Float32},
                                             ideal_dist_incs_CUDA::SVector{7, Float32},
                                             newly_tethered_sorted_ixs::Vector{Int},
                                             scale_factor::Float64)

Applies non-force-driven changes to agent positions using a CUDA GPU kernel. Specifically, this handles:
 - rescaling of positions due to domain size change, by `scale_factor` (from `domain_scale_factor`)
 - formation of new tethers
 - updating nascent-inserting ideal distances
 - updating effective radii of nascent agents

 We also update the grid dimensions.

The host has already applied the tethering and nascent updates to its own copies; this mirrors them onto
the device together with the rescaling, in one kernel launch. It therefore runs every step, even when the
domain is not growing. Called from `apply_non_force_updates!`.
"""
function compute_non_force_position_changes_CUDA!(
    non_force_position_kernel,
    all_data_CUDA::AllDataCUDA,
    grid_size::GridSize,
    grid_size_CUDA::GridSizeCUDA,
    effective_rad_incs_CUDA::SVector{7, Float32},
    ideal_dist_incs_CUDA::SVector{7, Float32},
    newly_tethered_sorted_ixs::Vector{Int},
    scale_factor::Float64
    )


    #make sure all previous GPU operations are complete
    KernelAbstractions.synchronize(CUDABackend())

    #update positions field on GPU
    copyto!(all_data_CUDA.positions, all_data_CUDA.next_positions[1:2*grid_size_CUDA.num_agents])

    #the kernel works in Float32, which can't represent small per-step growth factors exactly, so carry
    #the rounding error into later steps (see float32_scale_factor)
    scale_factor_CUDA, grid_size_CUDA.scale_residual = float32_scale_factor(grid_size_CUDA.scale_residual, scale_factor)


    #now, call the kernel on all agents (GPU)
    #this accounts for all position/state updates NOT due to forces, that is:
    # - rescaling of positions due to domain size change (not done on CPU, we pick this up after force resolution)
    # - formation of new tethers (already done on CPU)
    # - updating nascent-inserting ideal distances (already done on CPU)
    # - updating effective radii of nascent agents (already done on CPU)
    num_newly_tethered = length(newly_tethered_sorted_ixs)
    non_force_position_kernel(
        all_data_CUDA.positions,
        all_data_CUDA.next_positions,
        all_data_CUDA.effective_radii,
        all_data_CUDA.identifiers,
        all_data_CUDA.tether_points,
        all_data_CUDA.agg_dist_since_grid_sync,
        all_data_CUDA.substrate_inserting_ideal_dists,
        all_data_CUDA.newly_tethered_sorted_ixs,
        grid_size_CUDA.dims,
        effective_rad_incs_CUDA,
        ideal_dist_incs_CUDA,
        scale_factor_CUDA,
        num_newly_tethered;
        ndrange=grid_size_CUDA.num_agents
    )

    #change dims etc HERE (not before kernel call); the device dims follow the host dims directly
    grid_size.dims *= scale_factor
    grid_size_CUDA.dims = Float32.(grid_size.dims)

end




"""
    function _non_force_position_kernel!(
        positions::CuDeviceVector{Float32},
        next_positions::CuDeviceVector{Float32},
        effective_radii::CuDeviceVector{Float32},
        identifiers::CuDeviceVector{Int},
        tether_points::CuDeviceVector{Float32},
        agg_dist_since_grid_sync::CuDeviceVector{Float32},
        substrate_inserting_ideal_dists::CuDeviceVector{Float32},
        newly_tethered_sorted_ixs::CuDeviceVector{Int},
        dims::SVector{2, Float32},
        effective_rad_incs::SVector{7, Float32},
        ideal_dist_incs::SVector{7, Float32},
        scale_factor::Float32,
        num_newly_tethered::Int
    )

CUDA GPU kernel for computing non-force position changes.
"""
@kernel function _non_force_position_kernel_CUDA!(
    positions::CuDeviceVector{Float32},
    next_positions::CuDeviceVector{Float32},
    effective_radii::CuDeviceVector{Float32},
    identifiers::CuDeviceVector{Int},
    tether_points::CuDeviceVector{Float32},
    agg_dist_since_grid_sync::CuDeviceVector{Float32},
    substrate_inserting_ideal_dists::CuDeviceVector{Float32},
    newly_tethered_sorted_ixs::CuDeviceVector{Int},
    dims::SVector{2, Float32},
    effective_rad_incs::SVector{7, Float32},
    ideal_dist_incs::SVector{7, Float32},
    scale_factor::Float32,
    num_newly_tethered::Int
    )
    
    # Get sorted index
    sorted_ix = @index(Global)

    # parse this agent's identifier
    agent_data = parse_identifier_CUDA(identifiers[sorted_ix])
    is_tethered = agent_data[1]
    agent_type_num = agent_data[2]
    is_nascent = agent_data[3]
    nascent_ix = agent_data[5]

    # if this agent just became tethered, set its tether position
    if num_newly_tethered>0
        for i in 1:num_newly_tethered
            if newly_tethered_sorted_ixs[i]==sorted_ix
                # remember this agent is now tethered
                is_tethered = 1
                # and tell the force kernel (the sign of an identifier means tethered)
                if identifiers[sorted_ix] > 0
                    identifiers[sorted_ix] = -identifiers[sorted_ix]
                end
                # set tether position to current position
                tether_points[2*sorted_ix-1] = positions[2*sorted_ix-1]
                tether_points[2*sorted_ix] = positions[2*sorted_ix]
                break
            end
        end
    end

    # if this agent is nascent, update its effective radius and ideal distance
    if is_nascent==1
        effective_radii[sorted_ix] += effective_rad_incs[agent_type_num]
        substrate_inserting_ideal_dists[nascent_ix] += ideal_dist_incs[agent_type_num]
    end

    # compute new position and tether position due to domain rescaling
    added_area_err = 1.0f-20
    if abs(scale_factor - 1.0f0) > added_area_err
        if is_tethered==1
            agent_to_tether_vec = shortest_vec_CUDA(
                SVector{2, Float32}(positions[2*sorted_ix-1], positions[2*sorted_ix]),
                SVector{2, Float32}(tether_points[2*sorted_ix-1], tether_points[2*sorted_ix]),
                dims
            )
        end
        next_positions[2*sorted_ix-1] = scale_factor * positions[2*sorted_ix-1]
        next_positions[2*sorted_ix]   = scale_factor * positions[2*sorted_ix]
        if is_tethered==1
            new_tether_pos = SVector{2, Float32}(next_positions[2*sorted_ix-1], next_positions[2*sorted_ix]) + agent_to_tether_vec
            tether_points[2*sorted_ix-1] = new_tether_pos[1]
            tether_points[2*sorted_ix] = new_tether_pos[2]
        end
        # offsets from the (rescaled) grid cells scale too, so scale the neighbour-search margin with them
        agg_dist_since_grid_sync[sorted_ix] *= scale_factor
    end

end