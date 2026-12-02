"""
    update_tethers_and_nascent_CUDA!(tether_and_nascent_kernel, all_data_CUDA::AllDataCUDA,
                                      grid_size_CUDA::GridSizeCUDA,
                                      effective_rad_incs_CUDA::SVector{7, Float32},
                                      ideal_dist_incs_CUDA::SVector{7, Float32},
                                      newly_tethered_sorted_ixs::Vector{Int})

Mirrors onto the device the non-force updates the host has already made to its own copies this step:
 - formation of new tethers (tether point and tethered identifier), for the agents whose sorted indices
   were sent with `update_newly_tethered_sorted_ixs_CUDA!`
 - updating nascent-inserting ideal distances
 - updating effective radii of nascent agents
"""
function update_tethers_and_nascent_CUDA!(
    tether_and_nascent_kernel,
    all_data_CUDA::AllDataCUDA,
    grid_size_CUDA::GridSizeCUDA,
    effective_rad_incs_CUDA::SVector{7, Float32},
    ideal_dist_incs_CUDA::SVector{7, Float32},
    newly_tethered_sorted_ixs::Vector{Int}
    )

    tether_and_nascent_kernel(
        all_data_CUDA.next_positions,
        all_data_CUDA.effective_radii,
        all_data_CUDA.identifiers,
        all_data_CUDA.tether_points,
        all_data_CUDA.substrate_inserting_ideal_dists,
        all_data_CUDA.newly_tethered_sorted_ixs,
        effective_rad_incs_CUDA,
        ideal_dist_incs_CUDA,
        length(newly_tethered_sorted_ixs);
        ndrange=grid_size_CUDA.num_agents
    )
end


"""
    rescale_domain_CUDA!(rescale_kernel, all_data_CUDA::AllDataCUDA, grid_size::GridSize,
                          grid_size_CUDA::GridSizeCUDA, scale_factor::Float64)

Device counterpart of `apply_scale_factor!`: dilates all device positions by `scale_factor` (from
`domain_scale_factor`), preserving tether vectors, and scales the grid dimensions on host and device.
"""
function rescale_domain_CUDA!(
    rescale_kernel,
    all_data_CUDA::AllDataCUDA,
    grid_size::GridSize,
    grid_size_CUDA::GridSizeCUDA,
    scale_factor::Float64
    )

    #the kernel works in Float32, which can't represent small per-step growth factors exactly, so carry
    #the rounding error into later steps (see float32_scale_factor)
    scale_factor_CUDA, grid_size_CUDA.scale_residual = float32_scale_factor(grid_size_CUDA.scale_residual, scale_factor)

    #rescale the device positions (the kernel reads the device dims from before this step's rescale)
    if scale_factor_CUDA != 1.0f0
        rescale_kernel(
            all_data_CUDA.next_positions,
            all_data_CUDA.identifiers,
            all_data_CUDA.tether_points,
            all_data_CUDA.agg_dist_since_grid_sync,
            grid_size_CUDA.dims,
            scale_factor_CUDA;
            ndrange=grid_size_CUDA.num_agents
        )
    end

    #change dims HERE (not before kernel call); the device dims follow the host dims directly
    grid_size.dims *= scale_factor
    grid_size_CUDA.dims = Float32.(grid_size.dims)
end




"""
    _tether_and_nascent_kernel_CUDA!(
        next_positions::CuDeviceVector{Float32},
        effective_radii::CuDeviceVector{Float32},
        identifiers::CuDeviceVector{Int},
        tether_points::CuDeviceVector{Float32},
        substrate_inserting_ideal_dists::CuDeviceVector{Float32},
        newly_tethered_sorted_ixs::CuDeviceVector{Int},
        effective_rad_incs::SVector{7, Float32},
        ideal_dist_incs::SVector{7, Float32},
        num_newly_tethered::Int
    )

CUDA GPU kernel that sets up new tethers and grows nascent agents. Works on `next_positions`, which hold
the latest device positions.
"""
@kernel function _tether_and_nascent_kernel_CUDA!(
    next_positions::CuDeviceVector{Float32},
    effective_radii::CuDeviceVector{Float32},
    identifiers::CuDeviceVector{Int},
    tether_points::CuDeviceVector{Float32},
    substrate_inserting_ideal_dists::CuDeviceVector{Float32},
    newly_tethered_sorted_ixs::CuDeviceVector{Int},
    effective_rad_incs::SVector{7, Float32},
    ideal_dist_incs::SVector{7, Float32},
    num_newly_tethered::Int
    )

    # Get sorted index
    sorted_ix = @index(Global)

    # parse this agent's identifier
    agent_data = parse_identifier_CUDA(identifiers[sorted_ix])
    agent_type_num = agent_data[2]
    is_nascent = agent_data[3]
    nascent_ix = agent_data[5]

    # if this agent just became tethered, set its tether position
    if num_newly_tethered>0
        for i in 1:num_newly_tethered
            if newly_tethered_sorted_ixs[i]==sorted_ix
                # tell the force and rescale kernels (the sign of an identifier means tethered)
                if identifiers[sorted_ix] > 0
                    identifiers[sorted_ix] = -identifiers[sorted_ix]
                end
                # set tether position to current position
                tether_points[2*sorted_ix-1] = next_positions[2*sorted_ix-1]
                tether_points[2*sorted_ix] = next_positions[2*sorted_ix]
                break
            end
        end
    end

    # if this agent is nascent, update its effective radius and ideal distance
    if is_nascent==1
        effective_radii[sorted_ix] += effective_rad_incs[agent_type_num]
        substrate_inserting_ideal_dists[nascent_ix] += ideal_dist_incs[agent_type_num]
    end

end


"""
    _rescale_kernel_CUDA!(
        next_positions::CuDeviceVector{Float32},
        identifiers::CuDeviceVector{Int},
        tether_points::CuDeviceVector{Float32},
        agg_dist_since_grid_sync::CuDeviceVector{Float32},
        dims::SVector{2, Float32},
        scale_factor::Float32
    )

CUDA GPU kernel mirroring `apply_scale_factor!`: dilates each agent's position (in place in
`next_positions`, the latest device positions) about the origin, preserving the agent-to-tether vector
of tethered agents, and scales the neighbour-search margin. `dims` are the dimensions before rescaling.
"""
@kernel function _rescale_kernel_CUDA!(
    next_positions::CuDeviceVector{Float32},
    identifiers::CuDeviceVector{Int},
    tether_points::CuDeviceVector{Float32},
    agg_dist_since_grid_sync::CuDeviceVector{Float32},
    dims::SVector{2, Float32},
    scale_factor::Float32
    )

    # Get sorted index
    sorted_ix = @index(Global)

    # is this agent tethered?
    is_tethered = parse_identifier_CUDA(identifiers[sorted_ix])[1]

    # current position
    pos = SVector{2, Float32}(next_positions[2*sorted_ix-1], next_positions[2*sorted_ix])

    # agent-to-tether vector, to be preserved
    if is_tethered==1
        agent_to_tether_vec = shortest_vec_CUDA(
            pos,
            SVector{2, Float32}(tether_points[2*sorted_ix-1], tether_points[2*sorted_ix]),
            dims
        )
    end

    # dilate the position
    new_pos = scale_factor * pos
    next_positions[2*sorted_ix-1] = new_pos[1]
    next_positions[2*sorted_ix]   = new_pos[2]

    # move the tether point with the agent
    # (unlike apply_scale_factor!, tether points are not wrapped into the domain when it shrinks: the
    # device never shrinks it for real, as initial shrinkage runs on the host, and tether points are
    # only ever used through periodic distances, so a point just outside the domain is equivalent)
    if is_tethered==1
        new_tether_pos = new_pos + agent_to_tether_vec
        tether_points[2*sorted_ix-1] = new_tether_pos[1]
        tether_points[2*sorted_ix] = new_tether_pos[2]
    end

    # offsets from the (rescaled) grid cells scale too, so scale the neighbour-search margin with them
    agg_dist_since_grid_sync[sorted_ix] *= scale_factor

end
