"""
    resolve_forces_gpu!(force_kernel, all_data_gpu::AllDataGPU, grid_size_gpu::GridSizeGPU, params_gpu::ParamsGPU)

Main function for computing forces and updating agent positions on the GPU.
"""
function resolve_forces_gpu!(force_kernel, all_data_gpu::AllDataGPU, grid_size_gpu::GridSizeGPU, params_gpu::ParamsGPU)

    #ensure all previous GPU operations are complete
    synchronize_gpu(all_data_gpu)

    #update positions field on GPU
    copyto!(all_data_gpu.positions, all_data_gpu.next_positions[1:2*grid_size_gpu.num_agents])

    #some calculations needed for kernel
    max_effective_radius = Float32(max(params_gpu.OmpA_radius, params_gpu.OmpCF_radius, params_gpu.LptD_radius, params_gpu.BamA_radius, params_gpu.LPS_radius))
    max_agg_dist = maximum(view(all_data_gpu.agg_dist_since_grid_sync, 1:grid_size_gpu.num_agents))

    #run the force kernel
    force_kernel(
        all_data_gpu.positions,
        all_data_gpu.next_positions,
        all_data_gpu.effective_radii,
        all_data_gpu.identifiers,
        all_data_gpu.tether_points,
        all_data_gpu.agg_dist_since_grid_sync,
        all_data_gpu.nascent_to_inserting_ixs,
        all_data_gpu.nascent_to_substrate_ixs,
        all_data_gpu.substrate_inserting_ideal_dists,
        all_data_gpu.coords_to_z_ix,
        all_data_gpu.z_ix_to_coords,
        all_data_gpu.agent_cell_z_ixs,
        all_data_gpu.num_agents_in_cell,
        all_data_gpu.start_agents_in_cell,
        grid_size_gpu.dims,
        grid_size_gpu.num_cells,
        max_effective_radius,
        max_agg_dist,
        params_gpu;
        ndrange=grid_size_gpu.num_agents
    )
end


"""
    @kernel function _force_kernel_gpu!(
        positions::AbstractVector{Float32},
        next_positions::AbstractVector{Float32},
        effective_radii::AbstractVector{Float32},
        identifiers::AbstractVector{Int},
        tether_points::AbstractVector{Float32},
        agg_dist_since_grid_sync::AbstractVector{Float32},
        nascent_to_inserting_ixs::AbstractVector{Int},
        nascent_to_substrate_ixs::AbstractVector{Int},
        substrate_inserting_ideal_dists::AbstractVector{Float32},
        coords_to_z_ix::AbstractVector{Int},
        z_ix_to_coords::AbstractVector{Int},
        agent_cell_z_ixs::AbstractVector{Int},
        num_agents_in_cell::AbstractVector{Int},
        start_agents_in_cell::AbstractVector{Int},
        dims::SVector{2, Float32},
        num_cells::SVector{2, Int},
        max_effective_radius::Float32,
        max_agg_dist::Float32,
        params_gpu::ParamsGPU
    )

GPU kernel for computing next agent positions based on forces.
"""
@kernel function _force_kernel_gpu!(
    positions::AbstractVector{Float32},
    next_positions::AbstractVector{Float32},
    effective_radii::AbstractVector{Float32},
    identifiers::AbstractVector{Int},
    tether_points::AbstractVector{Float32},
    agg_dist_since_grid_sync::AbstractVector{Float32},
    nascent_to_inserting_ixs::AbstractVector{Int},
    nascent_to_substrate_ixs::AbstractVector{Int},
    substrate_inserting_ideal_dists::AbstractVector{Float32},
    coords_to_z_ix::AbstractVector{Int},
    z_ix_to_coords::AbstractVector{Int},
    agent_cell_z_ixs::AbstractVector{Int},
    num_agents_in_cell::AbstractVector{Int},
    start_agents_in_cell::AbstractVector{Int},
    dims::SVector{2, Float32},
    num_cells::SVector{2, Int},
    max_effective_radius::Float32,
    max_agg_dist::Float32,
    params_gpu::ParamsGPU
    )

    # Get sorted index
    sorted_ix = @index(Global)

    #parse this agent's identifier
    identifier = identifiers[sorted_ix]
    is_tethered, agent_type_num, is_nascent, is_inserting, nascent_ix = parse_identifier_gpu(identifier)

    #if inserting or nascent, get the substrate/inserting ix so we can ignore it in interaction force calculations
    if is_inserting==1
        sorted_substrate_inserting_ix = nascent_to_substrate_ixs[nascent_ix]
    elseif is_nascent==1
        sorted_substrate_inserting_ix = nascent_to_inserting_ixs[nascent_ix]
    else
        sorted_substrate_inserting_ix = -1
    end

    #tally forces acting on this agent (ignore substrate/inserting agent, if one exists)
    resultant_force = tally_interaction_forces_gpu(
        sorted_ix,
        sorted_substrate_inserting_ix,
        positions,
        effective_radii,
        identifiers,
        agg_dist_since_grid_sync,
        coords_to_z_ix,
        z_ix_to_coords,
        agent_cell_z_ixs,
        num_agents_in_cell,
        start_agents_in_cell,
        dims,
        num_cells,
        max_effective_radius,
        max_agg_dist,
        params_gpu
    )

    #if this agent has a substrate/inserting agent, compute the spring force between them
    if sorted_substrate_inserting_ix>0
        agent_pos = SVector{2, Float32}(
            positions[sorted_ix*2-1], 
            positions[sorted_ix*2]
        )
        neigh_pos = SVector{2, Float32}(
            positions[sorted_substrate_inserting_ix*2-1], 
            positions[sorted_substrate_inserting_ix*2]
        )
        resultant_force += compute_inserting_substrate_force_gpu(
            agent_pos,
            neigh_pos,
            dims,
            substrate_inserting_ideal_dists[nascent_ix],
            params_gpu.insertion_mu_attr,
            params_gpu.insertion_mu_rep,
            params_gpu.max_repulsion,
            params_gpu.rho,
            params_gpu.insertion_k_C
        )
    end

    #get actual radius
    if is_nascent == 1 && agent_type_num != 2  #ie. is a nascent OMP
        if agent_type_num == 1 #OmpA
            act_rad = params_gpu.OmpA_radius
        elseif agent_type_num == 3 #OmpCF
            act_rad = params_gpu.OmpCF_radius
        elseif agent_type_num == 5 #BamA
            act_rad = params_gpu.BamA_radius
        elseif agent_type_num == 7 #LptD
            act_rad = params_gpu.LptD_radius
        else
            act_rad = 0.0f0  #should never happen
        end
    else
        #otherwise, actual radius is just effective radius
        act_rad = effective_radii[sorted_ix]
    end

    #compute the displacement from the resultant force
    displacement = (params_gpu.dt/(params_gpu.eta*act_rad))*resultant_force

    #compute proposal position from force sum
    agent_pos = SVector{2, Float32}(positions[2*sorted_ix-1], positions[2*sorted_ix])
    next_pos = agent_pos + displacement
    next_pos = SVector{2, Float32}(
        mod(next_pos[1], dims[1]),
        mod(next_pos[2], dims[2])
    )

    #check if agent has a tether and if proposal position exceeds tether length
    if is_tethered==1
        tether_pos = SVector{2, Float32}(tether_points[2*sorted_ix-1], tether_points[2*sorted_ix])
        if agent_type_num == 1 #OmpA
            tether_length = params_gpu.OmpA_tether_radius
        elseif agent_type_num == 7 #LptD
            tether_length = params_gpu.LptD_tether_radius
        else
            tether_length = 0.0f0  #should never happen
        end
        if shortest_distance_gpu(next_pos, tether_pos, dims)>tether_length
            #make next position same as old position
            next_pos = SVector{2, Float32}(positions[2*sorted_ix-1], positions[2*sorted_ix])
        else
            #if proposal position is valid, update aggregated distance
            norm_displacement = sqrt(displacement[1]^2 + displacement[2]^2)
            agg_dist_since_grid_sync[sorted_ix] += norm_displacement
        end
    else
        #if no tether, proposal automatically accepted, update aggregated distance
        norm_displacement = sqrt(displacement[1]^2 + displacement[2]^2)
        agg_dist_since_grid_sync[sorted_ix] += norm_displacement
    end

    #write to the new positions vector
    next_positions[2*sorted_ix-1] = next_pos[1]
    next_positions[2*sorted_ix] = next_pos[2]

end



"""
    function tally_interaction_forces_gpu(
        sorted_ix::Int, 
        sorted_substrate_inserting_ix::Int,
        positions::AbstractVector{Float32},
        effective_radii::AbstractVector{Float32},
        identifiers::AbstractVector{Int},
        agg_dist_since_grid_sync::AbstractVector{Float32},
        coords_to_z_ix::AbstractVector{Int},
        z_ix_to_coords::AbstractVector{Int},
        agent_cell_z_ixs::AbstractVector{Int},
        num_agents_in_cell::AbstractVector{Int},
        start_agents_in_cell::AbstractVector{Int},
        dims::SVector{2, Float32},
        num_cells::SVector{2, Int},
        max_effective_radius::Float32,
        max_agg_dist::Float32,
        params_gpu::ParamsGPU
    )

Tally the total pairwise interaction forces acting on an agent from its neighbours, using the force
law in `params_gpu.pair_laws` for each pair class. Directly analogous to the CPU version
(`tally_interaction_forces`).
"""
@inline function tally_interaction_forces_gpu(
        sorted_ix::Int, 
        sorted_substrate_inserting_ix::Int,
        positions::AbstractVector{Float32},
        effective_radii::AbstractVector{Float32},
        identifiers::AbstractVector{Int},
        agg_dist_since_grid_sync::AbstractVector{Float32},
        coords_to_z_ix::AbstractVector{Int},
        z_ix_to_coords::AbstractVector{Int},
        agent_cell_z_ixs::AbstractVector{Int},
        num_agents_in_cell::AbstractVector{Int},
        start_agents_in_cell::AbstractVector{Int},
        dims::SVector{2, Float32},
        num_cells::SVector{2, Int},
        max_effective_radius::Float32,
        max_agg_dist::Float32,
        params_gpu::ParamsGPU
    ) :: SVector{2, Float32}

    #initialise
    resultant_force = SVector{2, Float32}(0.0f0, 0.0f0)

    #pull out this agent's position, radius and OMP bit (identifiers are odd for OMPs, even for LPS)
    agent_position = SVector{2, Float32}(positions[2*sorted_ix-1], positions[2*sorted_ix])
    agent_radius = effective_radii[sorted_ix]
    agent_is_OMP = identifiers[sorted_ix] & 1

    #determine the cell the agent is in
    agent_cell_z_ix = agent_cell_z_ixs[sorted_ix]
    agent_cell_ix = z_ix_to_coords[2*agent_cell_z_ix-1]
    agent_cell_jx = z_ix_to_coords[2*agent_cell_z_ix]

    #calculate how wide around this cell we need to search for neighbours
    agent_buffer_radius = agent_radius + params_gpu.sensing_radius + max_effective_radius
    
    #add in the error from movement of this agent and all possible neighbours since last grid sync
    agent_buffer_radius += max_agg_dist + agg_dist_since_grid_sync[sorted_ix]
    
    #determine how many cells to search in each direction
    cell_buffer_num_x = fast_floor_int32(agent_buffer_radius/(dims[1]/num_cells[1])) + 1
    cell_buffer_num_y = fast_floor_int32(agent_buffer_radius/(dims[2]/num_cells[2])) + 1
    
    #cap cell intervals so each cell is visited at most once (at most num_cells shifts per dimension)
    x_lo = -min(cell_buffer_num_x, div(num_cells[1], 2))
    x_hi = min(cell_buffer_num_x, num_cells[1] - 1 - div(num_cells[1], 2))
    y_lo = -min(cell_buffer_num_y, div(num_cells[2], 2))
    y_hi = min(cell_buffer_num_y, num_cells[2] - 1 - div(num_cells[2], 2))

    #loop over Moore neighbourhood
    x_shift = x_lo
    while x_shift <= x_hi
        y_shift = y_lo
        while y_shift <= y_hi

            #account for periodic boundaries
            neigh_cell_x = mod(agent_cell_ix + x_shift - 1, num_cells[1]) + 1
            neigh_cell_y = mod(agent_cell_jx + y_shift - 1, num_cells[2]) + 1
            neigh_cell_z_ix = coords_to_z_ix[(neigh_cell_y-1)*num_cells[1] + neigh_cell_x]

            #loop over agents in cell if not empty
            start_agent = start_agents_in_cell[neigh_cell_z_ix]
            num_agents = num_agents_in_cell[neigh_cell_z_ix]
            
            for sorted_n_ix = start_agent:(start_agent + num_agents - 1)

                #avoid self-interaction and interaction forces between substrate-inserting pairs
                if sorted_n_ix!=sorted_ix && sorted_n_ix!=sorted_substrate_inserting_ix

                    neighbour_position = SVector{2, Float32}(positions[2*sorted_n_ix-1], positions[2*sorted_n_ix])

                    #force law for this pair class, indexed by the number of OMPs in the pair (0, 1 or 2) + 1
                    law = params_gpu.pair_laws[agent_is_OMP + (identifiers[sorted_n_ix] & 1) + 1]

                    #add force contribution from this neighbour
                    resultant_force += compute_interaction_force_gpu(
                        law,
                        agent_position,
                        agent_radius,
                        neighbour_position,
                        effective_radii[sorted_n_ix],
                        dims,
                        params_gpu
                    )
            
                end
            end
            y_shift += 1
        end
        x_shift += 1
    end

    return resultant_force
end



"""
    compute_interaction_force_gpu(law::PairLawGPU, agent_pos::SVector{2, Float32}, agent_rad::Float32,
                                  neighbour_pos::SVector{2, Float32}, neighbour_rad::Float32,
                                  dims::SVector{2, Float32}, params_gpu::ParamsGPU)

Compute the interaction force on an agent from one neighbour, using the pairwise force function for
`law`. Directly analogous to the CPU version (`compute_interaction_force`).
"""
@inline function compute_interaction_force_gpu(law::PairLawGPU, agent_pos::SVector{2, Float32}, agent_rad::Float32,
                                               neighbour_pos::SVector{2, Float32}, neighbour_rad::Float32,
                                               dims::SVector{2, Float32}, params_gpu::ParamsGPU) :: SVector{2, Float32}
    if law.kind == ATTR_REP_LAW
        return compute_attr_rep_force_gpu(
            agent_pos, agent_rad, neighbour_pos, neighbour_rad, dims,
            params_gpu.sensing_radius, law.mu_attr, law.mu_rep, params_gpu.max_repulsion, params_gpu.rho, params_gpu.k_C
        )
    elseif law.kind == PURE_REP_LAW
        return compute_pure_repulsion_force_gpu(
            agent_pos, agent_rad, neighbour_pos, neighbour_rad, dims,
            params_gpu.sensing_radius, law.mu_rep, params_gpu.max_repulsion, params_gpu.rho
        )
    else
        #a kernel can't throw; unknown law codes are rejected on the host by `pair_law` and never reach the device
        return SVector{2, Float32}(0.0f0, 0.0f0)
    end
end



"""
    function compute_attr_rep_force_gpu(agent_pos::SVector{2, Float32}, agent_rad::Float32, 
                                          neighbour_pos::SVector{2, Float32}, neighbour_rad::Float32, 
                                          dims::SVector{2, Float32}, sensing_radius::Float32, 
                                          mu_attr::Float32, mu_rep::Float32, max_repulsion::Float32,
                                          rho::Float32, k_C::Float32)
    
Compute the attraction/repulsion force between two agents in the GPU simulation.
"""
@inline function compute_attr_rep_force_gpu(agent_pos::SVector{2, Float32}, agent_rad::Float32, 
                                      neighbour_pos::SVector{2, Float32}, neighbour_rad::Float32, 
                                      dims::SVector{2, Float32}, sensing_radius::Float32, 
                                      mu_attr::Float32, mu_rep::Float32, max_repulsion::Float32,
                                      rho::Float32, k_C::Float32) :: SVector{2, Float32}

    #compute vector and distance between agents
    force_vec = shortest_vec_gpu(agent_pos, neighbour_pos, dims)
    dist = sqrt(force_vec[1]*force_vec[1] + force_vec[2]*force_vec[2])

    #catch the case where distance is extremely small (avoid div by zero)
    dist_eps = Float32(1e-8)
    if dist<dist_eps
        return SVector{2, Float32}(0.0, 0.0)
    end

    #check if within sensing radius
    if dist > agent_rad + neighbour_rad + sensing_radius
        force = SVector{2, Float32}(0.0f0, 0.0f0)
    else

        ideal_dist = agent_rad + neighbour_rad

        #repulsion
        force_mag=0.0f0
        if dist<=rho*ideal_dist
            force_mag = max_repulsion
        elseif dist<ideal_dist && dist>rho*ideal_dist
            force_mag = mu_rep*ideal_dist*log((dist-rho*ideal_dist)/((1.0f0-rho)*ideal_dist))
            if force_mag < max_repulsion
                force_mag = max_repulsion
            end
        #attraction
        else
            norm_dist = (dist - ideal_dist)/((1.0f0-rho)*ideal_dist)
            force_mag = mu_attr*ideal_dist*norm_dist*exp(-k_C*norm_dist)
        end
        force = (force_mag/dist)*force_vec
    end

    return force
end


"""
    compute_pure_repulsion_force_gpu(agent_pos::SVector{2, Float32}, agent_rad::Float32,
                                     neighbour_pos::SVector{2, Float32}, neighbour_rad::Float32,
                                     dims::SVector{2, Float32}, sensing_radius::Float32,
                                     mu_rep::Float32, max_repulsion::Float32, rho::Float32)

Compute the pure repulsion force between two agents in the GPU simulation. Directly analogous to the
CPU version (`compute_pure_repulsion_force`).
"""
@inline function compute_pure_repulsion_force_gpu(agent_pos::SVector{2, Float32}, agent_rad::Float32,
                                                  neighbour_pos::SVector{2, Float32}, neighbour_rad::Float32,
                                                  dims::SVector{2, Float32}, sensing_radius::Float32,
                                                  mu_rep::Float32, max_repulsion::Float32, rho::Float32) :: SVector{2, Float32}

    #compute vector and distance between agents
    force_vec = shortest_vec_gpu(agent_pos, neighbour_pos, dims)
    dist = sqrt(force_vec[1]*force_vec[1] + force_vec[2]*force_vec[2])

    #catch the case where distance is extremely small (avoid div by zero)
    dist_eps = Float32(1e-8)
    if dist<dist_eps
        return SVector{2, Float32}(0.0f0, 0.0f0)
    end

    #check if within sensing radius
    if dist > agent_rad + neighbour_rad + sensing_radius
        force = SVector{2, Float32}(0.0f0, 0.0f0)
    else
        ideal_dist = agent_rad + neighbour_rad

        #repulsion
        force_mag=0.0f0
        if dist<=rho*ideal_dist
            force_mag = max_repulsion
        else
            #force is -mu_rep*ideal_dist*log(1+x)/x, with x the normalised distance from contact;
            #log(1+x)/x tends to 1 at contact (x=0), so use that limit there to avoid 0/0
            norm_dist = (dist - ideal_dist)/((1.0f0-rho)*ideal_dist)
            if abs(norm_dist) < Float32(1e-8)
                force_mag = -mu_rep*ideal_dist
            else
                force_mag = -mu_rep*ideal_dist*log1p(norm_dist)/norm_dist
            end
            if force_mag < max_repulsion
                force_mag = max_repulsion
            end
        end

        force = (force_mag/dist)*force_vec
    end

    return force
end


"""
    compute_inserting_substrate_force_gpu(agent_pos::SVector{2, Float32}, neighbour_pos::SVector{2, Float32},
                                           dims::SVector{2, Float32}, ideal_dist::Float32, 
                                           mu_attr::Float32, mu_rep::Float32, k_C::Float32)

Compute the force between an inserting agent and the substrate agent it is inserting.
"""
@inline function compute_inserting_substrate_force_gpu(agent_pos::SVector{2, Float32}, neighbour_pos::SVector{2, Float32},
                                           dims::SVector{2, Float32}, ideal_dist::Float32, 
                                           mu_attr::Float32, mu_rep::Float32, max_repulsion::Float32,
                                           rho::Float32, k_C::Float32) :: SVector{2, Float32}

    #handle case where ideal distance is zero or very small
    ideal_dist_eps = Float32(1e-8)
    if ideal_dist<ideal_dist_eps
        return SVector{2, Float32}(0.0f0, 0.0f0)
    end
    
    #otherwise, compute vector and distance between agents
    force_vec = shortest_vec_gpu(agent_pos, neighbour_pos, dims)
    dist = sqrt(force_vec[1]*force_vec[1] + force_vec[2]*force_vec[2])

    #catch the case where the actual distance is extremely small (avoid div by zero)
    dist_eps = Float32(1e-8)
    if dist<dist_eps
        return SVector{2, Float32}(0.0, 0.0)
    end

    #repulsion
    force_mag=0.0f0
    if dist<=rho*ideal_dist
        force_mag = max_repulsion
    elseif dist<ideal_dist && dist>rho*ideal_dist
        force_mag = mu_rep*ideal_dist*log((dist-rho*ideal_dist)/((1.0f0-rho)*ideal_dist))
        if force_mag < max_repulsion
            force_mag = max_repulsion
        end
    #attraction
    else
        norm_dist = (dist - ideal_dist)/((1.0f0-rho)*ideal_dist)
        force_mag = mu_attr*ideal_dist*norm_dist*exp(-k_C*norm_dist)
    end
    force = (force_mag/dist)*force_vec
    
    return force

end