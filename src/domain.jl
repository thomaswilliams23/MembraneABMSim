"""
    rescale_domain!(state::SimState, scale_factor::Float64)

Scales the domain dimensions by `scale_factor` (from `domain_scale_factor`) and dilates all agent
positions with them, preserving tether vectors. On the CPU nothing happens when `scale_factor == 1`.
On a GPU the dilation runs on the device (`rescale_domain_gpu!`), in
Float32 with the rounding error carried between steps (`float32_scale_factor`), so even with
`scale_factor == 1` it may apply the small correction it still owes (up to about 6e-8).
"""
function rescale_domain!(state::SimState{SimBackendCPU}, scale_factor::Float64)
    if scale_factor != 1.0
        apply_scale_factor!(state.agents, state.flat, state.grid_size, scale_factor)
    end
end
rescale_domain!(state::SimState{<:SimBackendGPU}, scale_factor::Float64) =
    rescale_domain_gpu!(state.backend.rescale_kernel, state.backend.all_data, state.grid_size, state.backend.grid_size_dev, scale_factor)


"""
    domain_scale_factor(state::SimState, params::AllParams, t::Float64) :: Float64

Returns the factor by which to scale each domain dimension this time step so that the membrane
gains the area added by insertions (density * total increase in exposed nascent object area,
read from the nascent added-area lookup tables). Returns exactly 1.0 if membrane growth is
currently blocked (a hole is present) or no area was added. Only computes the factor; applying
it is backend-specific.
"""
function domain_scale_factor(state::SimState, params::AllParams, t::Float64) :: Float64

    if isnothing(params.system.domain_resize_rule) || params.system.domain_resize_rule == "added_area"
        return compute_domain_scale_factor_from_added_area(state, params, t)
    elseif params.system.domain_resize_rule == "continuous_growth"
        return compute_domain_scale_factor_continuous_growth(state, params)
    else
        throw(ArgumentError("Invalid domain_resize_rule: $(params.system.domain_resize_rule)"))
    end
end


"""
    compute_domain_scale_factor_from_added_area(state::SimState, params::AllParams, t::Float64) :: Float64

Returns the factor by which to scale each domain dimension this time step so that the membrane
gains the area added by insertions (density * total increase in exposed nascent object area,
read from the nascent added-area lookup tables). Returns exactly 1.0 if membrane growth is
currently blocked (a hole is present) or no area was added. Only computes the factor; applying
it is backend-specific.
"""
function compute_domain_scale_factor_from_added_area(state::SimState, params::AllParams, t::Float64) :: Float64

    #no growth while a hole is present
    if !state.allow_membrane_growth
        return 1.0
    end

    #compute total added area this timestep
    added_agent_area_this_timestep = compute_added_area(state.agents, params, state.nascent_added_area_lookup, t)

    #no growth if no area added
    added_area_err = 1e-20
    if added_agent_area_this_timestep < added_area_err
        return 1.0
    end

    #scale both dimensions equally so the area grows by the added area (scaled by density)
    prev_area = prod(state.grid_size.dims)
    tot_added_area = added_agent_area_this_timestep/params.system.density
    return sqrt((prev_area + tot_added_area)/prev_area)
end



"""
    compute_domain_scale_factor_continuous_growth(state::SimState, params::AllParams) :: Float64

Computes the scale factor to apply to domain dimensions and agent positions to account for continuous growth, assuming
a fixed rate of growth.

_NOTE_: relies on the assumption that BAMs and Lpts are not added during simulation.
"""
function compute_domain_scale_factor_continuous_growth(state::SimState, params::AllParams) :: Float64
    
    # get the steady state polypeptide density (count per area)
    SS_polypeptides_per_area = compute_steady_state_polypeptide_density(params)

    # some rate and geometry calculations
    num_BAMs = params.init.num_BamA
    num_LptDs = params.init.num_LptD

    mean_OMP_radius = (params.OmpA.insertion_prob * params.OmpA.radius + params.OmpCF.insertion_prob * params.OmpCF.radius)
    mean_OMP_area = (π / params.system.density) * (params.OmpA.insertion_prob * params.OmpA.radius^2 + params.OmpCF.insertion_prob * params.OmpCF.radius^2)
    mean_OMP_assembly_time = mean_OMP_radius / params.insertion.OMP_assembly_rate

    LPS_area = (π / params.system.density) * params.LPS.radius^2
    total_mean_LPS_insertion_time = 1/params.LPS.arrival_rate + params.LPS.insertion_time
    mean_LPS_insertion_rate = 1 / total_mean_LPS_insertion_time

    # domain growth rate
    total_mean_OMP_insertion_time = 1 / (params.insertion.PP_bind_rate * SS_polypeptides_per_area) + mean_OMP_assembly_time
    mean_OMP_insertion_rate = 1/total_mean_OMP_insertion_time
    domain_growth_rate = num_BAMs * mean_OMP_area * mean_OMP_insertion_rate + num_LptDs * LPS_area * mean_LPS_insertion_rate

    # area added in a time step (includes scaling for density)
    tot_added_area = params.system.dt * domain_growth_rate

    # scale both dimensions equally so the area grows by the added area
    prev_area = prod(state.grid_size.dims)
    return sqrt((prev_area + tot_added_area)/prev_area)
end


"""
    compute_steady_state_polypeptide_density(params::AllParams) :: Float64

Computes the steady state polypeptide density (count per area) based on the parameters of the simulation.

_NOTE_: relies on the assumption that BAMs and Lpts are not added during simulation.
"""
function compute_steady_state_polypeptide_density(params::AllParams) :: Float64
    
    # this formula is only robust if no BAMs and Lpts are added
    @assert params.LptD.insertion_prob == 0.0 "Continuous growth scale factor computation assumes no LptD insertions."
    @assert params.BamA.insertion_prob == 0.0 "Continuous growth scale factor computation assumes no BamA insertions."

    ### compute the steady state polypeptide density (count per area) ------------
    num_BAMs = params.init.num_BamA
    num_LptDs = params.init.num_LptD

    mean_OMP_radius = (params.OmpA.insertion_prob * params.OmpA.radius + params.OmpCF.insertion_prob * params.OmpCF.radius)
    mean_OMP_area = (π / params.system.density) * (params.OmpA.insertion_prob * params.OmpA.radius^2 + params.OmpCF.insertion_prob * params.OmpCF.radius^2)
    mean_OMP_assembly_time = mean_OMP_radius / params.insertion.OMP_assembly_rate

    LPS_area = (π / params.system.density) * params.LPS.radius^2
    total_mean_LPS_insertion_time = 1/params.LPS.arrival_rate + params.LPS.insertion_time
    mean_LPS_insertion_rate = 1 / total_mean_LPS_insertion_time

    # coefficients a, b, c, such that the steady state polypeptide density ρ satisfies a ρ^2 + b ρ + c = 0 
    a = params.insertion.PP_bind_rate * (num_BAMs * mean_OMP_area + num_LptDs * mean_OMP_assembly_time * LPS_area * mean_LPS_insertion_rate)
    b = num_BAMs * params.insertion.PP_bind_rate - params.insertion.PP_bind_rate * mean_OMP_assembly_time * params.insertion.PP_arrival_rate + num_LptDs * LPS_area * mean_LPS_insertion_rate
    c = - params.insertion.PP_arrival_rate

    # solve for the steady state polypeptide density
    SS_polypeptides_per_area = (-b + sqrt(b^2 - 4*a*c)) / (2*a)

    return SS_polypeptides_per_area
end


"""
    apply_scale_factor!(agents::AllAgents, system_flat::AllAgentsFlat, grid_size::GridSize, scale_factor::Float64)

Helper function to apply a scale factor to all agent positions and grid dimensions, preserving tether vectors for tethered agents.
"""
function apply_scale_factor!(agents::AllAgents, system_flat::AllAgentsFlat, grid_size::GridSize, scale_factor::Float64)

    #iterate through each agent and rescale position (if has tether, preserve tether to agent vector)
    for untethered_agent in Iterators.flatten((agents.OMP.OmpCF, agents.OMP.BamA, agents.LPS, agents.nascent.nascent_OMP, agents.nascent.nascent_LPS))
        #update position as agent property
        untethered_agent.position = untethered_agent.position * scale_factor
        #update the position in the flat data structure
        sorted_ix = system_flat.agent_ix_to_sorted_ix[untethered_agent.index]
        system_flat.positions[2*sorted_ix-1] = untethered_agent.position[1]
        system_flat.positions[2*sorted_ix] = untethered_agent.position[2]
    end
    for tethered_agent in Iterators.flatten((agents.OMP.OmpA, agents.OMP.LptD))
        #compute agent-to-tether vector if tethered
        if tethered_agent.is_tethered
            agent_to_tether_vec = shortest_vec(tethered_agent.position, tethered_agent.tether_point, grid_size.dims)
        end
        #update position as agent property
        tethered_agent.position = tethered_agent.position * scale_factor
        #update the position in the flat data structure
        sorted_ix = system_flat.agent_ix_to_sorted_ix[tethered_agent.index]
        system_flat.positions[2*sorted_ix-1] = tethered_agent.position[1]
        system_flat.positions[2*sorted_ix] = tethered_agent.position[2]
        #if tethered, update tether point to preserve agent-to-tether vector
        if tethered_agent.is_tethered
            #update tether point as agent property
            tethered_agent.tether_point = tethered_agent.position + agent_to_tether_vec
            #also update the tether point in the flat data structure
            sorted_ix = system_flat.agent_ix_to_sorted_ix[tethered_agent.index]
            system_flat.tether_points[2*sorted_ix-1] = tethered_agent.tether_point[1]
            system_flat.tether_points[2*sorted_ix] = tethered_agent.tether_point[2]
        end
    end

    #update dims
    grid_size.dims *= scale_factor

    #offsets from the (rescaled) grid cells scale too, so scale the neighbour-search margin with them
    system_flat.agg_dist_since_grid_sync .*= scale_factor

    #if we are shrinking the domain, we also need to mod the tether points to ensure they are still within the domain
    if scale_factor<1.0
        for tethered_agent in Iterators.flatten((agents.OMP.OmpA, agents.OMP.LptD))
            if tethered_agent.is_tethered
                #update tether point as agent property
                tethered_agent.tether_point = mod.(tethered_agent.tether_point, grid_size.dims)
                #also update the tether point in the flat data structure
                sorted_ix = system_flat.agent_ix_to_sorted_ix[tethered_agent.index]
                system_flat.tether_points[2*sorted_ix-1] = tethered_agent.tether_point[1]
                system_flat.tether_points[2*sorted_ix] = tethered_agent.tether_point[2]
            end
        end
    end
end



"""
    membrane_contains_hole(agents::AllAgents, grid_size::GridSize, params::AllParams)

Determines whether the membrane contains a hole which can fit a circle of radius at least as large as some threshold.
"""
function membrane_contains_hole(agents::AllAgents, grid_size::GridSize, params::AllParams)

    #if the parameters specify no hole radius, return false immediately
    if isnothing(params.system.max_hole_radius)
        return false
    end

    #otherwise, continue
    PIXEL_GRID_WIDTH = params.system.max_hole_radius / 3.0 #TODO: hardcoded for now - need fine enough resolution to keep approximation error low, but not so fine that it becomes computationally expensive
    
    @inline function _mark_occupied_pixels!(occupied_grid::BitMatrix, agent_centre::SVector{2, Float64}, agent_radius::Float64, pixel_range::SVector{2, Int}, act_pixel_widths::SVector{2, Float64}, dims::SVector{2, Float64})
        #compute bounding box of pixels to check (accommodating periodic boundaries)
        centre_pixel_pos = act_pixel_widths .* (ceil.(Int, agent_centre ./ act_pixel_widths) .- 0.5)
        for pixel_shift_x in -pixel_range[1]:pixel_range[1]
            for pixel_shift_y in -pixel_range[2]:pixel_range[2]
                #compute pixel centre accommodating periodic boundaries
                this_pixel_pos = centre_pixel_pos .+ act_pixel_widths .* SVector{2, Int}(pixel_shift_x, pixel_shift_y)
                this_pixel_pos = mod.(this_pixel_pos, dims)
                #check if pixel centre is within agent radius
                if shortest_distance(agent_centre, this_pixel_pos, dims) < agent_radius
                    this_pixel_ixes = round.(Int, (this_pixel_pos + 0.5 .* act_pixel_widths) ./ act_pixel_widths)
                    occupied_grid[this_pixel_ixes...] = true
                end
            end
        end
    end
    
    #create a grid of booleans for whether each cell is occupied by an agent
    num_pixels = ceil.(Int, grid_size.dims ./ PIXEL_GRID_WIDTH)
    act_pixel_widths = grid_size.dims ./ num_pixels
    occupied_grid = falses(num_pixels...)

    #iterate over agents and mark all pixels occupied by agents
    OmpA_pixel_range = ceil.(Int, params.OmpA.radius ./ act_pixel_widths)
    for OmpA in agents.OMP.OmpA
        _mark_occupied_pixels!(occupied_grid, OmpA.position, params.OmpA.radius, OmpA_pixel_range, act_pixel_widths, grid_size.dims)
    end
    OmpCF_pixel_range = ceil.(Int, params.OmpCF.radius ./ act_pixel_widths)
    for OmpCF in agents.OMP.OmpCF
        _mark_occupied_pixels!(occupied_grid, OmpCF.position, params.OmpCF.radius, OmpCF_pixel_range, act_pixel_widths, grid_size.dims)
    end
    LptD_pixel_range = ceil.(Int, params.LptD.radius ./ act_pixel_widths)
    for LptD in agents.OMP.LptD
        _mark_occupied_pixels!(occupied_grid, LptD.position, params.LptD.radius, LptD_pixel_range, act_pixel_widths, grid_size.dims)
    end
    BamA_pixel_range = ceil.(Int, params.BamA.radius ./ act_pixel_widths)
    for BamA in agents.OMP.BamA
        _mark_occupied_pixels!(occupied_grid, BamA.position, params.BamA.radius, BamA_pixel_range, act_pixel_widths, grid_size.dims)
    end
    LPS_pixel_range = ceil.(Int, params.LPS.radius ./ act_pixel_widths)
    for LPS in agents.LPS
        _mark_occupied_pixels!(occupied_grid, LPS.position, params.LPS.radius, LPS_pixel_range, act_pixel_widths, grid_size.dims)
    end

    #nascent agents too
    for nascent_OMP in agents.nascent.nascent_OMP
        if nascent_OMP.OMP_type=="OmpA"
            agent_radius = params.OmpA.radius
            pixel_range = ceil.(Int, params.OmpA.radius ./ act_pixel_widths)
        elseif nascent_OMP.OMP_type=="OmpCF"
            agent_radius = params.OmpCF.radius
            pixel_range = ceil.(Int, params.OmpCF.radius ./ act_pixel_widths)
        elseif nascent_OMP.OMP_type=="BamA"
            agent_radius = params.BamA.radius
            pixel_range = ceil.(Int, params.BamA.radius ./ act_pixel_widths)
        elseif nascent_OMP.OMP_type=="LptD"
            agent_radius = params.LptD.radius
            pixel_range = ceil.(Int, params.LptD.radius ./ act_pixel_widths)
        else
            error("OMP type $(nascent_OMP.OMP_type) not recognised.")
        end
        _mark_occupied_pixels!(occupied_grid, nascent_OMP.position, agent_radius, pixel_range, act_pixel_widths, grid_size.dims)
    end
    for nascent_LPS in agents.nascent.nascent_LPS
        _mark_occupied_pixels!(occupied_grid, nascent_LPS.position, params.LPS.radius, LPS_pixel_range, act_pixel_widths, grid_size.dims)
    end
    

    #iterate over all unoccupied pixels and check to see if a hole could be centered there
    inscribed_square_pixel_range = floor.(Int, (params.system.max_hole_radius/sqrt(2)) ./ act_pixel_widths)
    hole_bounding_box_pixel_range = ceil.(Int, params.system.max_hole_radius ./ act_pixel_widths)
    for pixel_x in 1:num_pixels[1]
        for pixel_y in 1:num_pixels[2]
            if !occupied_grid[pixel_x, pixel_y]
                #first check the inscribed SQUARE to prune out easy falses (no distance calculations)
                easy_false = false
                for pixel_shift_x in -inscribed_square_pixel_range[1]:inscribed_square_pixel_range[1]
                    for pixel_shift_y in -inscribed_square_pixel_range[2]:inscribed_square_pixel_range[2]
                        check_pixel_x = mod(pixel_x + pixel_shift_x - 1, num_pixels[1]) + 1
                        check_pixel_y = mod(pixel_y + pixel_shift_y - 1, num_pixels[2]) + 1
                        if occupied_grid[check_pixel_x, check_pixel_y]
                            easy_false = true
                            break
                        end
                    end
                    if easy_false
                        break
                    end
                end
                if !easy_false
                    #then check the full circle of pixels around the center pixel to see if any are occupied
                    this_pixel_pos = act_pixel_widths .* (SVector{2, Int}(pixel_x, pixel_y) .- 0.5)
                    found_hole = true
                    for pixel_shift_x in -hole_bounding_box_pixel_range[1]:hole_bounding_box_pixel_range[1]
                        for pixel_shift_y in -hole_bounding_box_pixel_range[2]:hole_bounding_box_pixel_range[2]
                            #skip the ones in the inscribed square, since we've already checked those
                            if abs(pixel_shift_x)<=inscribed_square_pixel_range[1] && abs(pixel_shift_y)<=inscribed_square_pixel_range[2]
                                continue
                            end
                            check_pixel_x = mod(pixel_x + pixel_shift_x - 1, num_pixels[1]) + 1
                            check_pixel_y = mod(pixel_y + pixel_shift_y - 1, num_pixels[2]) + 1
                            check_pixel_pos = act_pixel_widths .* (SVector{2, Int}(check_pixel_x, check_pixel_y) .- 0.5)
                            if shortest_distance(check_pixel_pos, this_pixel_pos, grid_size.dims) < params.system.max_hole_radius && occupied_grid[check_pixel_x, check_pixel_y]
                                found_hole = false
                                break
                            end
                        end
                        if !found_hole
                            break
                        end
                    end

                    if found_hole
                        return true
                    end
                end
            end
        end
    end

    return false
end

