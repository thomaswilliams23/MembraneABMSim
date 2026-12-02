

"""
    rebuild_grid!(grid_size::GridSize, grid::SimGrid, agents::AllAgents, sensing_radius::Float64)

Recomputes the spatial grid, potentially changing the number of cells, and reassigning
agents to cells based on their current positions. Also builds two additional fields of
the grid object, `coords_to_z_ix` and `z_ix_to_coords`, which provide a mapping between
cartesian grid coordinates and a dense Morton z-order index.
"""
function rebuild_grid!(grid_size::GridSize, grid::SimGrid, agents::AllAgents, sensing_radius::Float64)

    #recompute the number of cells per dimension
    ideal_cell_width = sensing_radius
    num_cells = floor.(Int, grid_size.dims./ideal_cell_width)
    act_cell_width = grid_size.dims./num_cells

    #if grid size has changed, rebuild the grid
    grid_size.grid_size_changed = false
    if num_cells != grid_size.num_cells

        #flag that grid has changed
        grid_size.grid_size_changed = true

        #rebuild grid fields
        grid_size.num_cells = num_cells
        grid_size.tot_num_cells = prod(num_cells)

        #also need to rebuild the coord to Morton mapping
        coords_to_z_ix, z_ix_to_coords = build_dense_morton(num_cells)
        grid.coords_to_z_ix = coords_to_z_ix
        grid.z_ix_to_coords = z_ix_to_coords

        #check if grid vectors need resizing
        curr_grid_vec_size = length(grid.num_agents_in_cell)
        if grid_size.tot_num_cells > curr_grid_vec_size
            size_increase_ratio = 1.25
            new_vec_size = ceil(Int, size_increase_ratio*grid_size.tot_num_cells)
            resize!(grid.num_agents_in_cell, new_vec_size)
            resize!(grid.start_agents_in_cell, new_vec_size)
            resize!(grid.agent_ixs_in_cell, new_vec_size)
        end

    end

    #clear the cells
    for z_ix = 1:grid_size.tot_num_cells
        grid.agent_ixs_in_cell[z_ix] = Int[]
    end

    #if we have more agents than capacity in the agent_cell_z_ixs vector, resize it
    if grid_size.num_agents>length(grid.agent_cell_z_ixs)
        size_increase_ratio = 1.25
        new_vec_size = ceil(Int, size_increase_ratio*grid_size.num_agents)
        resize!(grid.agent_cell_z_ixs, new_vec_size)
    end

    #now partition agents into cells based on position
    all_agents = Iterators.flatten((agents.OMP.OmpA, agents.OMP.OmpCF, agents.OMP.LptD, agents.OMP.BamA, 
                                    agents.LPS, agents.nascent.nascent_OMP, agents.nascent.nascent_LPS))
    for agent in all_agents
        agent_ix = agent.index
        
        cell_x, cell_y = ceil.(Int, agent.position ./ act_cell_width)
        cell_x = clamp(cell_x, 1, num_cells[1])
        cell_y = clamp(cell_y, 1, num_cells[2])

        cell_z_ix = grid.coords_to_z_ix[(cell_y-1)*grid_size.num_cells[1] + cell_x]

        push!(grid.agent_ixs_in_cell[cell_z_ix], agent_ix)
        grid.agent_cell_z_ixs[agent_ix] = cell_z_ix
    end
    
    #update numbers of agents in each sim cell and its starting agent
    for z_ix = 1:grid_size.tot_num_cells
        if length(grid.agent_ixs_in_cell[z_ix])>0
            grid.start_agents_in_cell[z_ix] = grid.agent_ixs_in_cell[z_ix][1]
            grid.num_agents_in_cell[z_ix]=length(grid.agent_ixs_in_cell[z_ix])
        else
            grid.start_agents_in_cell[z_ix] = 0
            grid.num_agents_in_cell[z_ix] = 0
        end
    end

end



"""
    put_grid_in_sorted_order!(grid_size::GridSize, grid::SimGrid, system_flat::AllAgentsFlat)

Uses the ordering in system_flat to redefine grid fields in terms of sorted agent indices.
"""
function put_grid_in_sorted_order!(grid_size::GridSize, grid::SimGrid, system_flat::AllAgentsFlat)

    #redefine agent_cell_z_ixs in terms of sorted indices
    agent_cell_z_ixs_sorted = Vector{Int}(undef, grid_size.num_agents)
    for agent_ix = 1:grid_size.num_agents
        sorted_ix = system_flat.agent_ix_to_sorted_ix[agent_ix]
        agent_cell_z_ixs_sorted[sorted_ix] = grid.agent_cell_z_ixs[agent_ix]
    end
    grid.agent_cell_z_ixs = agent_cell_z_ixs_sorted

    #redefine start_agents_in_cell in terms of sorted indices
    for cell_z_ix = 1:grid_size.tot_num_cells
        if grid.num_agents_in_cell[cell_z_ix]>0
            start_ix = grid.start_agents_in_cell[cell_z_ix]
            sorted_start_ix = system_flat.agent_ix_to_sorted_ix[start_ix]
            grid.start_agents_in_cell[cell_z_ix] = sorted_start_ix
        end

        #actually don't need to reorder agent_ixs in each cell, as we don't use them after building successors list
        # for foo = 1:length(grid.agent_ixs_in_cell[cell_z_ix].agent_ixs)
        #     agent_ix = grid.agent_ixs_in_cell[cell_z_ix][foo]
        #     sorted_ix = system_flat.agent_ix_to_sorted_ix[agent_ix]
        #     grid.agent_ixs_in_cell[cell_z_ix][foo] = sorted_ix
        # end
    end

end



"""
    sync_grid!(state::SimState, params::AllParams)

Rebuilds the grid and flat data structures from the agent structs (copying data back from and
then onto the GPU if needed), checks for membrane holes to decide whether growth is allowed,
and resets the steps-since-sync counter.
"""
function sync_grid!(state::SimState, params::AllParams)

    #if using a GPU, copy data back to CPU to rebuild grid
    copy_to_host!(state)

    #rebuild grid and flat data structures
    rebuild_grid!(state.grid_size, state.grid, state.agents, params.force.sensing_radius)
    compile_flat_system_data_cpu!(state.flat, state.agents, state.grid_size, state.grid, params)
    put_grid_in_sorted_order!(state.grid_size, state.grid, state.flat)

    #if using a GPU, copy data to GPU
    copy_to_device!(state)

    state.grid_size.num_agents_changed = false

    #check for membrane holes (if a max hole radius is specified) and block growth if so
    state.allow_membrane_growth = !membrane_contains_hole(state.agents, state.grid_size, params)

    state.steps_since_grid_sync = 0
end
