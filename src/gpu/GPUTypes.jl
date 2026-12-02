"""
    ParamsGPU

Immutable struct holding simulation parameters required by the GPU for force calculations.
"""
struct ParamsGPU
    dt::Float32
    OmpA_radius::Float32
    OmpCF_radius::Float32
    BamA_radius::Float32
    LptD_radius::Float32
    LPS_radius::Float32
    OmpA_tether_radius::Float32
    LptD_tether_radius::Float32
    insertion_mu_attr::Float32
    insertion_mu_rep::Float32
    insertion_k_C::Float32
    sensing_radius::Float32
    mu_attr_LPS_LPS::Float32
    mu_attr_OMP_LPS::Float32
    mu_attr_OMP_OMP::Float32
    mu_rep::Float32
    max_repulsion::Float32
    rho::Float32
    k_C::Float32
    eta::Float32
end



"""
    GridSizeGPU

Mutable struct holding grid size and agent count information for GPU computations. Lives on CPU and updates every timestep.
`scale_residual` is the domain scaling not yet applied to the device positions because of Float32 rounding
(see `float32_scale_factor`); it starts at 1.0.
"""
mutable struct GridSizeGPU
    dims::SVector{2, Float32}
    num_cells::SVector{2, Int}
    tot_num_cells::Int
    num_agents::Int
    scale_residual::Float64
end



"""
    AllDataGPU{FV, IV}

Mutable struct aggregating all vector data required by the GPU for force calculations, including agent and grid data.
Lives on GPU. `FV` and `IV` are the device's concrete Float32 and Int vector types (e.g.
`MtlVector{Float32, Metal.PrivateStorage}`), inferred from the arrays it is built with, so field access stays
type-stable whichever device it is on.
"""
mutable struct AllDataGPU{FV<:AbstractVector{Float32}, IV<:AbstractVector{Int}}
    #these fields from AllAgentsFlat
    positions::FV
    next_positions::FV
    effective_radii::FV
    identifiers::IV
    tether_points::FV
    agg_dist_since_grid_sync::FV
    nascent_to_inserting_ixs::IV
    nascent_to_substrate_ixs::IV
    substrate_inserting_ideal_dists::FV

    #these fields from SimGrid
    coords_to_z_ix::IV
    z_ix_to_coords::IV
    agent_cell_z_ixs::IV
    num_agents_in_cell::IV
    start_agents_in_cell::IV

    #additional field for efficient updating when tethers form
    newly_tethered_sorted_ixs::IV
end

