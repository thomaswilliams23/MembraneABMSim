"""
    AbstractSimBackend

Supertype for the compute backend a simulation runs on (`SimBackendCPU`, `SimBackendGPU`, `SimBackendCUDA`).
"""
abstract type AbstractSimBackend end

"""
    SimBackendCPU <: AbstractSimBackend

CPU backend. Holds no extra data: the CPU uses `SimState.flat` directly.
"""
struct SimBackendCPU <: AbstractSimBackend end

"""
    SimBackendGPU <: AbstractSimBackend

GPU backend: the compiled kernels, the device-side data, and Float32 copies of the nascent increments.
"""
struct SimBackendGPU{FK, TK, RK, AD<:AllDataGPU} <: AbstractSimBackend
    force_kernel::FK
    tether_and_nascent_kernel::TK
    rescale_kernel::RK
    all_data::AD
    grid_size_dev::GridSizeGPU
    params_dev::ParamsGPU
    effective_rad_incs::SVector{7, Float32}
    ideal_dist_incs::SVector{7, Float32}
end

"""
    SimBackendCUDA <: AbstractSimBackend

CUDA GPU backend: the compiled kernels, the device-side data, and Float32 copies of the nascent increments.
"""
struct SimBackendCUDA{FK, TK, RK} <: AbstractSimBackend
    force_kernel::FK
    tether_and_nascent_kernel::TK
    rescale_kernel::RK
    all_data::AllDataCUDA
    grid_size_dev::GridSizeCUDA
    params_dev::ParamsCUDA
    effective_rad_incs::SVector{7, Float32}
    ideal_dist_incs::SVector{7, Float32}
end
