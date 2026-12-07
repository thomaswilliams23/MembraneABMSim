"""
    AbstractSimBackend

Supertype for the compute backend a simulation runs on (`SimBackendCPU`, `SimBackendGPU`).
"""
abstract type AbstractSimBackend end

"""
    SimBackendCPU <: AbstractSimBackend

CPU backend. Holds no extra data: the CPU uses `SimState.flat` directly.
"""
struct SimBackendCPU <: AbstractSimBackend end

"""
    SimBackendGPU <: AbstractSimBackend

GPU backend (Metal or CUDA): the compiled kernels, the device-side data, and Float32 copies of the nascent
increments. Which device it runs on is fixed by the KernelAbstractions backend it was built with (see `ka_backend`),
which is carried in the types of its kernels and `all_data` arrays.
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
