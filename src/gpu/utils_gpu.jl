"""
    gpu_vector(ka::KernelAbstractions.Backend, T::Type, n::Int)

Allocates an uninitialised length-`n` device vector of element type `T` on the device `ka` belongs to. The
only device-specific allocation: each method pins the device's storage mode explicitly rather than relying
on `KernelAbstractions.allocate` defaults.
"""
gpu_vector(::MetalBackend, ::Type{T}, n::Int) where T = MtlVector{T, Metal.PrivateStorage}(undef, n)
gpu_vector(::CUDABackend, ::Type{T}, n::Int) where T = CuArray{T, 1, CUDA.DeviceMemory}(undef, n)


"""
    synchronize_gpu(all_data_gpu::AllDataGPU)

Waits for all work queued on the device that holds `all_data_gpu` to complete.
"""
synchronize_gpu(all_data_gpu::AllDataGPU) = KernelAbstractions.synchronize(get_backend(all_data_gpu.positions))


"""
    shortest_vec_gpu(pos1::SVector{2, Float32}, pos2::SVector{2, Float32}, dims::SVector{2, Float32}) :: SVector{2, Float32}

Returns the shortest vector between two positions, accounting for periodic boundaries.
"""
@inline function shortest_vec_gpu(pos1::SVector{2, Float32}, pos2::SVector{2, Float32}, dims::SVector{2, Float32}) :: SVector{2, Float32}
    raw_vec = pos2 - pos1
    # Replace broadcast operations with component-wise
    wrapped_vec = SVector{2, Float32}(
        raw_vec[1] - round(raw_vec[1] / dims[1]) * dims[1],
        raw_vec[2] - round(raw_vec[2] / dims[2]) * dims[2]
    )
    return wrapped_vec
end


"""
    shortest_distance_gpu(pos1::SVector{2, Float32}, pos2::SVector{2, Float32}, dims::SVector{2, Float32}) :: Float32

Returns the shortest distance between two positions, accounting for periodic boundaries.
"""
@inline function shortest_distance_gpu(pos1::SVector{2, Float32}, pos2::SVector{2, Float32}, dims::SVector{2, Float32}) :: Float32
    vec = shortest_vec_gpu(pos1, pos2, dims)
    return sqrt(vec[1]*vec[1] + vec[2]*vec[2])
end


"""
    parse_identifier_gpu(identifier::Int)

Parses an agent identifier integer into its constituent properties for GPU kernels.
Returns a SVector of agent properties.
"""
@inline function parse_identifier_gpu(identifier::Int)

    is_tethered = identifier < 0
    if is_tethered
        identifier *= -1
    end
    is_nascent = identifier > 1000
    if is_nascent
        is_inserting = false
        identifier -= 1000
    else
        is_inserting = identifier > 10
    end
    nascent_ix = fast_floor_int32(identifier / 10.0f0)
    agent_type_num = identifier - nascent_ix * 10

    agent_data = SVector{5, Int}(is_tethered, agent_type_num, is_nascent, is_inserting, nascent_ix)

    return agent_data
end