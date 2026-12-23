// Managed-memory hint calls whose signatures differ between CUDA toolkits.
// CUDA 13 takes a cudaMemLocation where CUDA 12 takes a device index.
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace flashtier::cuda_compat {

#if CUDART_VERSION >= 13000

inline cudaMemLocation device_location(int device_index) {
    cudaMemLocation location{};
    location.type = cudaMemLocationTypeDevice;
    location.id = device_index;
    return location;
}

inline cudaError_t prefetch_to_device(const void* ptr, std::size_t bytes,
                                      int device_index) {
    return cudaMemPrefetchAsync(ptr, bytes, device_location(device_index), 0);
}

inline cudaError_t prefer_device(const void* ptr, std::size_t bytes,
                                 int device_index) {
    return cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation,
                         device_location(device_index));
}

#else

inline cudaError_t prefetch_to_device(const void* ptr, std::size_t bytes,
                                      int device_index) {
    return cudaMemPrefetchAsync(ptr, bytes, device_index);
}

inline cudaError_t prefer_device(const void* ptr, std::size_t bytes,
                                 int device_index) {
    return cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation,
                         device_index);
}

#endif

}  // namespace flashtier::cuda_compat
