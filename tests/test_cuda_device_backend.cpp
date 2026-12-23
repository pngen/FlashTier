#include "test_harness.hpp"

#include <cstring>
#include <vector>

#include "conformance.hpp"
#include "flashtier/backends/cuda_backend.hpp"
#include "flashtier/error.hpp"
#include "flashtier/integrity.hpp"
#include "flashtier/device_info.hpp"
#include "flashtier/backends/unified_memory.hpp"

#include <cuda_runtime.h>

using namespace flashtier;

#if FLASHTIER_HAVE_CUDA

// CUDA backend conformance + allocation/round-trip checks. Runs on the
// installed NVIDIA GPU (LABELS gpu); skipped cleanly when no CUDA device
// is available.

FT_TEST(cuda_backend_conformance_battery) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    conformance::run_battery(backend, "cuda", /*allow_exhaustion=*/false);
}

FT_TEST(cuda_backend_device_discovery) {
    CudaBackend backend;
    const auto devices = backend.enumerate_devices();
    if (devices.empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    backend.open(0);
    const DeviceInfo info = backend.device_info();
    FT_ASSERT(!info.name.empty());
    FT_ASSERT(info.total_memory > 0);
    FT_ASSERT(info.free_memory > 0);
    const DeviceCapabilities caps = backend.capabilities();
    FT_ASSERT(caps.explicit_allocation);
    FT_ASSERT(caps.async_host_to_device);
    FT_ASSERT(caps.pinned_host_allocation);
    FT_ASSERT(caps.alignment_bytes >= 256);
    FT_ASSERT(caps.max_allocation_size == info.total_memory);
    backend.close();
}

FT_TEST(cuda_backend_tiny_round_trip) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    backend.open(0);

    // Tiny allocation (16 MiB or less) with full byte-for-byte integrity.
    const std::size_t bytes = 16ull * 1024 * 1024;
    void* dev = backend.allocate(bytes);
    FT_ASSERT(dev != nullptr);
    void* pinned = backend.allocate_host_pinned(bytes);
    FT_ASSERT(pinned != nullptr);

    std::vector<uint8_t> pattern(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        pattern[i] = static_cast<uint8_t>((i * 131 + 7) & 0xFF);
    }

    backend.copy_host_to_device_sync(dev, pattern.data(), bytes);
    std::vector<uint8_t> out(bytes, 0);
    backend.copy_device_to_host_sync(out.data(), dev, bytes);
    FT_ASSERT(std::memcmp(pattern.data(), out.data(), bytes) == 0);

    // Deterministic integrity pattern round-trip (matches runtime fill).
    fill_pattern(pinned, bytes, 0xC0FFEE, 7);
    backend.copy_host_to_device_sync(dev, pinned, bytes);
    backend.copy_device_to_host_sync(out.data(), dev, bytes);
    FT_ASSERT(!verify_pattern(out.data(), bytes, 0xC0FFEE, 7).has_value());

    backend.free_host_pinned(pinned);
    backend.free(dev);
    backend.close();
}

FT_TEST(cuda_pattern_fill_is_independent_of_earlier_failed_calls) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    backend.open(0);
    const std::size_t bytes = 4096;
    void* dev = backend.allocate(bytes);
    DeviceEvent* start = backend.create_event();
    DeviceEvent* end = backend.create_event();
    // Neither event was recorded, so the runtime rejects the query and keeps
    // the error as the last error of this thread.
    FT_ASSERT_THROWS(backend.event_elapsed_us(start, end), ErrorCode::Cuda);

    backend.fill_device_pattern(dev, bytes, 0xC0FFEE, 7, nullptr);
    backend.sync_all();
    std::vector<uint8_t> out(bytes, 0);
    backend.copy_device_to_host_sync(out.data(), dev, bytes);
    FT_ASSERT(!verify_pattern(out.data(), bytes, 0xC0FFEE, 7).has_value());

    backend.destroy_event(end);
    backend.destroy_event(start);
    backend.free(dev);
    backend.close();
}

FT_TEST(cuda_backend_repeated_open_close) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    for (int i = 0; i < 3; ++i) {
        backend.open(0);
        void* p = backend.allocate(4096);
        backend.free(p);
        backend.close();
    }
    backend.close();  // idempotent
    FT_ASSERT(!backend.is_open());
}

FT_TEST(cuda_backend_typed_errors) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    backend.open(0);
    FT_ASSERT_THROWS(backend.allocate(0), ErrorCode::InvalidArgument);
    const DeviceCapabilities caps = backend.capabilities();
    FT_ASSERT_THROWS(backend.allocate(caps.max_allocation_size + 1), ErrorCode::Budget);
    FT_ASSERT_THROWS(backend.open(999), ErrorCode::Config);
    backend.close();
}

FT_TEST(system_probe_preserves_callers_cuda_device) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    FT_ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    int before = -1;
    FT_ASSERT_EQ(cudaGetDevice(&before), cudaSuccess);
    (void)probe_system(0, "");
    int after = -1;
    FT_ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
    FT_ASSERT_EQ(after, before);
}

FT_TEST(cuda_backend_rejects_closed_and_out_of_bounds_operations) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    FT_ASSERT_THROWS(backend.allocate(16), ErrorCode::State);
    FT_ASSERT_THROWS(backend.create_stream(), ErrorCode::State);
    backend.open(0);
    void* allocation = backend.allocate(16);
    std::vector<uint8_t> host(17, 0x5A);
    FT_ASSERT_THROWS(
        backend.async_copy_host_to_device(allocation, host.data(), host.size(), nullptr),
        ErrorCode::InvalidArgument);
    FT_ASSERT_THROWS(
        backend.async_copy_device_to_host(host.data(), allocation, host.size(), nullptr),
        ErrorCode::InvalidArgument);
    backend.free(allocation);
    FT_ASSERT_THROWS(backend.free(allocation), ErrorCode::State);
    backend.close();
}

FT_TEST(cuda_backend_close_reclaims_live_owned_resources) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    backend.open(0);
    void* device = backend.allocate(4096);
    void* host = backend.allocate_host_pinned(4096);
    DeviceStream* stream = backend.create_stream();
    DeviceEvent* event = backend.create_event();
    void* unified = nullptr;
    if (backend.capabilities().unified_memory) {
        unified = backend.allocate_unified(4096);
    }
    backend.close();  // owns and releases all still-live resources

    backend.open(0);
    FT_ASSERT_THROWS(backend.free(device), ErrorCode::State);
    FT_ASSERT_THROWS(backend.free_host_pinned(host), ErrorCode::State);
    FT_ASSERT_THROWS(backend.destroy_stream(stream), ErrorCode::State);
    FT_ASSERT_THROWS(backend.destroy_event(event), ErrorCode::State);
    if (unified != nullptr) {
        FT_ASSERT_THROWS(backend.free_unified(unified), ErrorCode::State);
    }
    backend.close();
}

FT_TEST(cuda_unified_memory_multi_iteration_integrity) {
    CudaBackend backend;
    if (backend.enumerate_devices().empty()) {
        std::printf("SKIP: no CUDA device available\n");
        return;
    }
    backend.open(0);
    const bool unified = backend.capabilities().unified_memory;
    backend.close();
    if (!unified) {
        std::printf("SKIP: CUDA managed memory unavailable\n");
        return;
    }

    constexpr uint64_t kWorkingSet = 4ull * 1024 * 1024;
    constexpr uint64_t kPageSize = 64ull * 1024;
    const UmResult result = run_unified_memory_benchmark(
        0, kWorkingSet, kPageSize, 8, 2, 0xC0FFEE);
    FT_ASSERT_EQ(result.ops, 128u);
    FT_ASSERT_EQ(result.bytes_moved, result.ops * sizeof(uint64_t));
    FT_ASSERT_EQ(result.mismatches, 0u);
    FT_ASSERT_THROWS(
        run_unified_memory_benchmark(0, kWorkingSet, kPageSize, 8, 0, 1),
        ErrorCode::InvalidArgument);
    FT_ASSERT_THROWS(
        run_unified_memory_benchmark(0, 4096, 7, 8, 1, 1),
        ErrorCode::InvalidArgument);
}

#else

FT_TEST(cuda_backend_not_compiled) {
    CudaBackend backend;
    FT_ASSERT(backend.enumerate_devices().empty());
    FT_ASSERT_THROWS(backend.open(0), ErrorCode::Unsupported);
}

#endif

int main() { return ft_test::run_all("test_cuda_device_backend"); }
