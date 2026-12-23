// Runtime behavior while other work is in progress: busy device pages, victims
// freed by their owner, failing cleanup, failing telemetry, and allocations
// that race for the last room of a tier. Uses the mock device backend.

#include "test_harness.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "flashtier/backends/backend_registry.hpp"
#include "flashtier/error.hpp"
#include "flashtier/runtime.hpp"
#include "mock_device_backend.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef DeviceCapabilities
#endif

using namespace flashtier;
using namespace std::chrono_literals;

namespace {

constexpr uint64_t kPage = 64 * 1024;

std::shared_ptr<MockDeviceBackend::Hooks> register_mock() {
    auto hooks = std::make_shared<MockDeviceBackend::Hooks>();
    BackendRegistry::instance().register_backend(
        "mock",
        [hooks] {
            MockDeviceBackend::Config config;
            config.device_count = 1;
            config.hooks = hooks;
            return std::make_unique<MockDeviceBackend>(config);
        },
        "Virtual (test mock)");
    return hooks;
}

Config device_config(uint64_t vram_pages) {
    Config cfg;
    cfg.backend = "mock";
    cfg.page_size = kPage;
    cfg.vram_budget_bytes = vram_pages * kPage;
    cfg.vram_reserve_margin = 0.0;
    cfg.host_budget_bytes = 32 * kPage;
    cfg.nvme_budget_bytes = 64 * kPage;
    cfg.output_dir = std::filesystem::temp_directory_path().string();
    cfg.queue_depth = 4;
    return cfg;
}

// Blocks a transfer until the test lets it continue.
class Gate {
public:
    void arrive_and_wait() {
        std::unique_lock lock(mu_);
        ++arrived_;
        cv_.notify_all();
        cv_.wait(lock, [this] { return open_; });
    }
    void await_arrival() {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [this] { return arrived_ != 0; });
    }
    void open() {
        std::lock_guard lock(mu_);
        open_ = true;
        cv_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int arrived_ = 0;
    bool open_ = false;
};

// "" when the call succeeded, otherwise the error code's name.
std::string outcome(const std::function<void()>& call) {
    try {
        call();
        return {};
    } catch (const Error& e) {
        return error_code_name(e.code());
    } catch (const std::exception& e) {
        return e.what();
    }
}

}  // namespace

FT_TEST(promotion_waits_while_the_only_device_page_is_in_transfer) {
    const auto hooks = register_mock();
    Runtime rt(device_config(1));
    rt.start();
    const PageId a = rt.allocate_page(kPage);
    rt.fill_page(a);
    rt.demote_to_host(a);
    const PageId b = rt.allocate_page(kPage);
    rt.fill_page(b);
    rt.demote_to_host(b);

    Gate gate;
    std::atomic<int> copies{0};
    hooks->before_host_to_device = [&] {
        if (copies.fetch_add(1) == 0) gate.arrive_and_wait();
    };
    auto promote_a = std::async(std::launch::async,
                                [&] { return outcome([&] { rt.promote(a); }); });
    gate.await_arrival();
    auto promote_b = std::async(std::launch::async,
                                [&] { return outcome([&] { rt.promote(b); }); });
    const bool b_waited = promote_b.wait_for(200ms) == std::future_status::timeout;
    gate.open();
    const std::string result_a = promote_a.get();
    const std::string result_b = promote_b.get();
    // Either page may hold the one device slot by now: the worker that serves
    // `a` brings it back if `b` took the slot first.
    const int device_copies = copies.load();
    const std::string verified = outcome([&] {
        rt.verify_page(a);
        rt.verify_page(b);
    });
    rt.shutdown();

    FT_ASSERT_EQ(result_a, std::string());
    FT_ASSERT_EQ(result_b, std::string());
    FT_ASSERT(b_waited);
    FT_ASSERT(device_copies >= 2);
    FT_ASSERT_EQ(verified, std::string());
}

FT_TEST(promotion_survives_a_victim_freed_during_eviction) {
    const auto hooks = register_mock();
    Runtime rt(device_config(2));
    rt.start();
    const PageId big = rt.allocate_page(2 * kPage);
    rt.fill_page(big);
    rt.demote_to_host(big);
    const PageId first = rt.allocate_page(kPage);
    rt.fill_page(first);
    const PageId second = rt.allocate_page(kPage);
    rt.fill_page(second);
    FT_ASSERT_EQ(rt.metadata(second).state, PageState::ResidentVram);

    // Both device pages are planned victims. The owner of the second one
    // frees it while the first one is being copied out.
    std::atomic<bool> once{true};
    hooks->before_device_to_host = [&] {
        if (once.exchange(false)) rt.free_page(second);
    };
    const std::string promoted = outcome([&] { rt.promote(big); });
    const PageState state = rt.metadata(big).state;
    const std::string verified = outcome([&] { rt.verify_page(first); });
    rt.shutdown();

    FT_ASSERT_EQ(promoted, std::string());
    FT_ASSERT_EQ(state, PageState::ResidentVram);
    FT_ASSERT_EQ(verified, std::string());
}

FT_TEST(failed_transfer_with_failed_cleanup_does_not_leave_the_page_busy) {
    const auto hooks = register_mock();
    Runtime rt(device_config(2));
    rt.start();
    const PageId page = rt.allocate_page(kPage);
    rt.fill_page(page);
    rt.demote_to_host(page);

    hooks->fail_transfer = true;
    hooks->fail_free = true;
    const std::string promoted = outcome([&] { rt.promote(page); });

    // A page left in its transfer state would keep this reader waiting.
    std::vector<uint8_t> out(kPage);
    auto reader = std::async(std::launch::async, [&] {
        return outcome([&] { rt.read_page(page, out.data()); });
    });
    const bool returned = reader.wait_for(5s) == std::future_status::ready;
    hooks->fail_transfer = false;
    hooks->fail_free = false;
    std::string freed = "not tried";
    if (returned) freed = outcome([&] { rt.free_page(page); });
    const uint64_t vram_left = rt.vram_used();
    const uint64_t host_left = rt.host_used();
    rt.shutdown();
    const std::string read = reader.get();

    FT_ASSERT_EQ(promoted, std::string(error_code_name(ErrorCode::Device)));
    FT_ASSERT(returned);
    FT_ASSERT_EQ(read, std::string(error_code_name(ErrorCode::State)));
    FT_ASSERT_EQ(freed, std::string());
    FT_ASSERT_EQ(vram_left, uint64_t{0});
    FT_ASSERT_EQ(host_left, uint64_t{0});
}

FT_TEST(concurrent_allocations_fall_through_to_the_next_tier) {
    register_mock();
    std::string failure;
    for (int round = 0; round < 20 && failure.empty(); ++round) {
        Config cfg = device_config(16);
        cfg.nvme_budget_bytes = 256 * kPage;
        Runtime rt(cfg);
        rt.start();
        std::atomic<int> ready{0};
        std::mutex mu;
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&] {
                ++ready;
                while (ready < 8) std::this_thread::yield();
                for (int i = 0; i < 12; ++i) {
                    const std::string result =
                        outcome([&] { (void)rt.allocate_page(kPage); });
                    if (!result.empty()) {
                        std::lock_guard lock(mu);
                        failure = result;
                    }
                }
            });
        }
        for (auto& thread : threads) thread.join();
        rt.shutdown();
    }
    FT_ASSERT_EQ(failure, std::string());
}

#if defined(_WIN32)
FT_TEST(default_store_opens_below_a_non_ascii_temp_directory) {
    const std::filesystem::path base = std::filesystem::temp_directory_path();
    const std::filesystem::path dir =
        base / (L"flashtier-\u00fc\u4fdd-" + std::to_wstring(GetCurrentProcessId()));
    std::filesystem::create_directories(dir);
    std::vector<wchar_t> saved(32768);
    const DWORD length = GetEnvironmentVariableW(
        L"TMP", saved.data(), static_cast<DWORD>(saved.size()));
    SetEnvironmentVariableW(L"TMP", dir.c_str());

    Config cfg;
    cfg.cuda_enabled = false;
    cfg.page_size = kPage;
    cfg.host_budget_bytes = 8 * kPage;
    cfg.nvme_budget_bytes = 16 * kPage;
    cfg.output_dir = base.string();
    const std::string result = outcome([&] {
        Runtime rt(cfg);
        rt.start();
        const PageId page = rt.allocate_page(kPage);
        rt.fill_page(page);
        rt.demote_to_nvme(page);
        rt.verify_page(page);
        rt.shutdown();
    });

    SetEnvironmentVariableW(L"TMP", length != 0 ? saved.data() : nullptr);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    FT_ASSERT_EQ(result, std::string());
}
#endif

FT_TEST(unwritable_telemetry_is_reported_and_does_not_end_the_process) {
    Config cfg;
    cfg.cuda_enabled = false;
    cfg.page_size = kPage;
    cfg.host_budget_bytes = 8 * kPage;
    cfg.nvme_budget_bytes = 16 * kPage;
    cfg.output_dir = std::filesystem::temp_directory_path().string();
#if defined(_WIN32)
    const std::filesystem::path log =
        std::filesystem::temp_directory_path() /
        ("flashtier-locked-" + std::to_string(GetCurrentProcessId()) + ".jsonl");
    cfg.jsonl_path = log.string();
#elif defined(__linux__)
    cfg.jsonl_path = "/dev/full";
#else
    return;
#endif
    Runtime rt(cfg);
    rt.start();
    const PageId page = rt.allocate_page(kPage);
    rt.fill_page(page);
#if defined(_WIN32)
    // A locked range makes every later write to the file fail.
    HANDLE file = CreateFileW(log.c_str(), GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, 0, nullptr);
    OVERLAPPED range{};
    const bool locked =
        file != INVALID_HANDLE_VALUE &&
        LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0,
                   MAXDWORD, 0x7FFFFFFF, &range) != FALSE;
#else
    const bool locked = true;
#endif
    int failures = 0;
    for (int i = 0; i < 200; ++i) {
        if (!outcome([&] { rt.demote_to_nvme(page); }).empty()) ++failures;
        if (!outcome([&] { rt.promote(page); }).empty()) ++failures;
    }
    (void)outcome([&] { rt.shutdown(); });
#if defined(_WIN32)
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    std::error_code ec;
    std::filesystem::remove(log, ec);
#endif
    FT_ASSERT(locked);
    FT_ASSERT(failures > 0);
}

FT_TEST(explicit_unusable_vram_budget_is_rejected) {
    register_mock();
    Config tiny = device_config(1);
    tiny.vram_budget_bytes = kPage / 2;
    Runtime rt1(tiny);
    FT_ASSERT_THROWS(rt1.start(), ErrorCode::Budget);

    Config reserve_zero = device_config(1);
    reserve_zero.vram_reserve_margin = 0.25;
    Runtime rt2(reserve_zero);
    FT_ASSERT_THROWS(rt2.start(), ErrorCode::Budget);

    Config over_free = device_config(1);
    over_free.vram_budget_bytes = 64ull * 1024 * 1024 + kPage;
    Runtime rt3(over_free);
    FT_ASSERT_THROWS(rt3.start(), ErrorCode::Budget);
}

FT_TEST(concurrent_pin_during_vram_eviction_never_evicts_pinned_page) {
    const auto hooks = register_mock();
    Runtime rt(device_config(2));
    rt.start();
    const PageId big = rt.allocate_page(2 * kPage);
    rt.fill_page(big);
    rt.demote_to_host(big);
    const PageId first = rt.allocate_page(kPage);
    rt.fill_page(first);
    const PageId second = rt.allocate_page(kPage);
    rt.fill_page(second);

    std::atomic<bool> once{true};
    hooks->before_device_to_host = [&] {
        if (once.exchange(false)) rt.pin(second, true);
    };
    const std::string promoted = outcome([&] { rt.promote(big); });
    const PageState second_state = rt.metadata(second).state;
    rt.pin(second, false);
    rt.shutdown();

    FT_ASSERT_EQ(promoted, std::string(error_code_name(ErrorCode::Budget)));
    FT_ASSERT_EQ(second_state, PageState::ResidentVram);
}

FT_TEST(demand_bypasses_full_prefetch_queue) {
    const auto hooks = register_mock();
    Config cfg = device_config(4);
    cfg.queue_depth = 1;
    cfg.worker_threads = 1;
    cfg.prefetch_depth = 4;
    Runtime rt(cfg);
    rt.start();

    const PageId blocker = rt.allocate_page(kPage);
    const PageId pf1 = rt.allocate_page(kPage);
    const PageId pf2 = rt.allocate_page(kPage);
    const PageId demand = rt.allocate_page(kPage);
    for (PageId id : {blocker, pf1, pf2, demand}) {
        rt.fill_page(id);
        rt.demote_to_nvme(id);
    }

    Gate gate;
    std::atomic<int> seen{0};
    std::atomic<bool> demand_ran_before_prefetch{false};
    hooks->before_host_to_device = [&] {
        const int idx = seen.fetch_add(1);
        if (idx == 0) {
            gate.arrive_and_wait();
        } else if (idx == 1) {
            demand_ran_before_prefetch.store(
                rt.metadata(demand).state == PageState::LoadingToVram);
        }
    };
    // Queue blocker first (worker picks it up and blocks in H2D), then fill prefetch queue.
    rt.prefetch({blocker});
    gate.await_arrival();
    rt.prefetch({pf1, pf2});

    // Demand must be admitted and dispatched before the queued prefetches.
    auto demand_future = std::async(std::launch::async, [&] {
        return outcome([&] { rt.promote(demand); });
    });
    std::this_thread::sleep_for(100ms);
    gate.open();
    const std::string demand_res = demand_future.get();
    rt.shutdown();
    FT_ASSERT_EQ(demand_res, std::string());
    FT_ASSERT(demand_ran_before_prefetch.load());
}

int main() { return ft_test::run_all("runtime_concurrency"); }
