#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

#include <c10/util/Exception.h>
#include <cuda_runtime.h>

namespace ffpa {

struct FfpaDeviceInfo {
  int major = 0;
  int minor = 0;
  int sm_count = 0;
  int l2_cache_bytes = 0;
  int max_smem_optin = 0;
};

}  // namespace ffpa

namespace ffpa::detail {

inline void check_cuda(cudaError_t err, const char* api) {
  TORCH_CHECK(err == cudaSuccess, "ffpa_attn: ", api,
              " failed: ", static_cast<int>(err), " (", cudaGetErrorName(err),
              ", ", cudaGetErrorString(err), ")");
}

inline FfpaDeviceInfo query_device_info(int device) {
  FfpaDeviceInfo info;
  const auto get_attr = [device](int* out, cudaDeviceAttr attr) {
    check_cuda(cudaDeviceGetAttribute(out, attr, device),
               "cudaDeviceGetAttribute");
  };
  get_attr(&info.major, cudaDevAttrComputeCapabilityMajor);
  get_attr(&info.minor, cudaDevAttrComputeCapabilityMinor);
  get_attr(&info.sm_count, cudaDevAttrMultiProcessorCount);
  get_attr(&info.l2_cache_bytes, cudaDevAttrL2CacheSize);
  get_attr(&info.max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin);
  return info;
}

struct SmemKey {
  const void* ptr = nullptr;
  int device = -1;
  bool operator==(const SmemKey&) const = default;
};

struct SmemKeyHash {
  size_t operator()(const SmemKey& k) const noexcept {
    return (reinterpret_cast<uintptr_t>(k.ptr) >> 4) ^
           (static_cast<size_t>(static_cast<uint32_t>(k.device)) *
            0x9e3779b97f4a7c15ULL);
  }
};

}  // namespace ffpa::detail

namespace ffpa {

// Immutable per-device hardware attributes cached once per process.
// NOTES: Stores only host POD integers (no CUDA handles/tensors), so process
// teardown cannot hit cudaErrorCudartUnloading.
inline const FfpaDeviceInfo& ffpa_get_device_info(int device) {
  static constexpr int kMaxDevices = 64;
  static FfpaDeviceInfo infos[kMaxDevices];
  static std::atomic<bool> ready[kMaxDevices]{};
  static std::mutex init_mu;

  if (device >= 0 && device < kMaxDevices) {
    if (!ready[device].load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(init_mu);
      if (!ready[device].load(std::memory_order_relaxed)) {
        infos[device] = detail::query_device_info(device);
        ready[device].store(true, std::memory_order_release);
      }
    }
    return infos[device];
  }
  static thread_local FfpaDeviceInfo fallback_info;
  fallback_info = detail::query_device_info(device);
  return fallback_info;
}

// Configure cudaFuncAttributeMaxDynamicSharedMemorySize at most once per
// (device, kernel_ptr) for monotonically growing requests (> 48 KiB).
// NOTES: Caller must hold CUDAGuard for `device` because cudaFuncSetAttribute
// applies to the current CUDA device. Cache stores only host POD values.
inline void ffpa_set_dynamic_smem_once_raw(const void* kernel_ptr,
                                           int smem_bytes, int device) {
  static constexpr int kDefaultDynamicSmemBytes = 48 * 1024;
  TORCH_CHECK(kernel_ptr != nullptr, "ffpa_attn: null kernel pointer");
  TORCH_CHECK(smem_bytes >= 0,
              "ffpa_attn: negative dynamic smem size: ", smem_bytes);
  if (smem_bytes <= kDefaultDynamicSmemBytes) {
    return;
  }

  static constexpr int kTlSlots = 64;
  static_assert((kTlSlots & (kTlSlots - 1)) == 0,
                "kTlSlots must be a power of two");
  struct TlEntry {
    const void* ptr = nullptr;
    int device = -1;
    int max_smem = 0;
  };
  static thread_local TlEntry tl_cache[kTlSlots];
  const size_t idx = ((reinterpret_cast<uintptr_t>(kernel_ptr) >> 4) ^
                      static_cast<uintptr_t>(device) * 2654435761u) &
                     (kTlSlots - 1);
  TlEntry& e = tl_cache[idx];
  if (e.ptr == kernel_ptr && e.device == device && e.max_smem >= smem_bytes) {
    return;
  }

  static std::mutex mu;
  static std::unordered_map<detail::SmemKey, int, detail::SmemKeyHash>
      global_cache;
  const detail::SmemKey key{.ptr = kernel_ptr, .device = device};
  std::lock_guard<std::mutex> lock(mu);
  const auto it = global_cache.find(key);
  if (it != global_cache.end() && it->second >= smem_bytes) {
    e = {.ptr = kernel_ptr, .device = device, .max_smem = it->second};
    return;
  }
  detail::check_cuda(
      cudaFuncSetAttribute(
          kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes),
      "cudaFuncSetAttribute");
  global_cache[key] = smem_bytes;
  e = {.ptr = kernel_ptr, .device = device, .max_smem = smem_bytes};
}

template <typename KernelT>
inline void ffpa_set_dynamic_smem_once(KernelT* kernel_ptr, int smem_bytes,
                                       int device) {
  ffpa_set_dynamic_smem_once_raw(reinterpret_cast<const void*>(kernel_ptr),
                                 smem_bytes, device);
}

// 128B-aligned byte-offset planner for single-slab CUDA scratch workspaces.
// NOTES: Pointers returned by ptr_at() are non-owning views valid only for the
// lifetime of the caller's backing torch::Tensor workspace (per-call scoped
// allocation; CUDA-Graph and multi-stream safe with zero persistent VRAM).
struct FfpaScratchArena {
  static constexpr int64_t kAlignBytes = 128;
  static_assert((kAlignBytes & (kAlignBytes - 1)) == 0,
                "kAlignBytes must be a power of two");

  int64_t total_bytes = 0;

  static constexpr int64_t align_up(int64_t n) noexcept {
    return (n + (kAlignBytes - 1)) & ~(kAlignBytes - 1);
  }

  int64_t reserve(int64_t bytes) {
    if (bytes <= 0) {
      return -1;
    }
    constexpr int64_t kMaxBytes = std::numeric_limits<int64_t>::max();
    TORCH_CHECK(total_bytes <= kMaxBytes - (kAlignBytes - 1),
                "ffpa_attn: scratch workspace alignment overflow");
    const int64_t off = align_up(total_bytes);
    TORCH_CHECK(bytes <= kMaxBytes - off,
                "ffpa_attn: scratch workspace size overflow");
    total_bytes = off + bytes;
    return off;
  }

  template <typename T>
  int64_t reserve_elems(int64_t elems) {
    if (elems <= 0) {
      return -1;
    }
    constexpr int64_t kElemSize = static_cast<int64_t>(sizeof(T));
    TORCH_CHECK(elems <= std::numeric_limits<int64_t>::max() / kElemSize,
                "ffpa_attn: scratch element count overflow");
    return reserve(elems * kElemSize);
  }

  template <typename T>
  static inline T* ptr_at(uint8_t* base, int64_t off) noexcept {
    return off < 0 ? nullptr : reinterpret_cast<T*>(base + off);
  }
};

}  // namespace ffpa
