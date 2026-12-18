#pragma once
#include <atomic>

namespace ffpa {

enum class CudaBackendImpl : int {
  AUTO = 0,
  NATIVE = 1,
  TMA = 2,
  CUTE = 3,
  CUTE_TMA = 4,
  // TMA kernel families; ffpa-attn ships sm_120 variants only. Future
  // Hopper/Blackwell-datacenter specialisations get their own entries
  // (e.g. CUTE_TMA_FP8_SM_90).
  CUTE_TMA_FP8_SM_120 = 5,
  CUTE_TMA_FP4_SM_120 = 6,
  // TMA-free cp.async fp8 persist-D family (D<=224), sm_89 target.
  CUTE_FP8_SM_89 = 7,
};

inline constexpr int kCudaBackendImplMax =
    static_cast<int>(CudaBackendImpl::CUTE_FP8_SM_89);

inline std::atomic<CudaBackendImpl>& backend_impl_hint() {
  static std::atomic<CudaBackendImpl> hint{CudaBackendImpl::AUTO};
  return hint;
}

// Per-thread scoped override used by stateless ffpa_attn::_fwd_cuda_v2 so
// concurrent callers never race on the process-global atomic hint and Python
// never calls set_cuda_backend_impl() on the hot path.
// NOTES: Sentinel < 0 inherits the process-global backend_impl_hint() without
// touching thread-local state (used by legacy ffpa_attn::_fwd_cuda).
inline int& tls_backend_impl_override() noexcept {
  static thread_local int override_val = -1;
  return override_val;
}

class ScopedBackendImplHint final {
 public:
  explicit ScopedBackendImplHint(int impl_hint) noexcept
      : active_(impl_hint >= 0) {
    if (active_) {
      int& slot = tls_backend_impl_override();
      prev_ = slot;
      slot = impl_hint;
    }
  }
  ~ScopedBackendImplHint() noexcept {
    if (active_) {
      tls_backend_impl_override() = prev_;
    }
  }
  ScopedBackendImplHint(const ScopedBackendImplHint&) = delete;
  ScopedBackendImplHint& operator=(const ScopedBackendImplHint&) = delete;

 private:
  int prev_ = -1;
  bool active_;
};

inline void set_backend_impl_hint(CudaBackendImpl impl) {
  backend_impl_hint().store(impl, std::memory_order_relaxed);
}

inline CudaBackendImpl get_backend_impl_hint() {
  const int tls_val = tls_backend_impl_override();
  if (tls_val >= 0) {
    return static_cast<CudaBackendImpl>(tls_val);
  }
  return backend_impl_hint().load(std::memory_order_relaxed);
}

}  // namespace ffpa
