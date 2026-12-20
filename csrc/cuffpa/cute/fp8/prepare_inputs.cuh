// Stage-independent fp8 input preprocessing: output allocation, smooth-K
// column mean, Q/K quantize (per-block or per-thread) and the per-channel
// V re-quantize. Shared verbatim by the persist_d / split_d / m4n2 fp8
// launchers (launch/cute_fp8.cuh). Explicitly instantiated once per
// (dtype, kBr, kBc, kHeadDim, kQKInt8) in the generated preprocess TU;
// every other TU sees extern-template declarations from
// generated/fwd_cute_fp8_preprocess.cuh and stops recompiling the
// quantize kernel family per stage variant.
#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>
#include "cute/fp8/input_layout.cuh"
#include "cute/fp8/quantize_fp8.cuh"
#include "cute/fp8/smooth_k.cuh"
#include "cute/fp8/smooth_v.cuh"
#include "device_info.h"
#include "native/utils.cuh"

namespace ffpa_fp8 {

struct Fp8QuantizedInputs {
  // NOTES: Single 128B-aligned backing workspace owning all internal scratch
  // buffers (q8, k8, vt8, q/k/v scales, smooth-K/V partials & means). All raw
  // pointers below are non-owning views valid for the lifetime of `workspace`
  // (released on scope exit; CUDA-Graph & multi-stream safe).
  torch::Tensor workspace;
  void* q8_ptr = nullptr;
  void* k8_ptr = nullptr;
  __nv_fp8_e4m3* vt8_ptr = nullptr;
  float* q_scale_ptr = nullptr;
  float* k_scale_ptr = nullptr;
  float* v_scale_ptr = nullptr;
  // Kernel-facing pointers (null when the corresponding pass is off or
  // softmax_lse is not requested).
  const float* km_f32_ptr = nullptr;
  const float* vm_kernel = nullptr;
};

template <typename kDataType, const int kBr, const int kBc, const int kHeadDim,
          bool kQKInt8>
Fp8QuantizedInputs prepare_fp8_inputs(
    const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V,
    const Fp8InputLayout& Lq, const Fp8InputLayout& Lkv,
    const Fp8InputLayout& Lv, int Nb, int Nh, int Nh_kv, int Nq, int Nkv,
    int n_rb_q, int n_rb_kv, int Nkv_pad, int D_og, bool smooth_k,
    bool qk_per_thread, bool v_per_channel, bool v_smooth_mean, float v_r,
    bool reorg_free, cudaStream_t stream, bool need_lse = true) {
  ffpa::FfpaScratchArena arena;
  const int64_t bh_q = static_cast<int64_t>(Nb) * Nh;
  const int64_t bh_kv = static_cast<int64_t>(Nb) * Nh_kv;
  // Per-thread QK: the Q quantize block is fixed at 128 rows (64
  // scale/block) for every variant -- m4n2's kBr=64 only sizes the
  // attention tile -- while K follows kBc (4 scale/block).
  const int n_rb_q_quant = ffpa::utils::div_ceil(Nq, 128);
  const int64_t q_scale_cols =
      qk_per_thread ? static_cast<int64_t>(n_rb_q_quant) * 64 : n_rb_q;
  const int64_t k_scale_cols =
      qk_per_thread ? static_cast<int64_t>(n_rb_kv) * 4 : n_rb_kv;

  const int64_t off_q8 = arena.reserve(bh_q * Nq * kHeadDim);
  const int64_t off_k8 = arena.reserve(bh_kv * Nkv * kHeadDim);
  const int64_t off_vt8 = arena.reserve(bh_kv * kHeadDim * Nkv_pad);
  const int64_t off_q_scale = arena.reserve_elems<float>(bh_q * q_scale_cols);
  const int64_t off_k_scale = arena.reserve_elems<float>(bh_kv * k_scale_cols);
  // Per-channel V (along D): v_scale is (bh, D) for per-channel, (bh,
  // n_rb_kv) for per-block.
  const int64_t off_v_scale =
      arena.reserve_elems<float>(bh_kv * (v_per_channel ? kHeadDim : n_rb_kv));

  int64_t off_km = -1;
  int64_t off_km_f32 = -1;
  int64_t off_km_partials = -1;
  if (smooth_k) {
    const int mean_chunks = (Nkv + kMeanRowsPerChunk - 1) / kMeanRowsPerChunk;
    off_km = arena.reserve_elems<kDataType>(bh_kv * kHeadDim);
    // km_f32 is only consumed by smooth_k_qk_dot for LSE correction.
    if (need_lse)
      off_km_f32 = arena.reserve_elems<float>(bh_kv * kHeadDim);
    off_km_partials =
        arena.reserve_elems<float>(bh_kv * mean_chunks * kHeadDim);
  }

  int64_t off_v_partials_max = -1;
  int64_t off_v_partials_sum = -1;
  int64_t off_v_partials_min = -1;
  int64_t off_vm = -1;
  if (v_per_channel) {
    const int stats_chunks =
        (Nkv + kVStatsRowsPerChunk - 1) / kVStatsRowsPerChunk;
    off_v_partials_max =
        arena.reserve_elems<float>(bh_kv * stats_chunks * kHeadDim);
    if (v_smooth_mean) {
      off_v_partials_sum =
          arena.reserve_elems<float>(bh_kv * stats_chunks * kHeadDim);
      off_v_partials_min =
          arena.reserve_elems<float>(bh_kv * stats_chunks * kHeadDim);
      off_vm = arena.reserve_elems<float>(bh_kv * kHeadDim);
    }
  }

  const auto opts_u8 =
      torch::TensorOptions().dtype(torch::kUInt8).device(Q.device());
  torch::Tensor workspace = torch::empty({arena.total_bytes}, opts_u8);
  uint8_t* const base = workspace.data_ptr<uint8_t>();

  void* q8_ptr = ffpa::FfpaScratchArena::ptr_at<void>(base, off_q8);
  void* k8_ptr = ffpa::FfpaScratchArena::ptr_at<void>(base, off_k8);
  auto* vt8_ptr = ffpa::FfpaScratchArena::ptr_at<__nv_fp8_e4m3>(base, off_vt8);
  float* q_scale_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_q_scale);
  float* k_scale_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_k_scale);
  float* v_scale_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_v_scale);
  // Per-channel V skips per-block VT quantize (skip_vt=true), so v_scale_quant
  // is never written on that path.
  float* v_scale_quant_ptr = v_per_channel ? nullptr : v_scale_ptr;

  kDataType* km_ptr = ffpa::FfpaScratchArena::ptr_at<kDataType>(base, off_km);
  float* km_f32_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_km_f32);
  float* km_partials_ptr =
      ffpa::FfpaScratchArena::ptr_at<float>(base, off_km_partials);

  const kDataType* q_ptr = reinterpret_cast<const kDataType*>(Q.data_ptr());
  const kDataType* k_ptr = reinterpret_cast<const kDataType*>(K.data_ptr());
  const kDataType* v_ptr = reinterpret_cast<const kDataType*>(V.data_ptr());

  if (smooth_k) {
    // Custom two-stage column mean (~50us) replacing at::mean + fp32 cast
    // (~85us); emits the in-dtype mean and (when need_lse) its fp32 copy.
    launch_kv_mean_sm120<kDataType, kHeadDim>(k_ptr, km_ptr, km_f32_ptr,
                                              km_partials_ptr, Nb, Nh_kv, Nkv,
                                              D_og, stream, &Lkv);
  }
  if (qk_per_thread) {
    launch_quantize_fp8_perthread_qk_sm120<kDataType, kBr, kBc, kHeadDim,
                                           kQKInt8>(
        q_ptr, k_ptr, v_ptr, q8_ptr, k8_ptr, vt8_ptr, q_scale_ptr, k_scale_ptr,
        v_scale_quant_ptr, Nb, Nh, Nh_kv, Nq, Nkv, Nkv_pad, D_og, Lq, Lkv,
        stream, km_ptr, reorg_free, v_per_channel, &Lv);
  } else {
    launch_quantize_fp8_sm120<kDataType, kBr, kBc, kHeadDim, kQKInt8>(
        q_ptr, k_ptr, v_ptr, q8_ptr, k8_ptr, vt8_ptr, q_scale_ptr, k_scale_ptr,
        v_scale_quant_ptr, Nb, Nh, Nh_kv, Nq, Nkv, Nkv_pad, D_og, Lq, Lkv,
        stream, km_ptr, reorg_free, v_per_channel, &Lv);
  }

  // Per-channel V (sage-style): re-quantize V with per-D scale via coalesced
  // stats + quantize/transpose. smooth_v uses sum/max/min for the residual
  // amax; otherwise only max(abs(V)) is needed.
  float* vm_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_vm);
  if (v_per_channel) {
    float* v_partials_sum_ptr =
        ffpa::FfpaScratchArena::ptr_at<float>(base, off_v_partials_sum);
    float* v_partials_max_ptr =
        ffpa::FfpaScratchArena::ptr_at<float>(base, off_v_partials_max);
    float* v_partials_min_ptr =
        ffpa::FfpaScratchArena::ptr_at<float>(base, off_v_partials_min);
    if (v_smooth_mean) {
      launch_quantize_fp8_vt_perchannel_sm120<kDataType, kBr, kBc, kHeadDim,
                                              true>(
          v_ptr, vt8_ptr, v_scale_ptr, vm_ptr, v_partials_sum_ptr,
          v_partials_max_ptr, v_partials_min_ptr, Nb, Nh_kv, Nkv, Nkv_pad,
          stream, D_og, v_r, reorg_free, &Lv);
    } else {
      launch_quantize_fp8_vt_perchannel_sm120<kDataType, kBr, kBc, kHeadDim,
                                              false>(
          v_ptr, vt8_ptr, v_scale_ptr, nullptr, nullptr, v_partials_max_ptr,
          nullptr, Nb, Nh_kv, Nkv, Nkv_pad, stream, D_og, v_r, reorg_free, &Lv);
    }
  }

  return Fp8QuantizedInputs{
      .workspace = std::move(workspace),
      .q8_ptr = q8_ptr,
      .k8_ptr = k8_ptr,
      .vt8_ptr = vt8_ptr,
      .q_scale_ptr = q_scale_ptr,
      .k_scale_ptr = k_scale_ptr,
      .v_scale_ptr = v_scale_ptr,
      .km_f32_ptr = km_f32_ptr,
      .vm_kernel = v_smooth_mean ? vm_ptr : nullptr,
  };
}

}  // namespace ffpa_fp8
