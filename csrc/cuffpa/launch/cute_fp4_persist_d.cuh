#pragma once
// CuTe fp4 persist_d launcher: kernel include + bias plan + variant
// body (`_v`), split out of launch/cute_fp4.cuh so the per-tag
// variant TUs (env.py) preprocess exactly one kernel table.
#include <ATen/cuda/EmptyTensor.h>
#include "launch/common.cuh"
#if defined(ENABLE_FFPA_CUTE_EXT) && defined(ENABLE_FFPA_TMA_EXT)
#include "cute/fp8/smooth_k.cuh"
#include "cute/fp4/quantize_fp4.cuh"
#include "cute/hadamard.cuh"
#include "cute/fp4/delta_s.cuh"
#include "generated/fwd_cute_fp4_preprocess.cuh"  // extern templates
#include "cute/fp4/sm_120/persist_d.cuh"

namespace ffpa {
// Single-source final bias-mode decision per fp4 impl: the wrapper
// dispatch and the variant body both call these, so a demote-rule drift
// fails the variant tag TORCH_CHECK instead of silently mismatching.
// All three read the device smem opt-in (dyn_limit = optin - 256, the
// static barrier-array reserve) at the call site and pass it in.

// persist_d: dense tiles single-buffered; row-broadcast double buffered
// and upgraded to the resident vector (mode 3) when the whole [1,Nkv]
// row fits AND the smem-driven blocks/SM of the base layout stay intact
// (this family is 1 CTA/SM, so the guard only rejects tight D corners).
template <typename kDataType, const int kHeadDim, bool kPvMxfp8>
inline FfpaBiasTilePlan fp4_persist_d_bias_plan(const FfpaBiasParams& bias_p,
                                                int Nb, int Nh, int Nq, int Nkv,
                                                int dyn_limit) {
  using ElementO = std::conditional_t<std::is_same_v<kDataType, __half>,
                                      cutlass::half_t, cutlass::bfloat16_t>;
  using Traits =
      ffpa_fp4::FFPAAttnCuTePersistDFP4Traits<ElementO, kHeadDim, kPvMxfp8>;
  constexpr int kBr = 128;
  constexpr int kBc = 128;
  FfpaBiasTilePlan plan = ffpa_bias_tile_plan_of(bias_p, Nb, Nh, Nq, Nkv);
  const int bias_stages = (plan.mode == 2) ? 2 : 1;
  if ((long long)Traits::kSmemBytes + plan.tile_bytes(kBr, kBc, bias_stages) >
      dyn_limit)
    plan.mode = 0;
  if (plan.mode == 2) {
    const long long kv_pad = (Nkv + kBc - 1) / kBc * kBc;
    const long long base_align = ((long long)Traits::kSmemBytes + 15) & ~15;
    const long long resident = base_align + kv_pad * plan.elem_size;
    if (resident <= dyn_limit && dyn_limit / resident >= dyn_limit / base_align)
      plan.mode = 3;
  }
  return plan;
}

}  // namespace ffpa
// NVFP4 persist-D launcher (D=128). Pipeline: km (two-stage K column mean,
// shared with fp8) -> q_block_mean -> 3 quantize kernels (Q centered by qm,
// K smoothed by km + row-permuted, V transposed) -> delta_s = qm @ (K-km)^T
// - qm.km (GQA broadcast bmm, fp16 domain like sageattn3) -> TMA descriptors
// -> persist_d_ws_fwd_cute_fp4_sm120. Workspaces are 128-padded along
// seqlen; delta_s tail columns zero-fill (masked -inf in-kernel).
// The `_v` suffix = variant body of the variant-TU split: a tag-pinned
// template whose explicit instantiations live in the env.py-generated
// per-tag TUs (fwd_*_cute_fp4_*_p*_b*m*f*.cu); the suffix-less wrapper
// below does the runtime plan -> tag dispatch into these.
// Variant tags: kPvMxfp8 (PV MMA dtype: MXFP8 vs NVFP4), kBiasOn
// (attn_bias tensor present), kBiasPlanMode (bias tile mode: 0 =
// gmem-direct fallback, 1 = dense [kBr,kBc] TMA tile, 2 = row-broadcast
// TMA, 3 = resident row vector), kBias4BytesPerElem (1 = 4-byte fp32
// mask, 0 = 2-byte fp16/bf16 mask). They pin the PV dtype and the bias
// tile mode so each kernel table compiles in its own TU (env.py).
template <typename kDataType, const int kHeadDim, bool kPvMxfp8, int kBiasOn,
          int kBiasPlanMode, int kBias4BytesPerElem>
void launch_cute_fwd_persist_d_fp4_sm120_v(torch::Tensor Q, torch::Tensor K,
                                           torch::Tensor V, torch::Tensor O,
                                           torch::Tensor attn_bias,
                                           torch::Tensor softmax_lse,
                                           int causal, double softmax_scale,
                                           int q_start_row, bool fp4_hadamard,
                                           bool fp4_smooth_v) {
  using namespace cute;
  constexpr int kBr = 128;
  constexpr int kBc = 128;
  constexpr int kNumThreads = 384;

  using ElementO = std::conditional_t<std::is_same_v<kDataType, __half>,
                                      cutlass::half_t, cutlass::bfloat16_t>;
  using Traits =
      ffpa_fp4::FFPAAttnCuTePersistDFP4Traits<ElementO, kHeadDim, kPvMxfp8>;
  const int dev_id = Q.get_device();
  const ffpa::FfpaDeviceInfo& dev_info = ffpa::ffpa_get_device_info(dev_id);
  FfpaBiasParams bias{};
  int bias_on = 0;
  if constexpr (kBiasOn != 0) {
    bias = ffpa_bias_params_of(attn_bias, Q, K);
    bias_on = bias.ptr != nullptr ? 1 : 0;
  } else {
    TORCH_CHECK(attn_bias.numel() == 0, "ffpa_attn: fp4 persist_d D=", kHeadDim,
                " variant tag mismatch (expected no bias)");
  }
  using Element = typename Traits::Element;
  using ElementSF = typename Traits::ElementSF;
  using ElementPV = typename Traits::ElementPV;
  using ElementSFV = typename Traits::ElementSFV;
  using SmemLayoutQ = typename Traits::SmemLayoutQ;
  using SmemLayoutK = typename Traits::SmemLayoutK;
  using SmemLayoutVt = typename Traits::SmemLayoutVt;
  using SmemLayoutSFQ = typename Traits::SmemLayoutSFQ;
  using SmemLayoutSFK = typename Traits::SmemLayoutSFK;
  using SmemLayoutSFVt = typename Traits::SmemLayoutSFVt;
  using SmemLayoutDS = typename Traits::SmemLayoutDS;
  using SmemLayoutO = typename Traits::SmemLayoutO;
  using SmemLayoutAtomDS = typename Traits::SmemLayoutAtomDS;
  using BlkScaledConfig = typename Traits::BlkScaledConfig;
  using BlkScaledConfigV = typename Traits::BlkScaledConfigV;

  const int Nb = Q.size(0);
  const int Nh = Q.size(1);
  const int Nh_kv = K.size(1);
  const int Nq = Q.size(2);
  const int Nkv = K.size(2);
  const int Nq_pad = utils::div_ceil(Nq, kBr) * kBr;
  const int Nkv_pad = utils::div_ceil(Nkv, kBc) * kBc;
  const int Mb = Nq_pad / kBr;
  const int Tc = Nkv_pad / kBc;
  const int total_q_rows = Nb * Nh * Nq;
  const float scale = static_cast<float>(softmax_scale);
  const bool need_lse = softmax_lse.numel() > 0;

  const c10::cuda::OptionalCUDAGuard device_guard(Q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // fp4_hadamard: rotate Q/K before the preprocessing chain. Exact in fp32
  // math (H orthogonal); only moves where quantization noise lands. The
  // rotated copies are kHeadDim-wide (rotated zero pad cols stored), so all
  // downstream consumers stay in one rotated domain; V and the hybrid
  // stage-1 (fp16, earlier in dispatch) are untouched.
  // Fused-hadamard path (pow2 D): rows are rotated inside the quantize
  // kernel; Q/K stay unrotated, mean/delta_s run in the unrotated domain
  // (WHT is linear, H H^T = I), and the attention kernel gets WHT-pre-
  // rotated qm/km copies for its lse correction. Non-pow2 D keeps the
  // standalone pre-rotation kernels.
  constexpr bool kFuseWht = (kHeadDim & (kHeadDim - 1)) == 0 && kHeadDim <= 512;
  const bool fused_wht = fp4_hadamard && kFuseWht;
  if (fp4_hadamard && !fused_wht) {
    // WHT pre-rotation needs BHND-packed rows; materialize NHD-family views.
    if (!Q.is_contiguous())
      Q = Q.contiguous();
    if (!K.is_contiguous())
      K = K.contiguous();
    Q = ffpa::apply_wht_qk_sm120<kDataType, kHeadDim>(Q);
    K = ffpa::apply_wht_qk_sm120<kDataType, kHeadDim>(K);
  }
  const kDataType* k_ptr = reinterpret_cast<const kDataType*>(K.data_ptr());
  // NHD (BNHD) permute views — including strided fused-QKV chunk rows —
  // are consumed natively by the pre-kernels.
  const ffpa_fp8::Fp8InputLayout Lkv =
      ffpa_layout_of(K, Nkv, K.size(3), /*allow_strided_rows=*/true);
  const ffpa_fp8::Fp8InputLayout Lv =
      ffpa_layout_of(V, Nkv, V.size(3), /*allow_strided_rows=*/true);

  // D <= 128 quantizes Q/K/V in a single launch that also emits qm (fp32
  // + in-dtype) and qkm = dot(qm_h, km_h) inside the Q-tile blocks,
  // replacing q_mean + the three quantize launches + qm cast + torch::matmul
  // (and the qm_rot WHT under hadamard), all backed by ONE arena allocation.
  // Larger head dims keep the separate quantize chain below.
  constexpr bool fused_qkv = kHeadDim <= 128;

  // NOTES: Backing storage must outlive the attention kernel launch below
  // (non-owning raw pointers feed the pre-kernels and TMA descriptors).
  // On the D <= 128 hot path, `backing` is a single torch::Tensor slab (1
  // destructor instead of 15 separate handles).
  struct SeparateScratch {
    torch::Tensor q4, sfq, k4, sfk, vt4, sfvt, qm, km_h, km_f32, qm_h, qkm,
        delta_s, vm_v, km_rot_f32, qm_rot;
  };
  std::conditional_t<fused_qkv, torch::Tensor, SeparateScratch> backing;
  uint8_t* q4_ptr = nullptr;
  uint8_t* sfq_ptr = nullptr;
  uint8_t* k4_ptr = nullptr;
  uint8_t* sfk_ptr = nullptr;
  uint8_t* vt4_ptr = nullptr;
  uint8_t* sfvt_ptr = nullptr;
  float* qm_ptr = nullptr;
  float* km_f32_ptr = nullptr;
  float* delta_s_ptr = nullptr;
  float* vm_v_ptr = nullptr;
  float* km_rot_ptr = nullptr;
  float* qm_rot_ptr = nullptr;

  if constexpr (fused_qkv) {
    const int64_t bh_q = static_cast<int64_t>(Nb) * Nh;
    const int64_t bh_kv = static_cast<int64_t>(Nb) * Nh_kv;
    const int mean_chunks =
        (Nkv + ffpa_fp8::kMeanRowsPerChunk - 1) / ffpa_fp8::kMeanRowsPerChunk;
    ffpa::FfpaScratchArena arena;
    const int64_t off_q4 = arena.reserve(bh_q * Nq_pad * (kHeadDim / 2));
    const int64_t off_sfq = arena.reserve(bh_q * Nq_pad * (kHeadDim / 16));
    const int64_t off_k4 = arena.reserve(bh_kv * Nkv_pad * (kHeadDim / 2));
    const int64_t off_sfk = arena.reserve(bh_kv * Nkv_pad * (kHeadDim / 16));
    const int64_t off_vt4 =
        arena.reserve(bh_kv * kHeadDim * (Nkv_pad / (kPvMxfp8 ? 1 : 2)));
    const int64_t off_sfvt =
        arena.reserve(bh_kv * kHeadDim * (Nkv_pad / (kPvMxfp8 ? 32 : 16)));
    // qm_f32 and qm_rot are only consumed by smooth_lse when LSE is requested
    // (mutually exclusive: fused_wht consumes qm_rot, non-WHT consumes qm_f32).
    const int64_t off_qm =
        (need_lse && !fused_wht)
            ? arena.reserve_elems<float>(bh_q * Mb * kHeadDim)
            : -1;
    const int64_t off_km_h = arena.reserve_elems<kDataType>(bh_kv * kHeadDim);
    const int64_t off_km_f32 = arena.reserve_elems<float>(bh_kv * kHeadDim);
    // Reused sequentially on the same stream for both km_partials and
    // vm_partials.
    const int64_t off_mean_partials =
        arena.reserve_elems<float>(bh_kv * mean_chunks * kHeadDim);
    const int64_t off_qm_h =
        arena.reserve_elems<kDataType>(bh_q * Mb * kHeadDim);
    const int64_t off_qkm = arena.reserve_elems<kDataType>(bh_q * Mb);
    // delta_s stored in the input dtype (2 bytes); producer warp expands to
    // FP32 in shared memory so sDS and consumer addressing stay unchanged.
    const int64_t off_delta_s =
        arena.reserve_elems<kDataType>(bh_q * Mb * Nkv_pad);
    const int64_t off_vm_v =
        fp4_smooth_v ? arena.reserve_elems<float>(bh_kv * kHeadDim) : -1;
    const int64_t off_km_rot =
        fused_wht ? arena.reserve_elems<float>(bh_kv * kHeadDim) : -1;
    const int64_t off_qm_rot =
        (fused_wht && need_lse)
            ? arena.reserve_elems<float>(bh_q * Mb * kHeadDim)
            : -1;

    torch::Tensor& slab = backing;
    slab = at::detail::empty_cuda({arena.total_bytes}, at::ScalarType::Byte,
                                  Q.device(), std::nullopt);
    uint8_t* const base = slab.data_ptr<uint8_t>();
    q4_ptr = ffpa::FfpaScratchArena::ptr_at<uint8_t>(base, off_q4);
    sfq_ptr = ffpa::FfpaScratchArena::ptr_at<uint8_t>(base, off_sfq);
    k4_ptr = ffpa::FfpaScratchArena::ptr_at<uint8_t>(base, off_k4);
    sfk_ptr = ffpa::FfpaScratchArena::ptr_at<uint8_t>(base, off_sfk);
    vt4_ptr = ffpa::FfpaScratchArena::ptr_at<uint8_t>(base, off_vt4);
    sfvt_ptr = ffpa::FfpaScratchArena::ptr_at<uint8_t>(base, off_sfvt);
    qm_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_qm);
    kDataType* km_h_ptr =
        ffpa::FfpaScratchArena::ptr_at<kDataType>(base, off_km_h);
    km_f32_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_km_f32);
    float* mean_partials_ptr =
        ffpa::FfpaScratchArena::ptr_at<float>(base, off_mean_partials);
    kDataType* qm_h_ptr =
        ffpa::FfpaScratchArena::ptr_at<kDataType>(base, off_qm_h);
    kDataType* qkm_ptr =
        ffpa::FfpaScratchArena::ptr_at<kDataType>(base, off_qkm);
    delta_s_ptr = reinterpret_cast<float*>(
        ffpa::FfpaScratchArena::ptr_at<kDataType>(base, off_delta_s));
    vm_v_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_vm_v);
    km_rot_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_km_rot);
    qm_rot_ptr = ffpa::FfpaScratchArena::ptr_at<float>(base, off_qm_rot);

    // 1/16 uniform subsample mean of K (km only enters softmax-shift and LSE
    // corrections, both exact for any km); keep full-row mean under fused_wht.
    ffpa_fp8::launch_kv_mean_sm120<kDataType, kHeadDim>(
        k_ptr, km_h_ptr, km_f32_ptr, mean_partials_ptr, Nb, Nh_kv, Nkv,
        static_cast<int>(K.size(3)), stream, &Lkv,
        (Nkv >= 4096 && !fused_wht) ? 16 : 1);
    if (fused_wht) {
      ffpa::apply_wht_f32_rows_raw_sm120<kHeadDim>(km_f32_ptr, km_rot_ptr,
                                                   bh_kv, stream);
    }
    if (fp4_smooth_v) {
      ffpa_fp8::launch_kv_mean_sm120<kDataType, kHeadDim>(
          reinterpret_cast<const kDataType*>(V.data_ptr()), nullptr, vm_v_ptr,
          mean_partials_ptr, Nb, Nh_kv, Nkv, static_cast<int>(V.size(3)),
          stream, &Lv);
    }
    ffpa_fp4::launch_fp4_quant_qkv_fused_sm120<kHeadDim>(
        ffpa_fp4::Fp4QuantQkvFusedArgs{
            .dtype = Q.scalar_type(),
            .q_in = Q.data_ptr(),
            .q_out = q4_ptr,
            .q_sf = sfq_ptr,
            .qm_f32 = qm_ptr,
            .qm_h = qm_h_ptr,
            .qm_rot = qm_rot_ptr,
            .km_h = km_h_ptr,
            .qkm_out = qkm_ptr,
            .km = fused_wht ? km_rot_ptr : km_f32_ptr,
            .k_in = K.data_ptr(),
            .k_out = k4_ptr,
            .k_sf = sfk_ptr,
            .vm = vm_v_ptr,
            .v_in = V.data_ptr(),
            .v_out = vt4_ptr,
            .v_sf = sfvt_ptr,
            .Nb = Nb,
            .Nh = Nh,
            .Nh_kv = Nh_kv,
            .Nq = Nq,
            .Nkv = Nkv,
            .d_og = static_cast<int>(Q.size(3)),
            .q_s_b = Q.stride(0),
            .q_s_h = Q.stride(1),
            .q_s_n = Q.stride(2),
            .k_s_b = K.stride(0),
            .k_s_h = K.stride(1),
            .k_s_n = K.stride(2),
            .v_s_b = V.stride(0),
            .v_s_h = V.stride(1),
            .v_s_n = V.stride(2),
            .q_pad = Nq_pad,
            .kv_pad = Nkv_pad,
            .hadamard = fused_wht,
            .pv_mxfp8 = kPvMxfp8,
            .stream = stream,
        });
    ffpa_fp4::launch_fp4_delta_s_impl_sm120<kDataType, kHeadDim, kDataType>(
        qm_h_ptr, k_ptr, qkm_ptr, reinterpret_cast<kDataType*>(delta_s_ptr), Nb,
        Nh, Nh_kv, Mb, Nkv, Nkv_pad, static_cast<int>(K.size(3)), stream, &Lkv,
        causal ? 1 : 0, q_start_row, dev_id);
  } else {
    SeparateScratch& s = backing;
    const int group = Nh / Nh_kv;
    const auto opts_u8 =
        torch::TensorOptions().dtype(torch::kUInt8).device(Q.device());
    const auto opts_f32 =
        torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
    s.q4 = torch::empty({Nb, Nh, Nq_pad, kHeadDim / 2}, opts_u8);
    s.sfq = torch::empty({Nb, Nh, Nq_pad, kHeadDim / 16}, opts_u8);
    s.k4 = torch::empty({Nb, Nh_kv, Nkv_pad, kHeadDim / 2}, opts_u8);
    s.sfk = torch::empty({Nb, Nh_kv, Nkv_pad, kHeadDim / 16}, opts_u8);
    s.vt4 = torch::empty({Nb, Nh_kv, kHeadDim, Nkv_pad / (kPvMxfp8 ? 1 : 2)},
                         opts_u8);
    s.sfvt = torch::empty({Nb, Nh_kv, kHeadDim, Nkv_pad / (kPvMxfp8 ? 32 : 16)},
                          opts_u8);
    s.qm = torch::empty({Nb, Nh, Mb, kHeadDim}, opts_f32);

    // Quantize kernels take (B,S,H,D)-strided inputs; pass the (B,H,N,D)
    // tensors as (B,N,H,D) views (strides only, no copy).
    auto Q_t = Q.transpose(1, 2);
    auto K_t = K.transpose(1, 2);
    auto V_t = V.transpose(1, 2);

    // [smooth Q - always on, mandatory for fp4 accuracy] per-128-row-block
    // Q mean: quantize bias (sub_qm) + the rank-1 delta_s/qkm terms.
    // Hoisted above the K chain so the qkm dot below only waits on the
    // small km kernels; the launch order targets L2 reuse (see the
    // quantize section).
    ffpa_fp4::launch_fp4_q_block_mean_sm120<kHeadDim>(Q_t, s.qm);
    if (fused_wht)
      s.qm_rot = ffpa::apply_wht_f32_rows_sm120<kHeadDim>(s.qm);

    // [smooth K - always on, mandatory for fp4 accuracy] per-(b,hkv) K column
    // mean: km_h/km_f32. Consumed as the quantize bias (sub_km) and by the
    // lse correction; delta_s restores the exact scores (see the kernel
    // header). Shared two-stage kernel from the fp8 path.
    s.km_h = torch::empty({Nb * Nh_kv, kHeadDim}, K.options());
    s.km_f32 = torch::empty({Nb * Nh_kv, kHeadDim}, opts_f32);
    {
      const int mean_chunks =
          (Nkv + ffpa_fp8::kMeanRowsPerChunk - 1) / ffpa_fp8::kMeanRowsPerChunk;
      torch::Tensor km_partials =
          torch::empty({Nb * Nh_kv, mean_chunks, kHeadDim}, opts_f32);
      ffpa_fp8::launch_kv_mean_sm120<kDataType, kHeadDim>(
          k_ptr, reinterpret_cast<kDataType*>(s.km_h.data_ptr()),
          s.km_f32.data_ptr<float>(), km_partials.data_ptr<float>(), Nb, Nh_kv,
          Nkv, static_cast<int>(K.size(3)), stream, &Lkv);
    }
    if (fused_wht)
      s.km_rot_f32 = ffpa::apply_wht_f32_rows_sm120<kHeadDim>(s.km_f32);

    // Launch order targets L2 reuse (96MB L2 vs ~67MB per input tensor): the
    // K chain km -> qkm -> K-quant -> delta_s keeps all four K touches back
    // to back, vm -> V-quant pairs the V reads, and Q-quant (the 2nd Q read)
    // runs last, where its L2 copy has aged out anyway. The fused path gets
    // the same locality for free: vm/km run right before the single launch
    // that re-reads all three tensors.
    s.qm_h = s.qm.to(Q.dtype());
    if (fused_wht) {
      // pow2-only WHT-fused variant; fused_wht is false for non-pow2 D
      // (standalone pre-rotated path), keep it uninstantiated there.
      if constexpr (kFuseWht)
        ffpa_fp4::launch_fp4_quant_k_wht_sm120<kHeadDim>(
            K_t, s.k4, s.sfk, s.km_rot_f32.view({Nb, Nh_kv, kHeadDim}),
            Nkv_pad);
    } else {
      ffpa_fp4::launch_fp4_quant_k_sm120<kHeadDim>(
          K_t, s.k4, s.sfk, s.km_f32.view({Nb, Nh_kv, kHeadDim}), Nkv_pad,
          /*sub_km=*/true);
    }
    s.qkm = torch::matmul(s.qm_h.view({Nb, Nh_kv, group, Mb, kHeadDim}),
                          s.km_h.view({Nb, Nh_kv, 1, kHeadDim, 1}))
                .reshape({Nb, Nh, Mb});

    // delta_s per 128-row Q block via the identity qm@(K-km)^T ==
    // qm@K^T - qm.km^T (2-byte out in Q.dtype, tail columns zero-filled;
    // producer warp expands it to FP32 in sDS). GQA broadcasts shared K heads.
    s.delta_s = torch::empty(
        {Nb, Nh, Mb, Nkv_pad},
        torch::TensorOptions().dtype(Q.dtype()).device(Q.device()));
    ffpa_fp4::launch_fp4_delta_s_impl_sm120<kDataType, kHeadDim, kDataType>(
        reinterpret_cast<const kDataType*>(s.qm_h.data_ptr()), k_ptr,
        reinterpret_cast<const kDataType*>(s.qkm.data_ptr()),
        reinterpret_cast<kDataType*>(s.delta_s.data_ptr()), Nb, Nh, Nh_kv, Mb,
        Nkv, Nkv_pad, static_cast<int>(K.size(3)), stream, &Lkv, causal ? 1 : 0,
        q_start_row, dev_id);

    // smooth_v: per-(b,hkv) V column mean. The attention kernel computes,
    // in exact math,
    //   O_i = sum_j P_ij V_j / sum_j P_ij,
    // and with V_j = Vhat_j + vm (vm constant per (b,hkv,d) column),
    //   O_i = [sum_j P_ij Vhat_j / sum_j P_ij] + vm,
    // so quantizing the residual Vhat and adding vm back in the epilogue is
    // exactly equivalent while shrinking the quantized dynamic range. The
    // chain: launch_kv_mean_sm120 (generic column-mean kernels shared with
    // the fp8 smooth_k path; km=nullptr skips the in-dtype copy) -> subtract
    // inside the V^T quantize kernel -> epilogue add-back after the softmax
    // normalize. Contrast with K-smoothing: K-mean subtraction changes the
    // scores, which stays exact only through softmax shift invariance plus
    // the delta_s/lse corrections; V-mean subtraction never touches the
    // scores at all.
    if (fp4_smooth_v) {
      s.vm_v = torch::empty({Nb, Nh_kv, kHeadDim}, opts_f32);
      const int v_mean_chunks =
          (Nkv + ffpa_fp8::kMeanRowsPerChunk - 1) / ffpa_fp8::kMeanRowsPerChunk;
      torch::Tensor vm_partials =
          torch::empty({Nb * Nh_kv, v_mean_chunks, kHeadDim}, opts_f32);
      ffpa_fp8::launch_kv_mean_sm120<kDataType, kHeadDim>(
          reinterpret_cast<const kDataType*>(V.data_ptr()), nullptr,
          s.vm_v.data_ptr<float>(), vm_partials.data_ptr<float>(), Nb, Nh_kv,
          Nkv, static_cast<int>(V.size(3)), stream, &Lv);
    }
    if constexpr (kPvMxfp8)
      ffpa_fp4::launch_mxfp8_quant_vt_sm120<kHeadDim>(V_t, s.vt4, s.sfvt,
                                                      Nkv_pad, s.vm_v);
    else
      ffpa_fp4::launch_fp4_quant_vt_sm120<kHeadDim>(V_t, s.vt4, s.sfvt, Nkv_pad,
                                                    s.vm_v);

    if (fused_wht) {
      // pow2-only WHT-fused variant (see the K quantize site above).
      if constexpr (kFuseWht)
        ffpa_fp4::launch_fp4_quant_q_wht_sm120<kHeadDim>(Q_t, s.q4, s.sfq,
                                                         s.qm_rot, Nq_pad);
    } else {
      ffpa_fp4::launch_fp4_quant_q_sm120<kHeadDim>(Q_t, s.q4, s.sfq, s.qm,
                                                   Nq_pad, /*sub_qm=*/true);
    }

    q4_ptr = s.q4.data_ptr<uint8_t>();
    sfq_ptr = s.sfq.data_ptr<uint8_t>();
    k4_ptr = s.k4.data_ptr<uint8_t>();
    sfk_ptr = s.sfk.data_ptr<uint8_t>();
    vt4_ptr = s.vt4.data_ptr<uint8_t>();
    sfvt_ptr = s.sfvt.data_ptr<uint8_t>();
    qm_ptr = s.qm.data_ptr<float>();
    km_f32_ptr = s.km_f32.data_ptr<float>();
    delta_s_ptr = reinterpret_cast<float*>(s.delta_s.data_ptr());
    vm_v_ptr = fp4_smooth_v ? s.vm_v.data_ptr<float>() : nullptr;
    km_rot_ptr = fused_wht ? s.km_rot_f32.data_ptr<float>() : nullptr;
    qm_rot_ptr = fused_wht ? s.qm_rot.data_ptr<float>() : nullptr;
  }

  const long total_q_pad = (long)Nb * Nh * Nq_pad;
  const long total_kv_pad = (long)Nb * Nh_kv * Nkv_pad;
  const long d_total = (long)Nb * Nh_kv * kHeadDim;
  auto gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(q4_ptr)),
                        make_shape(total_q_pad, Int<kHeadDim>{}),
                        make_stride(Int<kHeadDim>{}, _1{}));
  auto tma_q = make_tma_copy(SM90_TMA_LOAD{}, gQ, SmemLayoutQ{},
                             Shape<Int<kBr>, Int<kHeadDim>>{}, _1{});
  auto gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(k4_ptr)),
                        make_shape(total_kv_pad, Int<kHeadDim>{}),
                        make_stride(Int<kHeadDim>{}, _1{}));
  auto tma_k = make_tma_copy(SM90_TMA_LOAD{}, gK, SmemLayoutK{}(_, _, _0{}),
                             Shape<Int<kBc>, Int<kHeadDim>>{}, _1{});
  auto gV =
      make_tensor(make_gmem_ptr(reinterpret_cast<ElementPV*>(vt4_ptr)),
                  make_shape(d_total, Nkv_pad), make_stride(Nkv_pad, _1{}));
  auto tma_v = make_tma_copy(SM90_TMA_LOAD{}, gV, SmemLayoutVt{}(_, _, _0{}),
                             Shape<Int<kHeadDim>, Int<kBc>>{}, _1{});
  // BHND-packed O is flat [total_q_rows, D] with the per-(batch,head)
  // origin injected via domain_offset in the kernel; NHD (diffusers BNHD
  // packed) O, detected by storage, is flat [Nb*Nq, Nh*kHeadDim] with the
  // head selecting the column tile. Both branches use dynamic int64
  // extents/strides so TmaO has a single type and the kernel takes a
  // runtime nhd_out branch.
  const bool nhd_out = ffpa_is_nhd_view(O);
  auto gO = nhd_out
                ? make_tensor(
                      make_gmem_ptr(reinterpret_cast<ElementO*>(O.data_ptr())),
                      make_shape((int64_t)Nb * Nq, (int64_t)Nh * kHeadDim),
                      make_stride((int64_t)Nh * kHeadDim, _1{}))
                : make_tensor(
                      make_gmem_ptr(reinterpret_cast<ElementO*>(O.data_ptr())),
                      make_shape((int64_t)total_q_rows, (int64_t)kHeadDim),
                      make_stride((int64_t)kHeadDim, _1{}));
  auto tma_o = make_tma_copy(SM90_TMA_STORE{}, gO, SmemLayoutO{},
                             Shape<Int<kBr>, Int<kHeadDim>>{}, _1{});

  auto layout_SFQ = BlkScaledConfig::tile_atom_to_shape_SFQKV(
      make_shape(Nq_pad, Int<kHeadDim>{}, Nh, Nb));
  auto mSFQ = make_tensor(make_gmem_ptr(reinterpret_cast<ElementSF*>(sfq_ptr)),
                          layout_SFQ);
  auto tma_sfq =
      make_tma_copy<uint16_t>(SM90_TMA_LOAD{}, mSFQ, SmemLayoutSFQ{},
                              Shape<Int<kBr>, Int<kHeadDim>>{}, _1{});
  auto layout_SFK = BlkScaledConfig::tile_atom_to_shape_SFQKV(
      make_shape(Nkv_pad, Int<kHeadDim>{}, Nh_kv, Nb));
  auto mSFK = make_tensor(make_gmem_ptr(reinterpret_cast<ElementSF*>(sfk_ptr)),
                          layout_SFK);
  auto tma_sfk = make_tma_copy<uint16_t>(
      SM90_TMA_LOAD{}, mSFK, SmemLayoutSFK{}(_, _, _0{}),
      Shape<Int<kBc>, Int<kHeadDim>>{}, _1{});
  auto layout_SFVt = BlkScaledConfigV::tile_atom_to_shape_SFVt(
      make_shape(Int<kHeadDim>{}, Nkv_pad, Nh_kv, Nb));
  auto mSFVt = make_tensor(
      make_gmem_ptr(reinterpret_cast<ElementSFV*>(sfvt_ptr)), layout_SFVt);
  auto tma_sfvt = make_tma_copy<uint16_t>(
      SM90_TMA_LOAD{}, mSFVt, SmemLayoutSFVt{}(_, _, _0{}),
      Shape<Int<kHeadDim>, Int<kBc>>{}, _1{});
  // DS is loaded by producer warp 1 from ds_data (2-byte input dtype) and
  // expanded to FP32 sDS, not by TMA; keep the original float-typed dummy TMA
  // descriptor only so TmaDS and kernel parameter offsets stay unchanged.
  // int64 extents: tile_to_shape/make_ordered_layout accumulate the block
  // strides as products of these extents in their own integer type. With
  // int32 the batch-mode stride Nkv_pad * (Nq_pad/kBr) * Nh overflows
  // INT32_MAX for long sequences (e.g. ~70k tokens at Nh=56, a 10s 768x1344
  // MiniMax-H3 clip), wraps negative and trips the CUTLASS TMA assertion
  // (gmem_prob_stride[4] < 2^40) inside make_tma_copy_desc.
  auto layout_DS = tile_to_shape(
      SmemLayoutAtomDS{},
      make_shape(int64_t(Nq_pad), int64_t(Nkv_pad), int64_t(Nh), int64_t(Nb)),
      Step<_2, _1, _3, _4>{});
  auto mDS = make_tensor(make_gmem_ptr(delta_s_ptr), layout_DS);
  auto tma_ds = make_tma_copy(SM90_TMA_LOAD{}, mDS, SmemLayoutDS{}(_, _, _0{}),
                              Shape<Int<kBr>, Int<kBc>>{}, _1{});

  // PC-0-1 bias tile plan: single-source helper (the wrapper dispatch
  // calls it too); the tags below must match or the CHECK fires.
  TORCH_CHECK(q_start_row >= 0 && q_start_row < Nq,
              "ffpa_attn: q_start_row must be in [0, Nq)");
  TORCH_CHECK(q_start_row % kBr == 0,
              "ffpa_attn: q_start_row must be a multiple of kBr=128");
  const int dyn_limit = dev_info.max_smem_optin - 256;
  FfpaBiasTilePlan bias_plan{};
  if constexpr (kBiasOn != 0) {
    if (bias.ptr != nullptr) {
      FfpaBiasParams bias_p{bias.ptr,      bias.dtype,    bias.stride_b,
                            bias.stride_h, bias.stride_m, bias.stride_n};
      bias_plan = ffpa::fp4_persist_d_bias_plan<kDataType, kHeadDim, kPvMxfp8>(
          bias_p, Nb, Nh, Nq, Nkv, dyn_limit);
    }
  }
  TORCH_CHECK(kBiasOn == bias_on &&
                  kBiasPlanMode == (bias_on ? bias_plan.mode : 0) &&
                  kBias4BytesPerElem ==
                      ((kBiasPlanMode != 0 && bias.dtype == 3) ? 1 : 0),
              "ffpa_attn: fp4 persist_d D=", kHeadDim,
              " variant tag mismatch (wrapper dispatch vs plan)");
  const int bias_stages = (bias_plan.mode == 2) ? 2 : 1;
  [[maybe_unused]] const auto make_tma_bias = [&](auto mode_c, auto b4_c) {
    constexpr int kBiasModeT = decltype(mode_c)::value;
    constexpr int kBias4B = decltype(b4_c)::value;
    constexpr int bias_cols = kBc * (kBias4B ? 2 : 1);
    // The descriptor is live only when the template mode matches the plan
    // (mode 2 then spans the real [m_total, Nkv] plane); every other
    // combination is a never-issued dummy, where bias_cols keeps the TMA
    // descriptor's 16B outer-stride assert satisfied.
    const bool bias_desc_live = bias_plan.mode == kBiasModeT;
    const int64_t plane_rows =
        bias_desc_live ? (int64_t)bias_plan.m_total : (int64_t)1;
    const int64_t plane_cols =
        (int64_t)std::max<long long>(Nkv, 1) * (kBias4B ? 2 : 1);
    const int64_t plane_row_stride =
        bias_desc_live
            ? (kBiasModeT == 1 ? (int64_t)bias.stride_m * (kBias4B ? 2 : 1)
                               : plane_cols)
            : (int64_t)bias_cols;
    // mode 0 (any demote reason, incl. an unaligned mask ptr) never issues:
    // point every descriptor at the anchor so the 16B address assert holds.
    const uint16_t* bias_desc_base =
        bias_plan.mode != 0 ? reinterpret_cast<const uint16_t*>(bias.ptr)
                            : &kBiasDummyAnchor;
    auto gB = make_tensor(make_gmem_ptr(bias_desc_base),
                          make_shape(plane_rows, plane_cols),
                          make_stride(plane_row_stride, _1{}));
    auto sB = [&] {
      if constexpr (kBiasModeT == 1)
        return Layout<Shape<Int<kBr>, Int<bias_cols>>,
                      Stride<Int<bias_cols>, _1>>{};
      else
        return Layout<Shape<_1, Int<bias_cols>>, Stride<Int<bias_cols>, _1>>{};
    }();
    return make_tma_copy(SM90_TMA_LOAD{}, gB, sB, shape(sB), _1{});
  };
  // NOTES: CUtensorMap is a device-independent 64B host POD struct (no CUDA
  // handle/allocation), so caching the dummy descriptor once avoids 4x
  // cuTensorMapEncodeTiled per bias-free forward and is CUDA-Graph safe.
  [[maybe_unused]] const auto get_dummy_tma_bias =
      [](auto b4_c) -> const auto& {
    constexpr int kBias4B = decltype(b4_c)::value;
    constexpr int bias_cols = kBc * (kBias4B ? 2 : 1);
    static const auto kDummy = [] {
      auto gB = make_tensor(make_gmem_ptr(&kBiasDummyAnchor),
                            make_shape(int64_t{1}, int64_t{bias_cols}),
                            make_stride(int64_t{bias_cols}, _1{}));
      auto sB = Layout<Shape<_1, Int<bias_cols>>, Stride<Int<bias_cols>, _1>>{};
      return make_tma_copy(SM90_TMA_LOAD{}, gB, sB, shape(sB), _1{});
    }();
    return kDummy;
  };
  const int kSmemBytes =
      (int)(((long long)Traits::kSmemBytes + 15) & ~15) +
      (kBiasOn == 0 ? 0
                    : (int)((bias_plan.mode == 3)
                                ? ((long long)(Nkv + kBc - 1) / kBc * kBc) *
                                      bias_plan.elem_size
                                : bias_plan.tile_bytes(kBr, kBc, bias_stages)));
  TORCH_CHECK(kSmemBytes <= dyn_limit, "ffpa_attn: fp4 persist_d D=", kHeadDim,
              " needs ", kSmemBytes, "B smem, device opt-in allows ", dyn_limit,
              " (static reserved 256B)");
  float* softmax_lse_ptr = need_lse ? softmax_lse.data_ptr<float>() : nullptr;
  auto O_ptr = reinterpret_cast<ElementO*>(O.data_ptr());
  const dim3 block(kNumThreads, 1, 1);
  // Grid dispatch: one CTA per work (num_ctas == total_work; mb below must
  // equal the kernel's MB formula), so the kernel's grid-strided work loop
  // runs exactly one iteration per CTA. This avoids tail-wave straggler
  // imbalance on causal and removes cross-work epilogue/Q-TMA serialization
  // and static grid-stride work-count skew on dense and cross shapes (final-
  // stack A/B vs persistent 110-CTA dense grid: +0.3-0.5% on large dense;
  // official bench med self_32k 1.0517->1.0542, gqa_32k 1.0502->1.0543).
  const int mb = (Nq - q_start_row + kBr - 1) / kBr;
  const int total_work = mb * Nb * Nh;
  const int num_ctas = total_work;
  const dim3 grid(num_ctas, 1, 1);
  const auto launch_with = [&](auto bias_tag, const auto& tma_bias_sel,
                               auto mode_c, auto b4_c, auto causal_lpt_tag) {
    using TmaBiasSel = std::decay_t<decltype(tma_bias_sel)>;
    constexpr bool kCausalLpt = decltype(causal_lpt_tag)::value;
    auto kernel = ffpa_fp4::persist_d_ws_fwd_cute_fp4_sm120<
        Traits, ElementO, decltype(tma_q), decltype(tma_k), decltype(tma_v),
        decltype(tma_o), decltype(tma_sfq), decltype(tma_sfk),
        decltype(tma_sfvt), decltype(tma_ds), TmaBiasSel, kBiasPlanMode,
        kBias4BytesPerElem, kBiasOn, kCausalLpt>;
    int lpt_heads_per_sec = 0;
    if constexpr (kCausalLpt) {
      // Per-KV-head K+V working-set bytes used for L2 section sizing.
      const long long kv_head_bytes =
          (long long)Nkv_pad * kHeadDim * (kPvMxfp8 ? 3 : 2) / 2;
      if (causal && mb > 8) {
        const int hps =
            ffpa_causal_lpt_heads_per_sec(Nh, Nh_kv, kv_head_bytes, dev_id);
        if (hps > 1)
          lpt_heads_per_sec = hps;
      }
    }
    ffpa::ffpa_set_dynamic_smem_once(kernel, kSmemBytes, dev_id);
    kernel<<<grid, block, kSmemBytes, stream>>>(
        tma_q, tma_k, tma_v, tma_o, tma_sfq, tma_sfk, tma_sfvt, tma_ds,
        tma_bias_sel, O_ptr, softmax_lse_ptr,
        fused_wht ? km_rot_ptr : km_f32_ptr, fused_wht ? qm_rot_ptr : qm_ptr,
        fp4_smooth_v ? vm_v_ptr : nullptr, Nq, Nkv, Nq_pad, Nkv_pad, Nh, Nh_kv,
        scale, Tc, causal, total_q_rows, Nb, q_start_row, nhd_out, bias.ptr,
        bias.dtype, bias.stride_b, bias.stride_h, bias.stride_m, bias.stride_n,
        bias_plan.mode != 0 ? bias_plan.m_total : (long long)1,
        lpt_heads_per_sec, static_cast<const void*>(delta_s_ptr));
  };
  // Bias tags select the kernel table; no-bias selects between the default
  // and LPT-capable scheduling tags. LPT is default-on for causal
  // (non-persistent grid): it only permutes independent works and stays
  // bitwise-identical, and helps load-balance variable causal work lengths.
  // FFPA_FP4_CAUSAL_LPT=0 opts back into the plain bh-outer schedule.
  if constexpr (kBiasOn == 0) {
    const auto& dummy_r16 =
        get_dummy_tma_bias(std::integral_constant<int, 0>{});
    bool lpt_opt_in = false;
    if (causal) {
      const char* lpt_env = getenv("FFPA_FP4_CAUSAL_LPT");
      lpt_opt_in = !(lpt_env && lpt_env[0] == '0' && lpt_env[1] == '\0');
    }
    if (lpt_opt_in)
      launch_with(std::integral_constant<int, 0>{}, dummy_r16,
                  std::integral_constant<int, 0>{},
                  std::integral_constant<int, 0>{}, std::true_type{});
    else
      launch_with(std::integral_constant<int, 0>{}, dummy_r16,
                  std::integral_constant<int, 0>{},
                  std::integral_constant<int, 0>{}, std::false_type{});
  } else if constexpr (kBiasPlanMode == 1) {
    constexpr int kB4 = (kBias4BytesPerElem == 1) ? 1 : 0;
    auto tma_bias_d = make_tma_bias(std::integral_constant<int, 1>{},
                                    std::integral_constant<int, kB4>{});
    launch_with(std::integral_constant<int, 1>{}, tma_bias_d,
                std::integral_constant<int, 1>{},
                std::integral_constant<int, kB4>{}, std::false_type{});
  } else if constexpr (kBiasPlanMode == 2) {
    constexpr int kB4 = (kBias4BytesPerElem == 1) ? 1 : 0;
    auto tma_bias_r = make_tma_bias(std::integral_constant<int, 2>{},
                                    std::integral_constant<int, kB4>{});
    launch_with(std::integral_constant<int, 1>{}, tma_bias_r,
                std::integral_constant<int, 2>{},
                std::integral_constant<int, kB4>{}, std::false_type{});
  } else if constexpr (kBiasPlanMode == 3) {
    // resident row-vector: no TMA issue in-kernel, descriptor unused.
    constexpr int kB4 = (kBias4BytesPerElem == 1) ? 1 : 0;
    launch_with(std::integral_constant<int, 1>{},
                get_dummy_tma_bias(std::integral_constant<int, kB4>{}),
                std::integral_constant<int, 3>{},
                std::integral_constant<int, kB4>{}, std::false_type{});
  } else {
    launch_with(std::integral_constant<int, 1>{},
                get_dummy_tma_bias(std::integral_constant<int, 0>{}),
                std::integral_constant<int, 0>{},
                std::integral_constant<int, 0>{}, std::false_type{});
  }
}
#endif  // ENABLE_FFPA_CUTE_EXT && ENABLE_FFPA_TMA_EXT
