// Fused delta_s preprocess for the NVFP4 persist_d path:
//   delta_s[b,h,m,n] = qm[b,h,m,:] @ (K[b,hkv,n,:] - km)
//                    = qm @ K^T - qkm   with qkm[b,h,m] = qm . km
// (the kernel's S = Qhat@Khat^T + delta_s then equals q(k-km)^T, so the
// lse correction needs exactly scale * dot(q_row, km); any extra row
// constant here would shift the lse without changing O). Two kernel
// families replace the host-side bmm + transpose copy + cast (~1 ms at
// N=16384): a CuTe/TMA kernel (128x128 tile, 32-wide K chunks, 2 CTAs/SM)
// for larger D or Mb, and a compact 4-warp WMMA kernel (kMTile 16 or 32,
// 4 CTAs/SM) for small Mb. Both use plain bf16/fp16 HMMA in ascending
// HMMA k-order (this rank-1 correction is memory-bound, so block-scaled
// NVFP4 atoms buy nothing) and match the stock WMMA accumulation order
// on valid columns; causal tail-pad columns are masked by -inf in the
// attention kernel and pad columns are zeroed or skipped per epilogue.
// TOut defaults to float (split-D path); persist-D passes TOut = input dtype
// (2 bytes) and its otherwise-idle producer warp 1 expands ds to FP32 in sDS,
// keeping the consumer inner loop and FP32 sDS smem layout unchanged.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

// tensor.hpp MUST precede any cute/atom/* header (see sm_120/split_d.cuh).
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm75.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>

#include "device_info.h"
#include "../fp8/input_layout.cuh"
#include "../gemm.cuh"

namespace ffpa_fp4 {

// 2-byte delta_s smem staging row pitch in elements (272B = 17x16B).
constexpr int kDsOutLd = 136;

// CuTe + TMA delta_s kernel (shape-dispatched in launch_fp4_delta_s_sm120).
// 128x128 tile, 32-wide K chunks, 2-stage pipeline and __launch_bounds__(256,
// 2) so two CTAs co-reside per SM (34KB dynamic smem each instead of 96KB at 1
// CTA/SM). K accumulation order is still HMMA k = 0, 16, ..., kHeadDim-16
// ascending, so every ds element is bitwise identical to the 64-wide chunk
// version. Float epilogue stores directly from fragments as float2 __stcs
// (full 32B sector per quad of lanes); 2-byte TOut stages into retired A/B
// smem and writes full-sector uint4 per thread. A/B loops
// iterate the full kHeadDim/kChunk chunk count symmetrically: K chunks beyond
// d_og are all-OOB TMA boxes and zero-fill inside the TMA unit (no DRAM
// traffic). A uses a 3D (Mb, D, Nb*Nh) descriptor so tail rows of a partial
// m-tile zero-fill per (b,h) exactly like the old guards.
template <typename T, int kHeadDim, typename TmaA, typename TmaB,
          typename TOut = float>
__global__ void __launch_bounds__(256, 2)
    delta_s_cute_kernel(CUTLASS_GRID_CONSTANT TmaA const tma_a,
                        CUTLASS_GRID_CONSTANT TmaB const tma_b,
                        const T* __restrict__ qkm, TOut* __restrict__ ds,
                        int Nh, int Nh_kv, int Mb, int Nkv, int Nkv_pad,
                        int d_og, int Nb, int causal, int q_start_row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using namespace cute;
  using Element = std::conditional_t<std::is_same<T, __half>::value,
                                     cutlass::half_t, cutlass::bfloat16_t>;
  using TmaBarrier = cutlass::arch::ClusterTransactionBarrier;
  using CtaBarrier = cutlass::arch::ClusterBarrier;
  constexpr int kChunk = 32;
  constexpr int kStages = 2;
  constexpr int kDChunks = kHeadDim / kChunk;
  constexpr int kNumThreads = 256;
  constexpr int kStageElems = 2 * 128 * kChunk;  // A + B per stage
  constexpr int kSmemAB = kStages * kStageElems * (int)sizeof(T);
  constexpr int kOutLd = kDsOutLd;
  constexpr int kSmemOut = 128 * kOutLd * (int)sizeof(TOut);
  constexpr int kSmemBytes =
      (std::is_same<TOut, float>::value || kSmemAB >= kSmemOut) ? kSmemAB
                                                                : kSmemOut;
  static_assert(kSmemBytes <= 101376, "delta_s cute exceeds sm_120 optin");

  const int m_tiles = (Mb + 127) / 128;
  // Reverse CTA traversal order so delta_s reads K in LIFO order of the
  // producer's last-issued K blocks (maximizing L2 reuse on K). Pure CTA
  // index permutation: per-element math and stores unchanged.
  const int by = gridDim.y - 1 - blockIdx.y;
  const int bh = by / m_tiles;
  const int tile_m = by % m_tiles;
  const int b = bh / Nh;
  const int h = bh % Nh;
  const int h_kv = h / (Nh / Nh_kv);
  const int n_tile = gridDim.x - 1 - blockIdx.x;
  const int tid = threadIdx.x;

  extern __shared__ __align__(1024) char smem_raw[];
  Element* ab_base = reinterpret_cast<Element*>(smem_raw);

  using MmaAtom = std::conditional_t<std::is_same<T, __half>::value,
                                     MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>,
                                     MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>>;
  auto tiled_mma = make_tiled_mma(MmaAtom{}, Layout<Shape<_8, _1, _1>>{},
                                  Tile<Int<128>, Int<128>, _16>{});
  auto thr_mma = tiled_mma.get_thread_slice(tid);
  using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
  auto s2r_copy_a = make_tiled_copy_A(SmemCopyAtom{}, tiled_mma);
  auto s2r_copy_b = make_tiled_copy_B(SmemCopyAtom{}, tiled_mma);
  auto s2r_thr_a = s2r_copy_a.get_thread_slice(tid);
  auto s2r_thr_b = s2r_copy_b.get_thread_slice(tid);

  // A: (Mb, kHeadDim) per (b,h); B: (Nkv, d_og) per (b,h_kv), tiled
  // (128, 64) per chunk. gmem views are built per issue inside the lambda
  // (the split_d issue_qk_tma pattern) so the TMA partition has no rest mode.
  auto mA = tma_a.get_tma_tensor(make_shape(Mb, kHeadDim, gridDim.y / m_tiles));
  auto mB = tma_b.get_tma_tensor(make_shape(Nkv, d_og, Nh_kv, Nb));
  auto a_slice = tma_a.get_slice(_0{});
  auto b_slice = tma_b.get_slice(_0{});

  // 16-bit rows: 32 elements x 2B = 64B -> K_SW64 swizzle atom, tiled to the
  // (128, 32) chunk.
  using SmemAtomAB = GMMA::Layout_K_SW64_Atom<Element>;
  using SmemLayoutAB =
      decltype(tile_to_shape(SmemAtomAB{}, Shape<Int<128>, Int<kChunk>>{}));
  auto sA0 = make_tensor(make_smem_ptr(ab_base), SmemLayoutAB{});
  auto sB0 = make_tensor(make_smem_ptr(ab_base + 128 * kChunk), SmemLayoutAB{});

  // One stage's A+B TMA issue on `bar` (caller sets the expect_tx count).
  auto issue_tma = [&](int chunk, int stage, uint64_t& bar) {
    cutlass::arch::fence_view_async_shared();
    auto sA = make_tensor(make_smem_ptr(ab_base + stage * kStageElems),
                          SmemLayoutAB{});
    auto sB =
        make_tensor(make_smem_ptr(ab_base + stage * kStageElems + 128 * kChunk),
                    SmemLayoutAB{});
    auto gA = local_tile(mA(_, _, bh), Shape<Int<128>, Int<kChunk>>{},
                         make_coord(tile_m, chunk));
    auto gB = local_tile(mB(_, _, h_kv, b), Shape<Int<128>, Int<kChunk>>{},
                         make_coord(n_tile, chunk));
    copy(tma_a.with(bar), a_slice.partition_S(gA), a_slice.partition_D(sA));
    copy(tma_b.with(bar), b_slice.partition_S(gB), b_slice.partition_D(sB));
  };

  auto tCrA = thr_mma.partition_fragment_A(sA0);
  auto tCrB = thr_mma.partition_fragment_B(sB0);
  auto tCrC = partition_fragment_C(tiled_mma, Shape<Int<128>, Int<128>>{});
  clear(tCrC);

  auto gemm_stage = [&](int stage) {
    auto sA = make_tensor(make_smem_ptr(ab_base + stage * kStageElems),
                          SmemLayoutAB{});
    auto sB =
        make_tensor(make_smem_ptr(ab_base + stage * kStageElems + 128 * kChunk),
                    SmemLayoutAB{});
    auto tSsA = s2r_thr_a.partition_S(sA);
    auto tSsB = s2r_thr_b.partition_S(sB);
    ffpa_cute::gemm_ss(tCrC, tCrA, tCrB, tSsA, tSsB, tiled_mma, s2r_copy_a,
                       s2r_copy_b, s2r_thr_a, s2r_thr_b);
  };

  if constexpr (kDChunks <= kStages) {
    // Every chunk lands in its own stage: no stage reuse, so a single
    // barrier and zero empty-barrier handshake (the small-work fast path;
    // the full pipeline below costs more than it hides when D <= 192).
    __shared__ uint64_t full0;
    if (tid == 0)
      TmaBarrier::init(&full0, 1);
    __syncthreads();
    if (tid == 0) {
      TmaBarrier::arrive_and_expect_tx(
          &full0, kDChunks * 2 * 128 * kChunk * (int)sizeof(T));
#pragma unroll
      for (int c = 0; c < kDChunks; ++c)
        issue_tma(c, c, full0);
    }
    TmaBarrier::wait(&full0, 0);
    cutlass::arch::fence_view_async_shared();
#pragma unroll
    for (int c = 0; c < kDChunks; ++c)
      gemm_stage(c);
  } else {
    __shared__ uint64_t full[kStages];
    __shared__ uint64_t empty[kStages];
    if (tid == 0) {
      for (int s = 0; s < kStages; ++s) {
        TmaBarrier::init(&full[s], 1);
        CtaBarrier::init(&empty[s], kNumThreads);
      }
    }
    __syncthreads();

    // Signal all stages empty so tid=0's initial prefetch can land.
    for (int s = 0; s < kStages; ++s)
      CtaBarrier::arrive(&empty[s]);
    if (tid == 0) {
      for (int c = 0; c < kStages && c < kDChunks; ++c) {
        CtaBarrier::wait(&empty[c], 0);
        TmaBarrier::arrive_and_expect_tx(&full[c],
                                         2 * 128 * kChunk * (int)sizeof(T));
        issue_tma(c, c, full[c]);
      }
    }

#pragma unroll 1
    for (int c = 0; c < kDChunks; ++c) {
      const int stage = c % kStages;
      const int phase = (c / kStages) & 1;
      TmaBarrier::wait(&full[stage], phase);
      cutlass::arch::fence_view_async_shared();
      gemm_stage(stage);
      CtaBarrier::arrive(&empty[stage]);
      // Same-stage next-chunk prefetch must stay after the arrive above (see
      // the split_d QK loop deadlock note).
      if (tid == 0) {
        const int c_next = c + kStages;
        if (c_next < kDChunks) {
          const int s_next = c_next % kStages;
          const int phase_next = (c_next / kStages) & 1;
          CtaBarrier::wait(&empty[s_next], phase_next);
          TmaBarrier::arrive_and_expect_tx(&full[s_next],
                                           2 * 128 * kChunk * (int)sizeof(T));
          issue_tma(c_next, s_next, full[s_next]);
        }
      }
    }
  }

  // Epilogue: float stores float2 per thread directly from fragments (lanes
  // 0..3 of each quad cover 32 contiguous bytes = one full L2 sector), with
  // causal tail columns beyond nlim left unwritten as in stock. 2-byte TOut
  // instead writes every (row, col) slot (causal tail columns as 0.0f, also
  // masked -inf by the attention kernel) and emits full-sector uint4 stores.
  Tensor cC = make_identity_tensor(make_shape(Int<128>{}, Int<128>{}));
  auto tCcC = thr_mma.partition_C(cC);
  const int r0 = tile_m * 128 + get<0>(tCcC(0));
  const int r1 = tile_m * 128 + get<0>(tCcC(2));
  const int mg[2] = {r0, r1};
  const float qk[2] = {
      r0 < Mb ? static_cast<float>(__ldg(&qkm[(long)bh * Mb + r0])) : 0.0f,
      r1 < Mb ? static_cast<float>(__ldg(&qkm[(long)bh * Mb + r1])) : 0.0f};
  const int nlim[2] = {causal ? min(Nkv, q_start_row + (r0 + 1) * 128) : Nkv,
                       causal ? min(Nkv, q_start_row + (r1 + 1) * 128) : Nkv};
  const int n_off = n_tile * 128;
  TOut* ds_base = ds + ((long)bh * Mb) * Nkv_pad + n_off;
  constexpr int kValsPerThread = size(tCrC);
  static_assert(kValsPerThread == 64, "ep_f2 expects 64 values per thread");
  if constexpr (std::is_same<TOut, float>::value) {
#pragma unroll
    for (int blk = 0; blk < kValsPerThread / 4; ++blk) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int e = 4 * blk + 2 * r;
        if (mg[r] >= Mb)
          continue;
        const int col = get<1>(tCcC(e));
        if (nlim[r] - n_off - (col & ~63) <= 0)
          continue;
        const int n_full = nlim[r] - n_off;
        const float q = qk[r];
        float2 vv;
        vv.x = (col < n_full) ? (tCrC(e) - q) : 0.0f;
        vv.y = (col + 1 < n_full) ? (tCrC(e + 1) - q) : 0.0f;
        __stcs(reinterpret_cast<float2*>(ds_base + (long)mg[r] * Nkv_pad + col),
               vv);
      }
    }
  } else {
    // 2-byte TOut: stage into the retired A/B smem so gmem writes go out as
    // full-sector 16B-per-thread uint4 chunks instead of 4B-per-thread stores
    // that fill only half a 32B sector per quad. Every (row, col) pair of the
    // 128x128 tile is written exactly once across the 256 threads.
    TOut* sOut = reinterpret_cast<TOut*>(ab_base);
    __syncthreads();
#pragma unroll
    for (int blk = 0; blk < kValsPerThread / 4; ++blk) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int e = 4 * blk + 2 * r;
        if (mg[r] >= Mb)
          continue;
        const int col = get<1>(tCcC(e));
        const int n_full = nlim[r] - n_off;
        const float q = qk[r];
        union {
          TOut o[2];
          uint32_t u;
        } pk;
        pk.o[0] = static_cast<TOut>((col < n_full) ? (tCrC(e) - q) : 0.0f);
        pk.o[1] =
            static_cast<TOut>((col + 1 < n_full) ? (tCrC(e + 1) - q) : 0.0f);
        *reinterpret_cast<uint32_t*>(sOut + (mg[r] - tile_m * 128) * kOutLd +
                                     col) = pk.u;
      }
    }
    __syncthreads();
    constexpr int kU4PerRow = 128 * (int)sizeof(TOut) / 16;
#pragma unroll 1
    for (int idx = tid; idx < 128 * kU4PerRow; idx += kNumThreads) {
      const int r_loc = idx / kU4PerRow;
      if (tile_m * 128 + r_loc >= Mb)
        break;
      const int cu = idx % kU4PerRow;
      const uint4 val =
          reinterpret_cast<const uint4*>(sOut + r_loc * kOutLd)[cu];
      __stcs(reinterpret_cast<uint4*>(ds_base +
                                      (long)(tile_m * 128 + r_loc) * Nkv_pad +
                                      cu * (16 / (int)sizeof(TOut))),
             val);
    }
  }
#endif
}

// TMA launcher for the CuTe variant. s_batch is only stored for NHD inputs,
// so derive the BHND batch stride (Nh_kv planes of Nkv*d_og) here.
template <typename T, int kHeadDim, typename TOut = float>
inline void launch_fp4_delta_s_cute_sm120(const T* qm, const T* k, const T* qkm,
                                          TOut* ds, int Nb, int Nh, int Nh_kv,
                                          int Mb, int Nkv, int Nkv_pad,
                                          int d_og, cudaStream_t stream,
                                          const ffpa_fp8::Fp8InputLayout& L,
                                          int causal, int q_start_row,
                                          int device) {
  using namespace cute;
  constexpr int kChunk = 32;
  constexpr int kStages = 2;
  using Element = std::conditional_t<std::is_same<T, __half>::value,
                                     cutlass::half_t, cutlass::bfloat16_t>;
  using SmemAtomAB = GMMA::Layout_K_SW64_Atom<Element>;
  using SmemLayoutAB =
      decltype(tile_to_shape(SmemAtomAB{}, Shape<Int<128>, Int<kChunk>>{}));

  auto gA = make_tensor(
      make_gmem_ptr(const_cast<Element*>(reinterpret_cast<const Element*>(qm))),
      make_shape(Mb, kHeadDim, (long)Nh * Nb),
      make_stride((long)kHeadDim, _1{}, (long)Mb * kHeadDim));
  auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, gA, SmemLayoutAB{},
                             Shape<Int<128>, Int<kChunk>>{}, _1{});
  const long s_batch = L.nhd ? L.s_batch : (long)Nh_kv * L.s_head;
  auto gB = make_tensor(
      make_gmem_ptr(const_cast<Element*>(reinterpret_cast<const Element*>(k))),
      make_shape(Nkv, d_og, Nh_kv, Nb),
      make_stride(L.s_row, _1{}, L.s_head, s_batch));
  auto tma_b = make_tma_copy(SM90_TMA_LOAD{}, gB, SmemLayoutAB{},
                             Shape<Int<128>, Int<kChunk>>{}, _1{});

  constexpr int kSmemAB = kStages * 2 * 128 * kChunk * (int)sizeof(T);
  constexpr int kSmemOut = 128 * kDsOutLd * (int)sizeof(TOut);
  constexpr int smem = (std::is_same<TOut, float>::value || kSmemAB >= kSmemOut)
                           ? kSmemAB
                           : kSmemOut;
  auto kernel =
      delta_s_cute_kernel<T, kHeadDim, decltype(tma_a), decltype(tma_b), TOut>;
  ffpa::ffpa_set_dynamic_smem_once(kernel, smem, device);
  const int tc = Nkv_pad / 128;
  const int m_tiles = (Mb + 127) / 128;
  dim3 grid(tc, Nb * Nh * m_tiles);
  kernel<<<grid, 256, smem, stream>>>(tma_a, tma_b, qkm, ds, Nh, Nh_kv, Mb, Nkv,
                                      Nkv_pad, d_og, Nb, causal, q_start_row);
}

constexpr int kSmallMLdAB = 72;    // kChunk(64) + 8 halves padding
constexpr int kSmallMLdAcc = 136;  // multiple of 4 floats (16B) rows

// Small-Mb delta_s kernel for Mb < 32 (cross-attention Nq < 4096), avoiding
// 128-row M tiles that leave most warps idle and 69.6KB smem that caps
// residency at 1 CTA/SM. Each CTA covers kMTile (16 or 32) qm rows x 128 KV
// columns with 4 warps: warp w owns KV columns [32w, 32w+32) across ALL
// kMTile qm rows, so every warp computes valid rows and stores a full 512B
// row per step. kChunk=64 and the wmma 16x16x16 MMA order (kk=0..3 within
// each kc chunk, kc ascending, acc init 0) match the stock WMMA per-element
// accumulation order on [0, Nkv); pad columns [Nkv, Nkv_pad) are explicitly
// zero-filled (strictly defined, never stale scratch).
template <typename T, int kHeadDim, int kMTile, typename TOut = float>
__global__ void __launch_bounds__(128, 4)
    delta_s_small_m_kernel(const T* __restrict__ qm, const T* __restrict__ k,
                           const T* __restrict__ qkm, TOut* __restrict__ ds,
                           int Nh, int Nh_kv, int Mb, int Nkv, int Nkv_pad,
                           int d_og, ffpa_fp8::Fp8InputLayout Lkv) {
  namespace w = nvcuda::wmma;
  constexpr int kChunk = 64;
  constexpr int kNumThreads = 128;
  constexpr int kLdAB = kSmallMLdAB;
  constexpr int kLdAcc = kSmallMLdAcc;
  constexpr int kMTiles = kMTile / 16;
  constexpr int kSmemAB = (kMTile + 128) * kLdAB * (int)sizeof(T);
  constexpr int kSmemAcc = kMTile * kLdAcc * (int)sizeof(float);
  constexpr int kSmemBytes = kSmemAB > kSmemAcc ? kSmemAB : kSmemAcc;
  static_assert(kHeadDim % kChunk == 0, "delta_s requires 64-multiple D");
  static_assert(kMTile == 16 || kMTile == 32, "kMTile in {16,32}");
  static_assert(kSmemBytes <= 101376, "small-M delta_s exceeds sm_120 optin");

  const int m_tiles = (Mb + kMTile - 1) / kMTile;
  const int bh = blockIdx.y / m_tiles;
  const int tile_m = blockIdx.y % m_tiles;
  const int b = bh / Nh;
  const int h = bh % Nh;
  const int h_kv = h / (Nh / Nh_kv);
  const int bh_kv = b * Nh_kv + h_kv;
  const int m_base = tile_m * kMTile;
  const int n0 = blockIdx.x * 128;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  extern __shared__ __align__(1024) float smem[];
  T* sA = reinterpret_cast<T*>(smem);
  T* sB = sA + kMTile * kLdAB;

  const T* gA = qm + (long)bh * Mb * kHeadDim;
  const T* gB = k + fp8_plane_base(Lkv, bh_kv) + (long)n0 * Lkv.s_row;
  constexpr int kVec4PerRow = kChunk / 8;
  static_assert(kSmallMLdAB == kChunk + 8, "kSmallMLdAB must be kChunk + 8");
  static_assert(kMTile * kVec4PerRow % kNumThreads == 0 &&
                    128 * kVec4PerRow % kNumThreads == 0,
                "A/B load element counts must divide kNumThreads");

  w::fragment<w::accumulator, 16, 16, 16, float> acc[kMTiles][2];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
    for (int ns = 0; ns < 2; ++ns)
      w::fill_fragment(acc[mt][ns], 0.0f);

  for (int kc = 0; kc < kHeadDim; kc += kChunk) {
#pragma unroll
    for (int i = 0; i < kMTile * kVec4PerRow / kNumThreads; ++i) {
      const int idx = i * kNumThreads + tid;
      const int row = idx / kVec4PerRow;
      const int col = (idx % kVec4PerRow) * 8;
      uint4* dst = reinterpret_cast<uint4*>(sA + row * kLdAB + col);
      if (m_base + row < Mb)
        *dst = *reinterpret_cast<const uint4*>(
            gA + (long)(m_base + row) * kHeadDim + kc + col);
      else
        *dst = uint4{0, 0, 0, 0};
    }
#pragma unroll
    for (int i = 0; i < 128 * kVec4PerRow / kNumThreads; ++i) {
      const int idx = i * kNumThreads + tid;
      const int row = idx / kVec4PerRow;
      const int col = (idx % kVec4PerRow) * 8;
      uint4* dst = reinterpret_cast<uint4*>(sB + row * kLdAB + col);
      if (n0 + row < Nkv && kc + col < d_og)
        *dst = *reinterpret_cast<const uint4*>(gB + (long)row * Lkv.s_row + kc +
                                               col);
      else
        *dst = uint4{0, 0, 0, 0};
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kChunk / 16; ++kk) {
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        w::fragment<w::matrix_a, 16, 16, 16, T, w::row_major> fa;
        w::load_matrix_sync(fa, sA + mt * 16 * kLdAB + kk * 16, kLdAB);
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
          w::fragment<w::matrix_b, 16, 16, 16, T, w::col_major> fb;
          const int n_local = warp * 32 + ns * 16;
          w::load_matrix_sync(fb, sB + n_local * kLdAB + kk * 16, kLdAB);
          w::mma_sync(acc[mt][ns], fa, fb, acc[mt][ns]);
        }
      }
    }
    __syncthreads();
  }

  float* acc_buf = smem;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
    for (int ns = 0; ns < 2; ++ns)
      w::store_matrix_sync(acc_buf + (mt * 16) * kLdAcc + warp * 32 + ns * 16,
                           acc[mt][ns], kLdAcc, w::mem_row_major);
  __syncthreads();

  const int row_grp = tid >> 5;  // warp id (0..3): one 128-float row per warp
  const int col4 = (tid & 31) * 4;  // 32 lanes x float4 = full 128-float row
#pragma unroll
  for (int rr = 0; rr < kMTile / 4; ++rr) {
    const int row_local = row_grp + rr * 4;
    const int m_global = m_base + row_local;
    if (m_global >= Mb)
      continue;
    const float qk = static_cast<float>(qkm[(long)bh * Mb + m_global]);
    const float* s = acc_buf + row_local * kLdAcc + col4;
    TOut* out = ds + ((long)bh * Mb + m_global) * Nkv_pad + n0 + col4;
    const float v[4] = {s[0] - qk, s[1] - qk, s[2] - qk, s[3] - qk};
    const int n_valid = Nkv - n0 - col4;
    if constexpr (std::is_same<TOut, float>::value) {
      if (n_valid >= 4) {
        float4 packed = {v[0], v[1], v[2], v[3]};
        reinterpret_cast<float4*>(out)[0] = packed;
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
          out[k] = k < n_valid ? v[k] : 0.0f;
      }
    } else {
      if (n_valid >= 4) {
        union {
          TOut o[4];
          uint2 u;
        } pk;
#pragma unroll
        for (int k = 0; k < 4; ++k)
          pk.o[k] = static_cast<TOut>(v[k]);
        *reinterpret_cast<uint2*>(out) = pk.u;
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
          out[k] = static_cast<TOut>(k < n_valid ? v[k] : 0.0f);
      }
    }
  }
}

template <typename T, int kHeadDim, int kMTile, typename TOut = float>
inline void launch_delta_s_small_m(const T* qm, const T* k, const T* qkm,
                                   TOut* ds, int Nb, int Nh, int Nh_kv, int Mb,
                                   int Nkv, int Nkv_pad, int d_og,
                                   cudaStream_t stream,
                                   const ffpa_fp8::Fp8InputLayout& L,
                                   int device) {
  constexpr int kSmemAB = (kMTile + 128) * kSmallMLdAB * (int)sizeof(T);
  constexpr int kSmemAcc = kMTile * kSmallMLdAcc * (int)sizeof(float);
  constexpr int smem = kSmemAB > kSmemAcc ? kSmemAB : kSmemAcc;
  const int tc = Nkv_pad / 128;
  const int m_tiles = (Mb + kMTile - 1) / kMTile;
  dim3 grid(tc, Nb * Nh * m_tiles);
  auto kernel = delta_s_small_m_kernel<T, kHeadDim, kMTile, TOut>;
  ffpa::ffpa_set_dynamic_smem_once(kernel, smem, device);
  kernel<<<grid, 128, smem, stream>>>(qm, k, qkm, ds, Nh, Nh_kv, Mb, Nkv,
                                      Nkv_pad, d_og, L);
}

template <typename T, int kHeadDim, typename TOut>
inline void launch_fp4_delta_s_impl_sm120(
    const T* qm, const T* k, const T* qkm, TOut* ds, int Nb, int Nh, int Nh_kv,
    int Mb, int Nkv, int Nkv_pad, int d_og, cudaStream_t stream,
    const ffpa_fp8::Fp8InputLayout* Lkv = nullptr, int causal = 0,
    int q_start_row = 0, int device = -1) {
  if (device < 0) {
    ffpa::detail::check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  }
  // nullptr keeps the historical BHND addressing (bh*Nkv*d_og plane base).
  const ffpa_fp8::Fp8InputLayout L =
      Lkv ? *Lkv
          : ffpa_fp8::Fp8InputLayout{false, 0, 0, (long)Nkv * d_og, d_og};
  // Shape dispatch: TMA wins once enough CTAs hide its issue latency;
  // small-Mb cross shapes take the compact 4-warp small-M WMMA kernel.
  constexpr int kDChunks = kHeadDim / 64;
  if (kDChunks >= 4 || Mb >= 32 || (Mb >= 16 && Nkv_pad >= 4096)) {
    launch_fp4_delta_s_cute_sm120<T, kHeadDim, TOut>(
        qm, k, qkm, ds, Nb, Nh, Nh_kv, Mb, Nkv, Nkv_pad, d_og, stream, L,
        causal, q_start_row, device);
    return;
  }
  if (Mb <= 16) {
    launch_delta_s_small_m<T, kHeadDim, 16, TOut>(qm, k, qkm, ds, Nb, Nh, Nh_kv,
                                                  Mb, Nkv, Nkv_pad, d_og,
                                                  stream, L, device);
  } else {
    launch_delta_s_small_m<T, kHeadDim, 32, TOut>(qm, k, qkm, ds, Nb, Nh, Nh_kv,
                                                  Mb, Nkv, Nkv_pad, d_og,
                                                  stream, L, device);
  }
}

template <typename T, int kHeadDim>
inline void launch_fp4_delta_s_sm120(
    const T* qm, const T* k, const T* qkm, float* ds, int Nb, int Nh, int Nh_kv,
    int Mb, int Nkv, int Nkv_pad, int d_og, cudaStream_t stream,
    const ffpa_fp8::Fp8InputLayout* Lkv = nullptr, int causal = 0,
    int q_start_row = 0, int device = -1) {
  launch_fp4_delta_s_impl_sm120<T, kHeadDim, float>(
      qm, k, qkm, ds, Nb, Nh, Nh_kv, Mb, Nkv, Nkv_pad, d_og, stream, Lkv,
      causal, q_start_row, device);
}

}  // namespace ffpa_fp4
