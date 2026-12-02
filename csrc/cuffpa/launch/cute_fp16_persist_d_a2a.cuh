#pragma once
#include "launch/common.cuh"
#if defined(ENABLE_FFPA_CUTE_EXT) && defined(ENABLE_FFPA_TMA_EXT)
#include "cute/sm_120/persist_d_a2a.cuh"

namespace ffpa {

template <typename kDataType, const int kHeadDim, const int kStage>
void launch_cute_fwd_persist_d_a2a_sm120(torch::Tensor Q, torch::Tensor K,
                                         torch::Tensor V, torch::Tensor O,
                                         double softmax_scale) {
  using namespace cute;

  constexpr int kBr = 128;
  constexpr int kBc = (kHeadDim <= 64) ? 128 : 64;
  constexpr int kSmemBudgetBytes = 99 * 1024;
  constexpr int kElemSize = sizeof(kDataType);
  constexpr int kQPersistBytes = kBr * kHeadDim * kElemSize;
  constexpr int kPerStageBytes = 2 * kBc * kHeadDim * kElemSize;
  constexpr int kMaxStages =
      (kSmemBudgetBytes - kQPersistBytes) / kPerStageBytes;
  constexpr int kStagesK =
      (kStage < 1) ? 1 : (kStage > kMaxStages ? kMaxStages : kStage);
  constexpr int kStagesV = kStagesK;
  constexpr int kNumThreads = 384;
  static_assert(kStagesK >= 1 && kStagesV >= 1);

  using Element = std::conditional_t<std::is_same_v<kDataType, __half>,
                                     cutlass::half_t, cutlass::bfloat16_t>;
  using Traits =
      ffpa_cute::FFPAAttnCuTePersistDTraits<kHeadDim, kBr, kBc, kStagesK,
                                            kStagesV, Element>;
  using SmemLayoutQ = typename Traits::SmemLayoutQ;
  using SmemLayoutKV = typename Traits::SmemLayoutKV;
  using SmemLayoutO = typename Traits::SmemLayoutO;

  TORCH_CHECK(Q.dim() == 5 && K.dim() == 5 && V.dim() == 5 && O.dim() == 5,
              "ffpa_attn a2a: Q/K/V/O must be 5-D [W,B,S,H,D] tensors");
  const int world_size = Q.size(0);
  const int Nb = Q.size(1);
  const int seq_local = Q.size(2);
  const int Nh = Q.size(3);
  const int Nq = world_size * seq_local;
  const int Nkv = Nq;
  TORCH_CHECK(world_size > 0 && Nb > 0 && seq_local > 0 && Nh > 0,
              "ffpa_attn a2a: W/B/S/H must all be positive");
  TORCH_CHECK(Q.size(4) == kHeadDim, "ffpa_attn a2a: expected head_dim ",
              kHeadDim, ", got ", Q.size(4));
  TORCH_CHECK(seq_local % kBr == 0 && seq_local % kBc == 0,
              "ffpa_attn a2a: S_local must be divisible by 128, got ",
              seq_local);
  TORCH_CHECK(K.size(0) == world_size && K.size(1) == Nb &&
                  K.size(2) == seq_local && K.size(3) == Nh &&
                  K.size(4) == kHeadDim && V.sizes() == K.sizes() &&
                  O.sizes() == Q.sizes(),
              "ffpa_attn a2a: Q/K/V/O must have identical [W,B,S,H,D] "
              "geometry and MHA head counts");
  TORCH_CHECK(Q.scalar_type() == K.scalar_type() &&
                  Q.scalar_type() == V.scalar_type() &&
                  Q.scalar_type() == O.scalar_type(),
              "ffpa_attn a2a: Q/K/V/O must share one dtype");
  TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda() && O.is_cuda() &&
                  K.device() == Q.device() && V.device() == Q.device() &&
                  O.device() == Q.device(),
              "ffpa_attn a2a: Q/K/V/O must be CUDA tensors on one device");
  TORCH_CHECK(O.is_contiguous(),
              "ffpa_attn a2a: O must be a contiguous send-major buffer");

  const auto check_plane = [&](const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.stride(4) == 1 && x.stride(3) == kHeadDim,
                "ffpa_attn a2a: ", name,
                " requires unit D stride and head stride == head_dim");
    TORCH_CHECK(x.stride(2) >= (long)Nh * kHeadDim &&
                    x.stride(1) == (long)seq_local * x.stride(2) &&
                    x.stride(0) == (long)Nb * x.stride(1),
                "ffpa_attn a2a: ", name,
                " is not a receive-major plane view of [W,B,S,3,H,D]");
    const long es = x.element_size();
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                    (x.stride(0) * es) % 16 == 0 &&
                    (x.stride(1) * es) % 16 == 0 &&
                    (x.stride(2) * es) % 16 == 0,
                "ffpa_attn a2a: ", name,
                " requires 16B-aligned pointer and rank/batch/row strides");
  };
  check_plane(Q, "Q");
  check_plane(K, "K");
  check_plane(V, "V");

  const c10::cuda::OptionalCUDAGuard device_guard(Q.device());
  auto prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 12,
              "ffpa_attn a2a: persist_d_a2a requires an sm_120 device");
  const int max_smem_optin = prop->sharedMemPerBlockOptin;
  constexpr int kSmemBytes = Traits::kSmemElems * sizeof(Element);
  TORCH_CHECK(kSmemBytes <= max_smem_optin,
              "ffpa_attn a2a: required shared memory exceeds device opt-in");

  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 block(kNumThreads, 1, 1);
  const dim3 grid(utils::div_ceil(Nq, kBr), Nb * Nh, 1);
  const int Tc = utils::div_ceil(Nkv, kBc);
  const float scale = static_cast<float>(softmax_scale);
  const int total_q_rows = Nb * Nh * Nq;
  const int total_kv_rows = total_q_rows;

  auto gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(Q.data_ptr())),
                        make_shape((long)Nb * Nq, (long)Nh * kHeadDim),
                        make_stride(Q.stride(2), _1{}));
  auto gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(K.data_ptr())),
                        make_shape((long)Nb * Nkv, (long)Nh * kHeadDim),
                        make_stride(K.stride(2), _1{}));
  auto gV = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(V.data_ptr())),
                        make_shape((long)Nb * Nkv, (long)Nh * kHeadDim),
                        make_stride(V.stride(2), _1{}));
  auto gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(O.data_ptr())),
                        make_shape((long)Nb * Nq, (long)Nh * kHeadDim),
                        make_stride((long)Nh * kHeadDim, _1{}));
  auto tma_q = make_tma_copy(SM90_TMA_LOAD{}, gQ, SmemLayoutQ{},
                             Shape<Int<kBr>, Int<kHeadDim>>{}, _1{});
  auto tma_k = make_tma_copy(SM90_TMA_LOAD{}, gK, SmemLayoutKV{},
                             Shape<Int<kBc>, Int<kHeadDim>>{}, _1{});
  auto tma_v = make_tma_copy(SM90_TMA_LOAD{}, gV, SmemLayoutKV{},
                             Shape<Int<kBc>, Int<kHeadDim>>{}, _1{});
  auto tma_o = make_tma_copy(SM90_TMA_STORE{}, gO, SmemLayoutO{},
                             Shape<Int<kBr>, Int<kHeadDim>>{}, _1{});

  auto gB =
      make_tensor(make_gmem_ptr(&kBiasDummyAnchor),
                  make_shape((long)1, (long)kBc), make_stride((long)kBc, _1{}));
  auto sB = Layout<Shape<_1, Int<kBc>>, Stride<Int<kBc>, _1>>{};
  auto tma_bias = make_tma_copy(SM90_TMA_LOAD{}, gB, sB, shape(sB), _1{});

  using TmaQ = decltype(tma_q);
  using TmaK = decltype(tma_k);
  using TmaV = decltype(tma_v);
  using TmaO = decltype(tma_o);
  using TmaBias = decltype(tma_bias);
  auto kernel =
      persist_d_a2a_ws_fwd_cute_sm120<Traits, TmaQ, TmaK, TmaV, TmaO, TmaBias,
                                      0, 0, 0, 0, true, true>;
  const cudaError_t attr_status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  TORCH_CHECK(attr_status == cudaSuccess,
              "ffpa_attn a2a: cudaFuncSetAttribute failed: ",
              cudaGetErrorString(attr_status));
  kernel<<<grid, block, kSmemBytes, stream>>>(
      tma_q, tma_k, tma_v, tma_o, tma_bias,
      reinterpret_cast<Element*>(O.data_ptr()), Nq, Nkv, Nh, Nh, scale, Tc, 0,
      total_q_rows, total_kv_rows, seq_local, nullptr, 0, 0, 0, 0, 0, 0.0f, 0,
      0, true, 1, 0);
  const cudaError_t launch_status = cudaGetLastError();
  TORCH_CHECK(launch_status == cudaSuccess,
              "ffpa_attn a2a: kernel launch failed: ",
              cudaGetErrorString(launch_status));
}

}  // namespace ffpa

#endif  // ENABLE_FFPA_CUTE_EXT && ENABLE_FFPA_TMA_EXT
