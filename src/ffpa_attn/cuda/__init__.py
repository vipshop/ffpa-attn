"""CUDA FFPA attention forward/backward implementations for large-D (D > 256)."""
import enum

import torch

try:
  from .. import _C as _cuda_ext

  _ffpa_attn_fwd_cuda = _cuda_ext.ffpa_attn_forward
  CUDA_FWD_AVAILABLE = bool(getattr(_cuda_ext, "CUDA_FWD_AVAILABLE", False))
  F16_ACC_AVAILABLE = bool(getattr(_cuda_ext, "F16_ACC_AVAILABLE", False))
  CUDA_INPUT_FP16_AVAILABLE = bool(
    getattr(_cuda_ext, "CUDA_INPUT_FP16_AVAILABLE", True)
  )
  CUDA_MASK_FP32_AVAILABLE = bool(
    getattr(_cuda_ext, "CUDA_MASK_FP32_AVAILABLE", True)
  )
  CUDA_TMA_AVAILABLE = bool(getattr(_cuda_ext, "CUDA_TMA_AVAILABLE", False))
  CUDA_CUTE_TMA_AVAILABLE = bool(
    getattr(_cuda_ext, "CUDA_CUTE_TMA_AVAILABLE", False)
  )
  CUDA_FP8_SM89_AVAILABLE = bool(
    getattr(_cuda_ext, "CUDA_FP8_SM89_AVAILABLE", False)
  )
  CUDA_QUANT_SPLIT_D_AVAILABLE = bool(
    getattr(_cuda_ext, "CUDA_QUANT_SPLIT_D_AVAILABLE", False)
  )
  CUDA_FWD_V2_AVAILABLE = hasattr(torch.ops.ffpa_attn, "_fwd_cuda_v2")
  CUDA_BWD_AVAILABLE = False
  _CUDA_IMPORT_ERROR = None
except Exception as exc:
  _cuda_ext = None
  _ffpa_attn_fwd_cuda = None
  CUDA_FWD_AVAILABLE = False
  F16_ACC_AVAILABLE = False
  CUDA_INPUT_FP16_AVAILABLE = False
  CUDA_MASK_FP32_AVAILABLE = False
  CUDA_TMA_AVAILABLE = False
  CUDA_CUTE_TMA_AVAILABLE = False
  CUDA_FP8_SM89_AVAILABLE = False
  CUDA_QUANT_SPLIT_D_AVAILABLE = False
  CUDA_FWD_V2_AVAILABLE = False
  CUDA_BWD_AVAILABLE = False
  _CUDA_IMPORT_ERROR = exc


class CudaBackendImpl(enum.IntEnum):
  AUTO = 0
  NATIVE = 1
  TMA = 2
  CUTE = 3
  CUTE_TMA = 4
  # TMA kernel families; ffpa-attn ships sm_120 variants only. Future
  # Hopper/Blackwell-datacenter specialisations get their own entries.
  CUTE_TMA_FP8_SM_120 = 5
  CUTE_TMA_FP4_SM_120 = 6
  # TMA-free cp.async fp8 family (persist-D D<=224, split-D 224<D<=512),
  # sm_89 target.
  CUTE_FP8_SM_89 = 7


def set_cuda_backend_impl(impl: CudaBackendImpl) -> None:
  """Set the CUDA backend implementation hint for kernel dispatch."""
  if _cuda_ext is not None:
    _cuda_ext.set_cuda_backend_impl(int(impl))


def get_cuda_backend_impl() -> CudaBackendImpl:
  """Get the current CUDA backend implementation hint."""
  if _cuda_ext is not None:
    return CudaBackendImpl(_cuda_ext.get_cuda_backend_impl())
  return CudaBackendImpl.AUTO


from ._ffpa_bwd import _ffpa_attn_backward_cuda
from ._ffpa_fwd import _ffpa_attn_forward_cuda

_OP_NAMESPACE = "ffpa_attn"

# When the native C++ extension is loaded, csrc/cuffpa/ffpa_api.cc registers
# both ffpa_attn::_fwd_cuda_v2 and ffpa_attn::_fwd_cuda directly via
# TORCH_LIBRARY_FRAGMENT (zero Python boxing/pybind11 re-entry). Register a
# minimal stub only for pure-Python installs without _C.
if not hasattr(torch.ops.ffpa_attn, "_fwd_cuda"):
  torch.library.define(
    f"{_OP_NAMESPACE}::_fwd_cuda",
    "(Tensor q, Tensor k, Tensor v, Tensor attn_bias, int stages, int acc, int causal, "
    "float softmax_scale, float dropout_p, int philox_seed, int philox_offset, "
    "bool fp8_smooth_k, bool fp8_smooth_v, int fp8_q_quant_method, int fp8_k_quant_method, "
    "int fp8_v_quant_method, int fp8_pv_acc_type, int fp8_qk_mm_type, "
    "bool fp8_hybrid, int fp8_hybrid_n_early, "
    "bool fp4_hybrid, int fp4_hybrid_n_early, "
    "bool fp8_hadamard, bool fp4_hadamard, int fp4_pv_mm_type, bool fp4_smooth_v, "
    "int tensor_layout=1) -> "
    "(Tensor o, Tensor softmax_lse)",
  )

  @torch.library.impl(f"{_OP_NAMESPACE}::_fwd_cuda", "CUDA")
  def _fwd_cuda_unavailable(*args, **kwargs):
    raise RuntimeError(
      "ffpa_attn forward CUDA backend is unavailable. "
      "Rebuild with ENABLE_FFPA_CUDA_IMPL=1 to enable it. "
      f"Original import error: {_CUDA_IMPORT_ERROR}"
    )

  @torch.library.register_fake(f"{_OP_NAMESPACE}::_fwd_cuda")
  def _fwd_cuda_fake(
    Q: torch.Tensor,
    *args,
    tensor_layout: int = 1,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if len(args) >= 26:
      tensor_layout = args[25]
    if tensor_layout == 0:
      B, N, H, D = Q.shape
      O = torch.empty_strided(  # noqa: E741
        (B, N, H, D), (N * H * D, H * D, D, 1), dtype=Q.dtype, device=Q.device
      )
      softmax_lse = Q.new_empty(B, H, N, dtype=torch.float32)
    else:
      O = torch.empty_like(Q)  # noqa: E741
      softmax_lse = Q.new_empty(
        Q.size(0), Q.size(1), Q.size(2), dtype=torch.float32
      )
    return O, softmax_lse


__all__ = [
  "_ffpa_attn_forward_cuda",
  "_ffpa_attn_backward_cuda",
  "CUDA_FWD_AVAILABLE",
  "CUDA_FWD_V2_AVAILABLE",
  "CUDA_TMA_AVAILABLE",
  "CUDA_CUTE_TMA_AVAILABLE",
  "CUDA_BWD_AVAILABLE",
]
