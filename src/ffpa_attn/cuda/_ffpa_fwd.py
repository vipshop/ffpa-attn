from __future__ import annotations

import torch


def _ffpa_attn_forward_cuda(
  Q: torch.Tensor,
  K: torch.Tensor,
  V: torch.Tensor,
  O: torch.Tensor | None = None,
  attn_bias: torch.Tensor | None = None,
  stages: int = 2,
  acc: int = 1,
  causal: int = 0,
  softmax_scale: float = 0.0,
  dropout_p: float = 0.0,
  philox_seed: int = 0,
  philox_offset: int = 0,
  fp8_smooth_k: bool = True,
  fp8_smooth_v: bool = False,
  fp8_q_quant_method: int = 0,
  fp8_k_quant_method: int = 0,
  fp8_v_quant_method: int = 1,
  fp8_pv_acc_type: int = 1,
  fp8_qk_mm_type: int = 0,
  fp8_hybrid: bool = False,
  fp8_hybrid_n_early: int = 256,
  fp4_hybrid: bool = False,
  fp4_hybrid_n_early: int = 256,
  fp8_hadamard: bool = False,
  fp4_hadamard: bool = False,
  fp4_pv_mm_type: int = 0,
  fp4_smooth_v: bool = False,
  tensor_layout: int = 1,
  impl_hint: int | None = None,
  return_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Call FFPA CUDA forward via registered torch op, returning ``(O, softmax_lse)``.

  When ``impl_hint`` is provided and C++ ``ffpa_attn::_fwd_cuda_v2`` is
  registered, dispatches directly through the stateless C++ ``TORCH_LIBRARY``
  entry with optional ``attn_bias`` (zero placeholder allocation) and optional
  LSE skipping (``return_lse=False``).

  :returns: Output tensor and softmax LSE sliced to visible shape ``[B, H, Nq]``
      (or an empty 0-element tensor when ``return_lse=False``).
  """
  del O
  if impl_hint is not None and hasattr(torch.ops.ffpa_attn, "_fwd_cuda_v2"):
    O_storage, softmax_lse_storage = torch.ops.ffpa_attn._fwd_cuda_v2(
      Q,
      K,
      V,
      attn_bias,
      int(impl_hint),
      stages,
      acc,
      causal,
      softmax_scale,
      dropout_p,
      philox_seed,
      philox_offset,
      fp8_smooth_k,
      fp8_smooth_v,
      fp8_q_quant_method,
      fp8_k_quant_method,
      fp8_v_quant_method,
      fp8_pv_acc_type,
      fp8_qk_mm_type,
      fp8_hybrid,
      fp8_hybrid_n_early,
      fp4_hybrid,
      fp4_hybrid_n_early,
      fp8_hadamard,
      fp4_hadamard,
      fp4_pv_mm_type,
      fp4_smooth_v,
      tensor_layout,
      return_lse,
    )
    if return_lse and tensor_layout:
      return O_storage, softmax_lse_storage[..., :Q.size(2)]
    return O_storage, softmax_lse_storage
  if attn_bias is None:
    attn_bias = Q.new_empty((0, ))
  O_storage, softmax_lse_storage = torch.ops.ffpa_attn._fwd_cuda(
    Q,
    K,
    V,
    attn_bias,
    stages,
    acc,
    causal,
    softmax_scale,
    dropout_p,
    philox_seed,
    philox_offset,
    fp8_smooth_k,
    fp8_smooth_v,
    fp8_q_quant_method,
    fp8_k_quant_method,
    fp8_v_quant_method,
    fp8_pv_acc_type,
    fp8_qk_mm_type,
    fp8_hybrid,
    fp8_hybrid_n_early,
    fp4_hybrid,
    fp4_hybrid_n_early,
    fp8_hadamard,
    fp4_hadamard,
    fp4_pv_mm_type,
    fp4_smooth_v,
    tensor_layout,
  )
  # lse stays [B, Nh, Nq] for both layouts; the slice is a no-op guard for
  # HND (exact allocation) and must not run for NHD where Q.size(2) is H.
  if tensor_layout:
    return O_storage, softmax_lse_storage[..., :Q.size(2)]
  return O_storage, softmax_lse_storage
