"""Fused attention + QKVO all-to-all entry point (dense MHA, sm_120)."""
from __future__ import annotations

import math

import torch

# Head dims the fused A2A kernel instantiates (see env.py::_A2A_HEADDIMS).
_HEADDIMS = (32, 64, 96, 128)
# Q tile height. The kernel has no tail path, so every rank's local
# sequence chunk must be a whole number of tiles.
_ROW_TILE = 128


def _check_planes(
  q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor | None
) -> None:
  """Raise for every input the fused A2A kernel cannot consume.

  The kernel reads NCCL receive-major planes zero-copy (row stride is the
  packed ``3 * H_local * D``, head stride ``D``) and writes a contiguous
  send-major buffer, so a silently-accepted wrong stride would corrupt the
  output rather than crash. Validate the physical layout here instead of
  trusting the caller.

  :param q: Query plane set ``[W, B, S_local, H_local, D]``.
  :param k: Key plane set, same shape/dtype/device as ``q``.
  :param v: Value plane set, same shape/dtype/device as ``q``.
  :param out: Optional pre-allocated contiguous O send buffer.
  :raises ValueError: on any unsupported dtype/shape/stride/device.
  :raises RuntimeError: if the tensors are not on an sm_120 device.
  """
  if q.dim() != 5:
    raise ValueError(
      "ffpa_attn_a2a_func: q/k/v must be 5D [W, B, S_local, H_local, D] "
      f"all-to-all planes, got {q.dim()}D"
    )
  if q.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError(
      "ffpa_attn_a2a_func: q/k/v must be torch.float16 or torch.bfloat16, "
      f"got {q.dtype}"
    )
  for name, t in (("k", k), ("v", v)):
    if t.shape != q.shape:
      raise ValueError(
        f"ffpa_attn_a2a_func: dense MHA needs {name}.shape == q.shape, got "
        f"{tuple(t.shape)} vs {tuple(q.shape)}"
      )
    if t.dtype != q.dtype or t.device != q.device:
      raise ValueError(
        f"ffpa_attn_a2a_func: {name} must match q.dtype/{q.dtype} and "
        f"q.device/{q.device}, got {t.dtype}/{t.device}"
      )
  if not q.is_cuda:
    raise ValueError("ffpa_attn_a2a_func: q/k/v must be CUDA tensors")
  w, b, s_local, h_local, head_dim = q.shape
  if w < 1 or b < 1 or h_local < 1:
    raise ValueError(
      "ffpa_attn_a2a_func: W/B/H_local must be >= 1, got "
      f"W={w}, B={b}, H_local={h_local}"
    )
  if head_dim not in _HEADDIMS:
    raise ValueError(
      f"ffpa_attn_a2a_func: head_dim must be one of {_HEADDIMS}, got {head_dim}"
    )
  if s_local < 1 or s_local % _ROW_TILE != 0:
    raise ValueError(
      "ffpa_attn_a2a_func: S_local must be a positive multiple of "
      f"{_ROW_TILE} (no tail path), got S_local={s_local}"
    )
  for name, t in (("q", q), ("k", k), ("v", v)):
    if t.stride(-1) != 1 or t.stride(-2) != head_dim:
      raise ValueError(
        f"ffpa_attn_a2a_func: {name} must have last-dim stride 1 and head "
        f"stride {head_dim} (a packed plane view), got strides "
        f"{tuple(t.stride())}"
      )
  # Arch last: every layout/shape error above is reported on any device,
  # and only a well-formed call can reach the sm_120-only kernel.
  if torch.cuda.get_device_capability(q.device)[0] != 12:
    raise RuntimeError(
      "ffpa_attn_a2a_func: the fused A2A kernel is compiled for sm_120 only, "
      f"got {torch.cuda.get_device_capability(q.device)}"
    )
  if out is None:
    return
  if out.shape != q.shape:
    raise ValueError(
      "ffpa_attn_a2a_func: out must match the q shape "
      f"{tuple(q.shape)}, got {tuple(out.shape)}"
    )
  if out.dtype != q.dtype or out.device != q.device:
    raise ValueError(
      f"ffpa_attn_a2a_func: out must match q.dtype/{q.dtype} and "
      f"q.device/{q.device}, got {out.dtype}/{out.device}"
    )
  if not out.is_contiguous():
    raise ValueError(
      "ffpa_attn_a2a_func: out is the send-major all-to-all buffer and must "
      f"be contiguous, got strides {tuple(out.stride())}"
    )


def ffpa_attn_a2a_func(
  q: torch.Tensor,
  k: torch.Tensor,
  v: torch.Tensor,
  out: torch.Tensor | None = None,
  scale: float | None = None,
) -> torch.Tensor:
  """Dense attention over all-to-all planes, writing the O send buffer.

  Numerically identical to the dense FFPA persist-D forward, but the
  tensors are the context-parallel all-to-all planes instead of
  ``[B, Nh, Nq, D]``. For a rank holding the local head band
  ``[H_local]`` and the local sequence chunk ``[S_local]``, a head group
  of ``HC`` heads is one call:

  - ``q``/``k``/``v``: ``[W, B, S_local, HC, D]`` receive-major planes,
    dim 0 the source rank, so every Q row attends to the whole
    ``W * S_local`` sequence. Typically zero-copy ``unbind`` views of a
    packed ``[W, B, S_local, 3, HC, D]`` send buffer.
  - ``out``: ``[W, B, S_local, HC, D]`` contiguous send-major buffer,
    dim 0 the destination rank (the sequence chunk the rows belong to),
    so it can be handed straight to ``all_to_all_single``.

  Only dense MHA is supported: no bias, dropout, causal mask, GQA,
  backward or LSE output. The build must include the requested head dim;
  fp16 inputs also require ``ENABLE_FFPA_CUDA_INPUT_FP16=1`` (or
  ``--input-dtypes fp16,bf16``).

  :param q: Query plane set ``[W, B, S_local, HC, D]`` fp16/bf16.
  :param k: Key plane set, same shape/dtype/device as ``q``.
  :param v: Value plane set, same shape/dtype/device as ``q``.
  :param out: Optional pre-allocated contiguous O send buffer; allocated
      with ``torch.empty`` when ``None``.
  :param scale: Pre-softmax ``QK^T`` scale; ``1 / sqrt(D)`` when ``None``.
  :returns: The O send buffer (``out`` itself when supplied).
  :raises RuntimeError: if the extension was built without the fused A2A
      family (``CUDA_A2A_AVAILABLE`` is False), or the device is not
      sm_120.
  :raises ValueError: on an unsupported dtype, head dim, sequence chunk
      length, stride or shape.
  """
  _check_planes(q, k, v, out)
  if scale is None:
    scale = 1.0 / math.sqrt(q.size(-1))
  if out is None:
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
  return torch.ops.ffpa_attn._fwd_a2a_cuda(q, k, v, out, float(scale))
