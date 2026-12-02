"""Fused attention + QKVO all-to-all tests (dense MHA, sm_120).

The fused kernel is the shipped persist-D pipeline with the gmem tile
coordinates moved: Q/K/V are read from NCCL receive-major planes and O is
written send-major, while ``Nq = W * S_local`` keeps its global meaning.
So the reference is the existing FFPA NHD forward over the whole logical
``[B, W*S, H_global, D]`` sequence, sliced and repacked — the fused output
must match it bit-exactly.

The buffers mirror the cache-dit schedule: rank ``r`` holds every one of
the ``H_global`` heads for its own sequence chunk and sends head band
``dst`` to rank ``dst``, so the ``[W, B, S_local, 3, HC, D]`` recv buffer
carries row stride ``3 * HC * D`` (``unbind(3)`` gives the three 5D plane
views the kernel consumes) and the kernel writes the same-shaped
send-major O buffer whose dim 0 is the destination chunk.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import ffpa_attn
import ffpa_attn.cuda
from ffpa_attn import ffpa_attn_a2a_func, ffpa_attn_func
from ffpa_attn.cuda import (
  CUDA_A2A_AVAILABLE,
  CUDA_A2A_HEADDIMS,
  CUDA_INPUT_FP16_AVAILABLE,
)
from ffpa_attn.functional import CUDABackend

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
  reason="the fused A2A kernel requires an sm_120 GPU",
)

# Only the tests that actually run the kernel need the compiled family; the
# rejection tests exercise the Python-side validation, which is arch- and
# build-independent.
needs_kernel = pytest.mark.skipif(
  not CUDA_A2A_AVAILABLE,
  reason="build without the fused A2A family (ENABLE_FFPA_A2A_EXT)",
)

# Exercise exactly the head dims present in this build. Unsupported dims
# raise in the dispatch, so including them here would turn a trimmed build
# into a red test suite instead of a capability-aware skip.
HEADDIMS = tuple(d for d in (32, 64, 96, 128) if d in CUDA_A2A_HEADDIMS)
# Per-rank head count of the reference run and the head-group split, so a
# call covers HC = H_LOCAL // GROUPS heads (the cache-dit head-group size).
H_LOCAL = 8
GROUPS = 2
HC = H_LOCAL // GROUPS
# (W, S_local) pairs: S_local=256 only at W=2 keeps Nq=W*S_local >= 512,
# which is what the reference needs to stay on its NHD fast path (the
# Nq<512 branch rejects NHD outright).
SHAPES = ((1, 512), (2, 256), (2, 512))


def test_a2a_capability_matches_build():
  assert CUDA_A2A_AVAILABLE == bool(CUDA_A2A_HEADDIMS)
  assert len(CUDA_A2A_HEADDIMS) == len(set(CUDA_A2A_HEADDIMS))
  assert set(CUDA_A2A_HEADDIMS).issubset({32, 64, 96, 128})


def _mk_global(B, W, S, D, dtype=torch.bfloat16, seed=0):
  """The logical ``[B, W*S, H_global, D]`` NHD q/k/v of the whole sequence."""
  gen = torch.Generator(device="cuda").manual_seed(seed)
  shape = (B, W * S, W * H_LOCAL, D)
  return tuple(
    torch.randn(shape, dtype=dtype, device="cuda", generator=gen) * 0.5
    for _ in range(3)
  )


def _recv_buffer(q, k, v, rank, group, W, B, S):
  """``[W, B, S, 3, HC, D]`` recv buffer of (rank, head group) as rank holds it.

  Slot ``w`` of dim 0 is what the A2A delivers from source rank ``w``: its
  own ``S`` rows for this rank's head band. Built by copying the global
  NHD tensors, which is exactly what the pack + all-to-all do on device.
  """
  lo = rank * H_LOCAL + group * HC
  recv = torch.empty(W, B, S, 3, HC, q.size(-1), dtype=q.dtype, device=q.device)
  for src in range(W):
    for slot, t in enumerate((q, k, v)):
      recv[src, :, :, slot].copy_(t[:, src * S:(src + 1) * S, lo:lo + HC])
  return recv


def _ref_nhd(q, k, v, scale=None):
  """Reference: the shipped FFPA NHD forward over the full sequence."""
  backend = CUDABackend(
    backward=False,
    enable_tma=True,
    enable_cute=True,
    stages=2,
    tensor_layout="NHD",
  )
  with torch.no_grad():
    return ffpa_attn_func(q, k, v, scale=scale, forward_backend=backend)


def _expect(out_ref, rank, group, W, B, S):
  """Slice the NHD reference into the A2A send-major O layout."""
  lo = rank * H_LOCAL + group * HC
  D = out_ref.size(-1)
  band = out_ref[:, :, lo:lo + HC, :]
  return band.reshape(B, W, S, HC, D).permute(1, 0, 2, 3, 4)


def _assert_bitwise(got, ref, ctx):
  """Assert bit-exact equality: the fused kernel must not move any bits."""
  if torch.equal(got, ref):
    return
  diff = (got.float() - ref.float()).abs().max().item()
  raise AssertionError(
    f"{ctx}: fused A2A output differs from the FFPA NHD reference, "
    f"max|diff|={diff:.6g}"
  )


def _planes(W=2, B=1, S=256, D=64, dtype=torch.bfloat16):
  """Standalone contiguous 5D planes for the rejection tests."""
  shape = (W, B, S, HC, D)
  return [torch.randn(shape, dtype=dtype, device="cuda") for _ in range(3)]


@pytest.mark.parametrize("B", [1, 2], ids=["b1", "b2"])
@pytest.mark.parametrize("W,S", SHAPES, ids=[f"w{w}s{s}" for w, s in SHAPES])
@pytest.mark.parametrize("D", HEADDIMS, ids=[f"d{d}" for d in HEADDIMS])
@needs_kernel
def test_a2a_matches_nhd_reference(B, W, S, D, monkeypatch):
  monkeypatch.setenv("FFPA_CUDA_ALLOW_SMALL_D", "1")
  q, k, v = _mk_global(B, W, S, D)
  ref = _ref_nhd(q, k, v)
  for rank in range(W):
    for group in range(GROUPS):
      qp, kp, vp = _recv_buffer(q, k, v, rank, group, W, B, S).unbind(dim=3)
      assert qp.shape == (W, B, S, HC, D)
      assert qp.stride(-2) == D and qp.stride(-1) == 1
      got = ffpa_attn_a2a_func(qp, kp, vp)
      assert got.shape == (W, B, S, HC, D) and got.is_contiguous()
      _assert_bitwise(
        got,
        _expect(ref, rank, group, W, B, S),
        f"B={B} W={W} S={S} D={D} rank={rank} group={group}",
      )


@needs_kernel
def test_a2a_contiguous_planes_match_packed(monkeypatch):
  monkeypatch.setenv("FFPA_CUDA_ALLOW_SMALL_D", "1")
  B, W, S, D = 2, 2, 256, 64
  q, k, v = _mk_global(B, W, S, D, seed=1)
  qp, kp, vp = _recv_buffer(q, k, v, 1, 0, W, B, S).unbind(dim=3)
  packed = ffpa_attn_a2a_func(qp, kp, vp)
  dense = ffpa_attn_a2a_func(qp.contiguous(), kp.contiguous(), vp.contiguous())
  _assert_bitwise(dense, packed, "contiguous vs packed plane stride")


@needs_kernel
def test_a2a_out_buffer_and_scale(monkeypatch):
  monkeypatch.setenv("FFPA_CUDA_ALLOW_SMALL_D", "1")
  B, W, S, D = 2, 2, 512, 128
  scale = 0.25
  q, k, v = _mk_global(B, W, S, D, seed=2)
  ref = _ref_nhd(q, k, v, scale=scale)
  qp, kp, vp = _recv_buffer(q, k, v, 0, 1, W, B, S).unbind(dim=3)
  buf = torch.empty(W, B, S, HC, D, dtype=q.dtype, device=q.device)
  got = ffpa_attn_a2a_func(qp, kp, vp, out=buf, scale=scale)
  assert got is buf
  _assert_bitwise(got, _expect(ref, 0, 1, W, B, S), "out= + custom scale")


@needs_kernel
def test_a2a_non_default_stream(monkeypatch):
  monkeypatch.setenv("FFPA_CUDA_ALLOW_SMALL_D", "1")
  B, W, S, D = 2, 2, 256, 64
  q, k, v = _mk_global(B, W, S, D, seed=3)
  ref = _ref_nhd(q, k, v)
  # Everything runs on the side stream, so no cross-stream dependency is
  # implied: the kernel must pick up the caller's current stream itself.
  stream = torch.cuda.Stream()
  with torch.cuda.stream(stream):
    qp, kp, vp = _recv_buffer(q, k, v, 1, 0, W, B, S).unbind(dim=3)
    got = ffpa_attn_a2a_func(qp, kp, vp)
  stream.synchronize()
  _assert_bitwise(got, _expect(ref, 1, 0, W, B, S), "non-default stream")


@pytest.mark.skipif(
  not CUDA_INPUT_FP16_AVAILABLE,
  reason="build without fp16 inputs (ENABLE_FFPA_CUDA_INPUT_FP16)",
)
@pytest.mark.parametrize("D", HEADDIMS, ids=[f"d{d}" for d in HEADDIMS])
@needs_kernel
def test_a2a_fp16_dtype(D, monkeypatch):
  monkeypatch.setenv("FFPA_CUDA_ALLOW_SMALL_D", "1")
  B, W, S = 1, 2, 256
  q, k, v = _mk_global(B, W, S, D, dtype=torch.float16, seed=4)
  ref = _ref_nhd(q, k, v)
  qp, kp, vp = _recv_buffer(q, k, v, 1, 0, W, B, S).unbind(dim=3)
  got = ffpa_attn_a2a_func(qp, kp, vp)
  _assert_bitwise(got, _expect(ref, 1, 0, W, B, S), "fp16 inputs")


@needs_kernel
def test_a2a_fake_and_opcheck():
  W, B, S, D = 2, 1, 256, 64
  q, k, v = _planes(W, B, S, D)

  with FakeTensorMode():
    fq = torch.empty(W, B, S, HC, D, dtype=q.dtype, device="cuda")
    fbuf = torch.empty(W, B, S, HC, D, dtype=q.dtype, device="cuda")
    faked = torch.ops.ffpa_attn._fwd_a2a_cuda(fq, fq, fq, fbuf, 0.125)
    assert faked is fbuf
    assert faked.shape == (W, B, S, HC, D)
    assert faked.dtype == q.dtype and faked.device == q.device

  # test_aot_dispatch_dynamic is out of scope by design: the op writes the
  # caller's pre-allocated all-to-all send buffer (declared mutable), which
  # functionalization rejects for custom ops. The fused path is eager-only.
  buf = torch.empty(W, B, S, HC, D, dtype=q.dtype, device="cuda")
  torch.library.opcheck(
    torch.ops.ffpa_attn._fwd_a2a_cuda,
    (q, k, v, buf, 0.125),
    test_utils=("test_schema", "test_faketensor"),
  )


def test_a2a_missing_extension_raises(monkeypatch):
  q, k, v = _planes()
  monkeypatch.setattr(ffpa_attn.cuda, "_ffpa_attn_a2a_cuda", None)
  with pytest.raises(RuntimeError, match="ENABLE_FFPA_A2A_EXT"):
    ffpa_attn_a2a_func(q, k, v)


def test_a2a_rejects_4d_planes():
  q, k, v = _planes()
  with pytest.raises(ValueError, match="5D"):
    ffpa_attn_a2a_func(q[0], k[0], v[0])


def test_a2a_rejects_unsupported_headdim():
  q, k, v = _planes(D=48)
  with pytest.raises(ValueError, match="head_dim"):
    ffpa_attn_a2a_func(q, k, v)


def test_a2a_rejects_unaligned_seqlen():
  q, k, v = _planes(S=192)
  with pytest.raises(ValueError, match="S_local"):
    ffpa_attn_a2a_func(q, k, v)


def test_a2a_rejects_mismatched_shapes():
  q, k, v = _planes()
  with pytest.raises(ValueError, match="k.shape"):
    ffpa_attn_a2a_func(q, k[:, :, :128], v)
  with pytest.raises(ValueError, match="v"):
    ffpa_attn_a2a_func(q, k, v.to(torch.float16))


def test_a2a_rejects_bad_out():
  q, k, v = _planes()
  wrong = torch.empty(2, 1, 256, HC, 128, dtype=q.dtype, device="cuda")
  with pytest.raises(ValueError, match="out must match the q shape"):
    ffpa_attn_a2a_func(q, k, v, out=wrong)
  wide = torch.empty(2, 1, 256, HC, 2 * 64, dtype=q.dtype, device="cuda")
  with pytest.raises(ValueError, match="contiguous"):
    ffpa_attn_a2a_func(q, k, v, out=wide[..., :64])


def test_a2a_rejects_bad_stride():
  q, k, v = _planes()
  wide = torch.randn(2, 1, 256, HC, 2 * 64, dtype=q.dtype, device="cuda")
  with pytest.raises(ValueError, match="stride"):
    ffpa_attn_a2a_func(wide[..., ::2], k, v)
