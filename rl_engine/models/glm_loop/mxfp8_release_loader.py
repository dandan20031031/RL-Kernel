# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Load and check the original GLM-5.4 MXFP8 release (RFC #1388, row 46).

The published scales are U8 exponent bytes, one per 32 columns of *each* row.
Miles-converted FP8 and DeepSeek's 32 x 32 scales have different layouts.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from rl_engine.models.glm_loop import checkpoint_identity as identity
from rl_engine.moe.mx_format import MX_BLOCK, MXTensor, mx_dequantize, mx_quantize

_RELEASE = "zai-org/GLM-5.4"
_INDEX = "model.safetensors.index.json"


class LoadedWeight(NamedTuple):
    """One logical weight. Exclusions retain BF16 or the router bias in FP32."""

    name: str
    weight: MXTensor | torch.Tensor
    dequantized: torch.Tensor | None
    activation_backend: str | None


def _check_config(config: Mapping) -> None:
    if not isinstance(config, Mapping):
        raise ValueError("missing MXFP8 quantization_config")
    for field, expected in (
        ("quant_method", "mxfp8"),
        ("activation_scheme", "dynamic"),
        ("fmt", "e4m3"),
        ("scale_fmt", "ue8m0"),
    ):
        if config.get(field) != expected:
            raise ValueError(f"expected {field}={expected!r} for {_RELEASE}")
    block = config.get("weight_block_size")
    if block != [1, MX_BLOCK] or any(type(d) is not int for d in block):
        raise ValueError("expected weight_block_size [1, 32]")


def _e4m3_table() -> np.ndarray:
    """Decode independently of torch's float8 conversion, including signed zero."""
    code: np.ndarray = np.arange(256, dtype=np.int32)
    exponent, fraction = (code >> 3) & 15, code & 7
    mantissa = np.where(exponent == 0, fraction, 8 + fraction).astype(np.float32)
    value = np.ldexp(mantissa, np.maximum(exponent, 1) - 10)
    value[(code & 127) == 127] = np.nan
    return np.where(code >= 128, -value, value)


_E4M3 = _e4m3_table()


def _check_bytes(name: str, source: torch.Tensor, loaded: torch.Tensor) -> None:
    if loaded.dtype != source.dtype or loaded.shape != source.shape:
        raise ValueError(f"{name}: loaded layout differs from shard")
    # Avoid an extra host copy of large embeddings and LM head weights.
    expected = source.flatten().view(torch.uint8).split(1 << 25)
    actual = loaded.flatten().view(torch.uint8).split(1 << 25)
    for left, right in zip(expected, actual, strict=True):
        if not torch.equal(left, right.cpu()):
            raise ValueError(f"{name}: loaded bytes differ from shard")


def _load_pair(
    name: str, weight: torch.Tensor, scale: torch.Tensor, device: torch.device
) -> tuple[MXTensor, torch.Tensor]:
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or not weight.numel():
        raise ValueError(f"{name}: expected a nonempty E4M3 matrix")
    n, k = weight.shape
    if k % MX_BLOCK or scale.dtype != torch.uint8 or scale.shape != (n, k // MX_BLOCK):
        raise ValueError(f"{name}: expected U8 UE8M0 scales [{n}, K/32] with K divisible by 32")
    if (scale == 255).any():
        raise ValueError(f"{name}: reserved UE8M0 exponent 255")

    codes = weight.view(torch.uint8)
    # Keep the shard bytes independent even on CPU so in-place writes are detectable.
    mx = MXTensor(
        codes.to(device, copy=True), scale.to(device, copy=True), "e4m3", tuple(weight.shape)
    )
    decoded = mx_dequantize(mx)
    _check_bytes(name, codes, mx.codes)
    _check_bytes(f"{name}_scale_inv", scale, mx.scales)
    if (
        decoded.shape != weight.shape
        or decoded.dtype != torch.float32
        or decoded.device != mx.codes.device
    ):
        raise ValueError(f"{name}: invalid dequantized layout")

    # Bound CPU reference and device readback memory, even for the wide o_proj.
    rows = max(1, (1 << 20) // k)
    for start in range(0, n, rows):
        tile = slice(start, start + rows)
        elements = _E4M3[codes[tile].numpy()].reshape(-1, k // MX_BLOCK, MX_BLOCK)
        exponents = scale[tile].numpy().astype(np.int32) - 127
        with np.errstate(over="ignore", under="ignore"):
            ref = np.ldexp(elements, exponents[..., None]).reshape(-1, k)
        if not np.isfinite(ref).all():
            raise ValueError(f"{name}: non-finite E4M3 or FP32 product")
        actual = decoded[tile].cpu().numpy()
        mismatch = actual.view(np.uint32) != ref.view(np.uint32)
        if mismatch.any():
            row, col = divmod(int(mismatch.argmax()), k)
            raise ValueError(f"{name}: dequantization mismatch at [{start + row}, {col}]")
    return mx, decoded


def _check_activation(k: int, device: torch.device) -> str:
    """Check that changing values at the same shape refreshes both codes and scales."""
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant as cuda

    x = (torch.arange(k, device="cpu") % 71 - 32).to(torch.bfloat16)
    probe = torch.stack((x, x.flip(0) / 16))
    # Change sign and exponent so reusing either output from the first call fails.
    for batch in (probe, -probe / 8):
        expected = mx_quantize(batch, "e4m3")
        inputs = batch.to(device)
        actual = cuda.mxfp8_act_quant_fwd_cuda(inputs)
        if actual.shape != expected.shape or actual.elem_format != expected.elem_format:
            raise ValueError("activation quantizer returned an invalid layout")
        if actual.codes.device != inputs.device or actual.scales.device != inputs.device:
            raise ValueError("activation quantizer returned data on the wrong device")
        _check_bytes("activation codes", expected.codes, actual.codes)
        _check_bytes("activation scales", expected.scales, actual.scales)
    return f"{cuda.backend().__name__}.mxfp8_act_quant_forward"


def _read_shard(
    path: Path, names: set[str], scales: Mapping[str, str], device: torch.device
) -> Iterator[LoadedWeight]:
    from safetensors import safe_open

    backends: dict[int, str] = {}
    with safe_open(str(path), framework="pt", device="cpu") as shard:
        actual = set(shard.keys())
        if not names or actual != names:
            key = min(actual ^ names, default="<empty>")
            raise ValueError(f"{path.name}: shard inventory mismatch at {key}")
        for name in sorted(names.difference(scales.values())):
            tensor = shard.get_tensor(name)
            if name not in scales:
                bias = name.endswith(".mlp.gate.e_score_correction_bias")
                dtype, label = (torch.float32, "FP32") if bias else (torch.bfloat16, "BF16")
                if tensor.dtype != dtype or not tensor.numel():
                    raise ValueError(f"{name}: expected a nonempty {label} exclusion")
                loaded = tensor.to(device)
                _check_bytes(name, tensor, loaded)
                if not all(
                    torch.isfinite(chunk).all() for chunk in loaded.flatten().split(1 << 24)
                ):
                    raise ValueError(f"{name}: non-finite {label} exclusion")
                yield LoadedWeight(name, loaded, None, None)
                del loaded
                continue

            mx, decoded = _load_pair(name, tensor, shard.get_tensor(scales[name]), device)
            k = tensor.shape[1]
            if device.type == "cuda" and k not in backends:
                backends[k] = _check_activation(k, device)
            yield LoadedWeight(name, mx, decoded, backends.get(k))
            # Release the previous matrix before allocating the next FP32 decode.
            del mx, decoded


def load_release(
    root: Path, *, shards: Sequence[str] | None = None, device: str | torch.device = "cpu"
) -> Iterator[LoadedWeight]:
    """Verify row 01 pins and stream one logical tensor at a time from selected shards.

    Consume the iterator to completion to qualify the selection. Omit shards for the
    complete release. CUDA checks two batches per input width in each shard
    on the device selected at the start of iteration. CPU runs only the load
    and dequantization checks.
    """
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and torch.version.hip):
        raise ValueError("GLM-5.4 release audit supports CPU and NVIDIA CUDA")
    if target.type == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability(target) < (8, 9)
    ):
        raise ValueError("CUDA MXFP8 activation quantization requires SM89+")
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    identity.verify_files(root, _RELEASE, ["config.json", _INDEX])
    _check_config(json.loads((root / "config.json").read_bytes()).get("quantization_config"))
    index = json.loads((root / _INDEX).read_bytes())["weight_map"]
    scales = identity.map_scales(root)
    members: dict[str, set[str]] = defaultdict(set)
    for name, shard in index.items():
        members[shard].add(name)
    if not scales:
        raise ValueError("release contains no MXFP8 pairs")
    for name, scale in scales.items():
        if scale != f"{name}_scale_inv":
            raise ValueError(f"{name}: unexpected scale name {scale}")
        if index[name] != index[scale]:
            raise ValueError(f"{name}: scale is in another shard")

    if shards is not None and (
        not isinstance(shards, Sequence) or isinstance(shards, (str, bytes))
    ):
        raise ValueError("expected a sequence of distinct shards")
    selected = tuple(sorted(members)) if shards is None else tuple(shards)
    if (
        not selected
        or any(not isinstance(key, str) for key in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("expected a nonempty selection of distinct shards")
    for shard in selected:
        if shard not in members:
            raise ValueError(f"{shard}: not in the release index")
    for shard in selected:
        identity.verify_files(root, _RELEASE, [shard])
        yield from _read_shard(root / shard, members[shard], scales, target)
