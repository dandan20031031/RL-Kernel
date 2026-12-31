# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Offline tests of GLM-5.4's original MXFP8 layout (RFC #1388 row 46)."""

import hashlib
import json
import weakref

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.glm_loop import checkpoint_identity as identity
from rl_engine.models.glm_loop import mxfp8_release_loader as loader
from rl_engine.moe.mx_format import MXTensor

PROJ = "model.language_model.layers.10.mlp.experts.0.up_proj.weight"
SCALE = f"{PROJ}_scale_inv"
GATE = "loop_region_gate_1_0.weight"
SHARD = "model-00001-of-00282.safetensors"
INDEX = "model.safetensors.index.json"
CONFIG = {
    "quant_method": "mxfp8",
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "scale_fmt": "ue8m0",
    "weight_block_size": [1, 32],
    "modules_to_not_convert": ["model.language_model.loop_damp_gates.0"],
}
CPU = torch.device("cpu")


def tensors():
    weights = torch.tensor([[1.5, -2.0], [-0.5, 3.0]]).repeat_interleave(32, dim=1)
    return {
        PROJ: weights.to(torch.float8_e4m3fn),
        SCALE: torch.tensor([[126, 129], [128, 125]], dtype=torch.uint8),
        GATE: torch.tensor([[1.25, -3.5]], dtype=torch.bfloat16),
    }


def test_row_scales_and_exclusion(tmp_path):
    data = tensors()
    save_file(data, tmp_path / SHARD)
    loaded = {
        item.name: item
        for item in loader._read_shard(tmp_path / SHARD, set(data), {PROJ: SCALE}, CPU)
    }
    assert set(loaded) == {PROJ, GATE}
    assert loaded[GATE].weight.dtype == torch.bfloat16
    assert torch.equal(loaded[GATE].weight, data[GATE])
    assert loaded[GATE].dequantized is None
    mx = loaded[PROJ].weight
    assert isinstance(mx, MXTensor)
    assert torch.equal(mx.codes, data[PROJ].view(torch.uint8))
    assert torch.equal(mx.scales, data[SCALE])
    expected = torch.tensor([[0.75, -8.0], [-1.0, 0.75]]).repeat_interleave(32, dim=1)
    assert torch.equal(loaded[PROJ].dequantized, expected)
    assert loaded[PROJ].activation_backend is None


@pytest.mark.parametrize(
    "field,bad",
    [
        ("activation_scheme", "static"),
        ("quant_method", "fp8"),
        ("fmt", "e5m2"),
        ("scale_fmt", "float32"),
        ("weight_block_size", [128, 128]),
        ("weight_block_size", [32, 32]),
        ("weight_block_size", [True, 32]),
        ("weight_block_size", [1, 32.0]),
    ],
)
def test_reject_wrong_recipe(field, bad):
    loader._check_config(CONFIG)
    with pytest.raises(ValueError, match=field):
        loader._check_config({**CONFIG, field: bad})


@pytest.mark.parametrize(
    "name,replacement,reason",
    [
        (PROJ, torch.ones(2, 64), "E4M3 matrix"),
        (PROJ, torch.empty(0, 64, dtype=torch.float8_e4m3fn), "E4M3 matrix"),
        (PROJ, torch.zeros(2, 63).to(torch.float8_e4m3fn), "divisible by 32"),
        (PROJ, torch.full((2, 64), float("nan")).to(torch.float8_e4m3fn), "non-finite E4M3"),
        (SCALE, torch.ones(2, 2), "U8 UE8M0"),
        (SCALE, torch.ones(1, 2, dtype=torch.uint8), "U8 UE8M0"),
        (SCALE, torch.full((2, 2), 255, dtype=torch.uint8), "exponent 255"),
        (SCALE, torch.full((2, 2), 254, dtype=torch.uint8), "FP32 product"),
        (GATE, torch.ones(1, 2, dtype=torch.uint8), "BF16 exclusion"),
        (GATE, torch.tensor([torch.inf], dtype=torch.bfloat16), "non-finite BF16"),
    ],
)
def test_bad_shard_tensor(tmp_path, name, replacement, reason):
    data = {**tensors(), name: replacement}
    save_file(data, tmp_path / SHARD)
    with pytest.raises(ValueError, match=reason) as error:
        list(loader._read_shard(tmp_path / SHARD, set(data), {PROJ: SCALE}, CPU))
    assert (GATE if name == GATE else PROJ) in str(error.value)


def test_unindexed_tensor(tmp_path):
    data = tensors()
    save_file({**data, "extra": torch.zeros(1)}, tmp_path / SHARD)
    with pytest.raises(ValueError, match="shard inventory mismatch at extra"):
        list(loader._read_shard(tmp_path / SHARD, set(data), {PROJ: SCALE}, CPU))


def test_every_finite_code_including_signed_zero():
    codes = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
    codes[(codes & 127) == 127] = 0
    scales = torch.full((8, 1), 127, dtype=torch.uint8)
    weight = codes.view(torch.float8_e4m3fn)
    _, actual = loader._load_pair(PROJ, weight, scales, CPU)
    assert torch.equal(actual.view(torch.int32), weight.float().view(torch.int32))


def test_wrong_dequantizer_reports_first_element(monkeypatch):
    data = tensors()
    # A wrong implementation broadcasts the first row's scales over both rows.
    monkeypatch.setattr(
        loader,
        "mx_dequantize",
        lambda mx: mx.codes.view(torch.float8_e4m3fn).float()
        * torch.tensor([0.5, 4.0]).repeat_interleave(32),
    )
    with pytest.raises(ValueError, match=r"dequantization mismatch at \[1, 0\]"):
        loader._load_pair(PROJ, data[PROJ], data[SCALE], CPU)


def test_loaded_byte_mismatch():
    data = tensors()[GATE]
    with pytest.raises(ValueError, match="loaded bytes differ"):
        loader._check_bytes(GATE, data, data.flip(1))


def pin_snapshot(root, monkeypatch):
    files = {}
    for path in root.iterdir():
        raw = path.read_bytes()
        files[path.name] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    monkeypatch.setitem(identity.RELEASES, "zai-org/GLM-5.4", {"files": files})
    return files


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    data = tensors()
    save_file(data, tmp_path / SHARD)
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(data, SHARD)}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": CONFIG}))
    pin_snapshot(tmp_path, monkeypatch)
    return tmp_path


def test_pinned_release_and_subset(pinned):
    all_items = list(loader.load_release(pinned))
    assert {item.name for item in all_items} == {PROJ, GATE}
    assert len(list(loader.load_release(pinned, shards=[SHARD]))) == 2
    for bad in ([], [SHARD, SHARD], ["other.safetensors"], SHARD, [[]], {SHARD: False}, True):
        with pytest.raises(ValueError, match="distinct shards|release index"):
            list(loader.load_release(pinned, shards=bad))


@pytest.mark.parametrize("file", ["config.json", INDEX, SHARD])
def test_pin_checked_before_use(pinned, file):
    path = pinned / file
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256") as error:
        list(loader.load_release(pinned))
    assert file in str(error.value)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() < (8, 9),
    reason="requires NVIDIA SM89+",
)
def test_cuda_load_and_dynamic_activation(pinned):
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant as cuda

    if cuda.backend_name() == "jit":
        from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available

        if not CUDA_HOME or not is_ninja_available():
            pytest.skip("CUDA activation JIT needs nvcc and Ninja")
    items = list(loader.load_release(pinned, shards=[SHARD], device="cuda"))
    item = next(w for w in items if w.name == PROJ)
    assert item.activation_backend.endswith(".mxfp8_act_quant_forward")
    assert item.weight.codes.is_cuda and item.weight.scales.is_cuda
    assert item.dequantized.is_cuda
    assert torch.equal(item.dequantized.cpu()[:, 32], torch.tensor([-8.0, 0.75]))


def test_corrupt_last_tile(monkeypatch):
    original = loader.mx_dequantize

    def corrupt(mx):
        out = original(mx)
        out[-1, -1] = -0.0
        return out

    monkeypatch.setattr(loader, "mx_dequantize", corrupt)
    weight = torch.zeros(1025, 1024).to(torch.float8_e4m3fn)
    scale = torch.full((1025, 32), 127, dtype=torch.uint8)
    with pytest.raises(ValueError, match=r"dequantization mismatch at \[1024, 1023\]"):
        loader._load_pair(PROJ, weight, scale, CPU)


def test_scale_byte_and_boundary_exponents():
    data = tensors()
    data[SCALE][0, 0] = 0
    data[SCALE][1, 1] = 253
    _, out = loader._load_pair(PROJ, data[PROJ], data[SCALE], CPU)
    assert out[0, 0].item() == 1.5 * 2**-127
    assert out[1, -1].item() == 3.0 * 2**126
    with pytest.raises(ValueError, match="weight_scale_inv: loaded bytes"):
        loader._check_bytes(SCALE, data[SCALE], data[SCALE].flip(0))


def test_wrong_activation_device(monkeypatch):
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant as cuda

    def fallback(x):
        baseline = loader.mx_quantize(x, "e4m3")
        return baseline.to("meta")

    monkeypatch.setattr(cuda, "mxfp8_act_quant_fwd_cuda", fallback)
    with pytest.raises(ValueError, match="activation.*device"):
        loader._check_activation(64, CPU)


def test_inconsistent_scale_assignment(pinned, monkeypatch):
    index = json.loads((pinned / INDEX).read_bytes())
    index["weight_map"][SCALE] = "second.safetensors"
    raw = json.dumps(index).encode()
    (pinned / INDEX).write_bytes(raw)
    files = identity.RELEASES["zai-org/GLM-5.4"]["files"]
    monkeypatch.setitem(files, INDEX, {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    with pytest.raises(ValueError, match="scale is in another shard"):
        list(loader.load_release(pinned, shards=[SHARD]))


def test_fp32_router_bias_and_bf16_gate(tmp_path):
    router = "model.language_model.layers.10.mlp.gate"
    bias = f"{router}.e_score_correction_bias"
    gate = f"{router}.weight"
    data = {bias: torch.tensor([1.000123, -2.004]), gate: torch.ones(2, 64, dtype=torch.bfloat16)}
    save_file(data, tmp_path / SHARD)
    items = {w.name: w for w in loader._read_shard(tmp_path / SHARD, set(data), {}, CPU)}
    assert items[bias].weight.dtype == torch.float32
    assert torch.equal(items[bias].weight, data[bias])
    assert items[bias].dequantized is None
    assert items[gate].weight.dtype == torch.bfloat16
    save_file({**data, bias: data[bias].bfloat16()}, tmp_path / "bad.safetensors")
    with pytest.raises(ValueError, match="e_score_correction_bias.*FP32"):
        list(loader._read_shard(tmp_path / "bad.safetensors", set(data), {}, CPU))


def test_device_checks_before_loading(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="CPU and NVIDIA CUDA"):
        list(loader.load_release(tmp_path, device="meta"))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    with pytest.raises(ValueError, match="requires SM89"):
        list(loader.load_release(tmp_path, device="cuda"))


@pytest.mark.parametrize("field", ["codes", "scales"])
def test_corrupt_activation_readback(monkeypatch, field):
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant as cuda

    def corrupt(x):
        mx = loader.mx_quantize(x, "e4m3")
        getattr(mx, field)[1, -1] ^= 1
        return mx

    monkeypatch.setattr(cuda, "mxfp8_act_quant_fwd_cuda", corrupt)
    with pytest.raises(ValueError, match=f"activation {field}: loaded bytes"):
        loader._check_activation(64, CPU)


def test_only_requested_shards_need_to_be_local(tmp_path, monkeypatch):
    data = tensors()
    missing = "model-00002-of-00282.safetensors"
    save_file({PROJ: data[PROJ], SCALE: data[SCALE]}, tmp_path / SHARD)
    index = {PROJ: SHARD, SCALE: SHARD, GATE: missing}
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": index}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": CONFIG}))
    files = pin_snapshot(tmp_path, monkeypatch)
    files[missing] = {"sha256": "0" * 64, "size": 1}
    assert [w.name for w in loader.load_release(tmp_path, shards=[SHARD])] == [PROJ]
    with pytest.raises(FileNotFoundError, match=missing):
        list(loader.load_release(tmp_path))


@pytest.mark.parametrize("field", ["codes", "scales"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_dequantizer_cannot_modify_packed_weights(pinned, monkeypatch, field, when):
    original = loader.mx_dequantize

    def corrupt(mx):
        if when == "before":
            getattr(mx, field)[0, 0] ^= 1
        out = original(mx)
        if when == "after":
            getattr(mx, field)[0, 0] ^= 1
        return out

    monkeypatch.setattr(loader, "mx_dequantize", corrupt)
    with pytest.raises(ValueError, match="loaded bytes differ") as error:
        list(loader.load_release(pinned))
    expected = SCALE if field == "scales" else PROJ
    assert str(error.value).startswith(f"{expected}:")


@pytest.mark.parametrize("field", ["shape", "elem_format"])
def test_activation_metadata_must_match_reference(monkeypatch, field):
    from dataclasses import replace

    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant as cuda

    def wrong_layout(x):
        mx = loader.mx_quantize(x, "e4m3")
        return replace(mx, **{field: (1, 128) if field == "shape" else "e2m1"})

    monkeypatch.setattr(cuda, "mxfp8_act_quant_fwd_cuda", wrong_layout)
    monkeypatch.setattr(cuda, "backend", lambda: cuda)
    with pytest.raises(ValueError, match="activation.*layout"):
        loader._check_activation(64, CPU)


def test_wrong_scale_name_in_same_shard(tmp_path, monkeypatch):
    other = PROJ.replace("up_proj", "gate_proj")
    data = tensors()
    data[other] = data[PROJ].clone()
    data[other + "_scale_inv"] = data[SCALE].flip(1)
    save_file(data, tmp_path / SHARD)
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(data, SHARD)}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": CONFIG}))
    pin_snapshot(tmp_path, monkeypatch)
    swapped = {PROJ: other + "_scale_inv", other: SCALE}
    monkeypatch.setattr(identity, "map_scales", lambda root: swapped)
    with pytest.raises(ValueError, match="unexpected scale name"):
        list(loader.load_release(tmp_path))


@pytest.mark.parametrize("field", ["codes", "scales"])
def test_activation_must_refresh_on_new_input(monkeypatch, field):
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant as cuda

    previous = None

    def reuse_first(x):
        nonlocal previous
        mx = loader.mx_quantize(x, "e4m3")
        if previous is None:
            previous = getattr(mx, field).clone()
        else:
            getattr(mx, field).copy_(previous)
        return mx

    monkeypatch.setattr(cuda, "mxfp8_act_quant_fwd_cuda", reuse_first)
    monkeypatch.setattr(cuda, "backend", lambda: cuda)
    with pytest.raises(ValueError, match=f"activation {field}: loaded bytes"):
        loader._check_activation(64, CPU)


def test_stream_releases_previous_weight_before_next_decode(tmp_path, monkeypatch):
    data = tensors()
    other = PROJ.replace("up_proj", "gate_proj")
    data[other] = data[PROJ].clone()
    data[other + "_scale_inv"] = data[SCALE].clone()
    save_file(data, tmp_path / SHARD)
    pairs = {PROJ: SCALE, other: other + "_scale_inv"}
    previous = []
    original = loader._load_pair

    def check_released(*args):
        assert all(ref() is None for ref in previous)
        return original(*args)

    monkeypatch.setattr(loader, "_load_pair", check_released)
    for item in loader._read_shard(tmp_path / SHARD, set(data), pairs, CPU):
        if item.dequantized is None:
            previous.append(weakref.ref(item.weight))
        else:
            previous.extend(map(weakref.ref, (item.weight.codes, item.dequantized)))
        del item
    assert len(previous) == 5


@pytest.mark.parametrize("requested, expected", [("cuda", "cuda:1"), ("cuda:0", "cuda:0")])
def test_cuda_device_is_resolved_for_the_stream(pinned, monkeypatch, requested, expected):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    devices = []

    def capture(path, names, scales, device):
        devices.append(device)
        return iter(())

    monkeypatch.setattr(loader, "_read_shard", capture)
    list(loader.load_release(pinned, device=requested))
    assert devices == [torch.device(expected)]
