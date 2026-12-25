#!/usr/bin/env python3
"""Meta's Muse-Glimmer-1.5-30B-INT4 (fractional_q4, w = (q + o) s per 256 k) as a checkpoint xenithium-server loads.

Usage: tools/quant/convert_muse_qat.py SRC DST      (needs numpy; no GPU; DST must be new or empty; about 25 GB)

The trunk's codes, scales and offsets are copied exactly: .qweight / .scales / .qzeros in the GPTQ g128 layout (each
256-k scale written for both of its 128-k groups) plus .qoffset, F16 [k/256][n]. The embedding, the lm_head and the
vision tower are dequantised to bf16. With offsets the prompt GEMMs run W4A8 on oneDNN: --prefill-w4 a8."""
import json
import os
import shutil
import struct
import sys

import numpy as np

M = "model.language_model."
MODULES = ["self_attn." + x + "_proj" for x in ("q", "k", "v", "gate", "o")] + ["mlp." + x + "_proj" for x in ("gate", "up", "down")]
NORMS = ("input", "post_attention", "pre_feedforward", "post_feedforward")
DTYPES = {"U8": np.uint8, "I8": np.int8, "F16": np.float16, "BF16": np.uint16}  # bf16 as its bits


def bf16(x):
    """fp32 -> bf16 bits, to nearest even"""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class Source:
    def __init__(self, path):
        self.path, self.tensors = path, {}
        with open(f"{path}/model.safetensors.index.json") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        for shard in shards:
            with open(f"{path}/{shard}", "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            self.tensors.update({k: (shard, 8 + n, v) for k, v in header.items()})

    def get(self, name):
        shard, base, v = self.tensors[name]
        a, b = v["data_offsets"]
        with open(f"{self.path}/{shard}", "rb") as f:
            f.seek(base + a)
            return np.frombuffer(f.read(b - a), DTYPES[v["dtype"]]).reshape(v["shape"])

    def dequantised(self, module, group, bias):
        """a .weight_packed matrix as bf16: (q + offset) s, or q s + min (the vision tower)"""
        packed, s = self.get(module + ".weight_packed"), self.get(module + ".weight_scale").astype(np.float32)
        o = self.get(module + "." + bias).astype(np.float32)
        out = np.empty((packed.shape[0], packed.shape[1] * 2), np.uint16)
        for i in range(0, len(packed), 8192):  # row blocks keep the peak small
            p = packed[i:i + 8192]
            q = np.empty((len(p), p.shape[1] * 2), np.float32)
            q[:, ::2], q[:, 1::2] = p & 15, p >> 4
            q, a, b = q.reshape(len(p), -1, group), s[i:i + 8192, :, None], o[i:i + 8192, :, None]
            out[i:i + 8192] = bf16((q + b) * a if bias == "weight_offset" else q * a + b).reshape(len(p), -1)
        return out


def write_shard(path, tensors):
    """tensors: an iterable of (name, dtype, array); the body goes to a side file, so one tensor is in memory at a time"""
    header, offset = {}, 0
    with open(path + ".body", "wb") as body:
        for name, dtype, a in tensors:
            raw = np.ascontiguousarray(a).tobytes()
            body.write(raw)
            header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
            offset += len(raw)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as out, open(path + ".body", "rb") as body:
        out.write(struct.pack("<Q", len(text)) + text)
        shutil.copyfileobj(body, out, 1 << 24)
    os.remove(path + ".body")
    return list(header), offset


def misc(src):
    yield M + "embed_tokens.weight", "BF16", src.dequantised(M + "embed_tokens", 256, "weight_offset")
    yield "lm_head.weight", "BF16", src.dequantised("lm_head", 256, "weight_offset")
    yield M + "norm.weight", "BF16", src.get(M + "norm.weight")


def layers(src, first, last):
    for l in range(first, last):
        p = f"{M}layers.{l}."
        for norm in NORMS:
            yield p + norm + "_layernorm.weight", "BF16", src.get(p + norm + "_layernorm.weight")
        for module in MODULES:
            packed, s, o = (src.get(p + module + ".weight_" + x) for x in ("packed", "scale", "offset"))
            n, k = packed.shape[0], packed.shape[1] * 2
            if n % 16 or k % 256 or s.shape != (n, k // 256) or o.shape != s.shape:
                raise SystemExit(f"{p}{module}: {packed.shape} with scales {s.shape} is not int4 in groups of 256")
            yield p + module + ".qweight", "I32", packed.reshape(n, k // 8, 4).view(np.int32)[..., 0].T
            yield p + module + ".scales", "F16", np.repeat(s, 2, 1).T
            yield p + module + ".qzeros", "I32", np.full((k // 128, n // 8), 0x77777777, np.int32)
            yield p + module + ".qoffset", "F16", o.T


def vision(src):
    for name, (_, _, v) in src.tensors.items():
        if not name.startswith("model.vision"):
            continue
        if name.endswith(".weight_packed"):
            yield name[:-len("_packed")], "BF16", src.dequantised(name[:-len(".weight_packed")], 32, "weight_min")
        elif v["dtype"] == "I8":
            w, s = src.get(name).astype(np.float32), src.get(name + "_scale").astype(np.float32)
            yield name, "BF16", bf16(w.reshape(len(w), -1, 32) * s[..., None]).reshape(w.shape)
        elif v["dtype"] == "BF16":
            yield name, "BF16", src.get(name)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    path, dst = sys.argv[1:]
    with open(path + "/config.json") as f:
        config = json.load(f)
    if config.get("model_type") != "muse_glimmer":
        raise SystemExit(f"{path}: model_type {config.get('model_type')}, not muse_glimmer")
    os.makedirs(dst, exist_ok=True)
    if os.listdir(dst):
        raise SystemExit(f"{dst} is not empty")
    src, count = Source(path), config["text_config"]["num_hidden_layers"]
    shards = {"model-misc.safetensors": misc(src), "model-vision.safetensors": vision(src)}
    shards.update({f"model-layers-{i:02d}.safetensors": layers(src, i, min(i + 13, count)) for i in range(0, count, 13)})
    index, total = {}, 0
    for shard, tensors in shards.items():
        names, size = write_shard(f"{dst}/{shard}", tensors)
        index.update({k: shard for k in names})
        total += size
        print(shard, round(size / 1e9, 2), "GB", flush=True)
    with open(dst + "/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": index}, f)
    config["quantization_config"] = {"quant_method": "gptq", "format": "gptq", "pack_dtype": "int32", "bits": 4, "group_size": 128,
                                     "sym": True, "desc_act": False, "lm_head": False}
    with open(dst + "/config.json", "w") as f:
        json.dump(config, f, indent=1)
    for name in ("chat_template.jinja", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        if os.path.exists(f"{path}/{name}"):
            shutil.copy(f"{path}/{name}", dst)


if __name__ == "__main__":
    main()
