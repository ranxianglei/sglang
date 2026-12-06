#!/usr/bin/env python3
"""Qwen4-35B-A3B BF16 -> W8A16 (compressed-tensors, 复刻 8199 生产配方).

- int8 对称 per-group-128 (observer=memoryless_minmax, scale=amax/127)
- 布局与 8199 (qwen3.8-27b-w8a16) 逐字段同构:
    weight_packed  I32 [N, K/4]   (4 个 int8 小端打包: q0 | q1<<8 | q2<<16 | q3<<24)
    weight_scale   BF16 [N, K/128]
    weight_shape   I64 [N, K]
- MoE 3D fused experts 拆成 per-expert 2D (CT 标准 MoE 布局, sglang Marlin MoE 直接加载):
    mlp.experts.gate_up_proj.weight [E,2I,H] -> experts.{e}.gate_proj / up_proj 各 [I,H]
    mlp.experts.down_proj.weight    [E,H,I]  -> experts.{e}.down_proj [H,I]
- v2 (2026-12-05): lm_head 也量化 (性能: head bf16 读占解码 ~19.6%)
- 保持 bf16 (不量化): 整个 ple.*, visual, mtp, embed_tokens,
  GDN in_proj_a/b / conv1d / A_log / dt_bias / norm, hyper_connection,
  mlp.gate, shared_expert_gate, indexer 的 layernorm, self_attn q_norm/k_norm
  (quantization_config.ignore 与之一致)
"""
import json, os, sys, time, shutil
import torch
from safetensors.torch import load_file, save_file

SRC = "/mnt/8t/models/qwen4-35b-a3b"
# v2 = v1 + lm_head 也 int8 量化(2026-12-05 性能优化: lm_head bf16 读 1.017GB/次×3次/步
# = ~19.6% 解码时间, int8 减半)。v1 目录 /mnt/8t/models/qwen4-35b-a3b-w8a16 保留回退。
DST = "/mnt/8t/models/qwen4-35b-a3b-w8a16-v2"
G = 128  # group size

def quantize_2d(w: torch.Tensor):
    """[N,K] bf16 -> (packed I32 [N,K/4], scale BF16 [N,K/128], shape I64)"""
    assert w.dim() == 2 and w.dtype == torch.bfloat16
    N, K = w.shape
    assert K % G == 0, f"K={K} not divisible by {G}"
    wf = w.float()
    groups = wf.reshape(N, K // G, G)
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 127.0)  # [N, K//G, 1]
    # 内核约定(dequant.h byte-128 / quantize_weights +bias): 字节必须存 q+128 ∈ [0,255];
    # 旧代码 .to(torch.uint8) 对负数回绕成补码字节(0x81..0xFF)= 根因#1, 2026-12-05 修复。
    q = (torch.clamp(torch.round(groups / scale), -127, 127) + 128).to(torch.uint8)
    q4 = q.reshape(N, K // 4, 4)
    packed = (
        q4[..., 0].to(torch.int32)
        | (q4[..., 1].to(torch.int32) << 8)
        | (q4[..., 2].to(torch.int32) << 16)
        | (q4[..., 3].to(torch.int32) << 24)
    )
    return packed.contiguous(), scale.reshape(N, K // G).to(torch.bfloat16).contiguous(), \
           torch.tensor([N, K], dtype=torch.int64)

QUANT_2D = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
)

stats = {"quantized": 0, "copied": 0, "bytes_in": 0, "bytes_out": 0}

def main():
    os.makedirs(DST, exist_ok=True)
    idx = json.load(open(f"{SRC}/model.safetensors.index.json"))
    weight_map = idx["weight_map"]

    # 非权重文件原样拷贝
    for fn in os.listdir(SRC):
        p = os.path.join(SRC, fn)
        if not os.path.isfile(p) or fn.endswith(".safetensors"):
            continue
        shutil.copy2(p, os.path.join(DST, fn))

    # config.json: 加 quantization_config
    cfg = json.load(open(f"{SRC}/config.json"))
    cfg["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                # lm_head 必须按名字进 targets: get_lm_head_scheme 只认名字命中
                # (module-type "Linear" 不参考), 否则 head 留在 bf16 路径。
                "targets": ["Linear", "lm_head"],
                "weights": {
                    "actorder": None, "block_structure": None, "dynamic": False,
                    "group_size": G, "num_bits": 8, "observer": "memoryless_minmax",
                    "observer_kwargs": {}, "scale_dtype": None, "strategy": "group",
                    "symmetric": True, "type": "int", "zp_dtype": None,
                },
            }
        },
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": [
            "re:^mtp.*",
            "re:.*mtp.*",
            "re:.*visual.*",
            "re:.*linear_attn[.]in_proj_a$",
            "re:.*linear_attn[.]in_proj_b$",
            "re:.*ple[.].*",
        ],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.17.1",
    }
    json.dump(cfg, open(f"{DST}/config.json", "w"), indent=2, ensure_ascii=False)

    shards = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, []).append(name)

    t0 = time.time()
    for i, (shard, names) in enumerate(sorted(shards.items()), 1):
        src_tensors = load_file(os.path.join(SRC, shard), device="cpu")
        out = {}
        new_map_names = []
        for name in names:
            w = src_tensors[name]
            stats["bytes_in"] += w.numel() * w.element_size()
            if name.endswith(QUANT_2D) and not name.startswith("mtp."):
                # MTP 层必须保持 bf16 (8199 配方 re:.*mtp.* ignore)
                base = name[: -len(".weight")]
                packed, scale, shape = quantize_2d(w)
                out[base + ".weight_packed"] = packed
                out[base + ".weight_scale"] = scale
                out[base + ".weight_shape"] = shape
                stats["quantized"] += 1
                new_map_names += [base + s for s in (".weight_packed", ".weight_scale", ".weight_shape")]
            elif name.endswith(".mlp.experts.gate_up_proj") and not name.startswith("mtp."):
                # ckpt 里 fused experts 名字没有 .weight 后缀
                assert w.dim() == 3, f"{name} {w.shape}"
                E, twoI, H = w.shape
                I = twoI // 2
                for e in range(E):
                    for tag, sl in (("gate", slice(0, I)), ("up", slice(I, 2 * I))):
                        base = name[:-len("gate_up_proj")] + f"{e}.{tag}_proj"
                        packed, scale, shape = quantize_2d(w[e, sl, :])
                        out[base + ".weight_packed"] = packed
                        out[base + ".weight_scale"] = scale
                        out[base + ".weight_shape"] = shape
                stats["quantized"] += 1
                # 索引名必须带完整 layers 前缀(=写进 shard 的 base), 旧代码硬编码 ".mlp.experts." 丢前缀 -> 索引坏
                _pfx = name[: -len("gate_up_proj")]
                new_map_names += [_pfx + f"{e}.{tag}_proj{sfx}" for e in range(E)
                                  for tag in ("gate", "up")
                                  for sfx in (".weight_packed", ".weight_scale", ".weight_shape")]
            elif name.endswith(".mlp.experts.down_proj") and not name.startswith("mtp."):
                assert w.dim() == 3, f"{name} {w.shape}"
                E, H, I = w.shape
                for e in range(E):
                    base = name[:-len("down_proj")] + f"{e}.down_proj"
                    packed, scale, shape = quantize_2d(w[e])
                    out[base + ".weight_packed"] = packed
                    out[base + ".weight_scale"] = scale
                    out[base + ".weight_shape"] = shape
                stats["quantized"] += 1
                _pfx = name[: -len("down_proj")]
                new_map_names += [_pfx + f"{e}.down_proj{sfx}" for e in range(E)
                                  for sfx in (".weight_packed", ".weight_scale", ".weight_shape")]
            elif name == "lm_head.weight":
                # v2: head 也量化 (targets 按名字命中 + ignore 已移除)。
                # 布局同普通 Linear: lm_head.weight_packed/.weight_scale/.weight_shape
                base = name[: -len(".weight")]
                packed, scale, shape = quantize_2d(w)
                out[base + ".weight_packed"] = packed
                out[base + ".weight_scale"] = scale
                out[base + ".weight_shape"] = shape
                stats["quantized"] += 1
                new_map_names += [base + s for s in (".weight_packed", ".weight_scale", ".weight_shape")]
                weight_map.pop(name, None)
            else:
                out[name] = w
                stats["copied"] += 1
                new_map_names.append(name)
        save_file(out, os.path.join(DST, shard), metadata={"format": "pt"})
        for nn in new_map_names:
            weight_map[nn] = shard
        # 清理已被量化版本替代的旧索引名: fused experts + QUANT_2D 原始 .weight
        # (否则 weight_map 残留 phantom .weight 指向不含该张量的 shard)
        for name in names:
            if name.startswith("mtp."):
                continue
            if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")) or name.endswith(QUANT_2D):
                weight_map.pop(name, None)
        del src_tensors, out
        dt = time.time() - t0
        print(f"[{i:2d}/{len(shards)}] {shard}: {len(names)} tensors -> done in {dt:.0f}s", flush=True)

    out_idx = {k: v for k, v in idx.items() if k != "weight_map"}
    out_idx["weight_map"] = weight_map
    json.dump(out_idx, open(f"{DST}/model.safetensors.index.json", "w"), indent=1)
    print(f"DONE {dt=:.0f}s  quantized={stats['quantized']} copied={stats['copied']}", flush=True)
    total = sum(os.path.getsize(os.path.join(DST, f)) for f in os.listdir(DST) if f.endswith(".safetensors"))
    print(f"dst total: {total/1e9:.1f} GB", flush=True)

if __name__ == "__main__":
    main()
