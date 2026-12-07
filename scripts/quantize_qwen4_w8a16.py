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
- v3 (2026-12-07): 只 int8 量化 MoE 路由专家(experts)。GDN/QSA/shared_expert/lm_head
  全部留 bf16——v2 把 GDN 三大投影(in_proj_qkv/z/out)量成 int8 是 8399 质量下降的
  头号嫌疑(8299 gdnbf16 先例: GDN int8 损伤标准题库测不出, 只能真实负载主观判别);
  lm_head 量化省的是解码带宽(~19.6%)但属最敏感层。v3 用质量换回这部分, 代价是显存
  比 v2 多占 ~2GB(GDN/QSA/shared/lm_head 回 bf16); 解码速度服务端实测与 v2 基本持平
  (单流 N=1 ~260 tok/s, lm_head/GDN 回 bf16 增的带宽未成瓶颈), 干净无载 A/B 待重测。
- 保持 bf16 (不量化): GDN(linear_attn.*)、QSA(self_attn.*)、shared_expert.*、lm_head、
  整个 ple.*、visual、mtp、embed_tokens、mlp.gate(router)、shared_expert_gate、
  各 norm / conv1d / A_log / dt_bias / hyper_connection
  (quantization_config.ignore 与之一致; targets 去掉 "lm_head" 使 head 走 bf16 路径)
"""
import json, os, sys, time, shutil
import torch
from safetensors.torch import load_file, save_file

SRC = "/mnt/8t/models/qwen4-35b-a3b"
# v3 = 只量化 MoE 路由专家, 其余全 bf16(GDN/QSA/shared/lm_head)。v1/v2 目录保留回退。
DST = "/mnt/8t/models/qwen4-35b-a3b-w8a16-v3"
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

# v3: 不再量化任何 2D 张量(GDN/QSA/shared_expert 全留 bf16)。留空 => 下方 QUANT_2D
# 分支不触发, 这些张量全部走 else 原样拷贝。只有 MoE 路由专家(下面 experts 分支)被量化。
QUANT_2D = ()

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
                # v3: targets 去掉 "lm_head" -> get_lm_head_scheme 无名字 target 可命中,
                # head 走 bf16(compressed_tensors.py:1271 返回 None)。"Linear" 保留, MoE
                # 专家经 _add_fused_moe_to_target_scheme_map 由 "Linear"->"FusedMoE" 命中。
                "targets": ["Linear"],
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
            "re:.*ple[.].*",
            "re:.*linear_attn[.].*",
            "re:.*self_attn[.].*",
            "re:.*shared_expert[.].*",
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
