# Qwen4-35B-A3B W8A16 部署包说明(裁切格式 / 脚本 / 启动 / 注意事项)

> 适用范围:`ours/qwen4-w8a16` 分支 + 配套裁切脚本 + W8A16 checkpoint 三件套。
> 验证环境:2×RTX PRO 6000 Blackwell (96GB, sm120),sglang 1.0.1.dev554+,2026-12-05/06 验证。
> 一句话:这是把官方 BF16 版权重自压成 int8(W8A16)的完整部署资料。**checkpoint 只配这个 fork 用**,三者必须成对。

## 1. 为什么必须用这个 fork

| 引擎 | qwen4_moe 支持情况(2026-12 实测) |
|---|---|
| sglang 上游 main(2026-09) | ❌ 没有 Qwen4 |
| transformers 5.19.0 | ❌ 只有 `qwen4_exp` 家族,没有 `qwen4_moe`(本模型 architecture=`Qwen4MoeForConditionalGeneration`,auto_map 为空,裸 transformers 起不来) |
| vLLM 0.19.1 | ❌ models/registry.py 无任何 qwen4 |
| **本 fork(sglang 12 月初 main + 4 个提交)** | ✅ BF16 和 W8A16 都能跑 |

分支 = 上游 12 月初 main(含 `[Feat] Qwen4 day-0 support`,PR #55182)+ 以下 3 个修复:

| 提交 | 作用 | 缺了会怎样 |
|---|---|---|
| `50632a4ece` | SM120 int8 MoE (Marlin) 修复:block_size_m≤48 封顶、强制 fp32 归约路径、workspace 去上限 | 输出全乱码 / prefill 大 batch 直接 smem 越界崩溃 |
| `8d8d2bedc0` | lm_head int8 兼容(`get_embed_and_head` 用 getattr 容错) | 启动直接 AttributeError |
| `0406bd9ff4` | PLE offload `shared` 后端 | 少省 39G 主机内存(可选功能) |

## 2. 三件套与绑定关系

1. **本仓库分支** `ours/qwen4-w8a16`(代码)。
2. **裁切脚本** `scripts/quantize_qwen4_w8a16.py`(从官方 BF16 重裁时用;与已发布 checkpoint 逐字节同源)。
3. **checkpoint** `qwen4-35b-a3b-w8a16-v2`(磁盘 75GiB,33 分片 safetensors)。

⚠️ 绑定关系:checkpoint 用了本 fork 才认识的编码约定和加载补丁,**单独给 checkpoint 或单独给 fork 都跑不起来**;v2 与 v1 的区别只是 lm_head 是否量化,v2 快 15–19%,一律用 v2。

## 3. 裁切格式规范(自定义部分,重点)

外层是 compressed-tensors 标准 `pack-quantized` 容器,但**权重字节编码是 Marlin 内核约定,与常见 CT int8(有符号补码)不同**:

| 张量 | 布局 | 说明 |
|---|---|---|
| `weight_packed` | int32 `[N, K/4]` | 4 个 int8 小端打包:`q0 \| q1<<8 \| q2<<16 \| q3<<24`;**字节值 = q+128 ∈ [1,255](uint8)** |
| `weight_scale` | BF16 `[N, K/128]` | 每 128 元素一组,scale = amax/127 |
| `weight_shape` | int64 `[N, K]` | 原始形状 |

- 反量化:`w = (int32(byte) - 128) * scale`。
- 量化:`q = clamp(round(x/scale), -127, 127) + 128`,对称、per-group-128,observer=memoryless_minmax。
- **别的引擎(vLLM/transformers)按标准 signed int8 读我们的文件,负权重会全部出错** —— 这就是"格式自定义、不通用"的那一半。
- MoE 融合专家已拆成 CT 标准 per-expert 2D:`[E,2I,H] gate_up_proj` → 每专家 `gate_proj/up_proj [I,H]`;`[E,H,I] down_proj` → 每专家 `[H,I]`。
- `lm_head.weight` 也量化了(v2),张量名 `lm_head.weight_packed/.weight_scale/.weight_shape`。
- `config.json` 里 `quantization_config.ignore`(保持 bf16 不量化的层):`re:^mtp.*`、`re:.*mtp.*`、`re:.*visual.*`、GDN 的 `linear_attn.in_proj_a/in_proj_b`、`re:.*ple[.].*`;另有 embed_tokens、GDN conv1d/A_log/dt_bias/norm、hyper_connection、mlp.gate、shared_expert_gate、indexer layernorm、q_norm/k_norm 等小件全保持 bf16(脚本 docstring 有完整名单)。

## 4. 裁切脚本用法(从官方 BF16 重裁)

```bash
# 依赖:python3 + torch + safetensors,纯 CPU 计算,内存峰值 < 最大分片
# 先把脚本第 22-25 行的 SRC/DST 改成你的路径,再跑:
python3 scripts/quantize_qwen4_w8a16.py
# SRC = 官方 BF16 目录(如 /mnt/8t/models/qwen4-35b-a3b,33 分片 ~106GiB)
# DST = 输出目录(需要与 SRC 同盘 ~80GB 空闲)
# 参考耗时:SSD 机器全程十几分钟;结束打印 quantized/copied 统计和 dst 总大小
```

- 脚本是**原样保留**的生产版本(路径硬编码在 22-25 行),保证与已发布 v2 checkpoint 可复现地一致。
- 官方 BF16 来源:ModelScope `Qwen/Qwen4-35B-A3B`。
- 重裁完自检:用 `scripts/serve_qwen4_w8a16.sh` 起服务跑几条对话,确认输出正常(见 §7 冒烟)。

## 5. 启动

### 快速启动

```bash
MODEL=/path/to/qwen4-35b-a3b-w8a16-v2 PORT=8399 \
  bash scripts/serve_qwen4_w8a16.sh
```

脚本内所有旋钮都能用环境变量覆盖(`MODEL/SERVED_NAME/HOST/PORT/MEM_FRACTION/MAX_RUNNING/CTX_LEN/CHUNKED_PREFILL/PYTHON/CUDA_VISIBLE_DEVICES/FLASHINFER_CUDA_ARCH_LIST/SGLANG_QWEN4_PLE_SHARED_DIR`),默认值=我们 96GB 卡上的验证配置。

### 参数说明(相对默认配置的要点)

| 参数 | 值 | 为什么 |
|---|---|---|
| `--mem-fraction-static` | 0.85 | 0.90 时长上下文 prefill 突发会 OOM(QSA scratch 2.2GiB+碎片);0.85 留一倍余量 |
| `--max-running-requests` | 64 | 并发上限;W8 下 mamba state cache 不钳制 |
| `--context-length` | 262144 | 与 KV 池匹配(0.85 时 ~358 万 token) |
| `--speculative-* NEXTN 3/1/4` | 草稿 4 token | MTP 投机解码,accept length ~2.74,decode 提速关键 |
| `--qsa-indexer-dtype fp8_e4m3` | fp8 | QSA 索引器降精度 |
| `--mamba-ssm-dtype bfloat16` | bf16 | GDN 状态精度 |
| `--disable-shared-experts-fusion` | 开 | 与 SM120 Marlin MoE 路径配套 |
| `--ple-offload-embedding --ple-offload-backend shared` | shared | PLE 大表挪出显卡;见 §6 主机内存 |

### systemd(生产建议,验证过的 unit 模板)

```ini
[Unit]
Description=SGLang Qwen4-35B-A3B W8A16
After=network.target

[Service]
Environment=CUDA_VISIBLE_DEVICES=GPU-你的卡UUID      # nvidia-smi -L 查
Environment=SGLANG_QWEN4_PLE_SHARED_DIR=/dev/shm/ple-shared
Environment=HTTP_PROXY=
Environment=HTTPS_PROXY=
ExecStart=/path/to/venv/bin/python -m sglang.launch_server \
  --model-path /path/to/qwen4-35b-a3b-w8a16-v2 \
  --served-model-name qwen4-35b-a3b \
  --port 8399 --host 0.0.0.0 --trust-remote-code \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --mamba-ssm-dtype bfloat16 --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --chunked-prefill-size 4096 --disable-shared-experts-fusion \
  --mem-fraction-static 0.85 --max-running-requests 64 \
  --enable-metrics --enable-cache-report --context-length 262144 \
  --sampling-defaults model \
  --ple-offload-embedding --ple-offload-backend shared
Restart=on-failure
RestartSec=120

[Install]
WantedBy=default.target
```

SM120 消费级/工作站 Blackwell(RTX 5090、RTX PRO 6000)还要加 `Environment=FLASHINFER_CUDA_ARCH_LIST=12.0f`;H20 等 Hopper 卡 flashinfer 自动识别,通常不用设。

## 6. 显存与主机内存账

**显存(96GB 卡,mem-fraction 0.85 实测)**:

| 项 | 大小 |
|---|---|
| 主权重(int8 化的 348 个张量 + bf16 保留件) | 35.57 GB |
| MTP 草稿层(bf16) | 3.39 GB |
| KV 池(fp4_e4m3_block16) | ~358 万 token |
| CUDA graphs(prefill+verify) | ~2.8 GB |
| 启动后余量 | ~9.5 GB |

- **H20 / H800 / RTX PRO 6000(96GB)**:✅ 直接跑,上表即实测。
- **RTX 5090(32GB)**:❌ 单卡装不下——光权重就 39GB。要么双卡 `--tp 2` 自己调参(未验证),要么换小模型。
- OOM 处理:先把 `--mem-fraction-static` 往下调(0.85→0.80);`--max-running-requests` 被 mamba state cache 钳低时加 `--mamba-full-memory-ratio` 或 `--max-mamba-cache-size`。

**主机内存(PLE 表)**:

- Qwen4 的 PLE(n-gram 查表)有 **~39GiB**,默认实现每实例钉住一份 → 双实例就要 78G。
- `shared` 后端:所有实例 mmap 同一份文件再 `cudaHostRegister`,物理只占一份。
- ⚠️ 该目录**必须是 tmpfs**(`/dev/shm/ple-shared`):cudaHostRegister 只能钉 RAM 页,ext4 盘文件会报 `invalid argument`。
- ⚠️ 不要退而求其次用磁盘 `file` 后端:decode 每 token 随机查表 640 行,磁盘文件缺页风暴会让 decode 从 255 掉到 38 tok/s(实测)。
- `df /dev/shm` 确认 ≥ 40G 空闲;整机内存要装得下 PLE 表 39G(tmpfs 计入)+ 进程开销,多实例共享同一份表不会翻倍。

## 7. 冒烟测试

```bash
curl -s http://127.0.0.1:8399/v1/models          # 看到 qwen4-35b-a3b,max_model_len 262144
curl -s http://127.0.0.1:8399/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
  "max_tokens": 64
}'
```

- 启动耗时:权重加载 ~50s(主模型 35.6GB + MTP 3.4GB),总冷启动 **~2 分钟**;起服务后第一次请求还有 flashinfer JIT(~50s),别当成卡死。
- `/health` 返回 200 但 body 是空的,探活脚本用 `curl -s -o /dev/null -w '%{http_code}'`。
- 输出乱码/答非所问 → 见 §8 第一条。

## 8. 已知坑排查表

| 症状 | 原因 | 处理 |
|---|---|---|
| 输出乱码、胡言乱语 | checkpoint 字节编码(+128)与内核不匹配 | 确认 fork 含 `50632a4ece`;确认 checkpoint 是本脚本产的 v2 |
| SM120 上 MoE 输出 NaN | 旧 Marlin 内核 block_size_m=64 挤爆 shared memory | 同上,fork 已修 |
| 启动 `AttributeError: lm_head.weight` | fork 太老,无 lm_head int8 补丁 | 合入 `8d8d2bedc0` 或拉最新分支 |
| 启动 OOM(分配 2.2GiB 失败) | mem-fraction 0.90 余量不够 | 降到 0.85 或更低 |
| 并发被钳到个位数 | mamba state cache 限制 | `--mamba-full-memory-ratio` / `--max-mamba-cache-size` |
| PLE shared 初始化报 `invalid argument` | 目录在 ext4 盘上 | `SGLANG_QWEN4_PLE_SHARED_DIR` 指到 /dev/shm |
| 启动十几分钟没日志 | flashinfer/GDN 内核 JIT 编译 | `py-spy dump --pid <pid>` 看是否在编译栈,在就别动 |
| 请求莫名 400/超时 | 环境里残留 HTTP_PROXY | 启动前清空代理环境变量(unit/脚本里已清) |

## 9. 性能与质量参考(RTX PRO 6000 Blackwell 96GB 实测)

| 指标 | 数值 |
|---|---|
| 单流 decode | ~257 tok/s(v2 比 v1 快 15–19%,差距来自 lm_head int8) |
| 64 并发聚合吞吐 | ~2400 tok/s |
| prefill | 20–21K tok/s(500W 功耗帽下) |
| MTP 投机解码 | accept rate 0.58,accept length 2.74 |
| KV 池 | ~358 万 token(0.85 时) |
| 量化质量 | checkpoint 全量专家张量反量化 vs BF16,max 相对误差 0.4%;任务级评测未做 |

## 10. 许可

- 代码:基于上游 sglang(Apache-2.0),修复提交随同许可。
- 模型权重:官方 Qwen4-35B-A3B,遵循其模型许可;本裁切 checkpoint 为派生权重,分发时请一并遵守。