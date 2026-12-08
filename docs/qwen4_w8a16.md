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
3. **checkpoint** `qwen4-35b-a3b-w8a16-v3`(磁盘 77GiB,33 分片 safetensors;**仅 MoE 专家 int8,其余全 bf16**)。

⚠️ 绑定关系:checkpoint 用了本 fork 才认识的编码约定和加载补丁,**单独给 checkpoint 或单独给 fork 都跑不起来**。

**版本沿革(都用同一裁切脚本,改 config 即可复现)**:

| 版本 | 量化范围 | 磁盘 | 说明 |
|---|---|---|---|
| v1 | 除 mtp/visual/ple/GDN(in_proj_a/b) 外全 int8 | 76GiB | 首版 |
| v2 | v1 + GDN(in_proj_qkv/z/out) + QSA + shared_expert + lm_head 都 int8 | 75GiB | 比 v1 快 15–19%(提速主要来自 lm_head int8,投机解码每步多读 head) |
| **v3(当前推荐)** | **只 MoE 专家 int8,GDN/QSA/shared/lm_head 全 bf16** | 77GiB | 修 v2 质量问题:GDN 三大投影 int8 会损伤质量(标准题库测不出,真实 agent 负载才显形,同 8299 gdnbf16 先例)。代价:显存比 v2 多 ~2GB;decode 速度实测与 v2 基本持平(单流 ~260 tok/s,lm_head/GDN 回 bf16 增的带宽未成瓶颈)。收益主体不变——MoE 专家占上卡权重 ~89%,只量它就吃掉几乎全部显存收益 |

> **源 checkpoint MTP 更新(2026-12-08 采用)**:官方 2026-12-07 更新 MTP 权重(commit "Update MTP weights (1207)",只改 MTP 草稿头分片 31-33,主权重逐字节不动)。**本裁切脚本无需改**——MTP 按 ignore 名单原样 bf16 拷贝,从更新后的官方 BF16 源重裁即自动带入新 MTP。A/B 实测(同卡同配置只换 MTP,BF16 源 5×512 greedy)新 MTP **+8.7% 解码速度**(199.5→216.9 tok/s,accept len 2.23→2.42,accept rate 0.41→0.47),质量零影响。:8499(canonical BF16)与 :8399(v3)均已换新 MTP;旧 MTP 备份(.mtp-old-bak/.v3-old-mtp-bak)可回滚。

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
- **v3 只量化 MoE 专家**:`experts.{i}.gate_proj/up_proj/down_proj`(每专家 `[I,H]`/`[H,I]` → `weight_packed`)。其余张量(GDN `linear_attn`、QSA `self_attn`、`shared_expert`、`lm_head`、`mlp.gate` 路由、embed、MTP、visual、PLE)一律原样 bf16。v2 曾把 lm_head 也量化(`lm_head.weight_packed/...`),v3 不再量。
- `config.json` 的 `quantization_config`:顶层 `format=pack-quantized`;`config_groups.group_0.targets=["Linear"]`(v2 是 `["Linear","lm_head"]`);`ignore`(保持 bf16 不量化的层,正则):`re:^mtp.*`、`re:.*mtp.*`、`re:.*visual.*`、`re:.*ple[.].*`、`re:.*linear_attn[.].*`(整个 GDN)、`re:.*self_attn[.].*`(整个 QSA)、`re:.*shared_expert[.].*`(共享专家)。v2 的 ignore 只挡 mtp/visual/ple + GDN 的 `in_proj_a$`/`in_proj_b$`,GDN 三大投影/QSA/shared/lm_head 都被 v2 量了——这正是 v2 质量问题的来源。

## 4. 裁切脚本用法(从官方 BF16 重裁)

```bash
# 依赖:python3 + torch + safetensors,纯 CPU 计算,内存峰值 < 最大分片
# 先把脚本第 22-25 行的 SRC/DST 改成你的路径,再跑:
python3 scripts/quantize_qwen4_w8a16.py
# SRC = 官方 BF16 目录(如 /mnt/8t/models/qwen4-35b-a3b,33 分片 ~106GiB)
# DST = 输出目录(需要与 SRC 同盘 ~80GB 空闲)
# 参考耗时:SSD 机器全程十几分钟;结束打印 quantized/copied 统计和 dst 总大小
```

- 脚本是**原样保留**的生产版本(路径硬编码在 22-25 行 SRC/DST,config 在 ~100 行),保证与已发布 v3 checkpoint 可复现地一致。改版本只需调 `targets` 和 `ignore`(见 §2 版本沿革)。
- 官方 BF16 来源:ModelScope `Qwen/Qwen4-35B-A3B`。
- 重裁完自检:用 `scripts/serve_qwen4_w8a16.sh` 起服务跑几条对话,确认输出正常(见 §7 冒烟)。

## 5. 启动

### 快速启动

```bash
MODEL=/path/to/qwen4-35b-a3b-w8a16-v3 PORT=8399 \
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
  --model-path /path/to/qwen4-35b-a3b-w8a16-v3 \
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

| 项 | 大小(v3 实测) |
|---|---|
| 主权重(MoE 专家 int8 + GDN/QSA/shared/lm_head bf16) | 37.34 GB |
| MTP 草稿层(bf16) | 3.39 GB |
| KV 池(fp4_e4m3_block16) | ~337 万 token(3370176) |
| CUDA graphs(prefill 2.30 + verify 1.46) | ~3.76 GB |
| 图捕获后余量(avail) | ~11.9 GB |

> v3 比 v2 主权重多 ~1.8 GB(GDN/QSA/shared/lm_head 回 bf16),KV 池相应少 ~21 万 token;96GB 卡上余量仍充足,无需调 mem-fraction。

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
| 输出乱码、胡言乱语 | checkpoint 字节编码(+128)与内核不匹配 | 确认 fork 含 `50632a4ece`;确认 checkpoint 是本脚本产的 v3 |
| SM120 上 MoE 输出 NaN | 旧 Marlin 内核 block_size_m=64 挤爆 shared memory | 同上,fork 已修 |
| 启动 `AttributeError: lm_head.weight` | fork 太老,无 lm_head int8 补丁 | 合入 `8d8d2bedc0` 或拉最新分支 |
| 启动 OOM(分配 2.2GiB 失败) | mem-fraction 0.90 余量不够 | 降到 0.85 或更低 |
| 并发被钳到个位数 | mamba state cache 限制 | `--mamba-full-memory-ratio` / `--max-mamba-cache-size` |
| PLE shared 初始化报 `invalid argument` | 目录在 ext4 盘上 | `SGLANG_QWEN4_PLE_SHARED_DIR` 指到 /dev/shm |
| 启动十几分钟没日志 | flashinfer/GDN 内核 JIT 编译 | `py-spy dump --pid <pid>` 看是否在编译栈,在就别动 |
| 请求莫名 400/超时 | 环境里残留 HTTP_PROXY | 启动前清空代理环境变量(unit/脚本里已清) |

## 9. 性能与质量参考(RTX PRO 6000 Blackwell 96GB 实测)

v3 实测(2026-12-07,服务端指标。**注意:测量时 8399 有 eWork 实时并发负载 4–7 路**,单流数字取自干净的 N=1 采样,聚合吞吐为多样本均值):

| 指标 | v3 数值 | 对比 v2 档案 |
|---|---|---|
| 单流 decode(N=1 服务端 gen throughput) | ~260 tok/s | 与 v2(210–257)持平略高 |
| 聚合吞吐(随并发) | N=4:~644 / N=6:~805 tok/s | ≥ v2 档案(N=4:600) |
| MTP 投机解码 | accept rate 0.46–0.60,accept len 2.4–2.8 | 同 v2(0.38–0.68),投机解码健康 |
| prefill | 500W 功耗帽下与 v2 相当 | 持平 |
| KV 池 | ~337 万 token(0.85 时) | 略少于 v2(~358 万),权重更大所致 |
| 量化质量 | **任务级探针全过**(数学/逻辑/可执行代码/工具调用/长上下文 needle/15 步网格追踪),答案与 BF16(8499)一致,仅措辞差异 | v2 的 GDN/QSA/lm_head int8 有质量隐患(标准题库测不出),v3 已消除 |

> ⚠️ 干净的无载 A/B(v3 vs v2 的 fixed/并发曲线)需在 8399 无实时流量的窗口重测。测量期间 `bench.py single` 读出的 96–137 tok/s 是 **eWork 并发争用下的每请求速度**,**不代表空载单流**——空载单流见上表 ~260。

## 10. 许可

- 代码:基于上游 sglang(Apache-2.0),修复提交随同许可。
- 模型权重:官方 Qwen4-35B-A3B,遵循其模型许可;本裁切 checkpoint 为派生权重,分发时请一并遵守。