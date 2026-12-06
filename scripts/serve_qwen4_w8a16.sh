#!/usr/bin/env bash
# Serve the Qwen4-35B-A3B W8A16 checkpoint with sglang (this fork required).
#
# Mirrors the verified production unit (:8399 on RTX PRO 6000 Blackwell,
# sglang 1.0.1.dev554+, branch ours/qwen4-w8a16). Every knob can be overridden
# via environment variables; defaults match the reference deployment:
#
#   MODEL=/path/to/qwen4-35b-a3b-w8a16-v2 PORT=8399 bash scripts/serve_qwen4_w8a16.sh
#
# See docs/qwen4_w8a16.md for VRAM/host-memory sizing, systemd examples and
# troubleshooting.
set -euo pipefail

MODEL="${MODEL:-/mnt/8t/models/qwen4-35b-a3b-w8a16-v2}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8399}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
MAX_RUNNING="${MAX_RUNNING:-64}"
CTX_LEN="${CTX_LEN:-262144}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-4096}"
PYTHON="${PYTHON:-python3}"

# GPU selection: prefer the card UUID (nvidia-smi -L). Leave empty to use
# whatever CUDA_VISIBLE_DEVICES already exports (or the single visible GPU).
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
export CUDA_VISIBLE_DEVICES

# SM120 consumer/pro Blackwell (RTX 5090, RTX PRO 6000) needs the flashinfer
# arch override; data-center Hopper (H20/H800, sm90) is auto-detected and
# normally does not need it. Set explicitly if flashinfer complains about arch.
FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-}"
if [ -n "$FLASHINFER_CUDA_ARCH_LIST" ]; then
  export FLASHINFER_CUDA_ARCH_LIST
fi

# PLE embedding table offload: one ~39 GiB pinned host table per host when
# running several instances. "shared" maps a single tmpfs file; cudaHostRegister
# can only pin RAM-backed pages, so the dir MUST be tmpfs (/dev/shm), never ext4.
# Set SGLANG_QWEN4_PLE_SHARED_DIR=/dev/shm/ple-shared (default of the fork).
export SGLANG_QWEN4_PLE_SHARED_DIR="${SGLANG_QWEN4_PLE_SHARED_DIR:-/dev/shm/ple-shared}"

# A stray HTTP(S)_PROXY breaks local HuggingFace/tokenizer lookups.
export HTTP_PROXY= HTTPS_PROXY= http_proxy= https_proxy= NO_PROXY= no_proxy=

exec "$PYTHON" -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" --port "$PORT" \
  --trust-remote-code \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --mamba-ssm-dtype bfloat16 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --chunked-prefill-size "$CHUNKED_PREFILL" \
  --disable-shared-experts-fusion \
  --mem-fraction-static "$MEM_FRACTION" \
  --max-running-requests "$MAX_RUNNING" \
  --enable-metrics --enable-cache-report \
  --context-length "$CTX_LEN" \
  --sampling-defaults model \
  --ple-offload-embedding --ple-offload-backend shared