#!/usr/bin/env bash
# Download llama.cpp Windows binaries and GGUF models. Idempotent, resumable.
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
DL="$ROOT/downloads"
BIN="$ROOT/bin"
MODEL="$ROOT/models"

GEN_URL="https://hf-mirror.com/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
GEN_SMALL_URL="https://hf-mirror.com/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
EMB_URL="https://hf-mirror.com/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf"

fetch() {
    local url="$1" out="$2" label="$3"
    echo "[$(date +%H:%M:%S)] START $label"
    if [ -s "$out" ] && ! [ -s "$out.part" ]; then
        echo "[$(date +%H:%M:%S)] SKIP $label (already complete, $(du -h "$out" | cut -f1))"
        return 0
    fi
    curl -L --fail --retry 5 --retry-delay 3 --connect-timeout 20 \
        -C - -o "$out.part" "$url" 2>&1 | tail -3
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ] && [ -s "$out.part" ]; then
        mv -f "$out.part" "$out"
        echo "[$(date +%H:%M:%S)] DONE $label ($(du -h "$out" | cut -f1))"
    else
        echo "[$(date +%H:%M:%S)] PENDING $label rc=$rc size=$(du -h "$out.part" 2>/dev/null | cut -f1)"
        return 1
    fi
}

echo "[$(date +%H:%M:%S)] ENGINE via fetch_engine.py (GitHub API asset, CN-proxy friendly)"
python "$ROOT/fetch_engine.py"

fetch "$EMB_URL"       "$MODEL/embeddinggemma-300M-Q8_0.gguf" "embeddinggemma-300M-Q8_0"
fetch "$GEN_SMALL_URL" "$MODEL/Qwen3-0.6B-Q4_K_M.gguf" "Qwen3-0.6B-Q4_K_M (fast fallback)"
fetch "$GEN_URL"       "$MODEL/Qwen3-4B-Q4_K_M.gguf" "Qwen3-4B-Q4_K_M"

echo "[$(date +%H:%M:%S)] ALL DONE"
ls -lh "$MODEL"/*.gguf 2>/dev/null
