#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
gradmem=9aa98cbe45e9881775debdab965772ff10584f62
gpt2=607a30d783dfa663caf39e06633721c8d4cfcd7e
model_url="https://huggingface.co/openai-community/gpt2/resolve/$gpt2"

download() {
    local url=$1 path=$2 sha=$3
    if [[ -f "$path" ]] && echo "$sha  $path" | sha256sum --check --status; then
        return
    fi
    curl --fail --location --retry 2 "$url" --output "$path.part"
    echo "$sha  $path.part" | sha256sum --check
    mv "$path.part" "$path"
}

mkdir -p external/gpt2
download "https://raw.githubusercontent.com/yurakuratov/gradmem/$gradmem/grad_memgpt.py" \
    external/upstream.py 689096e6fbfdac738446dd10d772fab25abc144b7acd48177f9460500eb01a2e
# Eager attention does not use the optional second-order kernels.
sed '/^import attn_double_bwd /d' external/upstream.py > external/grad_memgpt.py
download "$model_url/config.json" external/gpt2/config.json \
    0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4
download "$model_url/model.safetensors" external/gpt2/model.safetensors \
    248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707
