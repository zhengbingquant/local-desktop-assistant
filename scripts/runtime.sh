#!/usr/bin/env bash
# Install the pinned upstream CUDA binaries and build the local text GGUF.
set -euo pipefail

default_data="$HOME/.local/share/luma"
if [[ ! -e "$default_data" && -d "$HOME/.local/share/qwork" ]]; then
    default_data="$HOME/.local/share/qwork"
fi
data=${LUMA_DATA:-${QWORK_DATA:-"$default_data"}}
runtime="$data/runtime"
source_dir="$data/source/Qwen3.8-27B"
models="$data/models"
revision=37561816e66b5b9153b1b64c10968c18c1e6f4a0
tag=b12927
commit=76500211950d5337bc5750df4dd98e8584ed1384
release="https://github.com/ggml-org/llama.cpp/releases/download/$tag"

archive() {
    local name=$1 digest=$2 file="$runtime/downloads/$1"
    if ! printf '%s  %s\n' "$digest" "$file" | sha256sum --status -c -; then
        curl -fLsS --retry 5 --retry-all-errors --connect-timeout 20 \
            --continue-at - --output "$file.part" "$release/$name"
        if ! printf '%s  %s\n' "$digest" "$file.part" | sha256sum --status -c -; then
            rm -f -- "$file.part"
            echo "Digest mismatch for $name. Rerun to download a fresh copy." >&2
            return 1
        fi
        mv -- "$file.part" "$file"
    fi
    tar -xzf "$file" --strip-components=1 -C "$runtime/bin"
}

install_runtime() {
    mkdir -p "$runtime"/{downloads,bin,converter}
    archive "llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz" \
        b03d9d0cb931a462c0c73a4dc994e213c9b2914bffee912fd5e7b33a6c983d7a
    archive "cudart-llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz" \
        df450cd839ebe2608d0c0a3d60bc4c0e5dc467272d9e1248544f4b7f23f093c6
    if [[ ! -d "$runtime/converter/.git" ]]; then
        git init -q "$runtime/converter"
    fi
    if [[ "$(git -C "$runtime/converter" rev-parse --verify HEAD 2>/dev/null || true)" != "$commit" ]]; then
        git -C "$runtime/converter" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$commit"
        git -C "$runtime/converter" checkout --detach "$commit"
    fi
    if [[ ! -x "$runtime/venv/bin/python" ]]; then
        uv venv --python 3.12 "$runtime/venv"
    fi
    uv pip install --python "$runtime/venv/bin/python" --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
    uv pip install --python "$runtime/venv/bin/python" -r "$runtime/converter/requirements/requirements-convert_legacy_llama.txt"
    "$runtime/bin/llama-server" --list-devices
}

convert() {
    local quant="${1:-Q4_K_M}"
    if [[ ! "$quant" =~ ^[A-Za-z0-9_]+$ ]]; then
        echo "Invalid quantization name: $quant (try Q4_K_M, Q6_K, or Q8_0)" >&2
        return 2
    fi
    local imatrix="$models/Qwen3.8-27B.imatrix"
    local suffix=""
    local extra_args=(
        --tensor-type 'ssm_beta_alpha=bf16'
        --tensor-type 'attn_k\.weight=q8_0'
        --tensor-type 'attn_v\.weight=q8_0'
        --tensor-type 'nextn\.eh_proj=q8_0'
        --output-tensor-type q8_0
    )
    if [[ "$quant" == "Q4_K_M" ]]; then
        extra_args+=(
            --tensor-type 'attn_q\.weight=q6_K'
            --tensor-type 'attn_output\.weight=q6_K'
            --tensor-type 'ssm_out\.weight=q6_K'
            --token-embedding-type q6_K
        )
    elif [[ "$quant" == "Q6_K" ]]; then
        extra_args+=(
            --tensor-type 'attn_q\.weight=q8_0'
            --tensor-type 'attn_output\.weight=q8_0'
        )
    fi
    if [[ -r "$imatrix" ]]; then
        extra_args+=(--imatrix "$imatrix")
        suffix="-imatrix"
    fi
    local target="$models/Qwen3.8-27B-${quant}${suffix}.gguf"
    if [[ ! -r "$source_dir/.verified" || "$(<"$source_dir/.verified")" != "$revision" ]]; then
        echo "Run scripts/download.py to verify the pinned Qwen checkpoint first." >&2
        return 1
    fi
    mkdir -p "$models"
    if [[ -f "$target" && -r "$target.sha256" ]] && (cd "$models" && sha256sum --status -c "${target##*/}.sha256"); then
        echo "$target is verified."
        return
    fi
    local intermediate="$models/.Qwen3.8-27B-BF16.gguf"
    local threads
    threads=$(lscpu --parse=CORE,SOCKET | sed '/^#/d' | sort -u | wc -l)
    if [[ ! -f "$intermediate" ]]; then
        env HF_HUB_OFFLINE=1 OMP_NUM_THREADS="$threads" \
            "$runtime/venv/bin/python" "$runtime/converter/convert_hf_to_gguf.py" "$source_dir" \
                --outtype bf16 --outfile "$intermediate.partial" --model-name Qwen3.8-27B
        mv -- "$intermediate.partial" "$intermediate"
    fi
    "$runtime/bin/llama-quantize" --max-buffer-size 512 "${extra_args[@]}" "$intermediate" "$target.partial" "$quant" "$threads"
    mv -- "$target.partial" "$target"
    (cd "$models" && sha256sum "${target##*/}" >"${target##*/}.sha256.partial")
    mv -- "$target.sha256.partial" "$target.sha256"
    rm -- "$intermediate"
    echo "Built and hashed $target"
}

mkdir -p "$runtime"
exec 9>"$runtime/.install.lock"
flock 9
case "${1:-}" in
    install) install_runtime ;;
    convert) convert "${2:-Q4_K_M}" ;;
    *) echo "Usage: $0 {install|convert [Q4_K_M|Q6_K|Q8_0|...]}" >&2; exit 2 ;;
esac
