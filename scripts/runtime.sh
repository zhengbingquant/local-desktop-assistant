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
# Pinned llama.cpp build with Qwen4 MTP normalization fix (#33778), fast MTP eh_proj (#33702),
# dynamic GPU MoE cache (--moe-cache-mib / --moe-cache-cpu-share), and --ple Engram support.
tag=b13023

archive() {
    local name=$1 digest=$2 target=$3 build=$4 file="$runtime/downloads/$1"
    if [[ ! -f "$file" ]] || ! printf '%s  %s\n' "$digest" "$file" | sha256sum --status -c -; then
        echo "Downloading $name from GitHub"
        curl -fLsS --retry 5 --retry-all-errors --connect-timeout 20 \
            --continue-at - --output "$file.part" \
            "https://github.com/ggml-org/llama.cpp/releases/download/$build/$name"
        if ! printf '%s  %s\n' "$digest" "$file.part" | sha256sum --status -c -; then
            rm -f -- "$file.part"
            echo "Digest mismatch for $name. Rerun to download a fresh copy." >&2
            return 1
        fi
        mv -- "$file.part" "$file"
    fi
    tar -xzf "$file" --strip-components=1 -C "$target"
}

install_runtime() (
    local dest="$runtime/$tag/bin"
    if [[ -x "$dest/llama-server" ]]; then
        "$dest/llama-server" --version
        return
    fi
    mkdir -p "$runtime/$tag" "$runtime/downloads"
    local stage
    stage=$(mktemp -d "$runtime/$tag/.install.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    archive "llama-$tag-bin-ubuntu-cuda-13.5-x64.tar.gz" \
        090c3e7d120b3f96553342b9627aee0c911d35546cde52394281a76dfd65db02 "$stage" "$tag"
    archive "cudart-llama-$tag-bin-ubuntu-cuda-13.5-x64.tar.gz" \
        dcaf53a77192b0a5f3e8831d89ec3467aa9b75729e54dd80f7b1d77eddb02666 "$stage" "$tag"
    "$stage/llama-server" --version
    mv -T -- "$stage" "$dest"
    echo "Installed llama.cpp $tag at $dest"
)

# Preserve the exact converter and quantizer from the Qwen3.8-27B study.
install_converter() {
    local tag=b12927 commit=76500211950d5337bc5750df4dd98e8584ed1384
    mkdir -p "$runtime"/{downloads,bin,converter}
    archive "llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz" \
        b03d9d0cb931a462c0c73a4dc994e213c9b2914bffee912fd5e7b33a6c983d7a "$runtime/bin" "$tag"
    archive "cudart-llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz" \
        df450cd839ebe2608d0c0a3d60bc4c0e5dc467272d9e1248544f4b7f23f093c6 "$runtime/bin" "$tag"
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
    if [[ -e "$target" || -L "$target" ]]; then
        local receipt digest filename
        for receipt in "$target.sha256" "$target.sha256.partial"; do
            if [[ -f "$target" && -f "$receipt" ]] && read -r digest filename <"$receipt" &&
               [[ "$filename" == "${target##*/}" ]] &&
               (cd "$models" && printf '%s  %s\n' "$digest" "$filename" | sha256sum --status -c -); then
                if [[ "$receipt" != "$target.sha256" ]]; then
                    mv -T -- "$receipt" "$target.sha256"
                fi
                echo "$target is verified."
                return
            fi
        done
        echo "Existing model could not be verified. Move $target before rebuilding." >&2
        return 1
    fi
    if [[ ! -d "$source_dir" ]]; then
        echo "Run python3 scripts/download.py 27b to fetch the Qwen3.8-27B source." >&2
        return 1
    fi
    # Keep the verified snapshot stable until conversion has finished.
    exec 8>>"$source_dir/.download.lock"
    flock --shared 8
    if [[ ! -r "$source_dir/.verified" || "$(<"$source_dir/.verified")" != "$revision" ]]; then
        echo "Run python3 scripts/download.py 27b to verify the pinned Qwen checkpoint first." >&2
        return 1
    fi
    if [[ ! -x "$runtime/bin/llama-quantize" || ! -x "$runtime/venv/bin/python" || ! -f "$runtime/converter/convert_hf_to_gguf.py" ]]; then
        echo "Run scripts/runtime.sh install-converter to install the pinned 27B conversion tools." >&2
        return 1
    fi
    mkdir -p "$models"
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
    local checksum
    checksum=$(cd "$models" && sha256sum -- "${target##*/}.partial")
    printf '%s  %s\n' "${checksum%% *}" "${target##*/}" >"$target.sha256.partial"
    mv -nT -- "$target.partial" "$target"
    if [[ -e "$target.partial" ]]; then
        echo "The output path became occupied during conversion: $target" >&2
        return 1
    fi
    mv -T -- "$target.sha256.partial" "$target.sha256"
    rm -- "$intermediate"
    echo "Built and hashed $target"
}

# Build our researched surgical Qwen4-35B-A3B-Luma-Q4_K_XL (+ Q8_0 Engram) directly from BF16 + imatrix.
convert_qwen4() (
    local bf16_dir="$data/source/Qwen4-35B-A3B-Unsloth-GGUF"
    local bf16="$bf16_dir/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
    local imatrix="$bf16_dir/imatrix_unsloth.gguf_file"
    local quantizer="$runtime/$tag/bin/llama-quantize"
    local out_dir="$models/Qwen4-35B-A3B/Luma-Q4_K_XL"
    if [[ ! -x "$quantizer" ]]; then
        echo "Run scripts/runtime.sh install first to install llama.cpp $tag." >&2
        return 1
    fi
    local input
    for input in "$bf16_dir"/Qwen4-35B-A3B-BF16-0000{1,2,3}-of-00003.gguf "$imatrix"; do
        if [[ ! -f "$input" ]]; then
            echo "Missing conversion input: $input" >&2
            return 1
        fi
    done
    if [[ -e "$out_dir" || -L "$out_dir" ]]; then
        echo "Output already exists. Move $out_dir before rebuilding." >&2
        return 1
    fi
    # Publish all shards together so the model picker cannot select a partial build.
    mkdir -p -- "${out_dir%/*}"
    local stage recipe
    stage=$(mktemp -d "${out_dir%/*}/.convert.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    recipe="$stage/tensor-types.txt"
    cat >"$recipe" <<'REC'
ple_conv1d\.weight=f32
ssm_beta_alpha\.weight=bf16
attn_k\.weight=bf16
attn_v\.weight=bf16
indexer\.q_proj\.weight=bf16
indexer\.k_proj\.weight=bf16
ple_key\.weight=bf16
ple_value\.weight=bf16
nextn\.eh_proj\.weight=bf16
nextn\.hc_head_down\.weight=bf16
nextn\.hc_head_up\.weight=bf16
output_hc_down\.weight=bf16
output_hc_up\.weight=bf16
^token_embd\.weight$=q6_k
^output\.weight$=q8_0
attn_qkv_gate\.weight=q8_0
ssm_out\.weight=q8_0
attn_q\.weight=q8_0
attn_output\.weight=q8_0
hc_attn_down_inject\.weight=q8_0
hc_ffn_down_inject\.weight=q8_0
hc_attn_up\.weight=q8_0
hc_ffn_up\.weight=q8_0
ffn_gate_shexp\.weight=q8_0
ffn_up_shexp\.weight=q8_0
ffn_down_shexp\.weight=q8_0
blk\.40\.ffn_gate_exps\.weight=q4_k
blk\.40\.ffn_up_exps\.weight=q4_k
blk\.40\.ffn_down_exps\.weight=q4_k
per_layer_token_embd\.weight=q8_0
REC
    for b in $(seq 0 39); do
        local dt=q5_k gt=q4_k
        if (( b >= 16 || b == 0 || b == 11 )); then dt=q6_k; fi
        if (( b == 39 )); then gt=q6_k; elif (( b >= 24 || b == 0 || b == 7 )); then gt=q5_k; fi
        printf 'blk\\.%d\\.ffn_down_exps\\.weight=%s\nblk\\.%d\\.ffn_gate_exps\\.weight=%s\nblk\\.%d\\.ffn_up_exps\\.weight=%s\n' \
            "$b" "$dt" "$b" "$gt" "$b" "$gt" >>"$recipe"
    done
    local threads
    threads=$(nproc)
    "$quantizer" --keep-split --max-buffer-size 2048 --imatrix "$imatrix" \
        --tensor-type-file "$recipe" --override-kv general.quantized_by=str:Luma \
        "$bf16" "$stage/Qwen4-35B-A3B-Luma-Q4_K_XL.gguf" Q4_K_M "$threads"
    rm -- "$recipe"
    mv -T -- "$stage" "$out_dir"
    echo "Built surgical Qwen4-35B-A3B-Luma-Q4_K_XL in $out_dir"
)

mkdir -p "$runtime"
exec 9>"$runtime/.install.lock"
flock 9
case "${1:-}" in
    install) install_runtime ;;
    install-converter) install_converter ;;
    convert) convert "${2:-Q4_K_M}" ;;
    convert-qwen4) convert_qwen4 ;;
    *) echo "Usage: $0 {install|install-converter|convert [Q4_K_M|Q6_K|Q8_0|...]|convert-qwen4}" >&2; exit 2 ;;
esac
