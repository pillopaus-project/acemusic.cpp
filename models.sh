#!/bin/bash
# Download the pre-quantized ACE Music V1 Flash GGUF release from HuggingFace
#
# Usage: ./models.sh [options]
#   default:    Q8_0 language model and DiT + F32 audio decoder + BF16 VAE encoder + F32 audio tokenizer
#               + Q8_0 audio encoder and transcriber
#   --all:      every published quant
#   --quant X:  language model and DiT quant (BF16, Q8_0, Q6_K, Q5_K_M), the
#               audio encoder and its head in F32 for BF16 and Q8_0 otherwise

set -eu

REPO="Serveurperso/ACE-Music-V1-Flash-GGUF"
DIR="models"
QUANT="Q8_0"
ALL=0

while [ $# -gt 0 ]; do
    case "$1" in
        --all)   ALL=1 ;;
        --quant) QUANT="$2"; shift ;;
        *)       echo "Unknown option: $1"; exit 1 ;;
    esac
    shift
done

mkdir -p "$DIR"

dl() {
    local file="$1"
    if [ -f "$DIR/$file" ]; then
        echo "[OK] $file"
        return
    fi
    echo "[Download] $file"
    hf download --quiet "$REPO" "$file" --local-dir "$DIR"
}

if [ "$ALL" = 1 ]; then
    dl "ACE-Music-V1-Flash-decoder-F32.gguf"
    dl "ACE-Music-V1-Flash-encoder-BF16.gguf"
    dl "ACE-Music-V1-Flash-tokenizer-F32.gguf"
    for q in BF16 Q5_K_M Q6_K Q8_0; do
        dl "ACE-Music-V1-Flash-lm-$q.gguf"
        dl "ACE-Music-V1-Flash-dit-$q.gguf"
    done
    for q in F32 Q8_0; do
        dl "MERT-v2-FullSong-$q.gguf"
        dl "SheetSage2-$q.gguf"
    done
    exit 0
fi

# Resolve the request to the closest published quant, rounding up.
# Matches the quantize.sh matrix: BF16, Q5_K_M, Q6_K, Q8_0, no Q4.
resolve_quant() {
    case "$1" in
        BF16|F32)      echo "BF16" ;;
        Q6_K)          echo "Q6_K" ;;
        Q5_K_M|Q4_K_M) echo "Q5_K_M" ;;
        *)             echo "Q8_0" ;;
    esac
}

dl "ACE-Music-V1-Flash-decoder-F32.gguf"
dl "ACE-Music-V1-Flash-encoder-BF16.gguf"
dl "ACE-Music-V1-Flash-tokenizer-F32.gguf"
dl "ACE-Music-V1-Flash-lm-$(resolve_quant "$QUANT").gguf"
dl "ACE-Music-V1-Flash-dit-$(resolve_quant "$QUANT").gguf"
# The audio encoder and its head ship in F32 and Q8_0, the head loading the
# audio encoder of the same quant beside it
transcriber_quant="Q8_0"
[ "$(resolve_quant "$QUANT")" = "BF16" ] && transcriber_quant="F32"
dl "MERT-v2-FullSong-$transcriber_quant.gguf"
dl "SheetSage2-$transcriber_quant.gguf"
