#!/bin/bash
# Download the checkpoints from HuggingFace
# Usage: ./checkpoints.sh
#   default: the audio decoder, the DiT and the language model of ACE-Music-V1-Flash
#            + the VAE encoder of romananderson/ACE-Music-V1-Flash-utils (audio to latents)
#            + the LM audio tokenizer of HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer (latents to codes)
#            + SheetSage2 and its MERT-v2-FullSong base model (audio to score),
#            both gated: accept their terms on HuggingFace and hf auth login first

set -eu

DIR="checkpoints"
mkdir -p "$DIR"

HF="hf download --quiet"

dl_repo() {
    local name="$1" repo="$2"
    local target="$DIR/$name"
    if [ -d "$target" ] && [ "$(ls "$target"/*.safetensors 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "[OK] $name"
        return
    fi
    echo "[Download] $name <- $repo"
    $HF "$repo" --local-dir "$target"
}

dl_folder() {
    local name="$1" repo="$2" folder="$3"
    local target="$DIR/$name"
    if [ "$(ls "$target/$folder"/*.safetensors 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "[OK] $name/$folder"
        return
    fi
    echo "[Download] $name/$folder <- $repo"
    $HF "$repo" --include "$folder/*" --local-dir "$target"
}

dl_file() {
    local name="$1" repo="$2" file="$3"
    local target="$DIR/$name"
    if [ -f "$target/$file" ]; then
        echo "[OK] $name/$file"
        return
    fi
    echo "[Download] $name/$file <- $repo"
    $HF "$repo" "$file" --local-dir "$target"
}

# Core (required)
dl_folder "ACE-Music-V1-Flash" "ACE-Music/ACE-Music-V1-Flash" "decoder"
dl_folder "ACE-Music-V1-Flash" "ACE-Music/ACE-Music-V1-Flash" "dit"
dl_folder "ACE-Music-V1-Flash" "ACE-Music/ACE-Music-V1-Flash" "lm"
dl_file "ACE-Music-V1-Flash/encoder" "romananderson/ACE-Music-V1-Flash-utils" "ace_spec_encoder_v2.safetensors"
dl_file "ACE-Music-V1-Flash/encoder" "romananderson/ACE-Music-V1-Flash-utils" "ace_spec_encoder_v2.py"
for f in flash-audiotok-lm-lora.safetensors flash-audiotok-lm-projector.safetensors flash_tokenize.py; do
    dl_file "ACE-Music-V1-Flash/tokenizer" "HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer" "$f"
done
dl_repo "SheetSage2" "m-a-p/SheetSage2"
dl_repo "MERT-v2-FullSong" "m-a-p/MERT-v2-FullSong"

find "$DIR" -name '.cache' -type d -exec rm -rf {} + 2>/dev/null
echo "[Done] Checkpoints ready in $DIR"
echo "[Done] Run: ./convert.py"
