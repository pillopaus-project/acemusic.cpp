#!/usr/bin/env python3
"""Parity of the LM audio tokenizer, one window and a tiled latent.

Owns both sides: runs tokenize of flash_tokenize.py, which checkpoints.sh
downloads beside the LoRA and the projector, with the language model of the
ACE-Music-V1-Flash code next to this repository, runs the GGML harness on the
same latent, caption and lyrics, compares the codes, exits non zero on
failure. The reference runs the bfloat16 weights of the language model in
float32, see test-lm.py. The tiled case runs in small windows, so the frames
two or three windows share are taken from their weighted log probabilities.
The latent is a song rendered by the DiT, the language model reads it as it
reads a recording.
Run from the tests/ directory.

Usage:
    ./test-tokenizer.py
    ./test-tokenizer.py --device CPU
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

BIN = "../build/test-tokenizer"
# A leading "--device <name>" is forwarded to the harness
DEVICE = ["--device", sys.argv[2]] if sys.argv[1:2] == ["--device"] else []
REFERENCE = "../../ACE-Music-V1-Flash"
TRANSFORMERS = "../../transformers/src"
CKPT = "../checkpoints/ACE-Music-V1-Flash"
MODELS = "../models/ACE-Music-V1-Flash"
TMP = "tmp"
# a code is the argmax over 32768 rows: the matrix products of the GPU backends round
# the activations they read with the bfloat16 weights, which flips the closest calls
MIN_MATCH = 0.98
CAPTION = "A soulful acoustic ballad with fingerpicked guitar, warm piano and an intimate male vocal"
LYRICS = "[verse]\nNeon lights are calling out my name\n[chorus]\nWe run, we run into the night"
# label, frames, window, stride
CASES = [("tokenizer", 300, 5000, 4000), ("tokenizer-tiled", 300, 120, 80)]


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TMP, exist_ok=True)
    os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"

    sys.path.insert(0, REFERENCE)
    sys.path.insert(0, TRANSFORMERS)
    sys.path.insert(0, CKPT + "/tokenizer")
    import flash_tokenize
    from safetensors.torch import load_file

    # the latent: the DiT renders a song from random codes, as test-render.py does
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT

    dit = AceMusicFlashDiT(Path(CKPT + "/dit"), "cpu")
    torch.manual_seed(42)
    codes = torch.randint(0, 32768, (max(frames for _, frames, _, _ in CASES),))
    request = {"caption": CAPTION, "lyrics": LYRICS, "duration_seconds": 12.0, "bpm": 120, "timesignature": "4",
               "keyscale": "C major", "vocal_language": None}
    with torch.inference_mode():
        latent, _ = dit.generate(codes, request, torch.empty((0, 128)), seed=1, redo=0, steps=15, sampler="ab3",
                                 full_context=True)
    latent = latent.float()
    del dit

    # tokenize of flash_tokenize.py in float32: the same steps, the autocast left out
    tok = flash_tokenize.AutoTokenizer.from_pretrained(CKPT + "/lm")
    model, config = flash_tokenize.load_looped_model(CKPT + "/lm", device="cpu", dtype=torch.float32)
    flash_tokenize.add_lora(model, CKPT + "/tokenizer/flash-audiotok-lm-lora.safetensors")
    model.eval()
    proj = flash_tokenize.Projector(config.hidden_size)
    proj.load_state_dict(load_file(CKPT + "/tokenizer/flash-audiotok-lm-projector.safetensors"))

    def reference(lat, window, stride):
        with torch.inference_mode():
            embed = model.model.embed_tokens
            music = torch.tensor([tok.convert_tokens_to_ids(f"<|{i:05d}|>") for i in range(32768)])
            parts = ["# Caption\n%s\n" % CAPTION, "# Lyric\n%s\n" % LYRICS]
            body = "\n".join(parts) + "\n# Audio\n"
            before, after = flash_tokenize.contract.build_chat_prompt(body + "<AUDIO>").split("<AUDIO>")
            head = embed(torch.tensor(tok(before, add_special_tokens=False)["input_ids"]))
            tail = embed(torch.tensor(tok(after + "\n", add_special_tokens=False)["input_ids"]))
            table = embed.weight[music].float()
            frames = len(lat)
            starts = list(range(0, max(1, frames - window), stride)) + ([frames - window] if frames > window else [])
            total = torch.zeros(frames, 32768)
            weight = torch.zeros(frames, 1)
            for start in starts:
                chunk = lat[start : start + window]
                n = len(chunk)
                rows = proj(chunk)
                x = torch.cat([head, rows, tail, rows + proj.slot])[None]
                hidden = model.model(inputs_embeds=x).last_hidden_state[0, -n:]
                model.loop_injection.write = None
                logp = torch.log_softmax(hidden.float() @ table.T, -1)
                pos = torch.arange(n).float()
                w = torch.minimum(pos + 1, n - pos).clamp(max=400)[:, None]
                total[start : start + n] += logp * w
                weight[start : start + n] += w
            return (total / weight).argmax(-1).numpy().astype(np.int32)

    with open(TMP + "/caption.txt", "w", encoding="utf-8") as f:
        f.write(CAPTION)
    with open(TMP + "/lyrics.txt", "w", encoding="utf-8") as f:
        f.write(LYRICS)
    ok = True
    for label, frames, window, stride in CASES:
        lat = latent[:frames].contiguous()
        ref = reference(lat, window, stride)
        lat.numpy().astype("float32").tofile(TMP + "/latent.bin")
        args = [BIN] + DEVICE + [MODELS + "-lm-BF16.gguf", MODELS + "-tokenizer-F32.gguf", TMP + "/latent.bin",
                                 str(frames), TMP + "/caption.txt", TMP + "/lyrics.txt", str(window), str(stride),
                                 TMP + "/codes.bin"]
        subprocess.run(args, check=True)
        got = np.fromfile(TMP + "/codes.bin", dtype="int32")
        match = float((got == ref).mean()) if got.size == ref.size else 0.0
        good = match >= MIN_MATCH
        print("[Parity] %s: %d frames, codes match %.4f %s" % (label, frames, match, "OK" if good else "FAIL"))
        ok = good and ok
    sys.exit(0 if ok else 1)


main()
