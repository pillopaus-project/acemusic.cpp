#!/bin/bash

set -eu

# Multi-GPU: add --device <name> below (CUDA0, CUDA1, Vulkan0, CPU)

# Q8_0 is near lossless. The quant is a straight swap: quantize.sh also
# builds Q6_K and Q5_K_M, and the native BF16 stays available.
./build/am-server \
    --host 0.0.0.0 \
    --port 8088 \
    --lm models/ACE-Music-V1-Flash-lm-Q8_0.gguf \
    --dit models/ACE-Music-V1-Flash-dit-Q8_0.gguf \
    --decoder models/ACE-Music-V1-Flash-decoder-F32.gguf \
    --encoder models/ACE-Music-V1-Flash-encoder-BF16.gguf \
    --tokenizer models/ACE-Music-V1-Flash-tokenizer-F32.gguf \
    --transcriber models/SheetSage2-Q8_0.gguf
