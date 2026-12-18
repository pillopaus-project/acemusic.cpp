@echo off

set PATH=%~dp0build\Release;%PATH%

rem Multi-GPU: add --device <name> below (CUDA0, CUDA1, Vulkan0, CPU)

rem Q8_0 is near lossless. The quant is a straight swap: quantize.sh also
rem builds Q6_K and Q5_K_M, and the native BF16 stays available.
am-server.exe ^
    --host 0.0.0.0 ^
    --port 8088 ^
    --lm models\ACE-Music-V1-Flash-lm-Q8_0.gguf ^
    --dit models\ACE-Music-V1-Flash-dit-Q8_0.gguf ^
    --decoder models\ACE-Music-V1-Flash-decoder-F32.gguf ^
    --encoder models\ACE-Music-V1-Flash-encoder-BF16.gguf ^
    --tokenizer models\ACE-Music-V1-Flash-tokenizer-F32.gguf ^
    --transcriber models\SheetSage2-Q8_0.gguf

pause
