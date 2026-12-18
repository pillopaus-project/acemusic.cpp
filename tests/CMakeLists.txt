# test-decoder: audio decoder parity harness against the torch reference.
add_executable(test-decoder test-decoder.cpp)
link_ggml_backends(test-decoder)

# test-encoder: audio encoder parity harness against the torch reference.
add_executable(test-encoder test-encoder.cpp)
link_ggml_backends(test-encoder)

# test-tokenizer: LM audio tokenizer parity harness against the torch reference.
add_executable(test-tokenizer test-tokenizer.cpp)
target_link_libraries(test-tokenizer PRIVATE yyjson)
link_ggml_backends(test-tokenizer)

# test-dit: DiT text encoders and backbone parity harness against the torch reference.
add_executable(test-dit test-dit.cpp)
target_link_libraries(test-dit PRIVATE yyjson)
link_ggml_backends(test-dit)

# test-lm: looped language model parity harness against the torch reference.
add_executable(test-lm test-lm.cpp)
target_link_libraries(test-lm PRIVATE yyjson)
link_ggml_backends(test-lm)

# test-generate: language model stage generation parity harness against the torch reference.
add_executable(test-generate test-generate.cpp)
target_link_libraries(test-generate PRIVATE yyjson)
link_ggml_backends(test-generate)

# test-prompt: text protocol parity harness (prompts, plan, score, conditions).
add_executable(test-prompt test-prompt.cpp)
target_link_libraries(test-prompt PRIVATE yyjson)
link_ggml_backends(test-prompt)

# test-stages: language model stage chaining parity harness against the torch reference.
add_executable(test-stages test-stages.cpp)
target_link_libraries(test-stages PRIVATE yyjson)
link_ggml_backends(test-stages)

# test-render: song rendering parity harness (conditions, DiT windows, decoder, seams).
add_executable(test-render test-render.cpp)
target_link_libraries(test-render PRIVATE yyjson)
link_ggml_backends(test-render)

# test-bpe: text BPE parity harness, pure CPU, no ggml.
add_executable(test-bpe test-bpe.cpp)
link_ggml_backends(test-bpe)

# test-sampling: stage sampling distribution parity harness, pure CPU.
add_executable(test-sampling test-sampling.cpp)
link_ggml_backends(test-sampling)

# test-rng: PyTorch CPU generator parity harness, pure CPU, no ggml.
add_executable(test-rng test-rng.cpp)
target_include_directories(test-rng PRIVATE ${CMAKE_SOURCE_DIR}/src)

# test-draw: token draw parity harness, pure CPU.
add_executable(test-draw test-draw.cpp)
link_ggml_backends(test-draw)

# test-sheetsage: SheetSage2 transcriber parity harness against the torch reference.
add_executable(test-sheetsage test-sheetsage.cpp)
target_link_libraries(test-sheetsage PRIVATE yyjson)
link_ggml_backends(test-sheetsage)
