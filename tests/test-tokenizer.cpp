// test-tokenizer.cpp: LM audio tokenizer parity harness
//
// Tokenizes a raw f32 latent [T, 128] time major through the GGML language
// model and the tokenizer LoRA, in windows of the given size and stride, and
// writes the codes as raw i32, for comparison against the torch reference.

#include "audio-tokenizer.h"
#include "backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string read_text(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return "";
    }
    std::string s;
    char        buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) {
        s.append(buf, n);
    }
    fclose(f);
    return s;
}

int main(int argc, char ** argv) {
    // A leading --device <name> picks the device, the positional arguments follow
    if (argc > 2 && !strcmp(argv[1], "--device")) {
        if (!backend_set_device(argv[2])) {
            return 1;
        }
        for (int i = 3; i <= argc; i++) {
            argv[i - 2] = argv[i];
        }
        argc -= 2;
    }
    if (argc != 10) {
        fprintf(stderr,
                "usage: %s [--device <name>] lm.gguf tokenizer.gguf latent.bin T caption.txt lyrics.txt window stride "
                "codes_out.bin\n",
                argv[0]);
        return 1;
    }
    const int T = atoi(argv[4]);
    if (T < 1) {
        fprintf(stderr, "[Test-Tokenizer] T must be positive\n");
        return 1;
    }
    std::vector<float> latent((size_t) T * 128);
    FILE *             f = fopen(argv[3], "rb");
    if (!f || fread(latent.data(), sizeof(float), latent.size(), f) != latent.size()) {
        fprintf(stderr, "[Test-Tokenizer] cannot read latent %s\n", argv[3]);
        return 1;
    }
    fclose(f);

    BPETokenizer   tok;
    LM             lm   = {};
    AudioTokenizer atok = {};
    if (!load_bpe_from_gguf(&tok, argv[1]) || !lm_load(&lm, argv[1]) || !atok_load(&atok, argv[2])) {
        return 1;
    }
    atok.window = atoi(argv[7]);
    atok.stride = atoi(argv[8]);
    std::vector<int> codes;
    const bool ok = atok_tokenize(&atok, &lm, &tok, latent.data(), T, read_text(argv[5]), read_text(argv[6]), &codes);
    atok_free(&atok);
    lm_free(&lm);
    if (!ok) {
        return 1;
    }
    FILE * out = fopen(argv[9], "wb");
    if (!out || fwrite(codes.data(), sizeof(int), codes.size(), out) != codes.size()) {
        fprintf(stderr, "[Test-Tokenizer] cannot write %s\n", argv[9]);
        return 1;
    }
    fclose(out);
    fprintf(stderr, "[Test-Tokenizer] Wrote %zu codes to %s\n", codes.size(), argv[9]);
    return 0;
}
