// am-tokenize.cpp: audio to music codes CLI
//
// Runs the LM audio tokenizer on a recording, through the VAE encoder, or on
// its latents, and writes the music codes it hears (CSV, 25 per second), the
// codes a continuation opens with.
#include "audio-encoder.h"
#include "audio-io.h"
#include "audio-resample.h"
#include "audio-tokenizer.h"
#include "backend.h"
#include "bpe.h"
#include "lm.h"
#include "version.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char * prog) {
    fprintf(stderr, "acemusic.cpp %s\n\n", AM_VERSION);
    fprintf(stderr,
            "Usage: %s --lm <gguf> --tokenizer <gguf> --encoder <gguf> --audio <file> [options]\n"
            "       %s --lm <gguf> --tokenizer <gguf> --latent <file> [options]\n"
            "\n"
            "Required:\n"
            "  --lm <gguf>            Language model GGUF\n"
            "  --tokenizer <gguf>     LM audio tokenizer GGUF\n"
            "  --encoder <gguf>       VAE encoder GGUF, with --audio\n"
            "  --audio <file>         Recording to tokenize (WAV or MP3)\n"
            "  --latent <file>        Or its latents (raw f32, [frames, 128])\n"
            "\n"
            "Optional:\n"
            "  --device <name>        Compute device: CUDA0, Vulkan0, MTL0, CPU...\n"
            "                         (default: best available)\n"
            "  --caption <text>       Style of the recording\n"
            "  --lyrics <file>        Its lyrics\n"
            "  --out <path>           Output codes (default: codes.csv)\n",
            prog, prog);
}

int main(int argc, char ** argv) {
    const char *lm_path = nullptr, *tokenizer_path = nullptr, *encoder_path = nullptr, *audio_path = nullptr;
    const char *latent_path = nullptr, *device = nullptr, *lyrics_path = nullptr, *out_path = "codes.csv";
    std::string caption;
    for (int i = 1; i < argc; i++) {
        bool last = i + 1 >= argc;
        if (!strcmp(argv[i], "--lm") && !last) {
            lm_path = argv[++i];
        } else if (!strcmp(argv[i], "--tokenizer") && !last) {
            tokenizer_path = argv[++i];
        } else if (!strcmp(argv[i], "--encoder") && !last) {
            encoder_path = argv[++i];
        } else if (!strcmp(argv[i], "--audio") && !last) {
            audio_path = argv[++i];
        } else if (!strcmp(argv[i], "--latent") && !last) {
            latent_path = argv[++i];
        } else if (!strcmp(argv[i], "--device") && !last) {
            device = argv[++i];
        } else if (!strcmp(argv[i], "--caption") && !last) {
            caption = argv[++i];
        } else if (!strcmp(argv[i], "--lyrics") && !last) {
            lyrics_path = argv[++i];
        } else if (!strcmp(argv[i], "--out") && !last) {
            out_path = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (!lm_path || !tokenizer_path || (!latent_path == !audio_path) || (audio_path && !encoder_path)) {
        print_usage(argv[0]);
        return 1;
    }
    if (device && !backend_set_device(device)) {
        print_usage(argv[0]);
        return 1;
    }

    std::string lyrics;
    if (lyrics_path) {
        size_t    size = 0;
        uint8_t * file = audio_io_load_file(lyrics_path, &size);
        if (!file) {
            fprintf(stderr, "[Tokenize] FATAL: cannot read %s\n", lyrics_path);
            return 1;
        }
        lyrics = text_strip(std::string((const char *) file, size));
        free(file);
    }

    // the latents: read as they are, or the VAE encoder of the recording at 48 kHz
    std::vector<float> latent;
    if (latent_path) {
        size_t    size = 0;
        uint8_t * file = audio_io_load_file(latent_path, &size);
        if (!file || size == 0 || size % (128 * sizeof(float)) != 0) {
            fprintf(stderr, "[Tokenize] FATAL: %s is not raw f32 latents of 128 per frame\n", latent_path);
            free(file);
            return 1;
        }
        latent.resize(size / sizeof(float));
        memcpy(latent.data(), file, size);
        free(file);
    } else {
        int     T = 0, sr = 0;
        float * planar = audio_read(audio_path, &T, &sr);
        if (!planar) {
            return 1;
        }
        if (sr != AUDIO_DECODER_SAMPLE_RATE) {
            int     n  = 0;
            float * rs = audio_resample(planar, T, sr, AUDIO_DECODER_SAMPLE_RATE, 2, &n);
            free(planar);
            if (!rs) {
                return 1;
            }
            planar = rs;
            T      = n;
        }
        AudioEncoder enc = {};
        if (!audio_encoder_load(&enc, encoder_path)) {
            free(planar);
            return 1;
        }
        latent.resize((size_t) ((T + enc.samples_per_latent - 1) / enc.samples_per_latent) * 128);
        const int frames = audio_encoder_encode(&enc, planar, T, latent.data());
        audio_encoder_free(&enc);
        free(planar);
        if (frames < 1) {
            return 1;
        }
    }

    BPETokenizer   tok;
    LM             lm   = {};
    AudioTokenizer atok = {};
    if (!load_bpe_from_gguf(&tok, lm_path) || !lm_load(&lm, lm_path) || !atok_load(&atok, tokenizer_path)) {
        return 1;
    }
    std::vector<int> codes;
    const bool       ok =
        atok_tokenize(&atok, &lm, &tok, latent.data(), (int) (latent.size() / 128), caption, lyrics, &codes);
    atok_free(&atok);
    lm_free(&lm);
    if (!ok) {
        return 1;
    }
    std::string csv;
    for (size_t i = 0; i < codes.size(); i++) {
        csv += (i ? "," : "") + std::to_string(codes[i]);
    }
    FILE * f = fopen(out_path, "w");
    if (!f || fwrite(csv.data(), 1, csv.size(), f) != csv.size()) {
        fprintf(stderr, "[Tokenize] FATAL: cannot write %s\n", out_path);
        return 1;
    }
    fclose(f);
    fprintf(stderr, "[Tokenize] Wrote %zu codes (%.2f s) to %s\n", codes.size(), (double) codes.size() / LM_CODE_RATE,
            out_path);
    return 0;
}
