// am-synth.cpp: full pipeline CLI, a request to stereo audio
//
// The language model writes the plan, the score when asked for one and the
// music codes, the DiT renders the latents under the text conditions, and
// the audio decoder turns them into 48 kHz stereo.

#include "audio-io.h"
#include "backend.h"
#include "pipeline.h"
#include "version.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// song.mp3 -> song12.mp3 for song 1, variation 2
static std::string indexed(const std::string & path, int song, int variation) {
    std::string idx = std::to_string(song) + std::to_string(variation);
    size_t      dot = path.rfind('.');
    return dot != std::string::npos ? path.substr(0, dot) + idx + path.substr(dot) : path + idx;
}

static bool write_file(const std::string & path, const void * data, size_t bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(data, 1, bytes, f) != bytes) {
        fprintf(stderr, "[Synth] FATAL: cannot write %s\n", path.c_str());
        return false;
    }
    fclose(f);
    return true;
}

static void print_usage(const char * prog) {
    fprintf(stderr, "acemusic.cpp %s\n", AM_VERSION);
    fprintf(stderr, "Runs ACE Music v1 Flash, a model by ACE Music: https://acemusic.ai\n\n");
    fprintf(stderr,
            "Usage: %s --lm <gguf> --dit <gguf> --decoder <gguf> --request <json> [options]\n"
            "\n"
            "Required:\n"
            "  --lm <gguf>            Language model GGUF\n"
            "  --dit <gguf>           DiT GGUF\n"
            "  --decoder <gguf>       Audio decoder GGUF\n"
            "  --request <json>       Input request JSON\n"
            "\n"
            "Optional:\n"
            "  --device <name>        Compute device: CUDA0, Vulkan0, MTL0, CPU...\n"
            "                         (default: best available)\n"
            "  --out <path>           Output audio (default: song.mp3), a batch numbers it\n"
            "  --source <path>        Latents of the source of a continuation (raw f32, [frames, 128])\n"
            "  --duration <s>         Target length in seconds\n"
            "  --lm-seed <N>          Token sampling seed\n"
            "  --seed <N>             Flow noise seed\n"
            "  --steps <N>            Flow matching steps\n"
            "  --low-vram             Keep one model in VRAM at a time\n"
            "                         (default: every model stays resident)\n"
            "  --vae-chunk <N>        Latent frames per tile of the audio decoder\n"
            "                         (default: -1, those of the model)\n"
            "  --vae-overlap <N>      Latent frames two tiles share\n"
            "                         (default: -1, those of the model)\n"
            "\n"
            "Debug:\n"
            "  --plan <path>          Also write the plan\n"
            "  --score <path>         Also write the score\n"
            "  --tokens <path>        Also write the music codes (CSV)\n"
            "  --latent <path>        Also write the latents (raw f32, [frames, 128])\n"
            "  --no-fa                Disable flash attention\n"
            "  --clamp-fp16           Clamp what the attention reads in F16\n"
            "  --dump <dir>           Dump intermediate tensors\n",
            prog);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char *      lm_path      = nullptr;
    const char *      dit_path     = nullptr;
    const char *      decoder_path = nullptr;
    const char *      device       = nullptr;
    const char *      plan_path    = nullptr;
    const char *      score_path   = nullptr;
    const char *      tokens_path  = nullptr;
    const char *      latent_path  = nullptr;
    const char *      source_path  = nullptr;
    const char *      out_path     = nullptr;
    bool              low_vram     = false;
    AcePipelineParams params;

    // The request file first, so that the options override its fields
    AceRequest r;
    request_init(&r);
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--request") && !request_parse(&r, argv[i + 1])) {
            return 1;
        }
    }

    for (int i = 1; i < argc; i++) {
        bool last = i + 1 >= argc;
        if (!strcmp(argv[i], "--lm") && !last) {
            lm_path = argv[++i];
        } else if (!strcmp(argv[i], "--dit") && !last) {
            dit_path = argv[++i];
        } else if (!strcmp(argv[i], "--decoder") && !last) {
            decoder_path = argv[++i];
        } else if (!strcmp(argv[i], "--device") && !last) {
            device = argv[++i];
        } else if (!strcmp(argv[i], "--request") && !last) {
            i++;
        } else if (!strcmp(argv[i], "--out") && !last) {
            out_path = argv[++i];
        } else if (!strcmp(argv[i], "--duration") && !last) {
            r.duration = (float) atof(argv[++i]);
        } else if (!strcmp(argv[i], "--lm-seed") && !last) {
            r.lm_seed = atoll(argv[++i]);
        } else if (!strcmp(argv[i], "--seed") && !last) {
            r.seed = atoll(argv[++i]);
        } else if (!strcmp(argv[i], "--steps") && !last) {
            r.steps = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--low-vram")) {
            low_vram = true;
        } else if (!strcmp(argv[i], "--plan") && !last) {
            plan_path = argv[++i];
        } else if (!strcmp(argv[i], "--score") && !last) {
            score_path = argv[++i];
        } else if (!strcmp(argv[i], "--tokens") && !last) {
            tokens_path = argv[++i];
        } else if (!strcmp(argv[i], "--latent") && !last) {
            latent_path = argv[++i];
        } else if (!strcmp(argv[i], "--source") && !last) {
            source_path = argv[++i];
        } else if (!strcmp(argv[i], "--vae-chunk") && !last) {
            params.vae_chunk = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--vae-overlap") && !last) {
            params.vae_overlap = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--no-fa")) {
            params.no_fa = true;
        } else if (!strcmp(argv[i], "--clamp-fp16")) {
            params.clamp_fp16 = true;
        } else if (!strcmp(argv[i], "--dump") && !last) {
            params.dump_dir = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!lm_path || !dit_path || !decoder_path) {
        print_usage(argv[0]);
        return 1;
    }
    if (device && !backend_set_device(device)) {
        print_usage(argv[0]);
        return 1;
    }

    request_resolve_seed(&r);
    params.max_batch = r.lm_batch_size;

    bool      is_mp3  = false;
    WavFormat wav_fmt = WAV_S16;
    if (!audio_parse_format(r.output_format.c_str(), is_mp3, wav_fmt)) {
        fprintf(stderr, "[Synth] FATAL: unknown output format %s\n", r.output_format.c_str());
        return 1;
    }
    std::string target = out_path ? out_path : ("song." + std::string(is_mp3 ? "mp3" : "wav"));

    // Model loads go through the store: NEVER by default (everything
    // accumulates), STRICT with --low-vram (the language model leaves VRAM
    // before the DiT and the decoder load)
    ModelStore * store = store_create(low_vram ? EVICT_STRICT : EVICT_NEVER);

    // the latents of the source of a continuation: raw f32, 128 per frame
    std::vector<float> source_latent;
    if (source_path) {
        size_t    size = 0;
        uint8_t * file = audio_io_load_file(source_path, &size);
        if (!file || size == 0 || size % (128 * sizeof(float)) != 0) {
            fprintf(stderr, "[Synth] FATAL: %s is not raw f32 latents of 128 per frame\n", source_path);
            free(file);
            store_free(store);
            return 1;
        }
        source_latent.resize(size / sizeof(float));
        memcpy(source_latent.data(), file, size);
        free(file);
    }
    AceSource source = { source_latent.data(), (int) (source_latent.size() / 128) };

    AcePipeline pipeline;
    pipeline.store = store;
    std::vector<AceSong> songs;
    if (!pipeline_configure(&pipeline, lm_path, dit_path, decoder_path, params) ||
        !pipeline_generate(&pipeline, r, &songs, nullptr, nullptr, nullptr, source_path ? &source : nullptr)) {
        store_free(store);
        return 1;
    }
    store_free(store);

    // A single track lands on the paths as given; a batch numbers each path
    // with song then variation index: song.mp3 -> song00.mp3. Every track
    // gets its replay request next to it (.json), carrying the plan, the
    // score, the music codes and the exact seeds of that track.
    const int M = r.synth_batch_size;
    for (size_t t = 0; t < songs.size(); t++) {
        AceSong &   song  = songs[t];
        int         i     = song.track / M;
        int         j     = song.track % M;
        bool        batch = songs.size() > 1;
        std::string path  = batch ? indexed(target, i, j) : target;
        std::string csv   = pipeline_format_tokens(song.codes);

        if (plan_path &&
            !write_file(batch ? indexed(plan_path, i, j) : plan_path, song.plan.data(), song.plan.size())) {
            return 1;
        }
        if (score_path && !song.score.empty() &&
            !write_file(batch ? indexed(score_path, i, j) : score_path, song.score.data(), song.score.size())) {
            return 1;
        }
        if (tokens_path &&
            !write_file(batch ? indexed(tokens_path, i, j) : tokens_path, (csv + "\n").data(), csv.size() + 1)) {
            return 1;
        }
        if (latent_path && !write_file(batch ? indexed(latent_path, i, j) : latent_path, song.latents.data(),
                                       song.latents.size() * sizeof(float))) {
            return 1;
        }

        if (!audio_write(path.c_str(), song.audio.data(), song.T_audio, AUDIO_DECODER_SAMPLE_RATE, is_mp3, wav_fmt,
                         r.mp3_bitrate)) {
            return 1;
        }

        AceRequest  replay = request_replay(r, song.plan, song.score, csv, i, j);
        std::string json   = request_to_json(&replay) + "\n";
        size_t      dot    = path.rfind('.');
        if (!write_file((dot != std::string::npos ? path.substr(0, dot) : path) + ".json", json.data(), json.size())) {
            return 1;
        }

        fprintf(stderr, "[Synth] Done: %.1f s of audio, seeds %lld and %lld -> %s\n",
                (float) song.T_audio / (float) AUDIO_DECODER_SAMPLE_RATE, (long long) replay.lm_seed,
                (long long) replay.seed, path.c_str());
    }
    return 0;
}
