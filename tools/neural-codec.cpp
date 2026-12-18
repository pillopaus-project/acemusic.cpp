// neural-codec.cpp: neural audio codec (VAE encoder + spectral audio decoder)
//
// encode: audio (WAV or MP3, any rate) -> latent file (.vae, .nac8, or .nac4)
// decode: latent file -> 48 kHz stereo audio (WAV or MP3)
//
// Three latent formats, decode auto-detects:
//
//   .vae (default): flat [T, 128] f32 frame-major, no header, the layout the
//     server and the WebUI exchange. T = file_size / 512. 25 Hz, 102.4 kbit/s.
//
//   .nac8 (--q8): symmetric per-frame int8 quantization.
//     header: "NAC8" magic (4B) + uint32 T_latent (4B)
//     frame:  f16 scale (2B) + int8[128] (128B) = 130B
//     25 Hz, 26 kbit/s.
//
//   .nac4 (--q4): symmetric per-frame 4-bit quantization.
//     header: "NAC4" magic (4B) + uint32 T_latent (4B)
//     frame:  f16 scale (2B) + nibbles[64] (64B) = 66B
//     25 Hz, 13.2 kbit/s.
//
// The encoder and the decoder are separate GGUFs: the decoder is the one of
// the model, the VAE encoder was trained to its latents (audio-encoder.h).
//
// Usage:
//   neural-codec --encoder encoder.gguf --encode -i song.wav -o song.vae
//   neural-codec --encoder encoder.gguf --encode --q8 -i song.mp3 -o song.nac8
//   neural-codec --decoder decoder.gguf --decode -i song.nac4 -o song.wav

#include "audio-decoder.h"
#include "audio-encoder.h"
#include "audio-io.h"
#include "audio-resample.h"
#include "backend.h"
#include "version.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const int LATENT_CH   = 128;
static const int SAMPLE_RATE = 48000;
static const int FRAME_RATE  = 25;

static const char NAC8_MAGIC[4] = { 'N', 'A', 'C', '8' };
static const int  NAC8_HEADER   = 8;              // 4B magic + 4B T_latent
static const int  NAC8_FRAME    = 2 + LATENT_CH;  // 2B f16 scale + int8 per channel

static const char NAC4_MAGIC[4] = { 'N', 'A', 'C', '4' };
static const int  NAC4_HEADER   = 8;                  // 4B magic + 4B T_latent
static const int  NAC4_FRAME    = 2 + LATENT_CH / 2;  // 2B f16 scale + packed nibbles

static void log_latent(const char * verb, const char * path, const char * kind, int T_latent, size_t bytes) {
    float duration = (float) T_latent / (float) FRAME_RATE;
    fprintf(stderr, "[Codec] %s %s (%s): %d frames, %.2fs, %zu bytes (%.1f kbit/s)\n", verb, path, kind, T_latent,
            duration, bytes, duration > 0 ? (float) bytes * 8.0f / duration / 1000.0f : 0.0f);
}

// Symmetric quantization of a frame to [-qmax, qmax]: the f16 scale, then the values
static float quantize_frame(const float * frame, int qmax, int * q) {
    float amax = 0.0f;
    for (int j = 0; j < LATENT_CH; j++) {
        amax = std::max(amax, std::fabs(frame[j]));
    }
    const float scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax / (float) qmax));
    const float inv   = scale > 0 ? 1.0f / scale : 0.0f;
    for (int j = 0; j < LATENT_CH; j++) {
        const int r = (int) std::lround(frame[j] * inv);
        q[j]        = r < -qmax ? -qmax : (r > qmax ? qmax : r);
    }
    return scale;
}

static bool write_latent(const char * path, const float * data, int T_latent, int quant) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "[Codec] FATAL: cannot write %s\n", path);
        return false;
    }
    bool ok = true;
    if (quant == 0) {
        const size_t count = (size_t) T_latent * LATENT_CH;
        ok                 = fwrite(data, sizeof(float), count, f) == count;
        fclose(f);
        if (ok) {
            log_latent("Wrote", path, "F32", T_latent, count * sizeof(float));
        }
        return ok;
    }
    fwrite(quant == 8 ? NAC8_MAGIC : NAC4_MAGIC, 1, 4, f);
    const uint32_t t = (uint32_t) T_latent;
    fwrite(&t, 4, 1, f);
    for (int i = 0; i < T_latent; i++) {
        int               q[LATENT_CH];
        const ggml_fp16_t scale =
            ggml_fp32_to_fp16(quantize_frame(data + (size_t) i * LATENT_CH, quant == 8 ? 127 : 7, q));
        uint8_t bytes[LATENT_CH];
        size_t  n = 0;
        if (quant == 8) {
            for (int j = 0; j < LATENT_CH; j++) {
                bytes[n++] = (uint8_t) (int8_t) q[j];
            }
        } else {
            // two signed nibbles per byte: (low & 0x0F) | (high << 4)
            for (int j = 0; j < LATENT_CH; j += 2) {
                bytes[n++] = (uint8_t) ((q[j] & 0x0F) | ((q[j + 1] & 0x0F) << 4));
            }
        }
        ok = ok && fwrite(&scale, 2, 1, f) == 1 && fwrite(bytes, 1, n, f) == n;
    }
    fclose(f);
    if (ok) {
        log_latent(
            "Wrote", path, quant == 8 ? "Q8" : "Q4", T_latent,
            (quant == 8 ? NAC8_HEADER + (size_t) T_latent * NAC8_FRAME : NAC4_HEADER + (size_t) T_latent * NAC4_FRAME));
    }
    return ok;
}

// Reads any of the three formats, dispatching on the magic
static std::vector<float> read_latent(const char * path, int * T_latent) {
    std::vector<float> data;
    size_t             size = 0;
    uint8_t *          file = audio_io_load_file(path, &size);
    if (!file) {
        fprintf(stderr, "[Codec] FATAL: cannot read %s\n", path);
        return data;
    }
    const bool q8 = size >= 4 && !memcmp(file, NAC8_MAGIC, 4);
    const bool q4 = size >= 4 && !memcmp(file, NAC4_MAGIC, 4);
    if (q8 || q4) {
        uint32_t t = 0;
        if (size >= 8) {
            memcpy(&t, file + 4, 4);
        }
        const size_t frame = q8 ? NAC8_FRAME : NAC4_FRAME;
        if (size < 8 || size != (q8 ? NAC8_HEADER : NAC4_HEADER) + (size_t) t * frame) {
            fprintf(stderr, "[Codec] FATAL: %s has %zu bytes, not a header and %u frames of %zu\n", path, size, t,
                    frame);
            free(file);
            return data;
        }
        data.resize((size_t) t * LATENT_CH);
        for (uint32_t i = 0; i < t; i++) {
            const uint8_t * p = file + 8 + (size_t) i * frame;
            ggml_fp16_t     h;
            memcpy(&h, p, 2);
            const float scale = ggml_fp16_to_fp32(h);
            float *     out   = data.data() + (size_t) i * LATENT_CH;
            for (int j = 0; j < LATENT_CH; j++) {
                const int v = q8 ? (int8_t) p[2 + j] :
                                   (j % 2 ? (int8_t) (p[2 + j / 2] & 0xF0) >> 4 : (int8_t) (p[2 + j / 2] << 4) >> 4);
                out[j]      = (float) v * scale;
            }
        }
        *T_latent = (int) t;
        log_latent("Read", path, q8 ? "Q8" : "Q4", *T_latent, size);
    } else {
        const size_t frame = (size_t) LATENT_CH * sizeof(float);
        if (size == 0 || size % frame != 0) {
            fprintf(stderr, "[Codec] FATAL: %s has %zu bytes, not a multiple of %zu\n", path, size, frame);
            free(file);
            return data;
        }
        *T_latent = (int) (size / frame);
        data.resize(size / sizeof(float));
        memcpy(data.data(), file, size);
        log_latent("Read", path, "F32", *T_latent, size);
    }
    free(file);
    return data;
}

static void print_usage(const char * prog) {
    fprintf(stderr, "acemusic.cpp %s\n\n", AM_VERSION);
    fprintf(stderr,
            "Usage: %s --encoder <gguf> --encode -i <audio> [-o <latent>] [options]\n"
            "       %s --decoder <gguf> --decode -i <latent> [-o <audio>] [options]\n"
            "\n"
            "Required:\n"
            "  --encoder <gguf>       VAE encoder GGUF (encode)\n"
            "  --decoder <gguf>       Audio decoder GGUF (decode)\n"
            "  --encode               Audio (WAV or MP3) to latent\n"
            "  --decode               Latent to audio\n"
            "  -i <path>              Input file\n"
            "\n"
            "Optional:\n"
            "  --device <name>        Compute device: CUDA0, Vulkan0, MTL0, CPU...\n"
            "                         (default: best available)\n"
            "  -o <path>              Output file (default: input with swapped extension)\n"
            "  --q8                   Quantize the latent to int8 (encode only)\n"
            "  --q4                   Quantize the latent to 4 bits (encode only)\n"
            "  --format <fmt>         mp3, wav16, wav24 or wav32 (decode, default: wav16)\n"
            "  --bitrate <kbps>       MP3 bitrate (default: 128)\n"
            "  --vae-chunk <N>        Latent frames per tile of the audio decoder\n"
            "                         (decode, default: -1, those of the model)\n",
            prog, prog);
}

// Swaps the extension of the input path. A dot that sits in a directory
// component, or a name without a dot at all, keeps the whole path.
static std::string auto_output(const char * input, const char * ext) {
    std::string out(input);
    size_t      dot = out.find_last_of('.');
    size_t      sep = out.find_last_of("/\\");
    if (dot != std::string::npos && (sep == std::string::npos || sep < dot)) {
        out.resize(dot);
    }
    return out + ext;
}

int main(int argc, char ** argv) {
    const char * encoder_path = nullptr;
    const char * decoder_path = nullptr;
    const char * device       = nullptr;
    const char * input_path   = nullptr;
    const char * output_path  = nullptr;
    const char * format       = "wav16";
    int          mode         = -1;  // 0 encode, 1 decode
    int          quant        = 0;   // 0 f32, 8 q8, 4 q4
    int          bitrate      = 128;
    int          vae_chunk    = -1;

    for (int i = 1; i < argc; i++) {
        bool last = i + 1 >= argc;
        if (!strcmp(argv[i], "--encoder") && !last) {
            encoder_path = argv[++i];
        } else if (!strcmp(argv[i], "--decoder") && !last) {
            decoder_path = argv[++i];
        } else if (!strcmp(argv[i], "-i") && !last) {
            input_path = argv[++i];
        } else if (!strcmp(argv[i], "--device") && !last) {
            device = argv[++i];
        } else if (!strcmp(argv[i], "-o") && !last) {
            output_path = argv[++i];
        } else if (!strcmp(argv[i], "--format") && !last) {
            format = argv[++i];
        } else if (!strcmp(argv[i], "--bitrate") && !last) {
            bitrate = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--vae-chunk") && !last) {
            vae_chunk = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--encode")) {
            mode = 0;
        } else if (!strcmp(argv[i], "--decode")) {
            mode = 1;
        } else if (!strcmp(argv[i], "--q8")) {
            quant = 8;
        } else if (!strcmp(argv[i], "--q4")) {
            quant = 4;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mode < 0 || !input_path || (mode == 0 ? !encoder_path : !decoder_path)) {
        print_usage(argv[0]);
        return 1;
    }
    if (device && !backend_set_device(device)) {
        print_usage(argv[0]);
        return 1;
    }

    bool      is_mp3  = false;
    WavFormat wav_fmt = WAV_S16;
    if (mode == 1 && !audio_parse_format(format, is_mp3, wav_fmt)) {
        fprintf(stderr, "[Codec] FATAL: unknown output format %s\n", format);
        return 1;
    }

    std::string target;
    if (output_path) {
        target = output_path;
    } else if (mode == 0) {
        target = auto_output(input_path, quant == 8 ? ".nac8" : (quant == 4 ? ".nac4" : ".vae"));
    } else {
        target = auto_output(input_path, is_mp3 ? ".mp3" : ".wav");
    }

    if (mode == 0) {
        int     T_audio = 0, sr = 0;
        float * planar = audio_read(input_path, &T_audio, &sr);
        if (!planar) {
            return 1;
        }
        if (sr != SAMPLE_RATE) {
            fprintf(stderr, "[Codec] Resampling %d Hz -> %d Hz\n", sr, SAMPLE_RATE);
            int     T_rs = 0;
            float * rs   = audio_resample(planar, T_audio, sr, SAMPLE_RATE, 2, &T_rs);
            free(planar);
            if (!rs) {
                fprintf(stderr, "[Codec] FATAL: resampling failed\n");
                return 1;
            }
            planar  = rs;
            T_audio = T_rs;
        }

        AudioEncoder enc = {};
        if (!audio_encoder_load(&enc, encoder_path)) {
            free(planar);
            return 1;
        }
        std::vector<float> latent((size_t) ((T_audio + enc.samples_per_latent - 1) / enc.samples_per_latent + 1) *
                                  LATENT_CH);
        const int          T_latent = audio_encoder_encode(&enc, planar, T_audio, latent.data());
        audio_encoder_free(&enc);
        free(planar);
        if (T_latent < 1) {
            return 1;
        }
        return write_latent(target.c_str(), latent.data(), T_latent, quant) ? 0 : 1;
    }

    int                T_latent = 0;
    std::vector<float> latent   = read_latent(input_path, &T_latent);
    if (latent.empty()) {
        return 1;
    }

    AudioDecoder dec = {};
    if (!audio_decoder_load(&dec, decoder_path)) {
        return 1;
    }
    dec.chunk = vae_chunk < 0 ? dec.chunk : vae_chunk;
    if (dec.overlap >= dec.chunk) {
        fprintf(stderr, "[Codec] FATAL: --vae-chunk %d must exceed the overlap of %d frames\n", dec.chunk, dec.overlap);
        audio_decoder_free(&dec);
        return 1;
    }
    std::vector<float> audio((size_t) 2 * T_latent * dec.samples_per_latent);
    const int          T_audio = audio_decoder_decode(&dec, latent.data(), T_latent, audio.data());
    audio_decoder_free(&dec);
    if (T_audio < 0) {
        return 1;
    }

    bool written = is_mp3 ? audio_write_mp3(target.c_str(), audio.data(), T_audio, SAMPLE_RATE, bitrate) :
                            audio_write_wav(target.c_str(), audio.data(), T_audio, SAMPLE_RATE, wav_fmt);
    return written ? 0 : 1;
}
