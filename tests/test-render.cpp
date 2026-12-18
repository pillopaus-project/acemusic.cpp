// test-render.cpp: song rendering parity harness
//
// Encodes the conditions of condition.json, then renders the songs listed in
// cases.txt from the head of their codes file (raw i32). Writes
// <label>-latent.bin [frames, 128] and <label>-audio.bin planar [2, samples]
// as raw f32, for comparison against the torch reference. A continuation opens
// with the latent of a song rendered before it, up to its cut.
//
// A line of cases.txt: label frames whole(0 or 1) redo seed codes source(- for none) cut

#include "backend.h"
#include "render.h"
#include "yyjson.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static std::string field(yyjson_val * c, const char * key) {
    yyjson_val * v = yyjson_obj_get(c, key);
    return v && yyjson_is_str(v) ? std::string(yyjson_get_str(v), yyjson_get_len(v)) : std::string();
}

static bool write_file(const std::string & path, const std::vector<float> & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(data.data(), sizeof(float), data.size(), f) != data.size()) {
        fprintf(stderr, "[Test-Render] cannot write %s\n", path.c_str());
        return false;
    }
    fclose(f);
    return true;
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
    if (argc != 4) {
        fprintf(stderr, "usage: %s [--device <name>] dit.gguf decoder.gguf dir\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[3];

    yyjson_doc * in = yyjson_read_file((dir + "/condition.json").c_str(), 0, NULL, NULL);
    if (!in) {
        fprintf(stderr, "[Test-Render] cannot read condition.json in %s\n", dir.c_str());
        return 1;
    }
    yyjson_val * o         = yyjson_doc_get_root(in);
    DiTCondition condition = { field(o, "caption"),
                               field(o, "lyrics"),
                               field(o, "bpm"),
                               field(o, "timesignature"),
                               field(o, "keyscale"),
                               field(o, "language"),
                               yyjson_get_num(yyjson_obj_get(o, "duration")) };
    yyjson_doc_free(in);

    BPETokenizer tok;
    if (!load_bpe_from_gguf(&tok, argv[1])) {
        return 1;
    }
    DiT          dit = {};
    AudioDecoder dec = {};
    if (!dit_load(&dit, argv[1])) {
        return 1;
    }
    if (!audio_decoder_load(&dec, argv[2])) {
        return 1;
    }

    RenderConditions                          conditions;
    std::map<std::string, std::vector<float>> latents;
    bool                                      ok    = render_conditions(&dit, &tok, condition, &conditions);
    FILE *                                    cases = fopen((dir + "/cases.txt").c_str(), "r");
    char                                      label[64], codes_file[64], source[64];
    int                                       frames, whole, redo, cut;
    unsigned long long                        seed;
    while (ok && cases &&
           fscanf(cases, "%63s %d %d %d %llu %63s %63s %d", label, &frames, &whole, &redo, &seed, codes_file, source,
                  &cut) == 8) {
        RenderParams         params = { seed, 15, DIT_SAMPLER_AB3, redo };
        RenderStream         song;
        std::vector<int32_t> codes;
        FILE *               f = fopen((dir + "/" + codes_file).c_str(), "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            codes.resize((size_t) ftell(f) / sizeof(int32_t));
            fseek(f, 0, SEEK_SET);
            ok = fread(codes.data(), sizeof(int32_t), codes.size(), f) == codes.size();
            fclose(f);
        }
        ok = ok && frames <= (int) codes.size();
        if (ok && strcmp(source, "-")) {
            const std::vector<float> & src = latents[source];
            const int                  C   = (int) dit.target_w->ne[0];
            ok                             = cut <= (int) src.size() / C;
            if (ok) {
                render_source(&song, src.data(), (int) src.size() / C, cut, C);
            }
        }
        if (whole) {
            ok = ok && render_whole(&dit, conditions, codes.data(), frames, params, &song);
        }
        while (ok && !whole && render_window_due(song, frames, true)) {
            ok = render_window(&dit, conditions, codes.data(), frames, true, params, &song);
        }
        while (ok && !song.waiting.empty()) {
            ok = render_audio(&dec, &song);
        }
        // planar [2, samples] like the reference dump
        std::vector<float> audio = song.audio[0];
        audio.insert(audio.end(), song.audio[1].begin(), song.audio[1].end());
        ok = ok && write_file(dir + "/" + label + "-latent.bin", song.latent) &&
             write_file(dir + "/" + label + "-audio.bin", audio);
        latents[label] = song.latent;
    }
    if (cases) {
        fclose(cases);
    }
    audio_decoder_free(&dec);
    dit_free(&dit);
    return ok && cases ? 0 : 1;
}
