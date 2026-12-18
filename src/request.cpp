// request.cpp: ACE Music request JSON read/write (yyjson)

#include "request.h"

#include "task-types.h"
#include "yyjson.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>

// FP_TO_FLOAT writes the shortest text that reads back to the same float, so
// a 0.7f comes out as 0.7 instead of 0.699999988079071 and a 1.005f survives
static const yyjson_write_flag WRITE_FLAGS =
    YYJSON_WRITE_PRETTY | YYJSON_WRITE_PRETTY_TWO_SPACES | YYJSON_WRITE_FP_TO_FLOAT;

void request_init(AceRequest * r) {
    r->caption = "";
    r->lyrics  = "";
    r->abc     = false;
    r->plan    = "";
    r->score   = "";

    r->bpm           = -1.0f;
    r->keyscale      = "";
    r->timesignature = "";
    r->duration      = -1.0f;

    r->lm_seed          = -1;
    r->seed             = -1;
    r->sampler          = SAMPLER_AB3;
    r->steps            = -1;
    r->streaming        = true;
    r->redo             = 16;
    r->lm_batch_size    = 1;
    r->synth_batch_size = 1;

    r->plan_sampling  = LM_SAMPLING_DEFAULTS[LM_STAGE_PLAN];
    r->abc_sampling   = LM_SAMPLING_DEFAULTS[LM_STAGE_ABC];
    r->music_sampling = LM_SAMPLING_DEFAULTS[LM_STAGE_MUSIC];

    r->music_tokens  = "";
    r->source_tokens = "";
    r->source_start  = 0.0f;
    r->source_end    = -1.0f;
    r->output_format = OUTPUT_FORMAT_MP3;
    r->mp3_bitrate   = 128;
}

static void get_str(yyjson_val * obj, const char * key, std::string * out) {
    yyjson_val * v = yyjson_obj_get(obj, key);
    if (v && yyjson_is_str(v)) {
        *out = std::string(yyjson_get_str(v), yyjson_get_len(v));
    }
}

static void get_float(yyjson_val * obj, const char * key, float * out) {
    yyjson_val * v = yyjson_obj_get(obj, key);
    if (v && yyjson_is_num(v)) {
        *out = (float) yyjson_get_num(v);
    }
}

static void get_int(yyjson_val * obj, const char * key, int * out) {
    yyjson_val * v = yyjson_obj_get(obj, key);
    if (v && yyjson_is_int(v)) {
        *out = yyjson_get_int(v);
    }
}

static void get_seed(yyjson_val * obj, const char * key, int64_t * out) {
    yyjson_val * v = yyjson_obj_get(obj, key);
    if (v && yyjson_is_int(v)) {
        *out = yyjson_get_sint(v);
    }
}

static void get_bool(yyjson_val * obj, const char * key, bool * out) {
    yyjson_val * v = yyjson_obj_get(obj, key);
    if (v && yyjson_is_bool(v)) {
        *out = yyjson_get_bool(v);
    }
}

static void parse_sampling(yyjson_val * obj, const char * key, LMSampling * s) {
    yyjson_val * node = yyjson_obj_get(obj, key);
    if (!node || !yyjson_is_obj(node)) {
        return;
    }
    get_float(node, "temperature", &s->temperature);
    get_int(node, "top_k", &s->top_k);
    get_float(node, "top_p", &s->top_p);
    get_float(node, "repetition_penalty", &s->penalty);
    get_int(node, "penalty_window", &s->window);
}

static void add_sampling(yyjson_mut_doc *   doc,
                         yyjson_mut_val *   root,
                         const char *       key,
                         const LMSampling & s,
                         const LMSampling & d,
                         bool               sparse) {
    yyjson_mut_val * node = yyjson_mut_obj(doc);
    bool             any  = false;
    if (!sparse || s.temperature != d.temperature) {
        yyjson_mut_obj_add_real(doc, node, "temperature", s.temperature);
        any = true;
    }
    if (!sparse || s.top_k != d.top_k) {
        yyjson_mut_obj_add_int(doc, node, "top_k", s.top_k);
        any = true;
    }
    if (!sparse || s.top_p != d.top_p) {
        yyjson_mut_obj_add_real(doc, node, "top_p", s.top_p);
        any = true;
    }
    if (!sparse || s.penalty != d.penalty) {
        yyjson_mut_obj_add_real(doc, node, "repetition_penalty", s.penalty);
        any = true;
    }
    if (!sparse || s.window != d.window) {
        yyjson_mut_obj_add_int(doc, node, "penalty_window", s.window);
        any = true;
    }
    if (any) {
        yyjson_mut_obj_add_val(doc, root, key, node);
    }
}

static void request_parse_obj(yyjson_val * obj, AceRequest * r) {
    get_str(obj, "caption", &r->caption);
    get_str(obj, "lyrics", &r->lyrics);
    get_bool(obj, "abc", &r->abc);
    get_str(obj, "plan", &r->plan);
    get_str(obj, "score", &r->score);
    get_float(obj, "bpm", &r->bpm);
    get_str(obj, "keyscale", &r->keyscale);
    get_str(obj, "timesignature", &r->timesignature);
    get_float(obj, "duration", &r->duration);
    get_seed(obj, "lm_seed", &r->lm_seed);
    get_seed(obj, "seed", &r->seed);
    get_str(obj, "sampler", &r->sampler);
    get_int(obj, "steps", &r->steps);
    get_bool(obj, "streaming", &r->streaming);
    get_int(obj, "redo", &r->redo);
    get_int(obj, "lm_batch_size", &r->lm_batch_size);
    get_int(obj, "synth_batch_size", &r->synth_batch_size);
    parse_sampling(obj, "plan_sampling", &r->plan_sampling);
    parse_sampling(obj, "abc_sampling", &r->abc_sampling);
    parse_sampling(obj, "music_sampling", &r->music_sampling);
    get_str(obj, "music_tokens", &r->music_tokens);
    get_str(obj, "source_tokens", &r->source_tokens);
    get_float(obj, "source_start", &r->source_start);
    get_float(obj, "source_end", &r->source_end);
    get_str(obj, "output_format", &r->output_format);
    get_int(obj, "mp3_bitrate", &r->mp3_bitrate);
}

bool request_parse_json(AceRequest * r, const char * json) {
    request_init(r);
    yyjson_doc * doc = yyjson_read(json, strlen(json), 0);
    if (!doc) {
        fprintf(stderr, "[Request] ERROR: malformed JSON\n");
        return false;
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        fprintf(stderr, "[Request] ERROR: root is not an object\n");
        yyjson_doc_free(doc);
        return false;
    }
    request_parse_obj(root, r);
    yyjson_doc_free(doc);
    return true;
}

bool request_parse(AceRequest * r, const char * path) {
    request_init(r);
    yyjson_doc * doc = yyjson_read_file(path, 0, NULL, NULL);
    if (!doc) {
        fprintf(stderr, "[Request] ERROR: cannot read %s\n", path);
        return false;
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        fprintf(stderr, "[Request] ERROR: root is not an object in %s\n", path);
        yyjson_doc_free(doc);
        return false;
    }
    request_parse_obj(root, r);
    yyjson_doc_free(doc);
    fprintf(stderr, "[Request] Parsed %s\n", path);
    return true;
}

std::string request_to_json(const AceRequest * r, bool sparse) {
    AceRequest d;
    request_init(&d);

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    auto add_str = [&](const char * key, const std::string & value, const std::string & def) {
        if (!sparse || value != def) {
            yyjson_mut_obj_add_strncpy(doc, root, key, value.data(), value.size());
        }
    };
    auto add_real = [&](const char * key, float value, float def) {
        if (!sparse || value != def) {
            yyjson_mut_obj_add_real(doc, root, key, value);
        }
    };
    auto add_int = [&](const char * key, int64_t value, int64_t def) {
        if (!sparse || value != def) {
            yyjson_mut_obj_add_sint(doc, root, key, value);
        }
    };
    auto add_bool = [&](const char * key, bool value, bool def) {
        if (!sparse || value != def) {
            yyjson_mut_obj_add_bool(doc, root, key, value);
        }
    };

    add_str("caption", r->caption, d.caption);
    add_str("lyrics", r->lyrics, d.lyrics);
    add_bool("abc", r->abc, d.abc);
    add_str("plan", r->plan, d.plan);
    add_str("score", r->score, d.score);
    add_real("bpm", r->bpm, d.bpm);
    add_str("keyscale", r->keyscale, d.keyscale);
    add_str("timesignature", r->timesignature, d.timesignature);
    add_real("duration", r->duration, d.duration);
    add_int("lm_seed", r->lm_seed, d.lm_seed);
    add_int("seed", r->seed, d.seed);
    add_str("sampler", r->sampler, d.sampler);
    add_int("steps", r->steps, d.steps);
    add_bool("streaming", r->streaming, d.streaming);
    add_int("redo", r->redo, d.redo);
    add_int("lm_batch_size", r->lm_batch_size, d.lm_batch_size);
    add_int("synth_batch_size", r->synth_batch_size, d.synth_batch_size);
    add_sampling(doc, root, "plan_sampling", r->plan_sampling, d.plan_sampling, sparse);
    add_sampling(doc, root, "abc_sampling", r->abc_sampling, d.abc_sampling, sparse);
    add_sampling(doc, root, "music_sampling", r->music_sampling, d.music_sampling, sparse);
    add_str("music_tokens", r->music_tokens, d.music_tokens);
    add_str("source_tokens", r->source_tokens, d.source_tokens);
    add_real("source_start", r->source_start, d.source_start);
    add_real("source_end", r->source_end, d.source_end);
    add_str("output_format", r->output_format, d.output_format);
    add_int("mp3_bitrate", r->mp3_bitrate, d.mp3_bitrate);

    char *      json = yyjson_mut_write(doc, WRITE_FLAGS, NULL);
    std::string out  = json ? json : "{}";
    free(json);
    yyjson_mut_doc_free(doc);
    return out;
}

void request_resolve_seed(AceRequest * r) {
    std::random_device rd;
    if (r->lm_seed < 0) {
        r->lm_seed = (int64_t) rd();
    }
    if (r->seed < 0) {
        r->seed = (int64_t) rd();
    }
}

AceRequest request_replay(const AceRequest &  base,
                          const std::string & plan,
                          const std::string & score,
                          const std::string & tokens,
                          int                 song,
                          int                 variation) {
    AceRequest r       = base;
    r.plan             = plan;
    r.score            = score;
    r.music_tokens     = tokens;
    r.source_tokens    = "";
    r.source_start     = 0.0f;
    r.source_end       = -1.0f;
    r.lm_seed          = base.lm_seed + song;
    r.seed             = base.seed + variation;
    r.lm_batch_size    = 1;
    r.synth_batch_size = 1;
    return r;
}
