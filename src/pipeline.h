#pragma once
// pipeline.h: ACE Music generation pipeline
//
// Turns one request into tracks: the language model writes a plan, a score
// when asked for one and the music codes of every song of the batch, the DiT
// renders each song under its text conditions for every noise variation, and
// the audio decoder turns the latents into 48 kHz stereo.
//
// The modules come from a ModelStore: the language model for the token
// stages, the DiT and the decoder for the synthesis, each held by a handle for
// as long as it runs. Whether they may be resident together is the policy
// of the store. A request that carries its plan and its music codes
// never loads the language model.

#include "audio-resample.h"
#include "audio-tokenizer.h"
#include "debug.h"
#include "model-store.h"
#include "render.h"
#include "request.h"
#include "stages.h"
#include "task-types.h"
#include "timer.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static const float PIPELINE_DURATION_MIN = 0.08f;  // seconds, two music codes
static const float PIPELINE_BPM_MIN      = 0.08f;
static const float PIPELINE_BPM_MAX      = 300.0f;

// VRAM and compatibility knobs. The store policy decides which model stays
// resident.
struct AcePipelineParams {
    int  max_batch   = 1;             // song batch limit, one cache set of the language model per song
    int  vae_chunk   = -1;            // latent frames per tile of the audio decoder, -1: those of the model
    int  vae_overlap = -1;            // latent frames two tiles share, -1: those of the model
    bool no_fa       = false;         // disable flash attention
    bool clamp_fp16  = false;         // clamp what the attention reads in F16 on sub-Ampere CUDA

    const char * dump_dir = nullptr;  // probe dumps of the first track for the cossim harness
};

struct AcePipeline {
    ModelStore *      store = nullptr;      // borrowed, owned by the tool
    std::string       lm_path;              // the language model GGUF and its tokenizer
    std::string       dit_path;             // the DiT GGUF, its tokenizer and the language identification
    std::string       decoder_path;
    std::string       transcriber_path;     // the SheetSage2 GGUF, empty without one
    std::string       encoder_path;         // the VAE encoder GGUF, empty without one
    std::string       tokenizer_path;       // the LM audio tokenizer GGUF, empty without one
    AudioTokenizer *  tokenizer = nullptr;  // loaded on first use beside the language model
    AcePipelineParams params;
    DebugDumper       dumper;
};

struct AceSong {
    int                track;    // its number in the batch, song-major
    std::string        plan;     // the fields of the plan, without the tags around them
    std::string        score;    // ABC without its closing tag, empty without one
    std::vector<int>   codes;    // music codes, one per frame
    std::vector<float> latents;  // [T_lat, 128] time major
    std::vector<float> audio;    // planar stereo, [2, T_audio]
    int                T_audio;  // samples per channel
    int                T_lat;    // frames
};

// Parses the CSV interchange of the music codes
static bool pipeline_parse_tokens(const std::string & csv, int n_codes, std::vector<int> * out) {
    out->clear();
    const char * p = csv.c_str();
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') {
            p++;
        }
        if (!*p) {
            break;
        }
        char * end   = nullptr;
        long   value = strtol(p, &end, 10);
        if (end == p || value < 0 || value >= n_codes) {
            fprintf(stderr, "[Pipeline] FATAL: music code outside [0, %d)\n", n_codes);
            return false;
        }
        out->push_back((int) value);
        p = end;
    }
    return !out->empty();
}

// Writes the CSV interchange of the music codes
static std::string pipeline_format_tokens(const std::vector<int> & tokens) {
    std::string csv;
    for (size_t i = 0; i < tokens.size(); i++) {
        csv += (i ? "," : "") + std::to_string(tokens[i]);
    }
    return csv;
}

// Record the paths and the knobs, load the two tokenizers and check that the
// audio decoder, the VAE encoder and the transcriber with its MERT open. No GPU module loads
// here, the first generate requires them.
static bool pipeline_configure(AcePipeline *             p,
                               const char *              lm_path,
                               const char *              dit_path,
                               const char *              decoder_path,
                               const AcePipelineParams & params) {
    p->lm_path      = lm_path;
    p->dit_path     = dit_path;
    p->decoder_path = decoder_path;
    p->params       = params;
    debug_init(&p->dumper, params.dump_dir);
    if (params.no_fa) {
        fprintf(stderr, "[Pipeline] Flash attention disabled\n");
    }
    if (params.clamp_fp16) {
        fprintf(stderr, "[Pipeline] FP16 clamp enabled\n");
    }
    return store_bpe(p->store, lm_path) && store_bpe(p->store, dit_path) && gf_check(decoder_path) &&
           (p->encoder_path.empty() || gf_check(p->encoder_path.c_str())) &&
           (p->tokenizer_path.empty() || gf_check(p->tokenizer_path.c_str())) &&
           (p->transcriber_path.empty() || ss2_check(p->transcriber_path.c_str()));
}

// Require helpers: one place builds the store key of each module from the
// configured paths and applies the runtime knobs after every require
// (idempotent on cache hits). The towers bake them into their graphs at
// build time, and a module builds its first graph after its require.
static void pipeline_knobs(const AcePipeline * p, Qwen35Tower * t) {
    t->use_flash_attn = t->use_flash_attn && !p->params.no_fa;
    t->clamp_fp16     = p->params.clamp_fp16;
}

static LM * require_lm(AcePipeline * p) {
    LM * m = store_require_lm(p->store, { MODEL_LM, p->lm_path });
    if (m) {
        pipeline_knobs(p, &m->tower);
    }
    return m;
}

static DiT * require_dit(AcePipeline * p) {
    DiT * m = store_require_dit(p->store, { MODEL_DIT, p->dit_path });
    if (m) {
        pipeline_knobs(p, &m->backbone);
        pipeline_knobs(p, &m->prompt);
        pipeline_knobs(p, &m->lyric);
    }
    return m;
}

static AudioDecoder * require_decoder(AcePipeline * p) {
    AudioDecoder * m = store_require_decoder(p->store, { MODEL_DECODER, p->decoder_path });
    if (!m) {
        return nullptr;
    }
    m->chunk   = p->params.vae_chunk < 0 ? m->chunk : p->params.vae_chunk;
    m->overlap = p->params.vae_overlap < 0 ? m->overlap : p->params.vae_overlap;
    if (m->overlap % 2 != 0 || m->overlap >= m->chunk) {
        fprintf(stderr, "[Pipeline] FATAL: tiles of %d frames cannot share %d: an even number below the tile\n",
                m->chunk, m->overlap);
        store_release(p->store, m);
        return nullptr;
    }
    return m;
}

static AudioEncoder * require_encoder(AcePipeline * p) {
    if (p->encoder_path.empty()) {
        fprintf(stderr, "[Pipeline] FATAL: no VAE encoder configured\n");
        return nullptr;
    }
    return store_require_encoder(p->store, { MODEL_ENCODER, p->encoder_path });
}

static SheetSage2 * require_ss2(AcePipeline * p) {
    if (p->transcriber_path.empty()) {
        fprintf(stderr, "[Pipeline] FATAL: no transcriber configured\n");
        return nullptr;
    }
    SheetSage2 * m = store_require_ss2(p->store, { MODEL_SS2, p->transcriber_path });
    if (m) {
        m->use_flash_attn = m->use_flash_attn && !p->params.no_fa;
    }
    return m;
}

// Latents [T_lat, 128] time major to 48 kHz planar stereo [2, T_audio]
static bool pipeline_decode(AcePipeline *        p,
                            const float *        latents,
                            int                  T_lat,
                            std::vector<float> * audio,
                            int *                T_audio) {
    AudioDecoder * dec = require_decoder(p);
    if (!dec) {
        return false;
    }
    ModelHandle handle(p->store, dec);
    audio->resize(AUDIO_DECODER_SIDES * (size_t) T_lat * dec->samples_per_latent);
    *T_audio = audio_decoder_decode(dec, latents, T_lat, audio->data());
    return *T_audio > 0;
}

// A recording to its latents: planar stereo at any rate, each channel
// resampled to 48 kHz, through the VAE encoder; [T_lat, 128] time major
static bool pipeline_encode(AcePipeline *        p,
                            const float *        planar,
                            int                  T,
                            int                  sr,
                            std::vector<float> * latents,
                            int *                T_lat,
                            bool (*cancelled)(void *),
                            void * cancel_data) {
    std::vector<float> audio(planar, planar + (size_t) 2 * T);
    int                T_audio = T;
    if (sr != AUDIO_DECODER_SAMPLE_RATE) {
        float * rs = audio_resample(planar, T, sr, AUDIO_DECODER_SAMPLE_RATE, 2, &T_audio);
        if (!rs) {
            return false;
        }
        audio.assign(rs, rs + (size_t) 2 * T_audio);
        free(rs);
    }
    AudioEncoder * enc = require_encoder(p);
    if (!enc) {
        return false;
    }
    ModelHandle handle(p->store, enc);
    latents->resize((size_t) ((T_audio + enc->samples_per_latent - 1) / enc->samples_per_latent + 1) *
                    enc->latent_channels);
    *T_lat = audio_encoder_encode(enc, audio.data(), T_audio, latents->data(), cancelled, cancel_data);
    if (*T_lat < 1) {
        return false;
    }
    latents->resize((size_t) *T_lat * enc->latent_channels);
    return true;
}

// Latents [T, 128] time major to their music codes, read by the language model with the
// LoRA of the tokenizer. caption and lyrics may be empty. The adapters stay beside the
// language model, except under a store that keeps one model at a time.
static bool pipeline_tokenize(AcePipeline *       p,
                              const float *       latents,
                              int                 T,
                              const std::string & caption,
                              const std::string & lyrics,
                              std::vector<int> *  codes) {
    if (p->tokenizer_path.empty()) {
        fprintf(stderr, "[Pipeline] FATAL: no audio tokenizer configured\n");
        return false;
    }
    LM * lm = require_lm(p);
    if (!lm) {
        return false;
    }
    ModelHandle handle(p->store, lm);
    if (!p->tokenizer) {
        p->tokenizer = new AudioTokenizer();
        if (!atok_load(p->tokenizer, p->tokenizer_path.c_str())) {
            delete p->tokenizer;
            p->tokenizer = nullptr;
            return false;
        }
    }
    const bool ok = atok_tokenize(p->tokenizer, lm, store_bpe(p->store, p->lm_path.c_str()), latents, T,
                                  text_strip(caption), text_strip(lyrics), codes);
    if (store_policy(p->store) == EVICT_STRICT) {
        atok_free(p->tokenizer);
        delete p->tokenizer;
        p->tokenizer = nullptr;
    }
    return ok;
}

// A recording to the ABC score of its lead sheet, or of its melody alone
static bool pipeline_transcribe(AcePipeline * p,
                                const float * audio,
                                int           n_samples,
                                bool          melody_only,
                                std::string * abc,
                                std::string * error) {
    SheetSage2 * m = require_ss2(p);
    if (!m) {
        *error = "transcriber unavailable";
        return false;
    }
    ModelHandle handle(p->store, m);
    return ss2_transcribe(m, audio, n_samples, melody_only, abc, error, &p->dumper);
}

// The request checked against what the pipeline renders. False names the field at fault.
static bool pipeline_validate(const AcePipeline * p, const AceRequest & r, DiTSampler * sampler, int * steps) {
    if (r.sampler == SAMPLER_AB3) {
        *sampler = DIT_SAMPLER_AB3;
    } else if (r.sampler == SAMPLER_EULER) {
        *sampler = DIT_SAMPLER_EULER;
    } else {
        fprintf(stderr, "[Pipeline] FATAL: unknown sampler %s\n", r.sampler.c_str());
        return false;
    }
    *steps = r.steps < 0 ? dit_default_steps(*sampler) : r.steps;
    if (*steps < 1 || *steps > DIT_MAX_STEPS) {
        fprintf(stderr, "[Pipeline] FATAL: steps must be 1 to %d\n", DIT_MAX_STEPS);
        return false;
    }
    if (!render_redo_valid(r.redo)) {
        fprintf(stderr, "[Pipeline] FATAL: redo must be 12, 16 or 32 frames, got %d\n", r.redo);
        return false;
    }
    if (r.lm_batch_size < 1 || r.lm_batch_size > p->params.max_batch || r.synth_batch_size < 1) {
        fprintf(stderr, "[Pipeline] FATAL: batch of %d songs and %d variations outside the limit of %d songs\n",
                r.lm_batch_size, r.synth_batch_size, p->params.max_batch);
        return false;
    }
    if ((r.duration >= 0 && r.duration < PIPELINE_DURATION_MIN) ||
        (r.bpm >= 0 && (r.bpm < PIPELINE_BPM_MIN || r.bpm > PIPELINE_BPM_MAX))) {
        fprintf(stderr, "[Pipeline] FATAL: duration must be at least %.2f s and bpm %.2f to %.0f\n",
                PIPELINE_DURATION_MIN, PIPELINE_BPM_MIN, PIPELINE_BPM_MAX);
        return false;
    }
    if (!r.source_tokens.empty() && (!r.music_tokens.empty() || !r.streaming)) {
        fprintf(stderr,
                "[Pipeline] FATAL: a continuation (source_tokens) renders in windows (streaming) and has no "
                "music_tokens\n");
        return false;
    }
    return lm_sampling_valid(r.plan_sampling, "plan") && lm_sampling_valid(r.abc_sampling, "abc") &&
           lm_sampling_valid(r.music_sampling, "music");
}

// What the request asks of the language model. The texts are stripped, a length above
// the longest song counts as the longest, the plan gets back the tags the model writes
// around it, and a given score is cut to its complete bars and gives the plan its key, its
// metre and its tempo where the request does not. False on a caption and lyrics too long
// together or a score without a complete bar.
static bool pipeline_job(const AceRequest & r, LMJob * job) {
    *job                          = {};
    job->caption                  = text_strip(r.caption);
    job->lyrics                   = text_strip(r.lyrics);
    job->abc                      = r.abc;
    job->music                    = true;
    job->plan                     = r.plan.empty() ? "" : lm_plan_wrap(r.plan);
    job->bpm                      = r.bpm < 0 ? "" : text_float(r.bpm);
    job->keyscale                 = text_strip(r.keyscale);
    job->timesignature            = text_strip(r.timesignature);
    job->duration                 = r.duration < 0 ? 0 : atof(text_float(r.duration).c_str());
    job->duration                 = job->duration > LM_DURATION_MAX ? LM_DURATION_MAX : job->duration;
    job->max_duration             = LM_DURATION_MAX;
    job->seed                     = r.lm_seed;
    job->sampling[LM_STAGE_PLAN]  = r.plan_sampling;
    job->sampling[LM_STAGE_ABC]   = r.abc_sampling;
    job->sampling[LM_STAGE_MUSIC] = r.music_sampling;
    if (text_head(job->caption + job->lyrics, LM_USER_PROMPT_MAX) != job->caption + job->lyrics) {
        fprintf(stderr, "[Pipeline] FATAL: caption and lyrics together must fit %d characters\n", LM_USER_PROMPT_MAX);
        return false;
    }
    std::string score = text_strip(r.score);
    if (!score.empty()) {
        job->score = lm_score_complete_prefix(score + "\n");
        if (job->score.empty()) {
            fprintf(stderr, "[Pipeline] FATAL: the score needs a K: header and at least one complete bar\n");
            return false;
        }
        std::string bpm, keyscale, timesignature;
        lm_score_metas(job->score, &bpm, &keyscale, &timesignature);
        job->abc           = true;
        job->bpm           = job->bpm.empty() ? bpm : job->bpm;
        job->keyscale      = job->keyscale.empty() ? keyscale : job->keyscale;
        job->timesignature = job->timesignature.empty() ? timesignature : job->timesignature;
    }
    return true;
}

// The source of a continuation: the latent its codes were rendered to, [frames, latent] flat
struct AceSource {
    const float * latent;
    int           frames;
};

// The section [start, end) of the source a continuation opens with, in frames: the
// seconds of the request rounded down to even frames, within the codes and the latent of
// the source. Leaves the codes of the section. False when the source cannot serve.
static bool pipeline_section(const AceRequest & r,
                             const AceSource *  source,
                             std::vector<int> * codes,
                             int *              start,
                             int *              end) {
    if (!pipeline_parse_tokens(r.source_tokens, LM_MUSIC_CODES, codes)) {
        return false;
    }
    if (!source || source->frames < 1) {
        fprintf(stderr, "[Pipeline] FATAL: a continuation needs the latent of its source\n");
        return false;
    }
    const int n = (int) codes->size() < source->frames ? (int) codes->size() : source->frames;
    int       a = r.source_start > 0 ? (int) floor(r.source_start * LM_CODE_RATE) : 0;
    int       b = r.source_end < 0 ? n : (int) floor(r.source_end * LM_CODE_RATE);
    a           = (a < n ? a : n) / 2 * 2;
    b           = b < n ? b : n;
    b           = a + (b > a ? b - a : 0) / 2 * 2;
    if (b <= a) {
        fprintf(stderr, "[Pipeline] FATAL: empty source section %.2f s .. %.2f s of a source of %.2f s\n",
                (double) r.source_start, (double) r.source_end, (double) n / LM_CODE_RATE);
        return false;
    }
    *codes = std::vector<int>(codes->begin() + a, codes->begin() + b);
    *start = a;
    *end   = b;
    fprintf(stderr, "[Pipeline] Continuation: frames %d to %d of the source (%.2f s to %.2f s) open the song\n", a, b,
            (double) a / LM_CODE_RATE, (double) b / LM_CODE_RATE);
    return true;
}

// What a caller receives while the tracks render. A track is numbered song-major over
// the whole batch, also when a song before it fails.
struct AceSink {
    // a track starts to render: the length its plan announces, in seconds
    void (*begin)(void * data, int track, double seconds);
    // samples of a track that became final, in the order of the song
    void (*audio)(void * data, int track, const float * left, const float * right, size_t n);
    void * data;
};

// The tracks of a request as they render
struct PipelineRender {
    DiT *                         dit;
    AudioDecoder *                dec;         // NULL while the audio waits for the DiT to leave
    const BPETokenizer *          tok;
    RenderParams                  params;      // the seed is that of the first variation
    bool                          whole;       // one pass over the whole song
    int                           variations;  // tracks per song
    std::vector<bool>             encoded;     // per song
    std::vector<RenderConditions> conditions;  // per song
    std::vector<RenderStream>     streams;     // per track
    const AceSink *               sink;
    bool (*cancelled)(void *);
    void * cancel_data;
};

static bool pipeline_cancelled(void * data) {
    const PipelineRender * x = (const PipelineRender *) data;
    return x->cancelled && x->cancelled(x->cancel_data);
}

// Hand the audio of a track that became final since `done` samples to the sink
static void pipeline_sink(PipelineRender * x, int track, size_t done) {
    const RenderStream & s = x->streams[(size_t) track];
    if (x->sink && s.audio[0].size() > done) {
        x->sink->audio(x->sink->data, track, s.audio[0].data() + done, s.audio[1].data() + done,
                       s.audio[0].size() - done);
    }
}

// Decode the windows of a track that wait for their audio
static bool pipeline_decode(PipelineRender * x, int track) {
    RenderStream & s = x->streams[(size_t) track];
    while (!s.waiting.empty()) {
        const size_t done = s.audio[0].size();
        if (!render_audio(x->dec, &s)) {
            return false;
        }
        pipeline_sink(x, track, done);
    }
    return true;
}

// Render what the codes of a song allow on each of its tracks: every window that is due,
// or the whole song once its codes are all there, each with its audio when the decoder is
// there. closed: no code will follow.
static bool pipeline_render(void * data, int index, const LMSong & song, bool closed) {
    PipelineRender * x = (PipelineRender *) data;
    const int        n = (int) song.codes.size();
    for (int j = 0; j < x->variations; j++) {
        const int      track  = index * x->variations + j;
        RenderStream & s      = x->streams[(size_t) track];
        RenderParams   params = x->params;
        params.seed += (uint64_t) j;
        while (x->whole ? closed && n > 0 && s.frames == 0 : render_window_due(s, n, closed)) {
            RenderConditions & c = x->conditions[(size_t) index];
            if (!x->encoded[(size_t) index]) {
                if (!render_conditions(x->dit, x->tok, song.condition, &c)) {
                    return false;
                }
                x->encoded[(size_t) index] = true;
                for (int k = 0; x->sink && k < x->variations; k++) {
                    x->sink->begin(x->sink->data, index * x->variations + k, song.condition.duration);
                }
            }
            if (!(x->whole ? render_whole(x->dit, c, song.codes.data(), n, params, &s) :
                             render_window(x->dit, c, song.codes.data(), n, closed, params, &s)) ||
                (x->dec && !pipeline_decode(x, track))) {
                return false;
            }
        }
        if (closed && !x->whole) {
            const size_t done = s.audio[0].size();
            render_close(&s);
            pipeline_sink(x, track, done);
        }
    }
    return true;
}

// The render of a request that streams, on a thread of its own beside the language
// model: the music stage posts the state of a song after each step, the thread renders
// what the latest state of each song allows. The two run on their own backend lanes.
struct PipelineLive {
    PipelineRender *        render;
    std::mutex              mtx;
    std::condition_variable cv;
    std::vector<LMSong>     latest;  // per song, the last state posted
    std::vector<bool>       fresh;   // per song, latest holds a state not rendered yet
    std::vector<bool>       closed;  // per song, latest holds its last code
    bool                    done = false;
    std::atomic<bool>       failed{ false };
};

static bool pipeline_live_cancelled(void * data) {
    return pipeline_cancelled(((PipelineLive *) data)->render);
}

// Music stage callback: hand the state of a song to the render thread
static bool pipeline_live_post(void * data, int index, const LMSong & song, bool closed) {
    PipelineLive * l = (PipelineLive *) data;
    if (l->failed.load()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(l->mtx);
    l->latest[(size_t) index] = song;
    l->fresh[(size_t) index]  = true;
    l->closed[(size_t) index] = closed;
    l->cv.notify_one();
    return true;
}

// Render thread: the latest state of each song until no state will come or the
// request is cancelled
static void pipeline_live_run(PipelineLive * l) {
    std::unique_lock<std::mutex> lock(l->mtx);
    for (;;) {
        if (pipeline_cancelled(l->render)) {
            return;
        }
        size_t index = 0;
        while (index < l->fresh.size() && !l->fresh[index]) {
            index++;
        }
        if (index == l->fresh.size()) {
            if (l->done) {
                return;
            }
            l->cv.wait(lock);
            continue;
        }
        LMSong     song   = l->latest[index];
        const bool closed = l->closed[index];
        l->fresh[index]   = false;
        lock.unlock();
        const bool ok = pipeline_render(l->render, (int) index, song, closed);
        lock.lock();
        if (!ok) {
            l->failed.store(true);
            return;
        }
    }
}

// The songs of a request: the plan and the codes it carries, or the stages of the
// language model, which leaves the store on return
static bool pipeline_songs(AcePipeline *         p,
                           const AceRequest &    r,
                           const LMJob &         job,
                           const LMStagesWatch & watch,
                           std::vector<LMSong> * songs) {
    if (!r.music_tokens.empty()) {
        // the codes are given, no music stage: the conditions read from the plan, or without
        // one from the request, the length that of the codes. The values the request gives
        // stand in the plan as in a generation: a plan that departs from one is cut there and
        // the language model writes on from the given value, its length that of the codes.
        LMSong           song;
        std::vector<int> codes;
        if (!pipeline_parse_tokens(r.music_tokens, LM_MUSIC_CODES, &codes)) {
            return false;
        }
        LMPlan given;
        given.bpm           = job.bpm;
        given.keyscale      = job.keyscale;
        given.timesignature = job.timesignature;
        std::string forced;
        if (!job.plan.empty() && lm_plan_force(job.plan, given, &forced)) {
            LM * lm = require_lm(p);
            if (!lm) {
                return false;
            }
            ModelHandle          handle(p->store, lm);
            const BPETokenizer * tok = store_bpe(p->store, p->lm_path.c_str());
            LMTokens             tokens;
            LMJob                plan_job = job;
            plan_job.abc                  = false;
            plan_job.music                = false;
            plan_job.duration             = (double) codes.size() / LM_CODE_RATE;
            plan_job.max_duration         = std::max(job.max_duration, plan_job.duration);
            std::vector<LMSong> written;
            if (!lm_tokens_load(tok, &tokens) || !lm_run_stages(lm, tok, tokens, plan_job, 1, &written, watch) ||
                !written[0].error.empty()) {
                return false;
            }
            song = written[0];
        } else if (!job.plan.empty() &&
                   (!lm_close_plan(job, LMPlan(), job.plan, false, &song, &forced) || !song.error.empty())) {
            fprintf(stderr, "[Pipeline] FATAL: the plan of the request cannot be read\n");
            return false;
        }
        song.codes = codes;
        if (job.plan.empty()) {
            song.condition = { job.caption,
                               job.lyrics,
                               job.bpm,
                               job.timesignature,
                               job.keyscale,
                               "",
                               (double) song.codes.size() / LM_CODE_RATE };
        }
        song.score = job.score;
        songs->assign((size_t) r.lm_batch_size, song);
        return true;
    }
    LM * lm = require_lm(p);
    if (!lm) {
        return false;
    }
    ModelHandle          handle(p->store, lm);
    const BPETokenizer * tok = store_bpe(p->store, p->lm_path.c_str());
    LMTokens             tokens;
    return lm_tokens_load(tok, &tokens) && lm_run_stages(lm, tok, tokens, job, r.lm_batch_size, songs, watch);
}

// Generate API: one request to its tracks, song-major. Returns false on error
// or cancellation; a song that fails alone is dropped with a log line. A
// continuation reads the latent of its source, a song with no code past the
// section of the source fails.
//
// Under a store that keeps every model resident, a request that streams
// renders each window on a thread of its own while the language model writes
// the codes after it.
// Otherwise the songs render after their last code, and under a store that
// keeps one model at a time every latent renders before the first audio.
// The audio is the same either way.
static bool pipeline_generate(AcePipeline *          p,
                              const AceRequest &     r,
                              std::vector<AceSong> * out,
                              const AceSink *        sink   = nullptr,
                              bool (*cancelled)(void *)     = nullptr,
                              void *            cancel_data = nullptr,
                              const AceSource * source      = nullptr) {
    Timer      timer;
    DiTSampler sampler;
    int        steps;
    if (!pipeline_validate(p, r, &sampler, &steps)) {
        return false;
    }
    LMJob job;
    if (!pipeline_job(r, &job)) {
        return false;
    }
    const bool continued = !r.source_tokens.empty();
    int        first = 0, cut = 0;  // the section of the source, cut frames long in the song
    if (continued) {
        if (!pipeline_section(r, source, &job.codes, &first, &cut)) {
            return false;
        }
        cut -= first;
    }
    const bool     resident = store_policy(p->store) == EVICT_NEVER;
    const bool     live     = r.streaming && r.music_tokens.empty() && resident;
    PipelineRender render   = {};
    render.params           = { (uint64_t) r.seed, steps, sampler, r.redo };
    render.whole            = !r.streaming;
    render.variations       = r.synth_batch_size;
    render.encoded.assign((size_t) r.lm_batch_size, false);
    render.conditions.resize((size_t) r.lm_batch_size);
    render.streams.resize((size_t) r.lm_batch_size * (size_t) r.synth_batch_size);
    render.sink        = sink;
    render.cancelled   = cancelled;
    render.cancel_data = cancel_data;

    std::vector<LMSong> songs;
    if (!live && !pipeline_songs(p, r, job, { pipeline_cancelled, nullptr, &render }, &songs)) {
        return false;
    }
    DiT *          dit = require_dit(p);
    AudioDecoder * dec = dit && resident ? require_decoder(p) : nullptr;
    ModelHandle    dit_handle(p->store, dit), dec_handle(p->store, dec);
    if (!dit || (resident && !dec)) {
        return false;
    }
    render.dit = dit;
    render.dec = dec;
    render.tok = store_bpe(p->store, p->dit_path.c_str());
    for (RenderStream & s : render.streams) {
        if (continued) {
            const int C = (int) dit->target_w->ne[0];
            render_source(&s, source->latent + (size_t) first * C, source->frames - first, cut, C);
        }
    }
    if (live) {
        PipelineLive l;
        l.render = &render;
        l.latest.resize((size_t) r.lm_batch_size);
        l.fresh.assign((size_t) r.lm_batch_size, false);
        l.closed.assign((size_t) r.lm_batch_size, false);
        std::thread thread(pipeline_live_run, &l);
        const bool  ok = pipeline_songs(p, r, job, { pipeline_live_cancelled, pipeline_live_post, &l }, &songs);
        {
            std::lock_guard<std::mutex> lock(l.mtx);
            l.done = true;
            l.cv.notify_one();
        }
        thread.join();
        if (!ok || l.failed.load()) {
            return false;
        }
    }
    for (size_t i = 0; i < songs.size(); i++) {
        if (songs[i].error.empty() && continued && (int) songs[i].codes.size() <= cut) {
            songs[i].error = "The language model wrote no music code after the section of the source";
        }
        if (!songs[i].error.empty()) {
            fprintf(stderr, "[Pipeline] Song %zu dropped: %s\n", i, songs[i].error.c_str());
            continue;
        }
        if (cancelled && cancelled(cancel_data)) {
            fprintf(stderr, "[Pipeline] Cancelled at song %zu\n", i);
            return false;
        }
        if (!pipeline_render(&render, (int) i, songs[i], true)) {
            return false;
        }
    }
    if (!resident) {
        // the DiT leaves the store before the decoder enters it
        dit_handle.reset();
        dec = require_decoder(p);
        dec_handle.reset(dec);
        render.dec = dec;
        if (!dec) {
            return false;
        }
        for (size_t track = 0; track < render.streams.size(); track++) {
            if (cancelled && cancelled(cancel_data)) {
                fprintf(stderr, "[Pipeline] Cancelled at track %zu\n", track);
                return false;
            }
            if (!pipeline_decode(&render, (int) track)) {
                return false;
            }
        }
    }

    out->clear();
    for (size_t i = 0; i < songs.size(); i++) {
        const LMSong & song = songs[i];
        if (!song.error.empty()) {
            continue;
        }
        for (int j = 0; j < r.synth_batch_size; j++) {
            RenderStream & s = render.streams[i * (size_t) r.synth_batch_size + (size_t) j];
            AceSong        track;
            track.track   = (int) i * r.synth_batch_size + j;
            track.plan    = lm_plan_body(song.plan);
            track.score   = song.score;
            track.codes   = song.codes;
            track.T_lat   = (int) song.codes.size();
            track.T_audio = (int) s.audio[0].size();
            track.latents = std::move(s.latent);
            track.audio   = std::move(s.audio[0]);
            track.audio.insert(track.audio.end(), s.audio[1].begin(), s.audio[1].end());
            if (out->empty() && p->dumper.enabled) {
                const RenderConditions & conditions = render.conditions[i];
                debug_dump_1d(&p->dumper, "music_codes", debug_ids(track.codes).data(), track.T_lat);
                debug_dump_2d(&p->dumper, "dit_prompt", conditions.prompt.data(), conditions.P,
                              (int) conditions.prompt.size() / conditions.P);
                debug_dump_2d(&p->dumper, "dit_lyric", conditions.lyric.data(), conditions.L,
                              (int) conditions.lyric.size() / conditions.L);
                debug_dump_2d(&p->dumper, "dit_latent", track.latents.data(), track.T_lat, dec->latent_channels);
                // Interleaved [T_audio, 2] like the torch reference dump
                std::vector<float> interleaved((size_t) track.T_audio * AUDIO_DECODER_SIDES);
                for (int n = 0; n < track.T_audio; n++) {
                    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
                        interleaved[(size_t) n * AUDIO_DECODER_SIDES + side] =
                            track.audio[(size_t) side * track.T_audio + n];
                    }
                }
                debug_dump_2d(&p->dumper, "decoder_audio", interleaved.data(), track.T_audio, AUDIO_DECODER_SIDES);
            }
            out->push_back(std::move(track));
        }
    }
    if (out->empty()) {
        fprintf(stderr, "[Pipeline] FATAL: no song went through its stages\n");
        return false;
    }
    fprintf(stderr, "[Pipeline] Generated: %zu tracks, %.1f s\n", out->size(), timer.ms() / 1000.0);
    return true;
}
