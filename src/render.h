// render.h: the music codes and the text conditions of a song -> latent and audio
//
// A song renders whole, one DiT pass over every frame and one decode, or in
// windows of RENDER_CONTEXT + RENDER_HOP frames. Every window after the first
// starts with the last RENDER_CONTEXT frames already rendered. The
// DiT locks the frames a window shares with the previous one, except the
// last `redo`, which it generates again. Each window decodes by itself: its
// audio is final up to its last RENDER_CONTEXT frames, which stay pending
// and fade linearly into the audio the next window decodes for them.
// Every window of a song draws its noise from the seed of the song.
//
// Rendering has two stages, the latent of a window by the DiT and its audio
// by the decoder, which never need each other: a window waits for its audio
// with the latent it was rendered with. A window renders as soon as its
// codes exist, so a song can render while the language model still writes
// it: a RenderStream holds what is rendered and the audio that is final.
//
// A continuation opens a song with a section of the latent of a source, as
// the release forks a song at a cut: its first window locks every frame it
// shares with the section, the audio of the section is the decode of the
// source, and the decode of the source past the section fades into the first
// window.
#pragma once

#include "audio-decoder.h"
#include "dit-sample.h"
#include "prompt.h"
#include "timer.h"

#include <cstdio>
#include <deque>
#include <vector>

static const int RENDER_CONTEXT = 256;  // frames a window shares with the previous one
static const int RENDER_HOP     = 512;  // new frames of a window

// The numbers of shared frames a window may generate again
static bool render_redo_valid(int redo) {
    return redo == 12 || redo == 16 || redo == 32;
}

struct RenderParams {
    uint64_t   seed;
    int        steps;
    DiTSampler sampler;
    int        redo;  // shared frames a window generates again
};

// A window whose latent is rendered and whose audio is not decoded yet
struct RenderWindow {
    int                start, end;  // frames
    int                stable;      // frames whose audio the window makes final, unless last
    bool               last;        // no window follows: its audio is final to its end
    std::vector<float> latent;      // [end - start, latent] flat
};

// A song as it renders
struct RenderStream {
    int                      frames = 0;                    // frames rendered
    std::vector<float>       latent;                        // [frames, latent] flat
    std::deque<RenderWindow> waiting;                       // windows to decode, in order
    std::vector<float>       audio[AUDIO_DECODER_SIDES];    // the samples that are final
    std::vector<float>       pending[AUDIO_DECODER_SIDES];  // decoded samples the next window fades into
    bool                     locked = false;                // the next window locks every frame it shares
    RenderWindow             source;                        // of a continuation, decoded before its first window
};

// The two text conditions of a song, encoded
struct RenderConditions {
    std::vector<float> prompt, lyric;  // [P, text H], [L, text H] flat
    int                P, L;
};

static bool render_conditions(DiT * dit, const BPETokenizer * tok, const DiTCondition & c, RenderConditions * out) {
    Timer            timer;
    const int        H      = dit->prompt.cfg.hidden_size;
    std::vector<int> prompt = dit_condition_ids(tok, dit_prompt_text(c), DIT_PROMPT_LIMIT);
    std::vector<int> lyric  = dit_condition_ids(tok, dit_lyric_text(c, dit->langid), DIT_LYRIC_LIMIT);
    out->P                  = (int) prompt.size();
    out->L                  = (int) lyric.size();
    out->prompt.resize((size_t) out->P * H);
    out->lyric.resize((size_t) out->L * H);
    if (!dit_encode_prompt(dit, prompt.data(), out->P, out->prompt.data()) ||
        !dit_encode_lyric(dit, lyric.data(), out->L, out->lyric.data())) {
        return false;
    }
    fprintf(stderr, "[Render] Conditions: prompt %d tokens, lyric %d tokens, %.0f ms\n", out->P, out->L, timer.ms());
    return true;
}

// Source API: a song opens with the first `cut` frames of a source latent [T, C] flat, the
// section of the source. The source up to `cut` + RENDER_CONTEXT frames waits to decode
// before the first window.
static void render_source(RenderStream * s, const float * latent, int T, int cut, int C) {
    const int end = cut + RENDER_CONTEXT < T ? cut + RENDER_CONTEXT : T;
    s->frames     = cut;
    s->latent.assign(latent, latent + (size_t) cut * C);
    s->source = { 0, end, cut, false, std::vector<float>(latent, latent + (size_t) end * C) };
    s->locked = true;
}

// Whether the next window of a song can render: `available` of its codes exist, closed
// when no more will come.
static bool render_window_due(const RenderStream & s, int available, bool closed) {
    const int overlap = s.frames < RENDER_CONTEXT ? s.frames : RENDER_CONTEXT;
    return available > s.frames && (closed || available >= s.frames - overlap + RENDER_CONTEXT + RENDER_HOP);
}

// Window API: render the latent of the next window of a song, which has to be due. The
// stream grows by the frames of the window, which waits for its audio. Returns false on
// error.
static bool render_window(DiT *                    dit,
                          const RenderConditions & c,
                          const int32_t *          codes,
                          int                      available,
                          bool                     closed,
                          const RenderParams &     p,
                          RenderStream *           s) {
    Timer        timer;
    const int    C       = (int) dit->target_w->ne[0];
    const int    overlap = s->frames < RENDER_CONTEXT ? s->frames : RENDER_CONTEXT;
    const int    start   = s->frames - overlap;
    const int    target  = start + RENDER_CONTEXT + RENDER_HOP;
    const int    end     = target < available ? target : available;
    const int    redo    = s->locked ? 0 : overlap < p.redo ? overlap : p.redo;
    RenderWindow window  = {
        start, end, end > RENDER_CONTEXT ? end - RENDER_CONTEXT : 0, closed && end == available, {}
    };
    window.latent.resize((size_t) (end - start) * C);
    if (!dit_generate(dit, c.prompt.data(), c.P, c.lyric.data(), c.L, codes + start, end - start,
                      s->latent.data() + (size_t) start * C, overlap, redo, p.seed, p.steps, p.sampler, false,
                      window.latent.data())) {
        return false;
    }
    if (s->locked) {
        s->waiting.push_back(std::move(s->source));
        s->locked = false;
    }
    s->frames = end;
    s->latent.resize((size_t) end * C);
    memcpy(s->latent.data() + (size_t) start * C, window.latent.data(), window.latent.size() * sizeof(float));
    fprintf(stderr, "[Render] Window: frames %d to %d%s, %.0f ms\n", start, end, window.last ? ", last" : "",
            timer.ms());
    s->waiting.push_back(std::move(window));
    return true;
}

// Close API: no code follows the frames a song has rendered. The window that waits last
// becomes the last one, or the pending audio of the last decoded window becomes final.
static void render_close(RenderStream * s) {
    if (!s->waiting.empty()) {
        s->waiting.back().last = true;
        return;
    }
    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
        s->audio[side].insert(s->audio[side].end(), s->pending[side].begin(), s->pending[side].end());
        s->pending[side].clear();
    }
}

// Whole API: n music codes -> the latent of a song rendered in one pass, one window that
// waits for its audio. Returns false on error.
static bool render_whole(DiT *                    dit,
                         const RenderConditions & c,
                         const int32_t *          codes,
                         int                      n,
                         const RenderParams &     p,
                         RenderStream *           s) {
    Timer timer;
    s->latent.resize((size_t) n * (size_t) dit->target_w->ne[0]);
    if (!dit_generate(dit, c.prompt.data(), c.P, c.lyric.data(), c.L, codes, n, NULL, 0, 0, p.seed, p.steps, p.sampler,
                      true, s->latent.data())) {
        return false;
    }
    s->frames = n;
    s->waiting.push_back({ 0, n, n, true, s->latent });
    fprintf(stderr, "[Render] Song: %d frames whole, %.0f ms\n", n, timer.ms());
    return true;
}

// Audio API: decode the first window that waits. The stream grows by the samples the
// window makes final. Returns false on error.
static bool render_audio(AudioDecoder * dec, RenderStream * s) {
    Timer              timer;
    const RenderWindow window    = std::move(s->waiting.front());
    const size_t       spl       = (size_t) dec->samples_per_latent;
    const int          start     = window.start;
    const int          end       = window.end;
    const bool         last      = window.last;
    const size_t       samples   = (size_t) (end - start) * spl;
    const size_t       committed = s->audio[0].size();
    std::vector<float> pcm(AUDIO_DECODER_SIDES * samples);
    s->waiting.pop_front();
    if (audio_decoder_decode(dec, window.latent.data(), end - start, pcm.data()) < 0) {
        return false;
    }

    // the audio of the window from the first sample that is not final yet
    const size_t offset = committed - (size_t) start * spl;
    const size_t stable = (size_t) (last ? end : window.stable) * spl;
    const size_t count  = stable > committed ? stable - committed : 0;
    for (int side = 0; side < AUDIO_DECODER_SIDES; side++) {
        float *              continuation  = pcm.data() + (size_t) side * samples + offset;
        const size_t         available_pcm = samples - offset;
        std::vector<float> & pending       = s->pending[side];
        const size_t         fade          = pending.size() < available_pcm ? pending.size() : available_pcm;
        for (size_t i = 0; i < fade; i++) {
            const float weight = fade > 1 ? (float) ((double) i / (double) (fade - 1)) : 0.0f;
            continuation[i]    = (1.0f - weight) * pending[i] + weight * continuation[i];
        }
        s->audio[side].insert(s->audio[side].end(), continuation, continuation + count);
        pending.assign(continuation + count, continuation + available_pcm);
    }
    fprintf(stderr, "[Render] Audio: frames %d to %d, %.0f ms\n", start, end, timer.ms());
    return true;
}
