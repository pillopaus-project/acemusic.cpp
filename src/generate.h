// generate.h: the three autoregressive stages of the language model
//
// One stage prefills the prefix of B sequences into cache sets 0..B-1 and
// decodes them in lockstep until each stops or spends its budget. A sequence
// draws with its own seed, so its stream only depends on it. The generator
// restarts with the stage, also when a stage resumes.
//
// The plan ends at </think>, the score once its text holds </abc>, the music at
// an end token. A sequence that is done stays in the batch as a passive row,
// so the graph shape holds for the whole loop.
//
// A caller may watch the decode: its hook runs after the draws of every step,
// with the sequences as they stand.
#pragma once
#include "bpe.h"
#include "lm.h"
#include "sampling.h"
#include "timer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char * const LM_STAGE_LABELS[] = { "Plan", "Score", "Music" };  // indexed by LMStage
static const char * const LM_ABC_END        = "</abc>";
static const int          LM_PROGRESS_STEPS = 100;                           // decode steps between two progress lines

struct LMSequence {
    std::vector<int> prefix;   // the prompt of the stage
    std::vector<int> ids;      // the tokens of the stage: those of a resumed stage on entry,
                               // then every token drawn, the stop token included
    int              limit;    // most tokens of the stage, the resumed ones counted
    int64_t          seed;
    int              song;     // names the sequence in the logs
    bool             stopped;  // a stop ended the stage, false when the budget did
};

// What a caller hands to a stage: either function may be null
struct LMWatch {
    bool (*cancelled)(void * data);                                   // true stops the stage
    bool (*step)(void * data, const std::vector<LMSequence> & seqs);  // false stops the stage
    void * data;
};

// Prefill set i with its prefix and the tokens it resumes from, or copy the set of an
// equal start already prefilled below it. The logits are the LM head rows [row0, row0 + rows).
static bool lm_prefill(LM *                                  lm,
                       LMCache *                             cache,
                       const std::vector<std::vector<int>> & starts,
                       const std::vector<LMSequence> &       seqs,
                       int                                   i,
                       float *                               logits,
                       int                                   row0,
                       int                                   rows,
                       const char *                          label) {
    Timer timer;
    for (int j = 0; j < i; j++) {
        if (starts[j] == starts[i]) {
            lm_cache_copy(cache, j, i);
            memcpy(logits + (size_t) i * rows, logits + (size_t) j * rows, (size_t) rows * sizeof(float));
            fprintf(stderr, "[LM] %s song %d: %zu tokens copied from song %d, %.0f ms\n", label, seqs[i].song,
                    starts[i].size(), seqs[j].song, timer.ms());
            return true;
        }
    }
    lm_cache_reset(cache, i);
    if (!lm_eval(lm, cache, starts[i].data(), (int) starts[i].size(), 1, i, row0, rows, logits + (size_t) i * rows)) {
        return false;
    }
    fprintf(stderr, "[LM] %s song %d: %zu tokens prefilled, %.0f ms\n", label, seqs[i].song, starts[i].size(),
            timer.ms());
    return true;
}

// Whether a drawn token ends the stage. text: the decoded tokens of a score so far.
static bool lm_stage_stops(const LMTokens & t, LMStage stage, int id, const std::string & text) {
    if (id == t.eos || id == t.im_end) {
        return true;
    }
    if (stage == LM_STAGE_PLAN) {
        return id == t.think_end;
    }
    return stage == LM_STAGE_ABC && (id == t.think_end || text.find(LM_ABC_END) != std::string::npos);
}

// Whether a sequence still draws: it has budget left and the tokens it resumes from do not
// already end the stage. text: the decoded tokens of a score.
static bool lm_sequence_open(const LMTokens & t, LMStage stage, const LMSequence & q, const std::string & text) {
    return (int) q.ids.size() < q.limit && !(q.ids.size() && lm_stage_stops(t, stage, q.ids.back(), text));
}

// Prefill the starts into sets 0..B-1 of the cache, then decode them in lockstep
static bool lm_decode(LM *                                  lm,
                      LMCache *                             cache,
                      const BPETokenizer *                  tok,
                      const LMTokens &                      t,
                      LMStage                               stage,
                      const LMSampling &                    s,
                      const std::vector<std::vector<int>> & starts,
                      std::vector<LMSequence> *             seqs,
                      const LMWatch &                       watch) {
    const int    B     = (int) seqs->size();
    const char * label = LM_STAGE_LABELS[stage];

    // The LM head only computes the rows the stage samples from
    int row0, rows;
    lm_stage_rows(t, stage, &row0, &rows);
    Timer              timer;
    std::vector<float> logits((size_t) B * rows);
    for (int i = 0; i < B; i++) {
        if (!lm_prefill(lm, cache, starts, *seqs, i, logits.data(), row0, rows, label)) {
            return false;
        }
    }
    fprintf(stderr, "[LM] %s prefill: %.0f ms, top_k=%d, songs=%d\n", label, timer.ms(), s.top_k, B);

    std::vector<bool>                     active(B);
    std::vector<std::string>              text(B);
    std::vector<int>                      tokens(B);
    // the draws of a step run on one thread per sequence, up to the cores: a sequence
    // draws from its own logits, history and seed, so the tokens are the same
    const int                             workers = std::max(1, std::min(B, (int) std::thread::hardware_concurrency()));
    std::vector<std::vector<LMCandidate>> candidates((size_t) workers);
    for (int i = 0; i < B; i++) {
        LMSequence & q = (*seqs)[i];
        tokens[i]      = starts[i].back();
        if (stage == LM_STAGE_ABC) {
            text[i] = bpe_decode(tok, q.ids);
        }
        active[i] = lm_sequence_open(t, stage, q, text[i]);
    }
    int step = 0;
    for (;; step++) {
        if (watch.cancelled && watch.cancelled(watch.data)) {
            fprintf(stderr, "[LM] Cancelled at step %d\n", step);
            return false;
        }
        auto draw = [&](int w) {
            for (int i = w; i < B; i += workers) {
                if (active[i]) {
                    lm_distribution(logits.data() + (size_t) i * rows, t, stage, s, (*seqs)[i].ids, candidates[w]);
                    tokens[i] = lm_draw(candidates[w], (*seqs)[i].seed, step);
                }
            }
        };
        if (workers > 1) {
            std::vector<std::thread> threads;
            for (int w = 1; w < workers; w++) {
                threads.emplace_back(draw, w);
            }
            draw(0);
            for (std::thread & th : threads) {
                th.join();
            }
        } else {
            draw(0);
        }
        bool pending = false;
        for (int i = 0; i < B; i++) {
            LMSequence & q = (*seqs)[i];
            if (!active[i]) {
                continue;
            }
            q.ids.push_back(tokens[i]);
            if (stage == LM_STAGE_ABC) {
                text[i] += bpe_decode(tok, { tokens[i] });
            }
            if (lm_stage_stops(t, stage, tokens[i], text[i])) {
                q.stopped = true;
                active[i] = false;
                fprintf(stderr, "[LM] %s song %d: stop at step %d\n", label, q.song, step);
            } else if ((int) q.ids.size() >= q.limit) {
                active[i] = false;
            }
            pending = pending || active[i];
        }
        if (watch.step && !watch.step(watch.data, *seqs)) {
            return false;
        }
        if (!pending) {
            break;
        }
        if (step % LM_PROGRESS_STEPS == 0) {
            fprintf(stderr, "[LM] %s step %d\n", label, step);
        }
        if (!lm_eval(lm, cache, tokens.data(), 1, B, 0, row0, rows, logits.data())) {
            return false;
        }
    }

    size_t total = 0;
    for (int i = 0; i < B; i++) {
        const LMSequence & q = (*seqs)[i];
        total += q.ids.size();
        fprintf(stderr, "[LM] %s song %d: %zu tokens%s\n", label, q.song, q.ids.size(), q.stopped ? "" : " (budget)");
    }
    fprintf(stderr, "[LM] %s: %zu tokens over %d songs, %d steps, %.1f s (%.1f ms/step)\n", label, total, B, step,
            timer.ms() / 1000.0, step > 0 ? timer.ms() / step : 0.0);
    return true;
}

// Generate API: one stage of every sequence, each within its own budget. Returns false
// on error or when the watch stops the stage.
static bool lm_generate(LM *                      lm,
                        const BPETokenizer *      tok,
                        const LMTokens &          t,
                        LMStage                   stage,
                        const LMSampling &        s,
                        std::vector<LMSequence> * seqs,
                        const LMWatch &           watch = {}) {
    const int B = (int) seqs->size();

    // Every set holds its start and the longest decode of the batch, passive rows included
    std::vector<std::vector<int>> starts(B);
    int                           longest = 0, max_seq = 0;
    for (int i = 0; i < B; i++) {
        const LMSequence & q = (*seqs)[i];
        starts[i]            = q.prefix;
        starts[i].insert(starts[i].end(), q.ids.begin(), q.ids.end());
        longest = q.limit - (int) q.ids.size() > longest ? q.limit - (int) q.ids.size() : longest;
        max_seq = (int) starts[i].size() > max_seq ? (int) starts[i].size() : max_seq;
    }
    // A stage every sequence resumes complete has nothing to draw
    bool open = false;
    for (LMSequence & q : *seqs) {
        q.stopped =
            q.ids.size() && lm_stage_stops(t, stage, q.ids.back(), stage == LM_STAGE_ABC ? bpe_decode(tok, q.ids) : "");
        open = open || lm_sequence_open(t, stage, q, stage == LM_STAGE_ABC ? bpe_decode(tok, q.ids) : "");
    }
    if (!open) {
        return true;
    }
    LMCache cache = {};
    if (!lm_cache_alloc(lm, &cache, B, max_seq + longest)) {
        return false;
    }
    bool ok = lm_decode(lm, &cache, tok, t, stage, s, starts, seqs, watch);
    lm_cache_free(&cache);
    return ok;
}
