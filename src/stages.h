// stages.h: the language model stages of a request, from its text to the music codes
//
// Every song of a request writes a plan, then a score when the request asks
// for one, then its music codes. The songs at the same stage decode together.
// The values a request gives (tempo, key, metre, length) are written into the
// plan as the model writes it: a plan that departs from one restarts from that
// field written as given. A plan that cannot be read is drawn again with
// another seed.
//
// A caller may follow the music stage: its hook receives every song after
// each step, with the codes written so far.
#pragma once

#include "generate.h"
#include "prompt.h"

#include <cstdio>
#include <string>
#include <vector>

static const int     LM_PLAN_LIMIT        = 1024;     // tokens of a plan
static const int     LM_ABC_LIMIT         = 8192;     // tokens of a score
static const int     LM_PLAN_ATTEMPTS     = 5;        // draws of a plan before the song fails
static const int64_t LM_PLAN_SEED_STRIDE  = 1000003;  // between the seeds of two draws of a plan
static const int64_t LM_MUSIC_SEED_OFFSET = 1;        // from the seed of a song to that of its codes

struct LMJob {
    std::string      caption, lyrics;
    bool             abc;    // write a score
    bool             music;  // write the music codes
    // A plan that stands where the model would write its own, <think> to </think>, empty: none
    std::string      plan;
    // A score that stands where the model would write its own, empty: none
    std::string      score;
    // Plan values the model has to write, empty: its own
    std::string      bpm, keyscale, timesignature;
    double           duration;      // seconds, 0: the length the plan chooses
    double           max_duration;  // seconds, the longest song
    int64_t          seed;          // song i draws from seed + i
    LMSampling       sampling[3];   // indexed by LMStage
    // Music codes every song opens with, the music stage writing on from them
    std::vector<int> codes;
};

struct LMSong {
    std::string      error;  // empty: the song went through its stages
    std::string      plan;   // <think> to </think>
    LMPlan           fields;
    DiTCondition     condition;
    std::string      score;  // without its closing tag, empty: none
    std::vector<int> codes;
};

// Where a song stands between two stages
struct LMSongState {
    int              stage;  // LMStage, or LM_STAGE_DONE
    std::vector<int> prefix, ids;
    int              attempt;
    size_t           seen;  // tokens of the music stage already read for their codes
};

// What a caller hands to the stages: either function may be null
struct LMStagesWatch {
    bool (*cancelled)(void * data);  // true stops the stages
    // the song `index` after a step of its music stage, closed when no code will follow:
    // false stops the stages
    bool (*music)(void * data, int index, const LMSong & song, bool closed);
    void * data;
};

// The music stage as the generator sees it
struct LMMusicStep {
    const LMTokens *           tokens;
    std::vector<LMSongState> * states;
    std::vector<LMSong> *      songs;
    const LMStagesWatch *      watch;
};

// Append the music codes among the tokens of a sequence that were not read yet
static void lm_take_codes(const LMTokens & t, const std::vector<int> & ids, size_t * seen, std::vector<int> * codes) {
    for (; *seen < ids.size(); (*seen)++) {
        const int id = ids[*seen];
        if (id >= t.first_code && id < t.first_code + t.n_codes) {
            codes->push_back(id - t.first_code);
        }
    }
}

static bool lm_music_cancelled(void * data) {
    const LMStagesWatch * watch = ((LMMusicStep *) data)->watch;
    return watch->cancelled && watch->cancelled(watch->data);
}

static bool lm_music_step(void * data, const std::vector<LMSequence> & seqs) {
    LMMusicStep * m = (LMMusicStep *) data;
    for (const LMSequence & q : seqs) {
        LMSong & song = (*m->songs)[q.song];
        lm_take_codes(*m->tokens, q.ids, &(*m->states)[q.song].seen, &song.codes);
        if (!m->watch->music(m->watch->data, q.song, song, q.stopped || (int) q.ids.size() >= q.limit)) {
            return false;
        }
    }
    return true;
}

static const int LM_STAGE_DONE = LM_STAGE_MUSIC + 1;

// Close the plan stage of a song: false when the plan has to be drawn again. floor: the
// length is one the model chose, which has a floor; a given length or a given plan stands
// as written.
static bool lm_close_plan(const LMJob &       job,
                          const LMPlan &      given,
                          const std::string & text,
                          bool                floor,
                          LMSong *            song,
                          std::string *       forced) {
    double written;
    forced->clear();
    if (!lm_plan_extract(text, &song->plan)) {
        return false;
    }
    if (lm_plan_force(song->plan, given, forced)) {
        return true;
    }
    if (!lm_plan_parse(song->plan, &song->fields) || !lm_plan_duration(song->fields, &written)) {
        return false;
    }
    double duration = written;
    if (floor) {
        duration = duration > LM_DURATION_MAX ? LM_DURATION_MAX : duration;
        duration = duration < LM_DURATION_AUTO_MIN ? LM_DURATION_AUTO_MIN : duration;
    }
    duration = duration > job.max_duration ? job.max_duration : duration;
    if (duration != written &&
        (!lm_plan_set_duration(song->plan, duration, &song->plan) || !lm_plan_parse(song->plan, &song->fields))) {
        song->error = "The duration of the plan cannot be rewritten";
        return true;
    }
    DiTCondition & c = song->condition;
    c.caption        = song->fields.caption.empty() ? job.caption : song->fields.caption;
    c.lyrics         = job.lyrics;
    c.bpm            = song->fields.bpm;
    c.timesignature  = song->fields.timesignature;
    c.keyscale       = song->fields.keyscale;
    c.duration       = duration;
    c.language       = song->fields.language;
    return true;
}

// Stages API: run the stages of every song. Returns false on error or when the watch
// stops them; a song that fails alone carries its error.
static bool lm_run_stages(LM *                  lm,
                          const BPETokenizer *  tok,
                          const LMTokens &      t,
                          const LMJob &         job,
                          int                   n_songs,
                          std::vector<LMSong> * songs,
                          const LMStagesWatch & watch = {}) {
    std::string user;
    double      longest = job.duration > 0 ? job.duration : job.max_duration;
    if (!lm_user_prompt(job.caption, job.lyrics, &user)) {
        fprintf(stderr, "[LM] FATAL: the caption is empty\n");
        return false;
    }
    if (!(job.max_duration > 0 && job.max_duration <= LM_DURATION_MAX) || !(longest <= LM_DURATION_MAX) ||
        lm_music_budget(longest) < 2) {
        fprintf(stderr, "[LM] FATAL: a song lasts at most %.0f s and holds at least two music codes\n",
                LM_DURATION_MAX);
        return false;
    }
    LMPlan given;
    given.bpm           = job.bpm;
    given.keyscale      = job.keyscale;
    given.timesignature = job.timesignature;
    if (job.duration > 0) {
        given.duration = text_number(job.duration < job.max_duration ? job.duration : job.max_duration);
    }
    const int limits[] = { LM_PLAN_LIMIT, LM_ABC_LIMIT, lm_music_budget(longest) };

    songs->assign((size_t) n_songs, LMSong());
    std::vector<LMSongState> states((size_t) n_songs);
    // the tempo opens the plan: a given one is written before the model starts
    std::vector<int>         opening;
    if (!given.bpm.empty()) {
        opening = bpe_encode_special(tok, std::string(LM_THINK_START) + "\nbpm: " + given.bpm + "\n");
    }
    for (LMSongState & state : states) {
        state.stage   = LM_STAGE_PLAN;
        state.attempt = 0;
        state.seen    = 0;
        state.prefix  = lm_chat_ids(tok, t, user, job.abc, "");
        state.ids     = job.plan.empty() ? opening : bpe_encode_special(tok, job.plan);
    }

    for (;;) {
        // The earliest stage a song still waits at
        int stage = LM_STAGE_DONE;
        for (const LMSongState & state : states) {
            stage = state.stage < stage ? state.stage : stage;
        }
        if (stage == LM_STAGE_DONE) {
            return true;
        }
        std::vector<LMSequence> seqs;
        for (int i = 0; i < n_songs; i++) {
            const LMSongState & state = states[i];
            if (state.stage != stage) {
                continue;
            }
            // the context holds the prefix and what the stage generates
            int     room  = LM_CONTEXT - (int) state.prefix.size();
            int     limit = limits[stage] < room ? limits[stage] : room;
            int64_t seed  = job.seed + i;
            seed += stage == LM_STAGE_PLAN ? state.attempt * LM_PLAN_SEED_STRIDE : 0;
            seed += stage == LM_STAGE_MUSIC ? LM_MUSIC_SEED_OFFSET : 0;
            seqs.push_back({ state.prefix, state.ids, limit, seed, i, false });
        }
        LMMusicStep step    = { &t, &states, songs, &watch };
        LMWatch     stepped = { lm_music_cancelled, stage == LM_STAGE_MUSIC && watch.music ? lm_music_step : nullptr,
                                &step };
        if (!lm_generate(lm, tok, t, (LMStage) stage, job.sampling[stage], &seqs, stepped)) {
            return false;
        }

        for (const LMSequence & q : seqs) {
            LMSongState & state = states[q.song];
            LMSong &      song  = (*songs)[q.song];
            std::string   text  = bpe_decode(tok, q.ids);
            std::string   written;  // what the assistant turn holds when the next stage starts
            bool          abc = job.abc;
            if (stage == LM_STAGE_PLAN) {
                std::string forced;
                if (!lm_close_plan(job, given, text, given.duration.empty() && job.plan.empty(), &song, &forced)) {
                    state.ids = opening;
                    if (++state.attempt >= LM_PLAN_ATTEMPTS) {
                        song.error = "The language model wrote no plan that can be read";
                    } else {
                        fprintf(stderr, "[LM] Plan song %d: unreadable, attempt %d\n", q.song, state.attempt + 1);
                        continue;
                    }
                } else if (!forced.empty()) {
                    state.ids = bpe_encode_special(tok, forced);
                    continue;
                }
                written = song.plan;
                if (!job.score.empty()) {
                    // the given score stands in the layout of a score the model wrote
                    song.score = job.score + "\n";
                    written += LM_ABC_START + job.score + "\n" + LM_ABC_END + LM_MUSIC_START;
                    state.stage = LM_STAGE_MUSIC;
                } else {
                    written += job.abc ? LM_ABC_START : LM_MUSIC_START;
                    state.stage = job.abc ? LM_STAGE_ABC : LM_STAGE_MUSIC;
                }
            } else if (stage == LM_STAGE_ABC) {
                size_t      end    = text.find(LM_ABC_END);
                bool        closed = end != std::string::npos;
                std::string score  = closed ? text.substr(0, end) : lm_score_complete_prefix(text);
                // without its closing tag, a score keeps its complete bars, and a song
                // without one goes on as a song that asked for no score
                abc                = closed || !score.empty();
                if (!closed) {
                    fprintf(stderr, "[LM] Score song %d: not closed, %s\n", q.song,
                            abc ? "complete bars kept" : "no complete bar");
                    score += abc ? "\n" : "";
                }
                if (!abc && !job.music) {
                    song.error = "The score has no playable bar";
                }
                song.score  = score;
                state.stage = LM_STAGE_MUSIC;
                written     = song.plan + (abc ? LM_ABC_START + score + LM_ABC_END : "") + LM_MUSIC_START;
            } else {
                lm_take_codes(t, q.ids, &state.seen, &song.codes);
                if (song.codes.empty()) {
                    song.error = "The language model wrote no music code";
                }
                state.stage = LM_STAGE_DONE;
            }
            if (!song.error.empty()) {
                fprintf(stderr, "[LM] song %d: %s\n", q.song, song.error.c_str());
                state.stage = LM_STAGE_DONE;
            } else if (state.stage == LM_STAGE_MUSIC && !job.music) {
                state.stage = LM_STAGE_DONE;
            } else if (state.stage != LM_STAGE_DONE) {
                state.prefix = lm_chat_ids(tok, t, user, abc, written);
                state.ids.clear();
                for (int code : state.stage == LM_STAGE_MUSIC ? job.codes : std::vector<int>()) {
                    state.ids.push_back(t.first_code + code);
                }
            }
        }
    }
}
