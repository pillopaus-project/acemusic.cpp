#pragma once
// request.h: ACE Music generation request (JSON serialization)
//
// Pure data container + JSON read/write. Zero business logic.
// Only fields the pipeline consumes: the protocol constants (prompt layout,
// stage limits, frame rate) live in the pipeline, not here.

#include "sampling.h"

#include <cstdint>
#include <string>

struct AceRequest {
    // text content
    std::string caption;  // ""
    std::string lyrics;   // ""

    // have the model write an ABC score between its plan and the music
    bool abc;  // false

    // what the model would write, given instead. A plan (its YAML fields,
    // without the tags the model writes around them) replaces the plan stage,
    // a score replaces the score stage (a cover), and both come back in the
    // reply so they can be edited and submitted again.
    std::string plan;   // ""
    std::string score;  // ""

    // plan values the model has to follow. Empty or -1 leaves the choice
    // to the model.
    float       bpm;            // -1
    std::string keyscale;       // ""
    std::string timesignature;  // ""

    // target length in seconds, the budget the music stage stops at. -1
    // lets the plan choose it, a length above 600 counts as 600.
    float duration;  // -1

    // generation. Two seeds: the token draw consumes lm_seed as a Philox key,
    // the flow noise consumes seed. Splitting them is ours, the release runs
    // both from one. Stored in int64_t to land positive after rd().
    int64_t     lm_seed;  // -1 = random
    int64_t     seed;     // -1 = random
    std::string sampler;  // "ab3" or "euler"
    int         steps;    // -1 = the default of the sampler

    // rendering: in windows as the release streams them, or the whole song
    // in one pass. redo is the number of shared frames a window generates
    // again: 12, 16 or 32.
    bool streaming;  // true
    int  redo;       // 16

    // batching: number of songs generated from this prompt. Song i draws
    // its tokens with lm_seed + i, consecutive seeds.
    int lm_batch_size;  // 1

    // number of flow matching variations per song, consecutive noise seeds
    // (seed + j) on the same music codes. Output order is song-major:
    // song * synth_batch_size + variation.
    int synth_batch_size;  // 1

    // sampling of each autoregressive stage, the release recipes by default
    LMSampling plan_sampling;
    LMSampling abc_sampling;
    LMSampling music_sampling;

    // music codes (CSV, 25 per second). Non empty replaces the language
    // model altogether, so re-rendering with other steps or another mode
    // costs no token loop. The DiT reads the plan they were written under,
    // or without one the caption, the lyrics and the metas of the request,
    // the length that of the codes.
    std::string music_tokens;  // ""

    // continuation: the music codes (CSV) of a source song, its latents sent
    // beside the request. The section [source_start, source_end) in seconds,
    // rounded down to even frames (source_end -1: the end of the source),
    // opens the song with its latents locked, and the model writes on from
    // there under the rest of the request.
    std::string source_tokens;  // ""
    float       source_start;   // 0
    float       source_end;     // -1

    // audio output format: "mp3", "wav16", "wav24", "wav32"
    std::string output_format;

    // MP3 encoder bitrate in kbps, used when output_format is "mp3".
    // WAV outputs ignore this field.
    int mp3_bitrate;  // 128
};

// fills every field with its default
void request_init(AceRequest * r);

// parses a JSON string, missing fields keep their default
bool request_parse_json(AceRequest * r, const char * json);

// parses a JSON file, missing fields keep their default
bool request_parse(AceRequest * r, const char * path);

// serializes, sparse skips the fields left at their default
std::string request_to_json(const AceRequest * r, bool sparse = true);

// resolves a negative seed to a random positive one
void request_resolve_seed(AceRequest * r);

// the request that renders one track of a batch again without the
// autoregression: its plan, its score, its music codes and the two seeds it
// consumed. A continuation renders again whole from its codes, its source left out.
AceRequest request_replay(const AceRequest &  base,
                          const std::string & plan,
                          const std::string & score,
                          const std::string & tokens,
                          int                 song,
                          int                 variation);
