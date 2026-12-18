// prompt.h: the text protocol between a request, the language model and the DiT
//
// The language model reads one chat:
//   <|im_start|>system\ninstruction<|im_end|>\n
//   <|im_start|>user\n# Caption\n...\n\n# Lyric\n...\n\n# Reference\nnone\nuse_abc: true<|im_end|>\n
//   <|im_start|>assistant\n
// and writes a plan (<think>, YAML fields, </think>), then a score
// (\n<abc>\n ... </abc>) when asked for one, then \n\n and the music codes.
// The chat markers are placed by id around what the user wrote, which never
// matches an added token; what the model wrote encodes with them.
// The DiT reads the caption with the fields of the plan, and the lyrics with
// their language, each closed by <|endoftext|>.
//
// The plan is read as the YAML the model was trained to write: one field per
// line, plain or quoted scalars, folded continuation lines. Anything else
// fails the plan. A value keeps the text the model wrote.
#pragma once

#include "bpe.h"
#include "langid.h"
#include "sampling.h"
#include "unicode.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char * const LM_INSTRUCTION       = "Generate audio semantic tokens based on the given conditions:";
static const char * const LM_INSTRUMENTAL      = "[Instrumental]";
static const char * const LM_THINK_START       = "<think>";
static const char * const LM_THINK_END         = "</think>";
static const char * const LM_ABC_START         = "\n<abc>\n";  // opens the score after the plan
static const char * const LM_MUSIC_START       = "\n\n";       // opens the music codes
static const int          LM_CONTEXT           = 24576;        // tokens of the checkpoint, prefix plus generation
static const int          LM_MUSIC_CODES       = 32768;        // values a music code takes
static const int          LM_CODE_RATE         = 25;           // music codes per second
static const int          LM_USER_PROMPT_MAX   = 4096;         // code points of the caption and lyrics block
static const double       LM_DURATION_MAX      = 600;          // seconds
static const double       LM_DURATION_AUTO_MIN = 30;           // floor of a length the model chose
static const int          DIT_PROMPT_LIMIT     = 512;          // tokens of the caption condition
static const int          DIT_LYRIC_LIMIT      = 2048;         // tokens of the lyric condition

// Text helpers, following the Python str methods the protocol was written with

static bool text_is_space(uint32_t cp) {
    return uni_is_space(cp) || (cp >= 0x1C && cp <= 0x1F);
}

// str.splitlines()
static std::vector<std::string> text_lines(const std::string & s) {
    std::vector<std::string> lines;
    size_t                   from = 0;
    for (size_t i = 0; i < s.size();) {
        int      n;
        uint32_t cp = (uint32_t) utf8_codepoint(s.c_str() + i, &n);
        size_t   to = i;
        i += (size_t) n;
        if (cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C || (cp >= 0x1C && cp <= 0x1E) || cp == 0x85 ||
            cp == 0x2028 || cp == 0x2029) {
            if (cp == '\r' && i < s.size() && s[i] == '\n') {
                i++;
            }
            lines.push_back(s.substr(from, to - from));
            from = i;
        }
    }
    if (from < s.size()) {
        lines.push_back(s.substr(from));
    }
    return lines;
}

static std::string text_replace(std::string s, const std::string & from, const std::string & to) {
    for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) {
        s.replace(at, from.size(), to);
    }
    return s;
}

// The byte order mark and the marks that set the direction of a text
static bool text_is_mark(uint32_t cp) {
    return cp == 0xFEFF || (cp >= 0x200B && cp <= 0x200F) || cp == 0x061C || (cp >= 0x202A && cp <= 0x202E) ||
           (cp >= 0x2066 && cp <= 0x2069);
}

// The text without the code points of one kind at its two ends
static std::string text_trim(const std::string & s, bool (*drop)(uint32_t)) {
    size_t begin = s.size(), end = 0;
    for (size_t i = 0; i < s.size();) {
        int      n;
        uint32_t cp = (uint32_t) utf8_codepoint(s.c_str() + i, &n);
        if (!drop(cp)) {
            begin = i < begin ? i : begin;
            end   = i + (size_t) n;
        }
        i += (size_t) n;
    }
    return begin < end ? s.substr(begin, end - begin) : std::string();
}

// str.strip()
static std::string text_strip(const std::string & s) {
    return text_trim(s, text_is_space);
}

// A line without the space and the marks around it
static std::string text_strip_marks(const std::string & s) {
    return text_trim(text_trim(text_trim(s, text_is_space), text_is_mark), text_is_space);
}

// The text without the byte order marks it starts with
static std::string text_skip_bom(const std::string & s) {
    size_t i = 0;
    while (!s.compare(i, 3, "\xEF\xBB\xBF")) {
        i += 3;
    }
    return s.substr(i);
}

// The first n code points
static std::string text_head(const std::string & s, int n) {
    size_t i = 0;
    for (; i < s.size() && n > 0; n--) {
        int advance;
        utf8_codepoint(s.c_str() + i, &advance);
        i += (size_t) advance;
    }
    return s.substr(0, i);
}

// format(value, ".15g")
static std::string text_number(double value) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.15g", value);
    return buf;
}

// The shortest text that reads back to the same float, as a request writes its numbers:
// 120 as "120", not "1.2e+02", an exponent only for a value no plain text reads back
static std::string text_float(float value) {
    char buf[32], plain[32] = "";
    for (int digits = 1; digits <= 9; digits++) {
        snprintf(buf, sizeof(buf), "%.*g", digits, (double) value);
        if (strtof(buf, NULL) == value && !plain[0]) {
            snprintf(plain, sizeof(plain), "%s", buf);
        }
        if (strtof(buf, NULL) == value && !strchr(buf, 'e')) {
            return buf;
        }
    }
    return plain[0] ? plain : buf;
}

// A stripped line made of [tags] only
static bool lm_line_is_tags(const std::string & line) {
    size_t i = 0;
    while (i < line.size()) {
        size_t close = line[i] == '[' ? line.find(']', i + 1) : std::string::npos;
        if (close == std::string::npos || close == i + 1) {
            return false;
        }
        i = close + 1;
        for (int n; i < line.size() && text_is_space((uint32_t) utf8_codepoint(line.c_str() + i, &n));
             i += (size_t) n) {
        }
    }
    return !line.empty();
}

// Lyrics without a sung line
static bool lm_is_instrumental(const std::string & lyrics) {
    for (const std::string & line : text_lines(lyrics)) {
        std::string stripped = text_strip_marks(line);
        if (!stripped.empty() && !lm_line_is_tags(stripped)) {
            return false;
        }
    }
    return true;
}

// The caption and lyrics block of the user turn. False on an empty caption.
static bool lm_user_prompt(const std::string & caption, const std::string & lyrics, std::string * out) {
    std::string stripped = text_strip(text_skip_bom(caption));
    if (stripped.empty()) {
        return false;
    }
    std::string normalized;
    bool        first = true;
    for (const std::string & line : text_lines(text_skip_bom(lyrics))) {
        normalized += (first ? "" : "\n") + text_strip(line);
        first = false;
    }
    if (lm_is_instrumental(normalized)) {
        normalized = LM_INSTRUMENTAL;
    }
    *out = text_head("# Caption\n" + stripped + "\n\n# Lyric\n" + normalized + "\n", LM_USER_PROMPT_MAX);
    return true;
}

// The chat up to the open assistant turn, followed by what the model already wrote
static std::vector<int> lm_chat_ids(const BPETokenizer * tok,
                                    const LMTokens &     t,
                                    const std::string &  user,
                                    bool                 abc,
                                    const std::string &  written) {
    std::vector<int> ids;
    auto             plain = [&](const std::string & text) {
        std::vector<int> part = bpe_encode(tok, text);
        ids.insert(ids.end(), part.begin(), part.end());
    };
    ids.push_back(t.im_start);
    plain(std::string("system\n# Instruction\n") + LM_INSTRUCTION);
    ids.push_back(t.im_end);
    plain("\n");
    ids.push_back(t.im_start);
    plain("user\n" + user + "\n\n# Reference\nnone\nuse_abc: " + (abc ? "true" : "false"));
    ids.push_back(t.im_end);
    plain("\n");
    ids.push_back(t.im_start);
    std::vector<int> part = bpe_encode_special(tok, "assistant\n" + written);
    ids.insert(ids.end(), part.begin(), part.end());
    return ids;
}

// Plan

struct LMPlan {
    std::string bpm, caption, duration, keyscale, language, timesignature;  // empty: absent
};

struct LMPlanField {
    const char * key;
    std::string LMPlan::* value;
};

// The fields in the order the model was trained to write them
static const LMPlanField LM_PLAN_FIELDS[] = {
    { "bpm",           &LMPlan::bpm           },
    { "caption",       &LMPlan::caption       },
    { "duration",      &LMPlan::duration      },
    { "keyscale",      &LMPlan::keyscale      },
    { "language",      &LMPlan::language      },
    { "timesignature", &LMPlan::timesignature },
};

// The plan through its closing tag. False when the model did not close it.
static bool lm_plan_extract(const std::string & text, std::string * plan) {
    size_t end = text.find(LM_THINK_END);
    if (end == std::string::npos) {
        return false;
    }
    *plan = text.substr(0, end + strlen(LM_THINK_END));
    return true;
}

// The fields of a plan without the tags around them, what a request carries
static std::string lm_plan_body(const std::string & plan) {
    return text_strip(text_replace(text_replace(plan, LM_THINK_START, ""), LM_THINK_END, ""));
}

// A plan as the model writes it, from the fields a request carries
static std::string lm_plan_wrap(const std::string & body) {
    return std::string(LM_THINK_START) + "\n" + lm_plan_body(body) + "\n" + LM_THINK_END;
}

enum LMScalar { LM_SCALAR_NULL, LM_SCALAR_BOOL, LM_SCALAR_NUMBER, LM_SCALAR_TEXT };

static bool lm_word_in(const std::string & word, const char * list) {
    size_t at = (" " + std::string(list) + " ").find(" " + word + " ");
    return !word.empty() && word.find(' ') == std::string::npos && at != std::string::npos;
}

// Whether the text is one finite decimal number
static bool lm_number(const std::string & text, double * value) {
    std::string stripped = text_strip(text);
    if (stripped.empty() || stripped.find_first_not_of("+-.0123456789eE") != std::string::npos) {
        return false;
    }
    char * end;
    *value = strtod(stripped.c_str(), &end);
    return *end == '\0' && std::isfinite(*value);
}

// One YAML scalar of the plan, its lines already folded. False when it is not one.
static bool lm_plan_scalar(const std::string & raw, std::string * text, LMScalar * kind) {
    text->clear();
    if (raw.empty()) {
        *kind = LM_SCALAR_NULL;
        return true;
    }
    if (raw[0] == '\'' || raw[0] == '"') {
        size_t i = 1;
        for (;; i++) {
            if (i >= raw.size()) {
                return false;
            }
            if (raw[0] == '\'' && raw[i] == '\'') {
                if (i + 1 >= raw.size() || raw[i + 1] != '\'') {
                    break;
                }
                i++;
            } else if (raw[0] == '"' && raw[i] == '"') {
                break;
            } else if (raw[0] == '"' && raw[i] == '\\') {
                const char * escapes = "\"\"\\\\//n\nt\t";
                const char * found   = i + 1 < raw.size() ? strchr(escapes, raw[i + 1]) : NULL;
                if (!found || (found - escapes) % 2 != 0) {
                    return false;
                }
                *text += found[1];
                i++;
                continue;
            }
            *text += raw[i];
        }
        std::string rest = text_strip(raw.substr(i + 1));
        *kind            = LM_SCALAR_TEXT;
        return rest.empty() || (rest[0] == '#' && text_is_space((unsigned char) raw[i + 1]));
    }
    if (strchr("[]{}&*!|>%@`,#", raw[0]) || !raw.compare(0, 2, "- ") || !raw.compare(0, 2, "? ") || raw == "-" ||
        raw == "?") {
        return false;
    }
    size_t comment = raw.find(" #");
    *text          = text_strip(raw.substr(0, comment));
    if (text->empty() || text->find(": ") != std::string::npos || text->back() == ':') {
        return false;
    }
    double number;
    if (lm_word_in(*text, "~ null Null NULL")) {
        text->clear();
        *kind = LM_SCALAR_NULL;
    } else if (lm_word_in(*text, "yes Yes YES true True TRUE on On ON")) {
        *text = "True";
        *kind = LM_SCALAR_BOOL;
    } else if (lm_word_in(*text, "no No NO false False FALSE off Off OFF")) {
        *text = "False";
        *kind = LM_SCALAR_BOOL;
    } else {
        *kind = lm_number(*text, &number) ? LM_SCALAR_NUMBER : LM_SCALAR_TEXT;
    }
    return true;
}

// Read the fields of a plan. False when the plan is not the YAML mapping of the protocol.
static bool lm_plan_parse(const std::string & plan, LMPlan * out) {
    std::string body = text_strip(text_replace(text_replace(plan, LM_THINK_START, ""), LM_THINK_END, ""));
    *out             = LMPlan();
    std::string key, raw;
    int         blanks = 0, fields = 0;
    bool        valid = true;
    auto        close = [&]() {
        if (key.empty()) {
            return;
        }
        std::string text;
        LMScalar    kind;
        if (!lm_plan_scalar(raw, &text, &kind)) {
            valid = false;
            return;
        }
        fields++;
        for (const LMPlanField & field : LM_PLAN_FIELDS) {
            if (key != field.key) {
                continue;
            }
            std::string & value = out->*field.value;
            value.clear();
            if (field.value == &LMPlan::caption) {
                // a caption is text, and not a word that stands for none
                std::string lower = text_strip(text);
                for (char & c : lower) {
                    c = c >= 'A' && c <= 'Z' ? (char) (c - 'A' + 'a') : c;
                }
                if (kind == LM_SCALAR_TEXT && !lower.empty() && lower != "n/a" && lower != "none" && lower != "null") {
                    value = text_strip(text);
                }
            } else if (kind != LM_SCALAR_NULL && text != "N/A" &&
                       !(field.value == &LMPlan::language && text == "False" && kind == LM_SCALAR_BOOL)) {
                value = text;
            }
        }
        key.clear();
    };
    size_t from = 0;
    while (valid && from <= body.size()) {
        size_t      to   = body.find('\n', from);
        std::string line = body.substr(from, to == std::string::npos ? std::string::npos : to - from);
        from             = to == std::string::npos ? body.size() + 1 : to + 1;
        if (text_strip(line).empty()) {
            blanks++;
            continue;
        }
        if (line[0] == ' ') {
            // a continuation line folds into the scalar of its field
            if (key.empty()) {
                return false;
            }
            raw += raw.empty() ? "" : (blanks > 0 ? std::string((size_t) blanks, '\n') : " ");
            raw += text_strip(line);
            blanks = 0;
            continue;
        }
        close();
        blanks = 0;
        if (line[0] == '#') {
            continue;
        }
        size_t colon = line.find(": ");
        if (colon == std::string::npos && line.back() == ':') {
            colon = line.size() - 1;
        }
        if (colon == std::string::npos || colon == 0 || line[0] == '\t') {
            return false;
        }
        key = line.substr(0, colon);
        raw = text_strip(line.substr(colon + 1));
    }
    close();
    return valid && fields > 0;
}

// The length a plan gives, in seconds. False when its duration is not a finite number.
static bool lm_plan_duration(const LMPlan & plan, double * seconds) {
    return lm_number(plan.duration, seconds);
}

// One "key: value" line of a plan as written: its offset, key and stripped value
struct LMPlanLine {
    size_t      start;
    std::string key, value;
};

static std::vector<LMPlanLine> lm_plan_lines(const std::string & plan) {
    std::vector<LMPlanLine> lines;
    for (size_t from = 0; from < plan.size();) {
        size_t to  = plan.find('\n', from);
        to         = to == std::string::npos ? plan.size() : to;
        size_t end = from;
        while (end < to && ((plan[end] >= 'a' && plan[end] <= 'z') || plan[end] == '_')) {
            end++;
        }
        if (end > from && end < to && plan[end] == ':') {
            lines.push_back({ from, plan.substr(from, end - from), text_strip(plan.substr(end + 1, to - end - 1)) });
        }
        from = to + 1;
    }
    return lines;
}

static int lm_plan_field_index(const std::string & key) {
    int n = (int) (sizeof(LM_PLAN_FIELDS) / sizeof(LM_PLAN_FIELDS[0]));
    for (int i = 0; i < n; i++) {
        if (key == LM_PLAN_FIELDS[i].key) {
            return i;
        }
    }
    return -1;
}

// Where a closed plan departs from the values the request gives: the plan cut at the first
// given field that is missing or written differently, with that field written as given, for
// the model to go on from. False when every given field reads as given.
static bool lm_plan_force(const std::string & plan, const LMPlan & given, std::string * forced) {
    std::vector<LMPlanLine> lines = lm_plan_lines(plan);
    for (const LMPlanField & field : LM_PLAN_FIELDS) {
        const std::string & value = given.*field.value;
        if (value.empty()) {
            continue;
        }
        const LMPlanLine * written = NULL;
        for (const LMPlanLine & line : lines) {
            if (line.key == field.key) {
                written = &line;
                break;
            }
        }
        if (written && written->value == value) {
            continue;
        }
        // a missing field goes before the first field that follows it in the plan
        size_t cut = written ? written->start : plan.find(LM_THINK_END);
        for (const LMPlanLine & line : lines) {
            if (!written && lm_plan_field_index(line.key) > lm_plan_field_index(field.key) && line.start < cut) {
                cut = line.start;
            }
        }
        *forced = plan.substr(0, cut) + field.key + ": " + value + "\n";
        return true;
    }
    return false;
}

// Number of music codes of a length
static int lm_music_budget(double seconds) {
    return (int) floor(seconds * LM_CODE_RATE);
}

// Rewrite the duration of a closed plan and nothing else, or add the field when the plan
// has none. False on a length out of range or a plan that holds several durations.
static bool lm_plan_set_duration(const std::string & plan, double seconds, std::string * out) {
    if (!std::isfinite(seconds) || seconds <= 0 || seconds > LM_DURATION_MAX || lm_music_budget(seconds) < 2) {
        return false;
    }
    const LMPlanLine *      written = NULL;
    std::vector<LMPlanLine> lines   = lm_plan_lines(plan);
    for (const LMPlanLine & line : lines) {
        if (line.key == "duration") {
            if (written) {
                return false;
            }
            written = &line;
        }
    }
    size_t end = plan.find(LM_THINK_END);
    if (!written) {
        std::string head = plan.substr(0, end);
        while (!head.empty() && text_is_space((unsigned char) head.back())) {
            head.pop_back();
        }
        *out = head + "\nduration: " + text_number(seconds) + "\n" + plan.substr(end);
        return true;
    }
    // the scalar alone, a comment after it stays
    std::string scalar = text_strip(written->value.substr(0, written->value.find(" #")));
    size_t      value  = plan.find(scalar, written->start + strlen("duration:"));
    *out               = plan.substr(0, value) + text_number(seconds) + plan.substr(value + scalar.size());
    return true;
}

// Score

// The score through its last bar line, empty when it holds no complete bar
static std::string lm_score_complete_prefix(const std::string & text) {
    // the key field closes the header
    size_t header = std::string::npos;
    for (size_t from = 0; from < text.size();) {
        size_t to = text.find('\n', from);
        if (to == std::string::npos) {
            break;
        }
        if (!text.compare(from, 2, "K:")) {
            header = to + 1;
            break;
        }
        from = to + 1;
    }
    if (header == std::string::npos) {
        return "";
    }
    // comments, field lines and quoted chord names can hold bar characters
    std::string notation = text.substr(header);
    auto        blank    = [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            notation[i] = ' ';
        }
    };
    for (size_t i = 0; i < notation.size();) {
        if (i == 0 || notation[i - 1] == '\n') {
            size_t j = i;
            for (int n; j < notation.size() && text_is_space((uint32_t) utf8_codepoint(notation.c_str() + j, &n));
                 j += (size_t) n) {
            }
            bool field = j + 1 < notation.size() && isalpha((unsigned char) notation[j]) && notation[j + 1] == ':';
            if (j < notation.size() && (notation[j] == '%' || field)) {
                size_t end = notation.find('\n', j);
                end        = end == std::string::npos ? notation.size() : end;
                blank(i, end);
                i = end;
                continue;
            }
        }
        size_t end = std::string::npos;
        if (notation[i] == '"') {
            end = notation.find_first_of("\"\n", i + 1);
            end = end != std::string::npos && notation[end] == '"' ? end + 1 : std::string::npos;
        } else if (notation[i] == '%') {
            end = notation.find('\n', i);
            end = end == std::string::npos ? notation.size() : end;
        }
        if (end == std::string::npos) {
            i++;
        } else {
            blank(i, end);
            i = end > i ? end : i + 1;
        }
    }
    size_t boundary = 0;
    for (size_t i = 0; i < notation.size();) {
        if (notation[i] == '|') {
            i += i + 1 < notation.size() && strchr("|]:", notation[i + 1]) ? 2 : 1;
            boundary = i;
        } else if (notation[i] == ':' && i + 1 < notation.size() && notation[i + 1] == '|') {
            i += 2;
            boundary = i;
        } else {
            i++;
        }
    }
    if (notation.substr(0, boundary).find_first_of("ABCDEFGabcdefgzZ") == std::string::npos) {
        return "";
    }
    return text.substr(0, header + boundary);
}

// The value of the first header line of a score that starts with the two characters of
// tag, stripped. False without one.
static bool lm_score_header(const std::string & score, const char * tag, std::string * value) {
    for (size_t from = 0; from < score.size();) {
        size_t to = score.find('\n', from);
        to        = to == std::string::npos ? score.size() : to;
        if (!score.compare(from, 2, tag)) {
            *value = text_strip(score.substr(from + 2, to - from - 2));
            return true;
        }
        from = to + 1;
    }
    return false;
}

static bool lm_all_digits(const std::string & s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

// Key, metre and tempo of a score, written the way the plan writes them: the key as
// "B♭ major" or "F# minor", the metre as its numerator, the tempo in quarter notes per
// minute. A header the plan has no spelling for leaves its value empty.
static void lm_score_metas(const std::string & score,
                           std::string *       bpm,
                           std::string *       keyscale,
                           std::string *       timesignature) {
    std::string value;
    bpm->clear();
    keyscale->clear();
    timesignature->clear();
    if (lm_score_header(score, "K:", &value) && !value.empty() && value[0] >= 'A' && value[0] <= 'G') {
        size_t      at    = value.size() > 1 && (value[1] == '#' || value[1] == 'b') ? 2 : 1;
        std::string mode  = value.substr(at);
        bool        minor = mode == "m" || mode == "min" || mode == "minor";
        if (minor || mode.empty() || mode == "maj" || mode == "major") {
            *keyscale = value.substr(0, 1) + (at == 2 ? (value[1] == 'b' ? "\xE2\x99\xAD" : "#") : "") +
                        (minor ? " minor" : " major");
        }
    }
    size_t slash;
    if (lm_score_header(score, "M:", &value) && (slash = value.find('/')) != std::string::npos &&
        lm_all_digits(value.substr(0, slash)) && lm_all_digits(value.substr(slash + 1))) {
        *timesignature = value.substr(0, slash);
    }
    size_t equal;
    if (lm_score_header(score, "Q:", &value) && (slash = value.find('/')) != std::string::npos &&
        (equal = value.find('=')) != std::string::npos && equal > slash) {
        std::string num = value.substr(0, slash), den = text_strip(value.substr(slash + 1, equal - slash - 1));
        std::string tempo = text_strip(value.substr(equal + 1));
        size_t      dot   = tempo.find('.');
        bool        whole = lm_all_digits(tempo) || (dot != std::string::npos && lm_all_digits(tempo.substr(0, dot)) &&
                                              lm_all_digits(tempo.substr(dot + 1)));
        if (lm_all_digits(num) && lm_all_digits(den) && whole) {
            double quarter = atof(tempo.c_str()) * 4 * atof(num.c_str()) / atof(den.c_str());
            char   buf[32];
            snprintf(buf, sizeof(buf), quarter == floor(quarter) ? "%.0f" : "%.1f", quarter);
            *bpm = buf;
        }
    }
}

// Conditions of the DiT

struct DiTCondition {
    std::string caption, lyrics;
    std::string bpm, timesignature, keyscale;  // as the plan writes them, empty: absent
    std::string language;                      // as the plan names it, see dit_language
    double      duration;                      // seconds
};

// The language line of the DiT, always one code: zxx for lyrics without a word outside
// [tags], otherwise the first code the plan gives, and when it names none the language
// the words are identified as
static std::string dit_language(const LangID & langid, const std::string & planned, const std::string & lyrics) {
    std::string words = lyrics;
    for (size_t open = words.find('['); open != std::string::npos; open = words.find('[', open + 1)) {
        size_t close = words.find(']', open);
        if (close == std::string::npos) {
            break;
        }
        words.replace(open, close - open + 1, " ");
    }
    words = text_strip(words);
    if (words.empty()) {
        return "zxx";
    }
    std::string code = text_strip(planned.substr(0, planned.find(',')));
    return code.empty() || lm_word_in(code, "unknown und zxx None none null N/A") ? langid_classify(langid, words) :
                                                                                    code;
}

static std::string dit_meta(const std::string & value) {
    std::string text = text_strip(value);
    return text.empty() || lm_word_in(text, "-1 None none null N/A") ? "N/A" : text;
}

// The caption condition, without the token that closes it
static std::string dit_prompt_text(const DiTCondition & c) {
    std::string timesignature = dit_meta(c.timesignature);
    if (timesignature != "N/A") {
        timesignature = dit_meta(text_replace(timesignature, "time signature", ""));
    }
    return std::string("# Instruction\n") + LM_INSTRUCTION + "\n\n# Caption\n" + c.caption +
           "\n\n# Metas\n- bpm: " + dit_meta(c.bpm) + "\n- timesignature: " + timesignature +
           "\n- keyscale: " + dit_meta(c.keyscale) + "\n- duration: " + text_number(ceil(c.duration)) + " seconds\n";
}

// The lyric condition, without the token that closes it
static std::string dit_lyric_text(const DiTCondition & c, const LangID & langid) {
    return "# Languages\n" + dit_language(langid, c.language, c.lyrics) + "\n\n# Lyric\n" + c.lyrics;
}

// Ids of one condition: its text, <|endoftext|> and the line break that follows, cut to the limit
static std::vector<int> dit_condition_ids(const BPETokenizer * tok, const std::string & text, int limit) {
    std::vector<int> ids = bpe_encode(tok, text);
    ids.push_back(tok->eos_id);
    std::vector<int> tail = bpe_encode(tok, "\n");
    ids.insert(ids.end(), tail.begin(), tail.end());
    if ((int) ids.size() > limit) {
        ids.resize((size_t) limit);
    }
    return ids;
}
