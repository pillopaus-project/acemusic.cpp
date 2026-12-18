// audio-tokenizer.h: VAE latents -> music codes, through the language model
//
// The LM audio tokenizer of HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer
// (ACE Music v1 Flash Community License): the language model itself, a LoRA on
// the projections of every layer, reads the latents of a recording and writes
// the music code of every frame in one pass, no token loop. Its GGUF holds the
// LoRA and the projector; the language model is the one of the pipeline,
// which has to loop its core twice.
//
// Prompt, as flash_tokenize.py builds it:
//   <|im_start|>system\n# Instruction\n...:<|im_end|>\n<|im_start|>user\n
//   [# Caption\n...\n\n][# Lyric\n...\n\n]# Audio\n  rows  <|im_end|>\n<|im_start|>assistant\n\n  rows + slot
// rows: the projector of each latent frame, MLP 128 -> H -> H -> H (GELU) on the
// normalized latent. The final hidden state of each of the last rows, read
// against the embeddings of the 32768 music tokens, gives the code of its frame.
// A recording past one window runs in windows of 5000 frames every 4000: a
// frame two windows share takes the argmax of their log probabilities, each
// weighted by its distance to the edge of its window, at most 400.

#pragma once
#include "backend.h"
#include "bpe.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf-weights.h"
#include "lm.h"
#include "prompt.h"
#include "sampling.h"
#include "timer.h"
#include "weight-ctx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

static const int ATOK_GRAPH_NODES = 8192;

struct AudioTokenizer {
    std::vector<Qwen35LayerLora> lora;                  // per layer of the language model
    struct ggml_tensor *         mean, *std;            // latent normalization [128]
    struct ggml_tensor *         w[3], *b[3];           // projector linears
    struct ggml_tensor *         slot;                  // added to the rows the codes are read from [H]
    int                          depth;                 // loop depth the LoRA was trained at
    int                          window, stride, edge;  // frames

    ggml_backend_t       backend;
    ggml_backend_sched_t sched;
    WeightCtx            wctx;
};

static bool atok_load(AudioTokenizer * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        fprintf(stderr, "[AudioTokenizer] FATAL: cannot load %s\n", path);
        return false;
    }
    const int64_t scale_key = gguf_find_key(gf.gguf, "acemusic-tokenizer.lora_scale");
    const float   scale     = scale_key < 0 ? 0.0f : gguf_get_val_f32(gf.gguf, scale_key);
    m->depth                = (int) gf_get_u32(gf, "acemusic-tokenizer.loop_depth");
    m->window               = (int) gf_get_u32(gf, "acemusic-tokenizer.window_frames");
    m->stride               = (int) gf_get_u32(gf, "acemusic-tokenizer.stride_frames");
    m->edge                 = (int) gf_get_u32(gf, "acemusic-tokenizer.edge_frames");
    if (scale <= 0.0f || m->depth < 1 || m->window < 1 || m->stride < 1 || m->stride > m->window || m->edge < 1) {
        fprintf(stderr, "[AudioTokenizer] FATAL: %s: unexpected config (scale %g, depth %d, window %d/%d)\n", path,
                (double) scale, m->depth, m->window, m->stride);
        gf_close(&gf);
        return false;
    }

    BackendPair bp = backend_init("AudioTokenizer", BACKEND_LANE_TOKENS);
    m->backend     = bp.backend;
    m->sched       = backend_sched_new(bp, ATOK_GRAPH_NODES);
    wctx_init(&m->wctx, (int) gguf_get_n_tensors(gf.gguf));

    // LoRA "lora.<layer>/<module>/<proj>/A|B": A [in, rank], B [rank, out]
    struct Target {
        const char * name;
        Qwen35Lora Qwen35LayerLora::* lora;
    };

    static const Target targets[] = {
        { "self_attn/q_proj",        &Qwen35LayerLora::q    },
        { "self_attn/k_proj",        &Qwen35LayerLora::k    },
        { "self_attn/v_proj",        &Qwen35LayerLora::v    },
        { "self_attn/o_proj",        &Qwen35LayerLora::o    },
        { "linear_attn/in_proj_qkv", &Qwen35LayerLora::qkv  },
        { "linear_attn/in_proj_z",   &Qwen35LayerLora::z    },
        { "linear_attn/out_proj",    &Qwen35LayerLora::out  },
        { "mlp/gate_proj",           &Qwen35LayerLora::gate },
        { "mlp/up_proj",             &Qwen35LayerLora::up   },
        { "mlp/down_proj",           &Qwen35LayerLora::down },
    };
    int adapters = 0;
    for (int layer = 0;; layer++) {
        bool any = false;
        m->lora.push_back({});
        for (const Target & t : targets) {
            const std::string key = "lora." + std::to_string(layer) + "/" + t.name;
            if (gguf_find_tensor(gf.gguf, (key + "/A").c_str()) < 0) {
                continue;
            }
            Qwen35Lora & a = m->lora.back().*t.lora;
            a.A            = gf_load_tensor(&m->wctx, gf, key + "/A");
            a.B            = gf_load_tensor(&m->wctx, gf, key + "/B");
            a.scale        = scale;
            any            = true;
            adapters++;
        }
        if (!any) {
            m->lora.pop_back();
            break;
        }
    }
    m->mean = gf_load_tensor(&m->wctx, gf, "projector.mean");
    m->std  = gf_load_tensor(&m->wctx, gf, "projector.std");
    for (int i = 0; i < 3; i++) {
        m->w[i] = gf_load_tensor(&m->wctx, gf, "projector.net." + std::to_string(2 * i) + ".weight");
        m->b[i] = gf_load_tensor(&m->wctx, gf, "projector.net." + std::to_string(2 * i) + ".bias");
    }
    m->slot       = gf_load_tensor(&m->wctx, gf, "projector.slot");
    // the weights upload from the mapping of the file
    const bool ok = wctx_alloc(&m->wctx, m->backend);
    gf_close(&gf);
    if (!ok) {
        return false;
    }
    fprintf(stderr, "[AudioTokenizer] Loaded: %d adapters on %zu layers, LoRA scale %g, windows of %d every %d\n",
            adapters, m->lora.size(), (double) scale, m->window, m->stride);
    return true;
}

// The prompt around the rows: the ids before them and the ids after them
static void atok_prompt(const BPETokenizer * tok,
                        const std::string &  caption,
                        const std::string &  lyrics,
                        std::vector<int> *   head,
                        std::vector<int> *   tail) {
    std::string body;
    if (!caption.empty()) {
        body += "# Caption\n" + caption + "\n";
    }
    if (!lyrics.empty()) {
        body += (body.empty() ? "" : "\n") + std::string("# Lyric\n") + lyrics + "\n";
    }
    body += (body.empty() ? "" : "\n") + std::string("# Audio\n");
    *head = bpe_encode_special(tok, std::string("<|im_start|>system\n# Instruction\n") + LM_INSTRUCTION +
                                        "<|im_end|>\n<|im_start|>user\n" + body);
    *tail = bpe_encode_special(tok, "<|im_end|>\n<|im_start|>assistant\n\n");
}

// One window: n latent frames [128, n] -> codes [n] and, for the frames of `keep`, their
// log probabilities [32768] each (row r of `keep` -> logp + 32768 * r)
static bool atok_window(AudioTokenizer *         m,
                        LM *                     lm,
                        const LMTokens &         t,
                        const std::vector<int> & head,
                        const std::vector<int> & tail,
                        const float *            latent,  // [n, 128] time major
                        int                      n,
                        const std::vector<int> & keep,    // frames of the window, ascending
                        int32_t *                codes,
                        float *                  logp) {
    const int H = lm->tower.cfg.hidden_size, Hh = (int) head.size(), Ht = (int) tail.size();
    const int S = Hh + n + Ht + n;
    const int V = t.n_codes;

    std::vector<uint8_t>    buf(ggml_tensor_overhead() * ATOK_GRAPH_NODES +
                                ggml_graph_overhead_custom(ATOK_GRAPH_NODES, false));
    struct ggml_init_params p   = { buf.size(), buf.data(), true };
    struct ggml_context *   ctx = ggml_init(p);

    struct ggml_tensor * head_ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Hh);
    struct ggml_tensor * tail_ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Ht);
    struct ggml_tensor * lat       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, n);
    struct ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    struct ggml_tensor * mask      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
    struct ggml_tensor * initial   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S);
    for (struct ggml_tensor * x : { head_ids, tail_ids, lat, positions, mask, initial }) {
        ggml_set_input(x);
    }

    // rows: the projector of the normalized latent
    struct ggml_tensor * rows = ggml_div(ctx, ggml_sub(ctx, lat, m->mean), m->std);
    for (int i = 0; i < 3; i++) {
        rows = ggml_add(ctx, ggml_mul_mat(ctx, m->w[i], rows), m->b[i]);
        rows = i < 2 ? ggml_gelu_erf(ctx, rows) : rows;
    }
    struct ggml_tensor * x = ggml_concat(ctx, ggml_get_rows(ctx, lm->embed, head_ids), rows, 1);
    x                      = ggml_concat(ctx, x, ggml_get_rows(ctx, lm->embed, tail_ids), 1);
    x                      = ggml_concat(ctx, x, ggml_add(ctx, rows, m->slot), 1);

    Qwen35Run r = {};
    r.T         = S;
    r.N         = 1;
    r.positions = positions;
    r.mask      = mask;
    r.lora      = m->lora.data();
    x           = lm_layers(ctx, lm, x, initial, r, NULL);
    x           = qwen35_norm(ctx, x, lm->tower.norm, lm->tower.cfg.rms_norm_eps);

    // the last n rows against the music token embeddings
    x = ggml_cont(ctx, ggml_view_2d(ctx, x, H, n, x->nb[1], (size_t) (S - n) * x->nb[1]));
    struct ggml_tensor * table =
        ggml_view_2d(ctx, lm->embed, H, V, lm->embed->nb[1], (size_t) t.first_code * lm->embed->nb[1]);
    struct ggml_tensor * logits = ggml_mul_mat(ctx, table, x);  // [V, n]
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    struct ggml_tensor * best = ggml_argmax(ctx, logits);
    struct ggml_tensor * lp   = keep.empty() ? NULL : ggml_log(ctx, ggml_soft_max(ctx, logits));
    struct ggml_cgraph * gf   = ggml_new_graph_custom(ctx, ATOK_GRAPH_NODES, false);
    ggml_set_output(best);
    ggml_build_forward_expand(gf, best);
    if (lp) {
        ggml_set_output(lp);
        ggml_build_forward_expand(gf, lp);
    }
    if (!ggml_backend_sched_alloc_graph(m->sched, gf)) {
        fprintf(stderr, "[AudioTokenizer] FATAL: graph alloc failed for %d tokens\n", S);
        ggml_free(ctx);
        return false;
    }

    std::vector<int32_t> pos((size_t) S);
    ggml_backend_tensor_set(head_ids, head.data(), 0, (size_t) Hh * sizeof(int32_t));
    ggml_backend_tensor_set(tail_ids, tail.data(), 0, (size_t) Ht * sizeof(int32_t));
    // time major [n, 128] is [128, n] with the channel fastest
    ggml_backend_tensor_set(lat, latent, 0, (size_t) 128 * n * sizeof(float));
    for (int i = 0; i < S; i++) {
        pos[(size_t) i] = i;
    }
    ggml_backend_tensor_set(positions, pos.data(), 0, pos.size() * sizeof(int32_t));
    std::vector<ggml_fp16_t> mask_data((size_t) S * S);
    const ggml_fp16_t        zero = ggml_fp32_to_fp16(0.0f), hidden = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < S; q++) {
        for (int k = 0; k < S; k++) {
            mask_data[(size_t) q * S + k] = k <= q ? zero : hidden;
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    lm_initial_rows(lm, S);
    ggml_backend_tensor_set(initial, lm->initial_state.data(), 0, (size_t) H * S * sizeof(float));

    ggml_backend_sched_graph_compute(m->sched, gf);
    ggml_backend_tensor_get(best, codes, 0, (size_t) n * sizeof(int32_t));
    for (size_t i = 0; i < keep.size(); i++) {
        ggml_backend_tensor_get(lp, logp + i * V, (size_t) keep[i] * V * sizeof(float), (size_t) V * sizeof(float));
    }
    ggml_backend_sched_reset(m->sched);
    ggml_free(ctx);
    return true;
}

// Tokenize API: latents [T, 128] time major -> T music codes. caption and lyrics may be
// empty. The language model has to loop its core as many times as the LoRA was trained at.
static bool atok_tokenize(AudioTokenizer *     m,
                          LM *                 lm,
                          const BPETokenizer * tok,
                          const float *        latent,
                          int                  T,
                          const std::string &  caption,
                          const std::string &  lyrics,
                          std::vector<int> *   codes) {
    Timer    timer;
    LMTokens t;
    if (!lm_tokens_load(tok, &t)) {
        return false;
    }
    if (lm->depth != m->depth || lm->embed->ne[0] != (int64_t) m->slot->ne[0]) {
        fprintf(stderr,
                "[AudioTokenizer] FATAL: the language model loops %d times with H=%lld, the LoRA wants %d and "
                "H=%lld\n",
                lm->depth, (long long) lm->embed->ne[0], m->depth, (long long) m->slot->ne[0]);
        return false;
    }
    std::vector<int> head, tail;
    atok_prompt(tok, caption, lyrics, &head, &tail);

    // the windows of flash_tokenize.py, and the frames more than one covers
    std::vector<int> starts;
    for (int s = 0; s < std::max(1, T - m->window); s += m->stride) {
        starts.push_back(s);
    }
    if (T > m->window) {
        starts.push_back(T - m->window);
    }
    std::vector<int> cover((size_t) T, 0);
    for (int s : starts) {
        for (int f = s; f < std::min(T, s + m->window); f++) {
            cover[(size_t) f]++;
        }
    }
    const int             V = t.n_codes;
    std::map<int, size_t> shared;  // frame -> row of total and weight
    std::vector<float>    total, weight;
    std::vector<int32_t>  best((size_t) T);
    for (int f = 0; f < T; f++) {
        if (cover[(size_t) f] > 1) {
            shared[f] = weight.size();
            weight.push_back(0.0f);
        }
    }
    total.assign(weight.size() * V, 0.0f);

    for (int s : starts) {
        const int            n = std::min(T, s + m->window) - s;
        std::vector<int>     keep;
        std::vector<int32_t> got((size_t) n);
        for (int f = s; f < s + n; f++) {
            if (cover[(size_t) f] > 1) {
                keep.push_back(f - s);
            }
        }
        std::vector<float> lp(keep.size() * V);
        if (!atok_window(m, lm, t, head, tail, latent + (size_t) s * 128, n, keep, got.data(), lp.data())) {
            return false;
        }
        for (int i = 0; i < n; i++) {
            if (cover[(size_t) (s + i)] == 1) {
                best[(size_t) (s + i)] = got[(size_t) i];
            }
        }
        for (size_t k = 0; k < keep.size(); k++) {
            const int    i   = keep[k];
            const float  w   = (float) std::min(std::min(i + 1, n - i), m->edge);
            const size_t row = shared[s + i];
            for (int v = 0; v < V; v++) {
                total[row * V + v] += lp[k * V + v] * w;
            }
            weight[row] += w;
        }
        fprintf(stderr, "[AudioTokenizer] Window: frames %d to %d, %d tokens, %.0f ms\n", s, s + n,
                (int) (head.size() + tail.size()) + 2 * n, timer.ms());
    }
    for (const auto & kv : shared) {
        const float * row = total.data() + kv.second * V;
        int           arg = 0;
        for (int v = 1; v < V; v++) {
            arg = row[v] > row[arg] ? v : arg;
        }
        best[(size_t) kv.first] = arg;
    }
    codes->assign(best.begin(), best.end());
    fprintf(stderr, "[AudioTokenizer] Tokenized: %d frames (%.2f s), %zu windows, %.0f ms\n", T,
            (double) T / LM_CODE_RATE, starts.size(), timer.ms());
    return true;
}

static void atok_free(AudioTokenizer * m) {
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    wctx_free(&m->wctx);
    backend_release(BACKEND_LANE_TOKENS);
    *m = {};
}
