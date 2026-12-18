// lm.h: ACE Music V1 Flash language model (looped Qwen3.5) via ggml
//
// The 24 layers of a Qwen3.5 2B (qwen35.h) run as a prelude, a core visited
// `depth` times and a coda: with the layout 8, 8, 8 and depth 2 a token crosses
//   layers 0-7, layers 8-15, layers 8-15, layers 16-23
// The loop boundary rewrites the hidden state before each core visit:
//   write = projection(prelude output) * softplus(dt_bias)
//   first visit: state = the initial state of the token position
//   later visits: state = the output of the previous visit
//   x = state * decay, minus its component along write, plus write
// with decay = exp(-softplus(dt_bias) * exp(log_a)). The initial state table is
// torch.randn on the CPU generator of seed 42, divided by sqrt(H).
// The output head is the token embedding.
//
// Decoding is incremental: every visit of a layer owns a cache slot (K/V rows of
// an attention layer, conv tail and delta state of a GDN layer), n_sets
// sequences side by side. lm_eval appends T tokens to N consecutive sets and
// returns the logits of their last token over a window of the vocabulary. Its
// graph is static: cache rows, positions and mask travel as data and the
// attention window grows by steps of LM_KV_PAD, so one graph replays across
// the decode steps of a stage.
//
// The loop boundary is adapted from acemusic/backend/pytorch/lm_transformers.py
// and loop_boundary.py of ACE-Music/ACE-Music-V1-Flash (Apache-2.0, see
// ACE-Music-V1-Flash.LICENSE).

#pragma once
#include "backend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf-weights.h"
#include "graph-arena.h"
#include "qwen35.h"
#include "static-graph.h"
#include "torch-cpu-rng.h"
#include "yyjson.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int      LM_GRAPH_NODES        = 8192;
static const uint64_t LM_INITIAL_STATE_SEED = 42;
static const int      LM_KV_PAD             = 256;  // step of the attention window
static const int      LM_NORMAL_BLOCK       = 16;   // values torch.randn transforms at once

// The cache of n_sets sequences, owned apart from the weights
struct LMCache {
    std::vector<Qwen35Slot>                        slots;  // one per layer visit, in the order a token crosses them
    std::vector<int>                               pos;    // tokens held, per set
    // the tensors of each slot seen one set at a time, for the copy of a set
    std::vector<std::vector<struct ggml_tensor *>> views;
    int                                            n_sets, max_seq;
    struct ggml_context *                          ctx;
    ggml_backend_buffer_t                          buf;
};

// Static graph of lm_eval, rebuilt when its key changes
struct LMGraph {
    bool                     built;
    int                      key_T, key_N, key_set0, key_n_kv, key_row0, key_rows;
    const LMCache *          key_cache;
    struct ggml_cgraph *     gf;
    struct ggml_tensor *     tokens, *positions, *kv_rows, *mask, *initial, *logits;
    StaticGraph              graph;
    std::vector<int32_t>     pos_data;
    std::vector<int64_t>     rows_data;
    std::vector<ggml_fp16_t> mask_data;
    std::vector<float>       initial_data;
};

struct LM {
    Qwen35Tower          tower;
    struct ggml_tensor * embed;                    // [H, vocab]: token rows and output head
    struct ggml_tensor * loop_proj;                // [H, H]
    struct ggml_tensor * loop_scale, *loop_decay;  // softplus(dt_bias), exp(-scale * exp(log_a)) [H]
    std::vector<int>     layout;                   // layer of each visit: prelude, core x depth, coda
    int                  prelude, core, depth;
    float                ortho_eps;

    // Initial loop state of the positions seen so far, [positions, H] flat: the stream of
    // the seeded generator, drawn row after row
    std::mt19937       initial_engine;
    std::vector<float> initial_state;

    ggml_backend_t       backend;
    ggml_backend_t       cpu_backend;
    ggml_backend_sched_t sched;
    WeightCtx            wctx;
    GraphArena           arena;  // stable node addresses across rebuilds
    LMGraph              graph;
};

// Load helpers
// softplus(dt_bias) and the decay it gives with log_a, F32 [H]
static void lm_load_boundary(LM * m, const GGUFModel & gf) {
    struct ggml_tensor * src = ggml_get_tensor(gf.meta, "loop.dt_bias");
    if (!src || !ggml_get_tensor(gf.meta, "loop.log_a")) {
        fprintf(stderr, "[LM] FATAL: loop tensors not found\n");
        exit(1);
    }
    const int64_t H     = ggml_nelements(src);
    auto          scale = std::make_unique<float[]>((size_t) H);
    auto          decay = std::make_unique<float[]>((size_t) H);
    qwen35_read_f32(gf, "loop.dt_bias", 0, scale.get(), H);
    qwen35_read_f32(gf, "loop.log_a", 0, decay.get(), H);
    for (int64_t i = 0; i < H; i++) {
        scale[i] = log1pf(expf(scale[i]));
        decay[i] = expf(-scale[i] * expf(decay[i]));
    }
    m->loop_scale = ggml_new_tensor_1d(m->wctx.ctx, GGML_TYPE_F32, H);
    m->loop_decay = ggml_new_tensor_1d(m->wctx.ctx, GGML_TYPE_F32, H);
    m->wctx.pending.push_back({ m->loop_scale, scale.get(), (size_t) H * sizeof(float), 0 });
    m->wctx.pending.push_back({ m->loop_decay, decay.get(), (size_t) H * sizeof(float), 0 });
    m->wctx.staging.push_back(std::move(scale));
    m->wctx.staging.push_back(std::move(decay));
}

// Load model
static bool lm_load(LM * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        fprintf(stderr, "[LM] FATAL: cannot load %s\n", path);
        return false;
    }
    const char * json      = gf_get_str(gf, "acemusic-lm.config_json");
    const char * loop_json = gf_get_str(gf, "acemusic-lm.loop_json");
    yyjson_doc * doc       = yyjson_read(json, strlen(json), 0);
    yyjson_doc * loop      = yyjson_read(loop_json, strlen(loop_json), 0);
    if (!doc || !loop) {
        fprintf(stderr, "[LM] FATAL: no config json in %s\n", path);
        exit(1);
    }
    m->tower.cfg        = qwen35_config(yyjson_obj_get(yyjson_doc_get_root(doc), "text_config"));
    yyjson_val * layout = yyjson_obj_get(yyjson_doc_get_root(loop), "layout");
    m->prelude          = (int) yyjson_get_num(yyjson_arr_get(layout, 0));
    m->core             = (int) yyjson_get_num(yyjson_arr_get(layout, 1));
    m->depth            = (int) yyjson_get_num(yyjson_obj_get(yyjson_doc_get_root(loop), "depth"));
    for (int i = 0; i < m->prelude; i++) {
        m->layout.push_back(i);
    }
    for (int visit = 0; visit < m->depth; visit++) {
        for (int i = 0; i < m->core; i++) {
            m->layout.push_back(m->prelude + i);
        }
    }
    for (int i = m->prelude + m->core; i < m->tower.cfg.n_layers; i++) {
        m->layout.push_back(i);
    }
    m->ortho_eps = (float) yyjson_get_num(yyjson_obj_get(yyjson_doc_get_root(loop), "ortho_eps"));
    yyjson_doc_free(doc);
    yyjson_doc_free(loop);

    BackendPair bp = backend_init("LM", BACKEND_LANE_TOKENS);
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, LM_GRAPH_NODES);
    wctx_init(&m->wctx, (int) gguf_get_n_tensors(gf.gguf));

    qwen35_load_tower(&m->tower, &m->wctx, gf, "model.language_model.", "model.language_model.norm.weight");
    m->tower.use_flash_attn = bp.has_gpu;
    m->tower.clamp_fp16     = false;
    m->embed                = gf_load_tensor(&m->wctx, gf, "model.language_model.embed_tokens.weight");
    m->loop_proj            = gf_load_tensor(&m->wctx, gf, "loop.projection.weight");
    lm_load_boundary(m, gf);
    if (!wctx_alloc(&m->wctx, m->backend) || !graph_arena_init(&m->arena, LM_GRAPH_NODES)) {
        exit(1);
    }
    m->initial_engine = torch_cpu_generator(LM_INITIAL_STATE_SEED);
    m->graph          = {};
    fprintf(stderr, "[LM] Loaded: %dL H=%d, layers %d-%d visited %d times, vocab %d, F32 activations\n",
            m->tower.cfg.n_layers, m->tower.cfg.hidden_size, m->prelude, m->prelude + m->core - 1, m->depth,
            (int) m->embed->ne[1]);
    gf_close(&gf);
    return true;
}

// Cache
static void lm_cache_free(LMCache * c) {
    if (c->buf) {
        ggml_backend_buffer_free(c->buf);
    }
    if (c->ctx) {
        ggml_free(c->ctx);
    }
    *c = {};
}

// Allocate the cache of n_sets empty sequences of at most max_seq tokens
static bool lm_cache_alloc(const LM * m, LMCache * c, int n_sets, int max_seq) {
    const Qwen35Config &    cfg = m->tower.cfg;
    struct ggml_init_params p   = { ggml_tensor_overhead() * m->layout.size() * 2 * (1 + (size_t) n_sets), NULL, true };
    *c                          = {};
    c->ctx                      = ggml_init(p);
    c->n_sets                   = n_sets;
    c->max_seq                  = max_seq;
    c->pos.assign(n_sets, 0);
    for (int layer : m->layout) {
        const Qwen35Layer & l    = m->tower.layers[layer];
        Qwen35Slot          slot = {};
        if (l.q) {
            slot.k = ggml_new_tensor_4d(c->ctx, GGML_TYPE_F16, cfg.head_dim, max_seq, cfg.n_kv_heads, n_sets);
            slot.v = ggml_new_tensor_4d(c->ctx, GGML_TYPE_F16, cfg.head_dim, max_seq, cfg.n_kv_heads, n_sets);
        } else {
            slot.conv = ggml_new_tensor_3d(c->ctx, GGML_TYPE_F32, l.conv->ne[0] - 1, l.conv->ne[1], n_sets);
            slot.delta =
                ggml_new_tensor_4d(c->ctx, GGML_TYPE_F32, cfg.gdn_head_dim, cfg.gdn_head_dim, cfg.gdn_heads, n_sets);
        }
        c->slots.push_back(slot);
    }
    c->views.resize(n_sets);
    for (int set = 0; set < n_sets; set++) {
        for (const Qwen35Slot & slot : c->slots) {
            for (struct ggml_tensor * t : { slot.k, slot.v, slot.conv, slot.delta }) {
                if (t) {
                    // the sets are the last dimension of the tensor
                    const int    last = ggml_n_dims(t) - 1;
                    const size_t at   = (size_t) set * t->nb[last];
                    c->views[set].push_back(
                        ggml_view_3d(c->ctx, t, t->ne[0], t->ne[1], last == 3 ? t->ne[2] : 1, t->nb[1], t->nb[2], at));
                }
            }
        }
    }
    c->buf = ggml_backend_alloc_ctx_tensors(c->ctx, m->backend);
    if (!c->buf) {
        fprintf(stderr, "[LM] FATAL: failed to allocate the cache\n");
        return false;
    }
    // Zero states, and finite values under the masked tail of the attention window
    ggml_backend_buffer_clear(c->buf, 0);
    fprintf(stderr, "[LM] Cache: %d sets x %zu slots, max_seq=%d, %.1f MB\n", n_sets, c->slots.size(), max_seq,
            (float) ggml_backend_buffer_get_size(c->buf) / (1024 * 1024));
    return true;
}

// Empty one set: zero GDN states. The K/V rows past the position are masked.
static void lm_cache_reset(LMCache * c, int set) {
    for (Qwen35Slot & slot : c->slots) {
        if (slot.conv) {
            ggml_backend_tensor_memset(slot.conv, 0, (size_t) set * slot.conv->nb[2], slot.conv->nb[2]);
            ggml_backend_tensor_memset(slot.delta, 0, (size_t) set * slot.delta->nb[3], slot.delta->nb[3]);
        }
    }
    c->pos[set] = 0;
}

// Replicate one set into another, position included: a prefix shared by several
// sequences prefills once
static void lm_cache_copy(LMCache * c, int src, int dst) {
    for (size_t i = 0; i < c->views[src].size(); i++) {
        ggml_backend_tensor_copy(c->views[src][i], c->views[dst][i]);
    }
    c->pos[dst] = c->pos[src];
}

// Graph building
// Loop boundary: state [H, X] decayed, its component along write removed, plus write
static struct ggml_tensor * lm_inject(struct ggml_context * ctx,
                                      const LM *            m,
                                      struct ggml_tensor *  state,
                                      struct ggml_tensor *  write) {
    struct ggml_tensor * kept  = ggml_mul(ctx, state, m->loop_decay);
    struct ggml_tensor * along = ggml_sum_rows(ctx, ggml_mul(ctx, kept, write));  // [1, X]
    struct ggml_tensor * norm  = ggml_scale_bias(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, write)), 1.0f, m->ortho_eps);
    kept                       = ggml_sub(ctx, kept, ggml_mul(ctx, write, ggml_div(ctx, along, norm)));
    return ggml_add(ctx, kept, write);
}

// The visits of the layers with the loop boundary: embeddings [H, X] -> hidden [H, X] before
// the final norm. initial: the initial loop state of each column [H, X]. slots: the cache
// slot of each visit, or NULL for a whole sequence without cache.
static struct ggml_tensor * lm_layers(struct ggml_context * ctx,
                                      const LM *            m,
                                      struct ggml_tensor *  x,
                                      struct ggml_tensor *  initial,
                                      const Qwen35Run &     r,
                                      const Qwen35Slot *    slots) {
    struct ggml_tensor * write = NULL;
    for (size_t visit = 0; visit < m->layout.size(); visit++) {
        // the loop boundary opens every visit of the core
        if (m->layout[visit] == m->prelude) {
            if (!write) {
                write = ggml_mul(ctx, ggml_mul_mat(ctx, m->loop_proj, x), m->loop_scale);
                x     = initial;
            }
            x = lm_inject(ctx, m, x, write);
        }
        x = qwen35_layer(ctx, m->tower, m->layout[visit], x, r, slots ? &slots[visit] : NULL);
    }
    return x;
}

// Initial loop state of the positions up to `positions`: the generator fills whole rows,
// by blocks
static void lm_initial_rows(LM * m, int positions) {
    const int H = m->tower.cfg.hidden_size;
    while (m->initial_state.size() < (size_t) positions * H) {
        const size_t row = m->initial_state.size();
        m->initial_state.resize(row + H);
        for (int i = 0; i < H; i++) {
            m->initial_state[row + i] = torch_cpu_uniform(m->initial_engine);
        }
        for (int i = 0; i < H; i += LM_NORMAL_BLOCK) {
            torch_cpu_normal_fill_16(m->initial_state.data() + row + i);
        }
        for (int i = 0; i < H; i++) {
            m->initial_state[row + i] /= sqrtf((float) H);
        }
    }
}

// T tokens of N sequences -> logits [rows, N] of their last tokens over the head rows
// [row0, row0 + rows). Fills the inputs of g.
static void lm_build_graph(struct ggml_context * ctx,
                           LM *                  m,
                           const LMCache *       cache,
                           LMGraph *             g,
                           const Qwen35Run &     shape) {
    const int64_t H = m->tower.cfg.hidden_size, T = shape.T, N = shape.N, X = T * N;
    g->gf        = ggml_new_graph_custom(ctx, LM_GRAPH_NODES, false);
    g->tokens    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, X);
    g->positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, X);
    g->kv_rows   = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, T, 1, N);
    g->mask      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, shape.n_kv, T, 1, N);
    g->initial   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, X);
    for (struct ggml_tensor * t : { g->tokens, g->positions, g->kv_rows, g->mask, g->initial }) {
        ggml_set_input(t);
    }
    Qwen35Run r = shape;
    r.positions = g->positions;
    r.mask      = g->mask;
    r.kv_rows   = g->kv_rows;
    r.gf        = g->gf;

    struct ggml_tensor * x =
        lm_layers(ctx, m, ggml_get_rows(ctx, m->embed, g->tokens), g->initial, r, cache->slots.data());
    x = qwen35_norm(ctx, x, m->tower.norm, m->tower.cfg.rms_norm_eps);

    // last token of each sequence, then the window of the head
    x = ggml_cont(ctx, ggml_view_2d(ctx, x, H, N, x->nb[1] * T, (size_t) (T - 1) * x->nb[1]));
    struct ggml_tensor * head =
        ggml_view_2d(ctx, m->embed, H, g->key_rows, m->embed->nb[1], (size_t) g->key_row0 * m->embed->nb[1]);
    g->logits = ggml_mul_mat(ctx, head, x);
    ggml_set_output(g->logits);
    ggml_build_forward_expand(g->gf, g->logits);
}

// Eval API: append T tokens to each of the N consecutive sets from set0 (ids [T] per set,
// set after set) and write the logits of their last tokens over the vocabulary window
// [row0, row0 + rows): [N, rows] flat. Returns false on error.
static bool
lm_eval(LM * m, LMCache * cache, const int32_t * ids, int T, int N, int set0, int row0, int rows, float * logits) {
    const int H = m->tower.cfg.hidden_size, X = T * N;
    int       longest = 0;
    for (int s = 0; s < N; s++) {
        longest = cache->pos[set0 + s] + T > longest ? cache->pos[set0 + s] + T : longest;
    }
    if (longest > cache->max_seq) {
        fprintf(stderr, "[LM] Sequence of %d tokens exceeds max_seq %d\n", longest, cache->max_seq);
        return false;
    }
    const int padded = (int) GGML_PAD(longest, LM_KV_PAD);
    const int n_kv   = padded < cache->max_seq ? padded : cache->max_seq;

    LMGraph & g = m->graph;
    if (!g.built || g.key_T != T || g.key_N != N || g.key_set0 != set0 || g.key_n_kv != n_kv || g.key_row0 != row0 ||
        g.key_rows != rows || g.key_cache != cache) {
        static_graph_release(&g.graph, m->sched);
        g.built         = false;
        g.key_T         = T;
        g.key_N         = N;
        g.key_set0      = set0;
        g.key_n_kv      = n_kv;
        g.key_row0      = row0;
        g.key_rows      = rows;
        g.key_cache     = cache;
        Qwen35Run shape = {};
        shape.T         = T;
        shape.N         = N;
        shape.set0      = set0;
        shape.n_kv      = n_kv;
        lm_build_graph(graph_arena_begin(&m->arena), m, cache, &g, shape);
        if (!static_graph_alloc(&g.graph, m->backend, m->sched, g.gf)) {
            fprintf(stderr, "[LM] FATAL: graph alloc failed (T=%d, N=%d)\n", T, N);
            return false;
        }
        g.pos_data.resize(X);
        g.rows_data.resize(X);
        g.mask_data.resize((size_t) n_kv * X);
        g.initial_data.resize((size_t) H * X);
        g.built = true;
        fprintf(stderr, "[LM] Graph: %d nodes, T=%d, N=%d, n_kv=%d, head rows=%d\n", ggml_graph_n_nodes(g.gf), T, N,
                n_kv, rows);
    }

    lm_initial_rows(m, longest);

    // token t of sequence s is column t + T*s: its position, its cache row, the keys it may read
    for (int s = 0; s < N; s++) {
        for (int t = 0; t < T; t++) {
            const int x = t + T * s, at = cache->pos[set0 + s] + t;
            g.pos_data[x]  = at;
            g.rows_data[x] = at;
            memcpy(g.initial_data.data() + (size_t) x * H, m->initial_state.data() + (size_t) at * H,
                   (size_t) H * sizeof(float));
            for (int j = 0; j < n_kv; j++) {
                g.mask_data[(size_t) x * n_kv + j] = ggml_fp32_to_fp16(j <= at ? 0.0f : -INFINITY);
            }
        }
    }
    ggml_backend_tensor_set(g.tokens, ids, 0, (size_t) X * sizeof(int32_t));
    ggml_backend_tensor_set(g.positions, g.pos_data.data(), 0, (size_t) X * sizeof(int32_t));
    ggml_backend_tensor_set(g.kv_rows, g.rows_data.data(), 0, (size_t) X * sizeof(int64_t));
    ggml_backend_tensor_set(g.mask, g.mask_data.data(), 0, g.mask_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(g.initial, g.initial_data.data(), 0, g.initial_data.size() * sizeof(float));

    static_graph_compute(&g.graph, m->backend, m->sched, g.gf);
    ggml_backend_tensor_get(g.logits, logits, 0, (size_t) rows * N * sizeof(float));
    for (int s = 0; s < N; s++) {
        cache->pos[set0 + s] += T;
    }
    return true;
}

// Free
static void lm_free(LM * m) {
    static_graph_release(&m->graph.graph, m->sched);
    graph_arena_free(&m->arena);
    ggml_backend_sched_free(m->sched);
    wctx_free(&m->wctx);
    backend_release(BACKEND_LANE_TOKENS);
}
