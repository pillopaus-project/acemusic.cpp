// qwen35.h: Qwen3.5 decoder layers via ggml
//
// One tower is a stack of layers and a final norm. Three layers out of four
// mix tokens with a gated delta network (GDN), the fourth with full attention.
//
// Architecture per layer:
//   RMSNorm -> GDN or attention -> +residual
//   RMSNorm -> gate/up proj -> SwiGLU -> down proj -> +residual
// GDN: qkv proj -> causal depthwise conv -> SiLU -> L2 norm of q, k
//      -> delta rule scan (decay and write strength per head and token)
//      -> RMSNorm per head -> SiLU gate (z proj) -> out proj
// Attention: Q proj (query + output gate per head), K/V proj -> QK-Norm -> RoPE on the
//            first rope_dims of a head -> GQA -> sigmoid gate -> O proj
// Every RMSNorm of a layer multiplies by 1 + weight, the GDN one by its weight.
// Hidden states are [H, S]. Matrices stay in their GGUF type, the small tensors
// are F32 in the form the graph multiplies by.
//
// A layer runs without cache on one whole sequence (the DiT towers) or with a
// cache slot on T new tokens of N sequences (the language model): the columns
// of the hidden state are then token t of sequence s at t + T*s, an attention
// layer appends its K/V rows to the slot and reads the window before them, a
// GDN layer carries its conv tail and its delta state in the slot.

#pragma once
#include "ggml.h"
#include "gguf-weights.h"
#include "weight-ctx.h"
#include "yyjson.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

static const float QWEN35_L2_NORM_EPS = 1e-6f;

struct Qwen35Config {
    int   hidden_size;   // H
    int   n_layers;
    int   n_heads;       // Nh (query heads)
    int   n_kv_heads;    // Nkv (key/value heads, for GQA)
    int   head_dim;      // D
    int   rope_dims;     // rotated dims of a head
    int   gdn_heads;     // Gh
    int   gdn_head_dim;  // Gd
    float rope_theta;
    float rms_norm_eps;
};

struct Qwen35Layer {
    struct ggml_tensor * norm1, *norm2;     // 1 + weight [H]
    struct ggml_tensor * gate, *up, *down;  // MLP
    // Attention (q is NULL in a GDN layer)
    struct ggml_tensor * q, *k, *v, *o;    // [H, 2*Nh*D], [H, Nkv*D], [H, Nkv*D], [Nh*D, H]
    struct ggml_tensor * q_norm, *k_norm;  // 1 + weight [D]
    // GDN
    struct ggml_tensor * qkv, *z, *a, *b, *out;       // [H, 3*Gh*Gd], [H, Gh*Gd], [H, Gh], [H, Gh], [Gh*Gd, H]
    struct ggml_tensor * conv;                        // [taps, 3*Gh*Gd]
    struct ggml_tensor * dt_bias, *decay, *gdn_norm;  // [Gh], -exp(A_log) [Gh], [Gd]
    // Refiner rows the audio tokens read after the mixer (NULL without refiner): per head
    // of the layer's query, [dim, rows, heads] with dim = D or Gd
    struct ggml_tensor * refiner_key, *refiner_value, *refiner_scale;
};

// A low-rank adapter of a projection W: W x + B (A x) * scale. A NULL: none.
struct Qwen35Lora {
    struct ggml_tensor *A, *B;  // [in, rank], [rank, out]
    float               scale;
};

// The adapters of the projections of a layer
struct Qwen35LayerLora {
    Qwen35Lora q, k, v, o;      // attention
    Qwen35Lora qkv, z, out;     // GDN
    Qwen35Lora gate, up, down;  // MLP
};

// The cache of one layer visit, n_sets sequences side by side
struct Qwen35Slot {
    struct ggml_tensor *k, *v;         // attention: F16 [D, max_seq, Nkv, n_sets]
    struct ggml_tensor *conv, *delta;  // GDN: F32 [taps-1, 3*Gh*Gd, n_sets], [Gd, Gd, Gh, n_sets]
};

// How a graph runs its layers
struct Qwen35Run {
    int64_t                 T, N;       // tokens per sequence, sequences
    struct ggml_tensor *    positions;  // I32 [T*N]
    struct ggml_tensor *    mask;       // F16 [keys, T, 1, N] or NULL
    // without cache
    struct ggml_tensor *    reverse;      // I32 [T], the token order reversed: every second GDN scans backwards
    int64_t                 audio_start;  // first token that reads the refiner rows
    // with cache
    struct ggml_cgraph *    gf;       // receives the cache writes
    struct ggml_tensor *    kv_rows;  // I64 [T, 1, N]: cache row of each new token
    int64_t                 set0;     // first of the N consecutive cache sets
    int64_t                 n_kv;     // attention window read from the cache
    // adapters, one per layer of the tower, or NULL
    const Qwen35LayerLora * lora;
};

struct Qwen35Tower {
    Qwen35Config             cfg;
    std::vector<Qwen35Layer> layers;
    struct ggml_tensor *     norm;            // 1 + weight [H]
    struct ggml_tensor *     zero_state;      // initial GDN state [Gd, Gd, Gh]
    bool                     use_flash_attn;  // the fused attention kernel, else matmul and softmax in F32
    // Clamp the values the attention reads in F16 to its range. The hidden states stay F32
    // and are left alone: those of the lyric encoder exceed the F16 range by design.
    bool                     clamp_fp16;
};

static const float QWEN35_FP16_MAX = 65504.0f;

// Loading
// Values of a tensor of the GGUF as float32, from the type it ships in: n values from the
// row-aligned byte offset
static void qwen35_read_f32(const GGUFModel & gf, const char * name, size_t offset, float * dst, int64_t n) {
    const struct ggml_tensor * src  = ggml_get_tensor(gf.meta, name);
    const uint8_t *            data = (const uint8_t *) gf_get_data(gf, name) + offset;
    if (src->type == GGML_TYPE_F32) {
        memcpy(dst, data, (size_t) n * sizeof(float));
    } else {
        ggml_get_type_traits(src->type)->to_float(data, dst, n);
    }
}

// The config of a tower from its json object (text_config of a Qwen3.5 checkpoint)
static Qwen35Config qwen35_config(yyjson_val * spec) {
    auto num = [&](yyjson_val * obj, const char * key) {
        yyjson_val * v = yyjson_obj_get(obj, key);
        if (!v || !yyjson_is_num(v)) {
            fprintf(stderr, "[Qwen35] FATAL: config has no numeric %s\n", key);
            exit(1);
        }
        return yyjson_get_num(v);
    };
    yyjson_val * rope = yyjson_obj_get(spec, "rope_parameters");
    Qwen35Config c;
    c.hidden_size  = (int) num(spec, "hidden_size");
    c.n_layers     = (int) num(spec, "num_hidden_layers");
    c.n_heads      = (int) num(spec, "num_attention_heads");
    c.n_kv_heads   = (int) num(spec, "num_key_value_heads");
    c.head_dim     = (int) num(spec, "head_dim");
    c.rope_dims    = (int) (num(spec, "head_dim") * num(rope, "partial_rotary_factor"));
    c.gdn_heads    = (int) num(spec, "linear_num_value_heads");
    c.gdn_head_dim = (int) num(spec, "linear_key_head_dim");
    c.rope_theta   = (float) num(rope, "rope_theta");
    c.rms_norm_eps = (float) num(spec, "rms_norm_eps");
    return c;
}

static float qwen35_identity(float w) {
    return w;
}

static float qwen35_one_plus(float w) {
    return 1.0f + w;
}

static float qwen35_neg_exp(float w) {
    return -expf(w);
}

// Small tensor converted to F32 at load, each value through map
static struct ggml_tensor * qwen35_load_f32(WeightCtx *         wctx,
                                            const GGUFModel &   gf,
                                            const std::string & name,
                                            float (*map)(float)) {
    struct ggml_tensor * src = ggml_get_tensor(gf.meta, name.c_str());
    if (!src) {
        fprintf(stderr, "[GGUF] FATAL: tensor '%s' not found\n", name.c_str());
        exit(1);
    }
    const int64_t n   = ggml_nelements(src);
    auto          buf = std::make_unique<float[]>((size_t) n);
    qwen35_read_f32(gf, name.c_str(), 0, buf.get(), n);
    for (int64_t i = 0; i < n; i++) {
        buf[i] = map(buf[i]);
    }
    // a kernel (C, 1, taps) is [taps, C], every other tensor is a vector
    struct ggml_tensor * t = ggml_n_dims(src) > 1 ?
                                 ggml_new_tensor_2d(wctx->ctx, GGML_TYPE_F32, src->ne[0], src->ne[2]) :
                                 ggml_new_tensor_1d(wctx->ctx, GGML_TYPE_F32, n);
    wctx->pending.push_back({ t, buf.get(), (size_t) n * sizeof(float), 0 });
    wctx->staging.push_back(std::move(buf));
    return t;
}

// Refiner rows (rows, heads*dim) -> F32 [dim, rows, heads]
static struct ggml_tensor * qwen35_load_refiner(WeightCtx *         wctx,
                                                const GGUFModel &   gf,
                                                const std::string & name,
                                                int64_t             dim) {
    struct ggml_tensor * src   = ggml_get_tensor(gf.meta, name.c_str());
    const int64_t        width = src->ne[0], rows = src->ne[1], heads = width / dim;
    auto                 flat = std::make_unique<float[]>((size_t) (width * rows));
    auto                 buf  = std::make_unique<float[]>((size_t) (width * rows));
    qwen35_read_f32(gf, name.c_str(), 0, flat.get(), width * rows);
    for (int64_t h = 0; h < heads; h++) {
        for (int64_t r = 0; r < rows; r++) {
            memcpy(buf.get() + (h * rows + r) * dim, flat.get() + (r * heads + h) * dim, (size_t) dim * sizeof(float));
        }
    }
    struct ggml_tensor * t = ggml_new_tensor_3d(wctx->ctx, GGML_TYPE_F32, dim, rows, heads);
    wctx->pending.push_back({ t, buf.get(), (size_t) (width * rows) * sizeof(float), 0 });
    wctx->staging.push_back(std::move(buf));
    return t;
}

// prefix: "model.transformer." for layers.N..., norm: name of the final norm weight
static void qwen35_load_tower(Qwen35Tower *       t,
                              WeightCtx *         wctx,
                              const GGUFModel &   gf,
                              const std::string & prefix,
                              const std::string & norm) {
    const Qwen35Config & c = t->cfg;
    t->layers.resize(c.n_layers);
    for (int i = 0; i < c.n_layers; i++) {
        Qwen35Layer & l = t->layers[i];
        std::string   p = prefix + "layers." + std::to_string(i) + ".";
        l               = {};
        l.norm1         = qwen35_load_f32(wctx, gf, p + "input_layernorm.weight", qwen35_one_plus);
        l.norm2         = qwen35_load_f32(wctx, gf, p + "post_attention_layernorm.weight", qwen35_one_plus);
        l.gate          = gf_load_tensor(wctx, gf, p + "mlp.gate_proj.weight");
        l.up            = gf_load_tensor(wctx, gf, p + "mlp.up_proj.weight");
        l.down          = gf_load_tensor(wctx, gf, p + "mlp.down_proj.weight");
        if (gguf_find_tensor(gf.gguf, (p + "self_attn.q_proj.weight").c_str()) >= 0) {
            l.q      = gf_load_tensor(wctx, gf, p + "self_attn.q_proj.weight");
            l.k      = gf_load_tensor(wctx, gf, p + "self_attn.k_proj.weight");
            l.v      = gf_load_tensor(wctx, gf, p + "self_attn.v_proj.weight");
            l.o      = gf_load_tensor(wctx, gf, p + "self_attn.o_proj.weight");
            l.q_norm = qwen35_load_f32(wctx, gf, p + "self_attn.q_norm.weight", qwen35_one_plus);
            l.k_norm = qwen35_load_f32(wctx, gf, p + "self_attn.k_norm.weight", qwen35_one_plus);
        } else {
            p += "linear_attn.";
            l.qkv      = gf_load_tensor(wctx, gf, p + "in_proj_qkv.weight");
            l.z        = gf_load_tensor(wctx, gf, p + "in_proj_z.weight");
            l.a        = gf_load_tensor(wctx, gf, p + "in_proj_a.weight");
            l.b        = gf_load_tensor(wctx, gf, p + "in_proj_b.weight");
            l.out      = gf_load_tensor(wctx, gf, p + "out_proj.weight");
            l.conv     = qwen35_load_f32(wctx, gf, p + "conv1d.weight", qwen35_identity);
            l.dt_bias  = qwen35_load_f32(wctx, gf, p + "dt_bias", qwen35_identity);
            l.decay    = qwen35_load_f32(wctx, gf, p + "A_log", qwen35_neg_exp);
            l.gdn_norm = qwen35_load_f32(wctx, gf, p + "norm.weight", qwen35_identity);
        }
        p = prefix + "layers." + std::to_string(i) + ".";
        if (gguf_find_tensor(gf.gguf, (p + "refiner_key").c_str()) >= 0) {
            const int64_t dim = l.q ? c.head_dim : c.gdn_head_dim;
            l.refiner_key     = qwen35_load_refiner(wctx, gf, p + "refiner_key", dim);
            l.refiner_value   = qwen35_load_refiner(wctx, gf, p + "refiner_value", dim);
            l.refiner_scale   = gf_load_tensor(wctx, gf, p + "refiner_scale");
        }
    }
    t->norm = qwen35_load_f32(wctx, gf, norm, qwen35_one_plus);

    // Every GDN scan starts from an all-zero state
    const size_t n = (size_t) c.gdn_head_dim * c.gdn_head_dim * c.gdn_heads;
    t->zero_state  = ggml_new_tensor_3d(wctx->ctx, GGML_TYPE_F32, c.gdn_head_dim, c.gdn_head_dim, c.gdn_heads);
    auto zeros     = std::make_unique<float[]>(n);
    wctx->pending.push_back({ t->zero_state, zeros.get(), n * sizeof(float), 0 });
    wctx->staging.push_back(std::move(zeros));
}

// Graph building
// W x, plus the adapter of W when there is one
static struct ggml_tensor * qwen35_linear(struct ggml_context * ctx,
                                          struct ggml_tensor *  w,
                                          struct ggml_tensor *  x,
                                          const Qwen35Lora *    a) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (!a || !a->A) {
        return y;
    }
    return ggml_add(ctx, y, ggml_scale(ctx, ggml_mul_mat(ctx, a->B, ggml_mul_mat(ctx, a->A, x)), a->scale));
}

static struct ggml_tensor * qwen35_norm(struct ggml_context * ctx,
                                        struct ggml_tensor *  x,
                                        struct ggml_tensor *  w,
                                        float                 eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// The N consecutive sets of a cache tensor from set0
static struct ggml_tensor * qwen35_sets(struct ggml_context * ctx,
                                        struct ggml_tensor *  t,
                                        int64_t               rows,
                                        const Qwen35Run &     r) {
    return ggml_view_4d(ctx, t, t->ne[0], rows, t->ne[2], r.N, t->nb[1], t->nb[2], t->nb[3],
                        (size_t) r.set0 * t->nb[3]);
}

// Scaled dot product attention: q [D, T, heads, N], k and v [D, keys, kv heads, N], each kv
// head serving a block of consecutive heads -> [D, heads, T, N]. mask: F16 [keys, T, 1, N] or NULL.
static struct ggml_tensor * qwen35_attend(struct ggml_context * ctx,
                                          const Qwen35Tower &   t,
                                          struct ggml_tensor *  q,
                                          struct ggml_tensor *  k,
                                          struct ggml_tensor *  v,
                                          struct ggml_tensor *  mask,
                                          float                 scale) {
    if (t.use_flash_attn) {
        // the kernel reads K and V in F16 and the permuted Q in place
        k                         = k->type == GGML_TYPE_F16 ? k : ggml_cast(ctx, k, GGML_TYPE_F16);
        v                         = v->type == GGML_TYPE_F16 ? v : ggml_cast(ctx, v, GGML_TYPE_F16);
        struct ggml_tensor * attn = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        return attn;
    }
    struct ggml_tensor * scores = ggml_mul_mat(ctx, k, ggml_cont(ctx, q));
    scores                      = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
    struct ggml_tensor * out    = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), scores);
    return ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
}

// Gated attention with grouped key/value heads: x [H, T*N] -> [H, T*N]
static struct ggml_tensor * qwen35_attention(struct ggml_context * ctx,
                                             const Qwen35Tower &   t,
                                             const Qwen35Layer &   l,
                                             struct ggml_tensor *  x,
                                             const Qwen35Run &     r,
                                             const Qwen35Slot *    slot,
                                             struct ggml_tensor ** query) {  // rotated q [Nh*D, T*N]
    const Qwen35Config &    c = t.cfg;
    const Qwen35LayerLora * a = r.lora ? &r.lora[&l - t.layers.data()] : NULL;
    const int64_t           X = x->ne[1], D = c.head_dim;
    // per head: D query values, then D values of the output gate
    struct ggml_tensor * qg = ggml_reshape_3d(ctx, qwen35_linear(ctx, l.q, x, a ? &a->q : NULL), 2 * D, c.n_heads, X);
    struct ggml_tensor * q  = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, c.n_heads, X, qg->nb[1], qg->nb[2], 0));
    struct ggml_tensor * gate =
        ggml_cont(ctx, ggml_view_3d(ctx, qg, D, c.n_heads, X, qg->nb[1], qg->nb[2], D * qg->nb[0]));
    struct ggml_tensor * k = ggml_reshape_3d(ctx, qwen35_linear(ctx, l.k, x, a ? &a->k : NULL), D, c.n_kv_heads, X);
    struct ggml_tensor * v = ggml_reshape_3d(ctx, qwen35_linear(ctx, l.v, x, a ? &a->v : NULL), D, c.n_kv_heads, X);
    q                      = qwen35_norm(ctx, q, l.q_norm, c.rms_norm_eps);
    k                      = qwen35_norm(ctx, k, l.k_norm, c.rms_norm_eps);
    q = ggml_rope_ext(ctx, q, r.positions, NULL, c.rope_dims, GGML_ROPE_TYPE_NEOX, 0, c.rope_theta, 1.0f, 0.0f, 1.0f,
                      0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, r.positions, NULL, c.rope_dims, GGML_ROPE_TYPE_NEOX, 0, c.rope_theta, 1.0f, 0.0f, 1.0f,
                      0.0f, 0.0f);
    *query = ggml_reshape_2d(ctx, q, D * c.n_heads, X);
    if (t.clamp_fp16) {
        k = ggml_clamp(ctx, k, -QWEN35_FP16_MAX, QWEN35_FP16_MAX);
        v = ggml_clamp(ctx, v, -QWEN35_FP16_MAX, QWEN35_FP16_MAX);
    }

    // [D, heads, T, N] -> [D, T, heads, N]
    q = ggml_permute(ctx, ggml_reshape_4d(ctx, q, D, c.n_heads, r.T, r.N), 0, 2, 1, 3);
    k = ggml_permute(ctx, ggml_reshape_4d(ctx, k, D, c.n_kv_heads, r.T, r.N), 0, 2, 1, 3);
    v = ggml_permute(ctx, ggml_reshape_4d(ctx, v, D, c.n_kv_heads, r.T, r.N), 0, 2, 1, 3);
    if (slot) {
        // The fresh rows land at the positions kv_rows carries: destinations travel as data
        // and the topology holds across decode steps. The window read back is padded, the
        // mask hides its tail.
        ggml_build_forward_expand(r.gf, ggml_set_rows(ctx, qwen35_sets(ctx, slot->k, slot->k->ne[1], r), k, r.kv_rows));
        ggml_build_forward_expand(r.gf, ggml_set_rows(ctx, qwen35_sets(ctx, slot->v, slot->v->ne[1], r), v, r.kv_rows));
        k = qwen35_sets(ctx, slot->k, r.n_kv, r);
        v = qwen35_sets(ctx, slot->v, r.n_kv, r);
    }
    struct ggml_tensor * attn = qwen35_attend(ctx, t, q, k, v, r.mask, 1.0f / sqrtf((float) D));
    attn                      = ggml_reshape_2d(ctx, attn, D * c.n_heads, X);
    attn                      = ggml_mul(ctx, attn, ggml_sigmoid(ctx, ggml_reshape_2d(ctx, gate, D * c.n_heads, X)));
    return qwen35_linear(ctx, l.o, attn, a ? &a->o : NULL);
}

// Gated delta network: x [H, T*N] -> [H, T*N], causal in the order of the tokens
static struct ggml_tensor * qwen35_gdn(struct ggml_context * ctx,
                                       const Qwen35Tower &   t,
                                       const Qwen35Layer &   l,
                                       struct ggml_tensor *  x,
                                       const Qwen35Run &     r,
                                       const Qwen35Slot *    slot,
                                       struct ggml_tensor ** query) {  // q after the SiLU [Gh*Gd, T*N]
    const Qwen35Config &    c = t.cfg;
    const Qwen35LayerLora * a = r.lora ? &r.lora[&l - t.layers.data()] : NULL;
    const int64_t           X = x->ne[1], D = c.gdn_head_dim, G = c.gdn_heads, taps = l.conv->ne[0];
    const int64_t           C = l.conv->ne[1];

    // q, k, v channels through the causal depthwise conv and SiLU: [3*G*D, T*N]. The conv
    // reads [taps-1 + T, C, N]: the tail of the previous tokens, zeros without cache.
    struct ggml_tensor * qkv = ggml_reshape_3d(ctx, qwen35_linear(ctx, l.qkv, x, a ? &a->qkv : NULL), C, r.T, r.N);
    qkv                      = ggml_cont(ctx, ggml_permute(ctx, qkv, 1, 0, 2, 3));  // [T, C, N]
    struct ggml_tensor * state;
    if (slot) {
        struct ggml_tensor * tail = ggml_view_3d(ctx, slot->conv, taps - 1, C, r.N, slot->conv->nb[1],
                                                 slot->conv->nb[2], (size_t) r.set0 * slot->conv->nb[2]);
        qkv                       = ggml_concat(ctx, tail, qkv, 0);
        ggml_build_forward_expand(
            r.gf,
            ggml_cpy(ctx, ggml_view_3d(ctx, qkv, taps - 1, C, r.N, qkv->nb[1], qkv->nb[2], (size_t) r.T * qkv->nb[0]),
                     tail));
        state = qwen35_sets(ctx, slot->delta, D, r);
    } else {
        qkv   = ggml_pad_ext(ctx, qkv, (int) taps - 1, 0, 0, 0, 0, 0, 0, 0);
        state = ggml_reshape_4d(ctx, t.zero_state, D, D, G, 1);
    }
    qkv    = ggml_silu(ctx, ggml_ssm_conv(ctx, qkv, l.conv));  // [C, T, N]
    *query = ggml_view_2d(ctx, qkv, G * D, X, qkv->nb[1], 0);
    qkv    = ggml_reshape_3d(ctx, qkv, D, C / D, X);

    // q and k are unit vectors per head; v is read as is
    struct ggml_tensor * unit = ggml_l2_norm(ctx, qkv, QWEN35_L2_NORM_EPS);
    const size_t         nb = qkv->nb[0], row = (size_t) C * nb;
    struct ggml_tensor * q = ggml_view_4d(ctx, unit, D, G, r.T, r.N, D * nb, row, row * r.T, 0);
    struct ggml_tensor * k = ggml_view_4d(ctx, unit, D, G, r.T, r.N, D * nb, row, row * r.T, (size_t) (G * D) * nb);
    struct ggml_tensor * v = ggml_view_4d(ctx, qkv, D, G, r.T, r.N, D * nb, row, row * r.T, (size_t) (2 * G * D) * nb);

    // per head and token: log decay of the state and write strength
    struct ggml_tensor * g    = ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, l.a, x), l.dt_bias));
    g                         = ggml_reshape_4d(ctx, ggml_mul(ctx, g, l.decay), 1, G, r.T, r.N);
    struct ggml_tensor * beta = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.b, x)), 1, G, r.T, r.N);

    // the scan returns the T*N output rows followed by the final state of each sequence
    struct ggml_tensor * scan = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, NULL, NULL, NULL, NULL, false);
    if (slot) {
        struct ggml_tensor * last =
            ggml_view_4d(ctx, scan, D, D, G, r.N, D * nb, D * D * nb, D * D * G * nb, (size_t) (X * D * G) * nb);
        ggml_build_forward_expand(r.gf, ggml_cpy(ctx, last, state));
    }
    struct ggml_tensor * out = ggml_reshape_3d(ctx, ggml_view_2d(ctx, scan, D * G, X, scan->nb[1], 0), D, G, X);

    out                    = ggml_mul(ctx, ggml_rms_norm(ctx, out, c.rms_norm_eps), l.gdn_norm);
    struct ggml_tensor * z = ggml_reshape_3d(ctx, qwen35_linear(ctx, l.z, x, a ? &a->z : NULL), D, G, X);
    out                    = ggml_mul(ctx, out, ggml_silu(ctx, z));
    return qwen35_linear(ctx, l.out, ggml_reshape_2d(ctx, out, D * G, X), a ? &a->out : NULL);
}

// The tokens from audio_start on add the refiner rows they attend to with the layer's own
// query, scaled: mixed [H, S] -> [H, S]
static struct ggml_tensor * qwen35_refiner(struct ggml_context * ctx,
                                           const Qwen35Tower &   t,
                                           const Qwen35Layer &   l,
                                           struct ggml_tensor *  query,  // [heads*dim, S]
                                           struct ggml_tensor *  mixed,
                                           const Qwen35Run &     r) {
    const int64_t        H = mixed->ne[0], A = mixed->ne[1] - r.audio_start, dim = l.refiner_key->ne[0];
    struct ggml_tensor * q = ggml_cont(ctx, ggml_view_2d(ctx, query, H, A, query->nb[1], r.audio_start * query->nb[1]));
    q                      = ggml_permute(ctx, ggml_reshape_3d(ctx, q, dim, H / dim, A), 0, 2, 1, 3);
    struct ggml_tensor * d = qwen35_attend(ctx, t, q, l.refiner_key, l.refiner_value, NULL, 1.0f / sqrtf((float) dim));
    d                      = ggml_mul(ctx, ggml_reshape_2d(ctx, d, H, A), l.refiner_scale);
    struct ggml_tensor * head = ggml_view_2d(ctx, mixed, H, r.audio_start, mixed->nb[1], 0);
    struct ggml_tensor * tail = ggml_view_2d(ctx, mixed, H, A, mixed->nb[1], r.audio_start * mixed->nb[1]);
    return ggml_concat(ctx, head, ggml_add(ctx, tail, d), 1);
}

// Layer i: x [H, T*N] -> [H, T*N], on the cache slot of this visit or without cache (NULL)
static struct ggml_tensor * qwen35_layer(struct ggml_context * ctx,
                                         const Qwen35Tower &   t,
                                         int                   i,
                                         struct ggml_tensor *  x,
                                         const Qwen35Run &     r,
                                         const Qwen35Slot *    slot) {
    const Qwen35Config & c = t.cfg;
    const Qwen35Layer &  l = t.layers[i];
    struct ggml_tensor * h = qwen35_norm(ctx, x, l.norm1, c.rms_norm_eps);
    struct ggml_tensor * query;
    if (l.q) {
        h = qwen35_attention(ctx, t, l, h, r, slot, &query);
    } else if (r.reverse && i % 2) {
        h     = ggml_get_rows(ctx, qwen35_gdn(ctx, t, l, ggml_get_rows(ctx, h, r.reverse), r, slot, &query), r.reverse);
        query = ggml_get_rows(ctx, query, r.reverse);
    } else {
        h = qwen35_gdn(ctx, t, l, h, r, slot, &query);
    }
    if (l.refiner_key) {
        h = qwen35_refiner(ctx, t, l, query, h, r);
    }
    x                         = ggml_add(ctx, x, h);
    h                         = qwen35_norm(ctx, x, l.norm2, c.rms_norm_eps);
    const Qwen35LayerLora * a = r.lora ? &r.lora[i] : NULL;
    h                         = ggml_swiglu_split(ctx, qwen35_linear(ctx, l.gate, h, a ? &a->gate : NULL),
                                                  qwen35_linear(ctx, l.up, h, a ? &a->up : NULL));
    return ggml_add(ctx, x, qwen35_linear(ctx, l.down, h, a ? &a->down : NULL));
}

// One whole sequence through every layer and the final norm, without cache: x [H, S] -> [H, S].
// mask: F16 [S, S] or NULL. reverse and audio_start as in Qwen35Run.
static struct ggml_tensor * qwen35_tower(struct ggml_context * ctx,
                                         const Qwen35Tower &   t,
                                         struct ggml_tensor *  x,
                                         struct ggml_tensor *  positions,
                                         struct ggml_tensor *  mask,
                                         struct ggml_tensor *  reverse,
                                         int64_t               audio_start) {
    Qwen35Run r   = {};
    r.T           = x->ne[1];
    r.N           = 1;
    r.positions   = positions;
    r.mask        = mask;
    r.reverse     = reverse;
    r.audio_start = audio_start;
    for (int i = 0; i < t.cfg.n_layers; i++) {
        x = qwen35_layer(ctx, t, i, x, r, NULL);
    }
    return qwen35_norm(ctx, x, t.norm, t.cfg.rms_norm_eps);
}
