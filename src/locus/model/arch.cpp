#include "locus/model/arch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "locus/model/deepseek41.hpp"
#include "locus/model/gguf_load.hpp"
#include "locus/model/gqa_attend.hpp"

namespace locus::model {

namespace {

using namespace load_util;
using backend::Mat;
using backend::Ops;

/**
 * One token's GQA attention (gqa_attend) at position pos over rows t0
 * .. pos of layer l of a quantized cache, whose rows at pos are stored:
 * read as stored where the kernel decodes them in registers (f16,
 * i#1356; q8 / q4, i#1368), else those rows decoded to f32 once. Both
 * give the same values, so the same bits.
 */
void attend_quantized(const kv::PagedKvCache& cache,
                      const kv::PagedKvCache::Seq& seq, std::uint32_t l,
                      std::uint32_t t0, std::uint32_t pos, const float* q,
                      float* out, const Hparams& hp, AttendIsa isa) {
    const std::uint32_t hd = hp.head_dim;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    const std::uint32_t n = pos + 1 - t0;
    const kv::KvType type = cache.geometry().kv_type;
    if (attend_f16_rows(isa, hd)) {
        const auto run = [&](const auto& krow, const auto& vrow) {
            gqa_attend(q, out, hp.n_heads, hd, group, n - 1, hp.kq_scale,
                       krow, vrow, kAttendMinWork, isa);
        };
        switch (type) {
            case kv::KvType::kF16:
                run([&](std::uint32_t t) {
                        return cache.half_row(seq, l, t0 + t, false);
                    },
                    [&](std::uint32_t t) {
                        return cache.half_row(seq, l, t0 + t, true);
                    });
                return;
            case kv::KvType::kQ8:
                run([&](std::uint32_t t) {
                        return KvQ8Row{
                            cache.quant_row(seq, l, t0 + t, false), 0};
                    },
                    [&](std::uint32_t t) {
                        return KvQ8Row{
                            cache.quant_row(seq, l, t0 + t, true), 0};
                    });
                return;
            case kv::KvType::kQ4:
                run([&](std::uint32_t t) {
                        return KvQ4Row{
                            cache.quant_row(seq, l, t0 + t, false), 0};
                    },
                    [&](std::uint32_t t) {
                        return KvQ4Row{
                            cache.quant_row(seq, l, t0 + t, true), 0};
                    });
                return;
            case kv::KvType::kF32:
                break;
        }
    }
    const std::size_t kv_dim = std::size_t{hp.n_kv_heads} * hd;
    std::vector<float> kmat(n * kv_dim), vmat(n * kv_dim);
    for (std::uint32_t t = 0; t < n; ++t) {
        cache.load_row(seq, l, t0 + t, false,
                       {kmat.data() + t * kv_dim, kv_dim});
        cache.load_row(seq, l, t0 + t, true,
                       {vmat.data() + t * kv_dim, kv_dim});
    }
    gqa_attend(
        q, out, hp.n_heads, hd, group, n - 1, hp.kq_scale,
        [&](std::uint32_t t) -> const float* {
            return kmat.data() + t * kv_dim;
        },
        [&](std::uint32_t t) -> const float* {
            return vmat.data() + t * kv_dim;
        },
        kAttendMinWork, isa);
}


// ----------------------------------------------------------------
// llama (dense or Mixtral-style MoE, GQA attention)
// ----------------------------------------------------------------

void llama_hparams(const gguf::GgufFile& g, const std::string& p,
                   Hparams& hp) {
    hp.arch = Arch::kLlama;
    if (hp.n_heads == 0) {
        throw gguf::Error("invalid head configuration");
    }
    // attention.key_length, when given, sets the head size (Mistral
    // Small 3.1: 128, not 5120 / 32), so q is n_heads * head_dim wide.
    const auto klen = g.get_uint(p + "attention.key_length");
    const auto vlen = g.get_uint(p + "attention.value_length");
    if (klen) {
        hp.head_dim = static_cast<std::uint32_t>(*klen);
    } else if (hp.n_embd % hp.n_heads == 0) {
        hp.head_dim = hp.n_embd / hp.n_heads;
    } else {
        throw gguf::Error("invalid head configuration");
    }
    if (hp.head_dim == 0 || (vlen && *vlen != hp.head_dim)) {
        throw gguf::Error("llama: unsupported key/value lengths");
    }
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = hp.n_ff;
    hp.expert_weights_norm = true;  // Mixtral renormalizes
    hp.kq_scale =
        1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

// ----------------------------------------------------------------
// granite (IBM Granite 3.x dense: llama plus four scales)
// ----------------------------------------------------------------

/** Reads a granite scale; a granite file without it is refused, so a
 *  missing key does not run as 1 (a silently wrong model). */
float granite_scale(const gguf::GgufFile& g, const std::string& key) {
    const float v =
        get_float(g, key, std::numeric_limits<float>::quiet_NaN());
    if (!std::isfinite(v) || v <= 0.0f) {
        throw gguf::Error("granite: missing or bad " + key);
    }
    return v;
}

void granite_hparams(const gguf::GgufFile& g, const std::string& p,
                     Hparams& hp) {
    llama_hparams(g, p, hp);
    if (hp.n_expert > 0) {
        // granitemoe is its own arch in GGUF; refuse experts here.
        throw gguf::Error("granite: experts are not supported");
    }
    hp.embd_scale = granite_scale(g, p + "embedding_scale");
    hp.residual_scale = granite_scale(g, p + "residual_scale");
    // The score scale replaces 1 / sqrt(head_dim); the logits are
    // divided by logit_scale, and locus multiplies.
    hp.kq_scale = granite_scale(g, p + "attention.scale");
    hp.logit_scale = 1.0f / granite_scale(g, p + "logit_scale");
}

void llama_attention_tensors(const gguf::GgufFile& g,
                             const std::string& bp,
                             const Hparams& hp,
                             TransformerModel::Layer& lay) {
    const std::uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    const std::uint32_t q_dim = hp.n_heads * hp.head_dim;
    lay.wq = need_mat(g, bp + "attn_q.weight", hp.n_embd, q_dim);
    lay.wk = need_mat(g, bp + "attn_k.weight", hp.n_embd, kv_dim);
    lay.wv = need_mat(g, bp + "attn_v.weight", hp.n_embd, kv_dim);
    lay.wo = need_mat(g, bp + "attn_output.weight", q_dim, hp.n_embd);
}

void llama_attention(const TransformerModel& m,
                     const TransformerModel::Layer& lay,
                     kv::PagedKvCache& cache,
                     kv::PagedKvCache::Seq& seq,
                     TransformerModel::Workspace& ws, std::uint32_t l,
                     std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t hd = hp.head_dim;
    const std::size_t kv_dim =
        static_cast<std::size_t>(hp.n_kv_heads) * hd;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    // n_heads * head_dim, which ws.q (max of it and n_embd) can exceed.
    const std::size_t q_dim = static_cast<std::size_t>(hp.n_heads) * hd;
    const std::span<float> q(ws.q.data(), q_dim);

    // Quantized KV (DESIGN.md R14): compute this position's K/V into
    // scratch, store it quantized, and attend over the stored rows
    // (attend_quantized), with the F32 zero-copy path's arithmetic.
    if (cache.quantized()) {
        std::vector<float> kbuf(kv_dim), vbuf(kv_dim);
        const MatvecJob qkv[] = {{lay.wq, ws.xb, q},
                                 {lay.wk, ws.xb, kbuf},
                                 {lay.wv, ws.xb, vbuf}};
        matvec_mt_group(op, qkv);
        rope_norm(q, hp.n_heads, hd, pos, hp.rope_freq_base,
                  m.rope_factors());
        rope_norm(kbuf, hp.n_kv_heads, hd, pos, hp.rope_freq_base,
                  m.rope_factors());
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        // An F16 cache's device mirror (CUDA, i#1420) holds the same
        // halves, so the GPU attends over the stored values.
        cache.sync_rows(seq, l, pos, 1);
        if (device_gqa_attend(op, cache, seq, l, hp, pos, 1, q.data(),
                              ws.out.data(), q_dim)) {
            return;
        }
        attend_quantized(cache, seq, l, 0, pos, ws.q.data(), ws.out.data(),
                         hp, attend_isa(op));
        return;
    }
    float* krow = cache.k(seq, l, pos);
    float* vrow = cache.v(seq, l, pos);
    const MatvecJob qkv[] = {{lay.wq, ws.xb, q},
                             {lay.wk, ws.xb, {krow, kv_dim}},
                             {lay.wv, ws.xb, {vrow, kv_dim}}};
    matvec_mt_group(op, qkv);
    rope_norm(q, hp.n_heads, hd, pos, hp.rope_freq_base,
              m.rope_factors());
    rope_norm({krow, kv_dim}, hp.n_kv_heads, hd, pos, hp.rope_freq_base,
              m.rope_factors());
    // With a device KV mirror (CUDA, i#466) the attention runs on the
    // GPU over it; the host pool stays the source of truth.
    cache.sync_rows(seq, l, pos, 1);
    if (device_gqa_attend(op, cache, seq, l, hp, pos, 1, q.data(),
                          ws.out.data(), q_dim)) {
        return;
    }
    auto krow_at = [&](std::uint32_t t) -> const float* {
        return cache.k(seq, l, t);
    };
    auto vrow_at = [&](std::uint32_t t) -> const float* {
        return cache.v(seq, l, t);
    };

    gqa_attend(q.data(), ws.out.data(), hp.n_heads, hd, group, pos,
               hp.kq_scale, krow_at, vrow_at, kAttendMinWork,
               attend_isa(op));
}

std::uint32_t llama_kv_dim(const Hparams& hp) {
    return hp.n_kv_heads * hp.head_dim;
}

// ----------------------------------------------------------------
// deepseek2 (MLA latent attention, DeepSeek MoE)
// ----------------------------------------------------------------

void deepseek2_hparams(const gguf::GgufFile& g,
                       const std::string& p, Hparams& hp) {
    hp.arch = Arch::kDeepseek2;
    hp.q_lora_rank = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.q_lora_rank").value_or(0));
    hp.kv_lora_rank = need_uint(g, p + "attention.kv_lora_rank");
    hp.qk_rope_dim = need_uint(g, p + "rope.dimension_count");
    // Newer conversions store per-head dims in *_mla and repurpose
    // key/value_length for the absorbed sizes; prefer the former.
    const std::uint32_t qk = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.key_length_mla")
            .value_or(need_uint(g, p + "attention.key_length")));
    // A rope part past the key length underflowed qk_nope_dim (R01).
    if (hp.qk_rope_dim > qk || hp.qk_rope_dim % 2 != 0) {
        throw gguf::Error("deepseek2: rope.dimension_count is odd or past "
                          "the key length");
    }
    hp.qk_nope_dim = qk - hp.qk_rope_dim;
    hp.v_head_dim = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.value_length_mla")
            .value_or(
                need_uint(g, p + "attention.value_length")));
    hp.head_dim = qk;
    hp.n_expert_shared = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_shared_count").value_or(0));
    hp.n_dense_lead = static_cast<std::uint32_t>(
        g.get_uint(p + "leading_dense_block_count").value_or(0));
    hp.n_ff_exp = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_feed_forward_length")
            .value_or(hp.n_ff));
    hp.expert_weights_scale =
        get_float(g, p + "expert_weights_scale", 1.0f);
    hp.expert_weights_norm =
        g.get_bool(p + "expert_weights_norm").value_or(false);
    hp.gating = static_cast<GatingFunc>(
        g.get_uint(p + "expert_gating_func")
            .value_or(static_cast<std::uint64_t>(
                GatingFunc::kSoftmax)));
    hp.n_group = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_group_count").value_or(1));
    hp.n_group_used = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_group_used_count").value_or(1));
    if (hp.n_group == 0 || hp.n_group_used == 0 ||
        hp.n_group_used > hp.n_group ||
        (hp.n_expert > 0 && hp.n_expert % hp.n_group != 0)) {
        throw gguf::Error("invalid expert group configuration");
    }

    // YARN: frequencies are corrected; the cos/sin mscale cancels
    // for DeepSeek (mscale == mscale_all_dim) and the attention
    // scale carries mscale^2 instead.
    const float factor =
        get_float(g, p + "rope.scaling.factor", 1.0f);
    const float log_mul = get_float(
        g, p + "rope.scaling.yarn_log_multiplier", 0.0f);
    if (g.get_string(p + "rope.scaling.type") == "yarn" &&
        factor > 0.0f) {
        hp.yarn.freq_scale = 1.0f / factor;
        hp.yarn.n_ctx_orig = static_cast<std::uint32_t>(
            g.get_uint(p + "rope.scaling.original_context_length")
                .value_or(hp.n_ctx));
        const float mscale = 1.0f + log_mul * std::log(factor);
        hp.kq_scale =
            mscale * mscale / std::sqrt(static_cast<float>(qk));
    } else {
        hp.kq_scale = 1.0f / std::sqrt(static_cast<float>(qk));
    }
}

void deepseek2_attention_tensors(const gguf::GgufFile& g,
                                 const std::string& bp,
                                 const Hparams& hp,
                                 TransformerModel::Layer& lay) {
    const std::uint32_t qk = hp.qk_nope_dim + hp.qk_rope_dim;
    if (hp.q_lora_rank > 0) {
        lay.wq_a = need_mat(g, bp + "attn_q_a.weight", hp.n_embd,
                            hp.q_lora_rank);
        lay.q_a_norm = need_vec(g, bp + "attn_q_a_norm.weight",
                                hp.q_lora_rank);
        lay.wq_b = need_mat(g, bp + "attn_q_b.weight",
                            hp.q_lora_rank, hp.n_heads * qk);
    } else {
        lay.wq = need_mat(g, bp + "attn_q.weight", hp.n_embd,
                          hp.n_heads * qk);
    }
    lay.wkv_a =
        need_mat(g, bp + "attn_kv_a_mqa.weight", hp.n_embd,
                 hp.kv_lora_rank + hp.qk_rope_dim);
    lay.kv_a_norm = need_vec(g, bp + "attn_kv_a_norm.weight",
                             hp.kv_lora_rank);
    if (g.find_tensor(bp + "attn_kv_b.weight") != nullptr) {
        lay.wkv_b = need_mat(
            g, bp + "attn_kv_b.weight", hp.kv_lora_rank,
            hp.n_heads * (hp.qk_nope_dim + hp.v_head_dim));
    } else {
        // MLA-cache-era split: 3-D per-head tensors, with k_b
        // stored transposed ([rank x nope] per head) so
        // absorption is a plain matvec; v_b matches the fused
        // W_uv slices. Heads are outermost, so flattening ne[1]
        // and ne[2] into rows preserves the memory layout.
        lay.wk_b = need_mat3(g, bp + "attn_k_b.weight",
                             hp.qk_nope_dim, hp.kv_lora_rank,
                             hp.n_heads)
                       .base;
        lay.wk_b.rows = hp.n_heads * hp.kv_lora_rank;
        lay.wv_b = need_mat3(g, bp + "attn_v_b.weight",
                             hp.kv_lora_rank, hp.v_head_dim,
                             hp.n_heads)
                       .base;
        lay.wv_b.rows = hp.n_heads * hp.v_head_dim;
    }
    lay.wo = need_mat(g, bp + "attn_output.weight",
                      hp.n_heads * hp.v_head_dim, hp.n_embd);
}

/**
 * @returns Where this position's cache row is written: the F32 cache
 *     row itself, or, on a quantized cache, ws.mla_cur, which
 *     mla_commit stores through the KV codec (i#63).
 */
float* mla_row(kv::PagedKvCache& cache, const kv::PagedKvCache::Seq& seq,
               std::uint32_t l, std::uint32_t pos,
               TransformerModel::Workspace& ws) {
    if (!cache.quantized()) {
        return cache.k(seq, l, pos);
    }
    ws.mla_cur.assign(cache.geometry().kv_dim, 0.0f);
    return ws.mla_cur.data();
}

/**
 * Points ws.mla_ptr at the layer's rows [0, pos] as the attention reads
 * them: the F32 rows in place, or, on a quantized cache, after storing
 * ws.mla_cur, every row decoded into ws.mla_mat, as the dense quantized
 * path (llama_attention) reads them.
 */
void mla_commit(kv::PagedKvCache& cache, const kv::PagedKvCache::Seq& seq,
                std::uint32_t l, std::uint32_t pos,
                TransformerModel::Workspace& ws) {
    const std::size_t dim = cache.geometry().kv_dim;
    ws.mla_ptr.resize(pos + 1);
    if (!cache.quantized()) {
        for (std::uint32_t t = 0; t <= pos; ++t) {
            ws.mla_ptr[t] = cache.k(seq, l, t);
        }
        return;
    }
    cache.store_row(seq, l, pos, false, ws.mla_cur);
    ws.mla_mat.resize((std::size_t{pos} + 1) * dim);
    for (std::uint32_t t = 0; t <= pos; ++t) {
        float* r = ws.mla_mat.data() + t * dim;
        cache.load_row(seq, l, t, false, {r, dim});
        ws.mla_ptr[t] = r;
    }
}

/** The latent row: rms-normed c_kv followed by the roped shared k_pe. */
void mla_latent(const TransformerModel& m,
                const TransformerModel::Layer& lay,
                TransformerModel::Workspace& ws, std::uint32_t pos,
                float* row) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const std::uint32_t rank = hp.kv_lora_rank;
    const std::uint32_t rope = hp.qk_rope_dim;
    matvec_mt(m.ops(), lay.wkv_a, ws.xb, ws.kv_a);
    rmsnorm({ws.kv_a.data(), rank}, lay.kv_a_norm, hp.rms_eps,
            {row, rank});
    std::copy(ws.kv_a.begin() + rank, ws.kv_a.end(), row + rank);
    rope_norm_yarn({row + rank, rope}, 1, rope, pos,
                   hp.rope_freq_base, hp.yarn);
}

/**
 * MLA attention over the cached latents (ws.mla_ptr, from mla_commit).
 * When sel is non-null only the n_att positions it lists (ascending)
 * are attended (the DSA path); a null sel attends all n_att = pos + 1
 * cached positions, the dense case, bit-identical to the pre-DSA
 * implementation.
 */
void mla_attend(const TransformerModel& m,
                const TransformerModel::Layer& lay,
                TransformerModel::Workspace& ws, std::uint32_t pos,
                const std::uint32_t* sel, std::uint32_t n_att) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t rank = hp.kv_lora_rank;
    const std::uint32_t nope = hp.qk_nope_dim;
    const std::uint32_t rope = hp.qk_rope_dim;
    const std::uint32_t vd = hp.v_head_dim;
    const std::uint32_t qk = nope + rope;

    // Query: direct, or through the compressed q_lora path.
    if (hp.q_lora_rank > 0) {
        matvec_mt(op, lay.wq_a, ws.xb, ws.q_a);
        rmsnorm(ws.q_a, lay.q_a_norm, hp.rms_eps, ws.q_a);
        matvec_mt(op, lay.wq_b, ws.q_a, ws.q);
    } else {
        matvec_mt(op, lay.wq, ws.xb, ws.q);
    }

    for (std::uint32_t h = 0; h < hp.n_heads; ++h) {
        float* qh =
            ws.q.data() + static_cast<std::size_t>(h) * qk;
        rope_norm_yarn({qh + nope, rope}, 1, rope, pos,
                       hp.rope_freq_base, hp.yarn);

        // Weight absorption: q_abs = W_uk_h^T q_nope, so scores
        // are dot products against the cached latents directly.
        // Split-form k_b is already transposed per head.
        if (lay.wk_b.rows > 0) {
            const Mat k_b = mat_rows(lay.wk_b, h * rank, rank);
            op.matvec(k_b, {qh, nope}, ws.q_abs);
        } else {
            const Mat w_uk =
                mat_rows(lay.wkv_b, h * (nope + vd), nope);
            matvec_t(w_uk, {qh, nope}, ws.q_abs);
        }

        std::span<float> att(ws.att.data(), n_att);
        for (std::uint32_t j = 0; j < n_att; ++j) {
            const std::uint32_t t = sel != nullptr ? sel[j] : j;
            const float* ckv = ws.mla_ptr[t];
            float s = 0.0f;
            for (std::uint32_t i = 0; i < rank; ++i) {
                s += ws.q_abs[i] * ckv[i];
            }
            for (std::uint32_t i = 0; i < rope; ++i) {
                s += qh[nope + i] * ckv[rank + i];
            }
            att[j] = s * hp.kq_scale;
        }
        softmax_inplace(att);

        // o_h = W_uv_h (sum_t a_t c_kv(t)).
        std::fill(ws.latent.begin(), ws.latent.end(), 0.0f);
        for (std::uint32_t j = 0; j < n_att; ++j) {
            const std::uint32_t t = sel != nullptr ? sel[j] : j;
            const float* ckv = ws.mla_ptr[t];
            const float a = att[j];
            for (std::uint32_t i = 0; i < rank; ++i) {
                ws.latent[i] += a * ckv[i];
            }
        }
        const Mat w_uv =
            lay.wv_b.rows > 0
                ? mat_rows(lay.wv_b, h * vd, vd)
                : mat_rows(lay.wkv_b, h * (nope + vd) + nope,
                           vd);
        op.matvec(w_uv, ws.latent,
                  {ws.out.data() +
                       static_cast<std::size_t>(h) * vd,
                   vd});
    }
}

void deepseek2_attention(const TransformerModel& m,
                         const TransformerModel::Layer& lay,
                         kv::PagedKvCache& cache,
                         kv::PagedKvCache::Seq& seq,
                         TransformerModel::Workspace& ws,
                         std::uint32_t l, std::uint32_t pos) {
    mla_latent(m, lay, ws, pos, mla_row(cache, seq, l, pos, ws));
    mla_commit(cache, seq, l, pos, ws);
    mla_attend(m, lay, ws, pos, nullptr, pos + 1);
}

std::uint32_t deepseek2_kv_dim(const Hparams& hp) {
    // One latent row per position; the paged cache's V half goes
    // unused (simplicity > 2x space; still ~9x smaller than
    // caching materialized K/V heads).
    return hp.kv_lora_rank + hp.qk_rope_dim;
}

/**
 * GLM-5.2 (DSA): MLA with q_lora + split k_b/v_b and V3-style
 * sigmoid gating -- computationally the deepseek2 stack -- plus
 * the DSA lightning indexer, which picks the top_k cached
 * positions the MLA attention sees. For contexts <= top_k the
 * selection keeps everything and DSA equals dense MLA, which is
 * what the llama.cpp golden anchors.
 */
void glm_dsa_hparams(const gguf::GgufFile& g,
                     const std::string& p, Hparams& hp) {
    deepseek2_hparams(g, p, hp);
    // The trailing MTP block(s) are not part of the causal
    // stack: llama.cpp likewise loads and ignores them.
    const std::uint32_t nextn = static_cast<std::uint32_t>(
        g.get_uint(p + "nextn_predict_layers").value_or(0));
    if (nextn >= hp.n_layers) {
        throw gguf::Error("invalid nextn_predict_layers");
    }
    hp.n_layers -= nextn;
    hp.idx_heads = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.indexer.head_count")
            .value_or(0));
    hp.idx_dim = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.indexer.key_length")
            .value_or(0));
    hp.idx_top_k = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.indexer.top_k")
            .value_or(2048));
    if (hp.idx_heads == 0 || hp.idx_dim == 0 ||
        hp.q_lora_rank == 0) {
        // No indexer metadata: dense-equivalent DSA only, so
        // the usable context stays capped at top_k.
        hp.n_ctx = std::min(hp.n_ctx, hp.idx_top_k);
        hp.idx_heads = 0;
        hp.idx_dim = 0;
        hp.idx_top_k = 0;
    }
}

void glm_dsa_attention_tensors(const gguf::GgufFile& g,
                               const std::string& bp,
                               const Hparams& hp,
                               TransformerModel::Layer& lay) {
    deepseek2_attention_tensors(g, bp, hp, lay);
    if (hp.idx_heads == 0) {
        return;
    }
    lay.idx_proj = need_mat(g, bp + "indexer.proj.weight",
                            hp.n_embd, hp.idx_heads);
    lay.idx_k = need_mat(g, bp + "indexer.attn_k.weight",
                         hp.n_embd, hp.idx_dim);
    lay.idx_q_b =
        need_mat(g, bp + "indexer.attn_q_b.weight",
                 hp.q_lora_rank, hp.idx_heads * hp.idx_dim);
    lay.idx_k_norm = need_vec(g, bp + "indexer.k_norm.weight",
                              hp.idx_dim);
    lay.idx_k_norm_b = need_vec(g, bp + "indexer.k_norm.bias",
                                hp.idx_dim);
}

/** LayerNorm with bias, in place (the indexer k norm). */
void layernorm_inplace(std::span<float> x,
                       std::span<const float> w,
                       std::span<const float> b, float eps) {
    const std::size_t n = x.size();
    float mean = 0.0f;
    for (float v : x) {
        mean += v;
    }
    mean /= static_cast<float>(n);
    float var = 0.0f;
    for (float v : x) {
        var += (v - mean) * (v - mean);
    }
    var /= static_cast<float>(n);
    const float inv = 1.0f / std::sqrt(var + eps);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/**
 * Half-split (non-interleaved) rope on the first d dims of x:
 * pair (i, i + d/2). The DSA reference is explicit that the
 * indexer's rope is NOT interleaved, unlike the main MLA rope.
 */
void rope_half(float* x, std::uint32_t d, std::uint32_t pos,
               float base) {
    const std::uint32_t half = d / 2;
    for (std::uint32_t i = 0; i < half; ++i) {
        const float freq = std::pow(
            base, -2.0f * static_cast<float>(i) /
                      static_cast<float>(d));
        const float a = static_cast<float>(pos) * freq;
        const float c = std::cos(a);
        const float s = std::sin(a);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

void glm_dsa_attention(const TransformerModel& m,
                       const TransformerModel::Layer& lay,
                       kv::PagedKvCache& cache,
                       kv::PagedKvCache::Seq& seq,
                       TransformerModel::Workspace& ws, std::uint32_t l,
                       std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t n_pos = pos + 1;
    const std::uint32_t* sel = nullptr;
    std::uint32_t n_att = n_pos;

    // This position's row holds the MLA latent and, after it, the
    // indexer key; on a quantized cache it is built whole, then stored
    // once (i#63), before anything reads the rows.
    float* row = mla_row(cache, seq, l, pos, ws);
    const std::uint32_t off = hp.kv_lora_rank + hp.qk_rope_dim;
    const std::uint32_t d = hp.idx_dim;
    if (hp.idx_heads > 0) {
        // The indexer key: layernorm(W_k x), roped half-split on the
        // rope dims.
        float* krow = row + off;
        matvec_mt(op, lay.idx_k, ws.xb, {krow, d});
        layernorm_inplace({krow, d}, lay.idx_k_norm,
                          lay.idx_k_norm_b, hp.rms_eps);
        rope_half(krow, hp.qk_rope_dim, pos, hp.rope_freq_base);
    }
    mla_latent(m, lay, ws, pos, row);
    mla_commit(cache, seq, l, pos, ws);

    if (hp.idx_heads > 0) {
        if (n_pos > hp.idx_top_k) {
            // Indexer queries share the MLA q latent path.
            matvec_mt(op, lay.wq_a, ws.xb, ws.q_a);
            rmsnorm(ws.q_a, lay.q_a_norm, hp.rms_eps, ws.q_a);
            matvec_mt(op, lay.idx_q_b, ws.q_a, ws.idx_q);
            for (std::uint32_t h = 0; h < hp.idx_heads; ++h) {
                rope_half(ws.idx_q.data() +
                              static_cast<std::size_t>(h) * d,
                          hp.qk_rope_dim, pos,
                          hp.rope_freq_base);
            }
            matvec_mt(op, lay.idx_proj, ws.xb, ws.idx_w);
            for (std::uint32_t t = 0; t < n_pos; ++t) {
                ws.idx_scores[t] = dsa_index_score(
                    ws.idx_q, ws.idx_w, {ws.mla_ptr[t] + off, d});
            }
            ws.idx_sel.resize(n_pos);
            for (std::uint32_t t = 0; t < n_pos; ++t) {
                ws.idx_sel[t] = t;
            }
            std::nth_element(
                ws.idx_sel.begin(),
                ws.idx_sel.begin() + hp.idx_top_k,
                ws.idx_sel.end(),
                [&](std::uint32_t a, std::uint32_t b) {
                    return ws.idx_scores[a] > ws.idx_scores[b];
                });
            ws.idx_sel.resize(hp.idx_top_k);
            std::sort(ws.idx_sel.begin(), ws.idx_sel.end());
            sel = ws.idx_sel.data();
            n_att = hp.idx_top_k;
        }
    }
    mla_attend(m, lay, ws, pos, sel, n_att);
}

std::uint32_t glm_dsa_kv_dim(const Hparams& hp) {
    // MLA latent row plus the cached indexer key.
    return hp.kv_lora_rank + hp.qk_rope_dim + hp.idx_dim;
}

// ---- qwen2moe (Qwen1.5/2 MoE): GQA + q/k/v bias + gated shared
// expert. Reuses the llama GQA attention math (a clone with bias
// adds, so llama_attention stays untouched) and the shared MoE
// forward (gated shared expert via Layer.gate_inp_shexp, wired in
// model/transformer.cpp). ----

void qwen2moe_hparams(const gguf::GgufFile& g, const std::string&,
                      Hparams& hp) {
    hp.arch = Arch::kLlama;  // GQA attention + standard MoE forward
    if (hp.n_heads == 0 || hp.n_embd % hp.n_heads != 0) {
        throw gguf::Error("invalid head configuration");
    }
    hp.head_dim = hp.n_embd / hp.n_heads;
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    // Routed / shared expert widths are absent from this GGUF's
    // metadata (only feed_forward_length); take them from the expert
    // tensor shapes (ne[1]) so the loader's shape checks pass.
    const auto* ge = g.find_tensor("blk.0.ffn_gate_exps.weight");
    const auto* gs = g.find_tensor("blk.0.ffn_gate_shexp.weight");
    if (ge == nullptr || gs == nullptr) {
        throw gguf::Error("qwen2moe: missing expert tensors");
    }
    hp.n_ff_exp = static_cast<std::uint32_t>(ge->ne[1]);    // routed
    hp.n_ff_shexp = static_cast<std::uint32_t>(gs->ne[1]);  // shared
    hp.n_expert_shared = 1;  // one gated shared expert
    hp.expert_weights_norm = false;  // Qwen1.5-MoE: raw softmax probs
                                     // (norm_topk_prob=false)
    hp.rope_neox = true;  // read by GPU backends
    hp.kq_scale =
        1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

// ---- qwen2 (Qwen2 / Qwen2.5 dense, the LM of Qwen2.5-VL): the llama
// dense forward with qwen2moe's attention (q/k/v bias, NEOX rope). ----

void qwen2_hparams(const gguf::GgufFile&, const std::string&,
                   Hparams& hp) {
    hp.arch = Arch::kLlama;
    if (hp.n_heads == 0 || hp.n_embd % hp.n_heads != 0) {
        throw gguf::Error("invalid head configuration");
    }
    hp.head_dim = hp.n_embd / hp.n_heads;
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = hp.n_ff;
    hp.rope_neox = true;  // read by GPU backends
    hp.kq_scale =
        1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

// ---- qwen2vl (Qwen2-VL / Qwen2.5-VL's LM, as llama.cpp writes it):
// qwen2 plus M-RoPE's sections (rope.dimension_sections, e.g. 16, 24,
// 24, 0). A text token's three positions are equal, so a text-only
// prompt is plain qwen2. ----

/**
 * Reads M-RoPE's rope.dimension_sections (t, h, w, then a 0) into
 * hp.rope_sections and checks that they cover head_dim / 2 pairs.
 * @param name The arch, for the error messages.
 */
void read_rope_sections(const gguf::GgufFile& g, const std::string& p,
                        Hparams& hp, const char* name) {
    const auto* sec = g.get_array(p + "rope.dimension_sections");
    if (sec == nullptr || sec->size() < 3) {
        throw gguf::Error(std::string(name) +
                          ": missing rope.dimension_sections");
    }
    std::uint32_t sum = 0;
    for (std::size_t i = 0; i < sec->size(); ++i) {
        const gguf::Value& v = (*sec)[i];
        const std::int64_t x = v.type == gguf::ValueType::kInt32
                                   ? v.i
                                   : static_cast<std::int64_t>(v.u);
        if (x < 0 || (i >= 3 && x != 0)) {
            throw gguf::Error(std::string(name) +
                              ": unsupported rope sections");
        }
        if (i < 3) hp.rope_sections[i] = static_cast<std::uint32_t>(x);
        sum += static_cast<std::uint32_t>(x);
    }
    if (sum != hp.head_dim / 2 || hp.rope_sections[0] == 0) {
        throw gguf::Error(std::string(name) +
                          ": rope sections do not cover head_dim");
    }
}

void qwen2vl_hparams(const gguf::GgufFile& g, const std::string& p,
                     Hparams& hp) {
    qwen2_hparams(g, p, hp);
    read_rope_sections(g, p, hp, "qwen2vl");
}

void qwen2moe_attention_tensors(const gguf::GgufFile& g,
                                const std::string& bp,
                                const Hparams& hp,
                                TransformerModel::Layer& lay) {
    const std::uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    lay.wq = need_mat(g, bp + "attn_q.weight", hp.n_embd, hp.n_embd);
    lay.wk = need_mat(g, bp + "attn_k.weight", hp.n_embd, kv_dim);
    lay.wv = need_mat(g, bp + "attn_v.weight", hp.n_embd, kv_dim);
    lay.wo = need_mat(g, bp + "attn_output.weight", hp.n_embd,
                      hp.n_embd);
    // Qwen2 carries q/k/v projection bias (no output bias).
    lay.wq_bias = need_vec(g, bp + "attn_q.bias", hp.n_embd);
    lay.wk_bias = need_vec(g, bp + "attn_k.bias", kv_dim);
    lay.wv_bias = need_vec(g, bp + "attn_v.bias", kv_dim);
}

// Clone of llama_attention with q/k/v projection bias added right
// after each projection (before RoPE), matching Qwen2. llama_attention
// itself is left untouched.
void qwen2moe_attention(const TransformerModel& m,
                        const TransformerModel::Layer& lay,
                        kv::PagedKvCache& cache,
                        kv::PagedKvCache::Seq& seq,
                        TransformerModel::Workspace& ws, std::uint32_t l,
                        std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t hd = hp.head_dim;
    const std::size_t kv_dim =
        static_cast<std::size_t>(hp.n_kv_heads) * hd;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    auto add_bias = [](std::span<float> d,
                       std::span<const float> b) {
        if (!b.empty()) {
            for (std::size_t i = 0; i < d.size(); ++i) {
                d[i] += b[i];
            }
        }
    };
    // Qwen2 uses NEOX rope, not interleaved; qwen2vl's M-RoPE when the
    // token has a (t, h, w) position, the cache slot otherwise.
    const bool mrope = ws.mrope_pos != nullptr && hp.rope_sections[0] != 0;
    auto rope = [&](std::span<float> x, std::uint32_t heads) {
        if (mrope) {
            rope_mrope(x, heads, hd, ws.mrope_pos, hp.rope_sections,
                       hp.rope_freq_base);
        } else {
            rope_neox_yarn(x, heads, hd, pos, hp.rope_freq_base, Yarn{});
        }
    };

    // q, k and v in one pool dispatch, as llama_attention (i#1956:
    // Qwen2.5 0.5B Q8_0 decode +3% on an M4 Max); then the biases.
    std::vector<float> kbuf, vbuf;
    std::span<float> k, v;
    if (cache.quantized()) {
        kbuf.resize(kv_dim);
        vbuf.resize(kv_dim);
        k = kbuf;
        v = vbuf;
    } else {
        k = {cache.k(seq, l, pos), kv_dim};
        v = {cache.v(seq, l, pos), kv_dim};
    }
    const MatvecJob qkv[] = {
        {lay.wq, ws.xb, ws.q}, {lay.wk, ws.xb, k}, {lay.wv, ws.xb, v}};
    matvec_mt_group(op, qkv);
    add_bias({ws.q.data(), static_cast<std::size_t>(hp.n_embd)},
             lay.wq_bias);
    rope(ws.q, hp.n_heads);

    if (cache.quantized()) {
        add_bias(kbuf, lay.wk_bias);
        add_bias(vbuf, lay.wv_bias);
        rope(kbuf, hp.n_kv_heads);
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        // An F16 cache's mirror stays in step for the CUDA forward.
        cache.sync_rows(seq, l, pos, 1);
        attend_quantized(cache, seq, l, 0, pos, ws.q.data(), ws.out.data(),
                         hp, attend_isa(op));
        return;
    }
    add_bias(k, lay.wk_bias);
    add_bias(v, lay.wv_bias);
    rope(k, hp.n_kv_heads);
    // The device KV mirror (CUDA, i#1196) follows the host rows: a later
    // GPU step reads it.
    cache.sync_rows(seq, l, pos, 1);
    auto krow_at = [&](std::uint32_t t) -> const float* {
        return cache.k(seq, l, t);
    };
    auto vrow_at = [&](std::uint32_t t) -> const float* {
        return cache.v(seq, l, t);
    };

    gqa_attend(ws.q.data(), ws.out.data(), hp.n_heads, hd, group, pos,
               hp.kq_scale, krow_at, vrow_at, kAttendMinWork,
               attend_isa(op));
}

// ---- qwen3moe (Qwen3 MoE, Qwen3-Coder): GQA with per-head q/k RMS
// norm before NEOX rope, head_dim from attention.key_length (so q is
// n_heads * head_dim wide, not n_embd), no q/k/v bias, routed experts
// only with renormalized top-k weights. ----

void qwen3moe_hparams(const gguf::GgufFile& g, const std::string& p,
                      Hparams& hp) {
    hp.arch = Arch::kLlama;  // GQA attention + standard MoE forward
    hp.head_dim = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.key_length").value_or(0));
    if (hp.head_dim == 0 && hp.n_heads != 0) {
        hp.head_dim = hp.n_embd / hp.n_heads;
    }
    const auto vlen = g.get_uint(p + "attention.value_length");
    if (hp.head_dim == 0 || (vlen && *vlen != hp.head_dim)) {
        throw gguf::Error("qwen3moe: unsupported key/value lengths");
    }
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_feed_forward_length").value_or(0));
    if (hp.n_expert > 0 && hp.n_ff_exp == 0) {
        throw gguf::Error("qwen3moe: missing expert_feed_forward_length");
    }
    hp.n_expert_shared = 0;          // routed experts only
    hp.expert_weights_norm = true;   // norm_topk_prob
    hp.rope_neox = true;             // read by GPU backends
    hp.kq_scale =
        1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

// ---- qwen3vl (Qwen3-VL's LM, i#1476): dense qwen3 plus M-RoPE's
// sections, which Qwen3-VL interleaves (pair s takes h when s % 3 == 1,
// w when s % 3 == 2, each below 3 x its section; t otherwise). A text
// token's three positions are equal, so every pair rotates by its
// position: plain qwen3, as the reference does (HiDream-O1-Image's
// apply_interleaved_mrope keeps t on the pairs past the h / w slots;
// llama.cpp's [p, p, p, 0] leaves two of them unrotated). A token given
// a (t, h, w) position (forward_batch's mrope, ws.mrope_pos) turns by
// the interleaved rule (rope_mrope interleaved); HiDream-O1 places image
// patch (r, c) at (4096, 4096 + r, 4096 + c). ----

void qwen3vl_hparams(const gguf::GgufFile& g, const std::string& p,
                     Hparams& hp) {
    qwen3moe_hparams(g, p, hp);
    if (hp.n_expert != 0) {
        throw gguf::Error("qwen3vl: experts are not supported");
    }
    read_rope_sections(g, p, hp, "qwen3vl");
    hp.rope_interleaved = true;
}

void qwen3moe_attention_tensors(const gguf::GgufFile& g,
                                const std::string& bp,
                                const Hparams& hp,
                                TransformerModel::Layer& lay) {
    const std::uint32_t q_dim = hp.n_heads * hp.head_dim;
    const std::uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    lay.wq = need_mat(g, bp + "attn_q.weight", hp.n_embd, q_dim);
    lay.wk = need_mat(g, bp + "attn_k.weight", hp.n_embd, kv_dim);
    lay.wv = need_mat(g, bp + "attn_v.weight", hp.n_embd, kv_dim);
    lay.wo = need_mat(g, bp + "attn_output.weight", q_dim, hp.n_embd);
    lay.attn_q_norm = need_vec(g, bp + "attn_q_norm.weight", hp.head_dim);
    lay.attn_k_norm = need_vec(g, bp + "attn_k_norm.weight", hp.head_dim);
}

// Clone of qwen2moe_attention without the q/k/v bias and with Qwen3's
// per-head RMS norm on q and k right after their projections (before
// NEOX rope). The rest of the attention math is unchanged.
void qwen3moe_attention(const TransformerModel& m,
                        const TransformerModel::Layer& lay,
                        kv::PagedKvCache& cache,
                        kv::PagedKvCache::Seq& seq,
                        TransformerModel::Workspace& ws, std::uint32_t l,
                        std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t hd = hp.head_dim;
    const std::size_t q_dim = static_cast<std::size_t>(hp.n_heads) * hd;
    const std::size_t kv_dim =
        static_cast<std::size_t>(hp.n_kv_heads) * hd;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    // Per-head RMS norm (weights head_dim wide) in place.
    auto head_norm = [&](std::span<float> x, std::uint32_t heads,
                         std::span<const float> w) {
        for (std::uint32_t h = 0; h < heads; ++h) {
            std::span<float> xh = x.subspan(std::size_t{h} * hd, hd);
            rmsnorm(xh, w, hp.rms_eps, xh);
        }
    };
    // NEOX rope at the cache slot; qwen3vl's M-RoPE when the token has a
    // (t, h, w) position (i#1476).
    const bool mrope = ws.mrope_pos != nullptr && hp.rope_sections[0] != 0;
    auto rope = [&](std::span<float> x, std::uint32_t heads) {
        if (mrope) {
            rope_mrope(x, heads, hd, ws.mrope_pos, hp.rope_sections,
                       hp.rope_freq_base, hp.rope_interleaved);
        } else {
            rope_neox_yarn(x, heads, hd, pos, hp.rope_freq_base, Yarn{});
        }
    };

    std::span<float> q(ws.q.data(), q_dim);
    matvec_mt(op, lay.wq, ws.xb, q);
    head_norm(q, hp.n_heads, lay.attn_q_norm);
    rope(q, hp.n_heads);

    if (cache.quantized()) {
        std::vector<float> kbuf(kv_dim), vbuf(kv_dim);
        matvec_mt(op, lay.wk, ws.xb, kbuf);
        matvec_mt(op, lay.wv, ws.xb, vbuf);
        head_norm(kbuf, hp.n_kv_heads, lay.attn_k_norm);
        rope(kbuf, hp.n_kv_heads);
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        attend_quantized(cache, seq, l, 0, pos, q.data(), ws.out.data(), hp,
                         attend_isa(op));
        return;
    }
    float* krow = cache.k(seq, l, pos);
    float* vrow = cache.v(seq, l, pos);
    matvec_mt(op, lay.wk, ws.xb, {krow, kv_dim});
    matvec_mt(op, lay.wv, ws.xb, {vrow, kv_dim});
    head_norm({krow, kv_dim}, hp.n_kv_heads, lay.attn_k_norm);
    rope({krow, kv_dim}, hp.n_kv_heads);
    auto krow_at = [&](std::uint32_t t) -> const float* {
        return cache.k(seq, l, t);
    };
    auto vrow_at = [&](std::uint32_t t) -> const float* {
        return cache.v(seq, l, t);
    };

    gqa_attend(q.data(), ws.out.data(), hp.n_heads, hd, group, pos,
               hp.kq_scale, krow_at, vrow_at, kAttendMinWork,
               attend_isa(op));
}

// ---- dbrx (Databricks DBRX): GQA with a FUSED qkv projection +
// clip_qkv clamp, LayerNorm (weight-only, via the norm-type seam),
// and fine-grained MoE (16 experts / 4 active, no shared expert).
// Attention is a new fn (fused split + clamp + NEOX rope); the norm
// dispatch + gated-shexp-less MoE are the shared forward. ----

void dbrx_hparams(const gguf::GgufFile& g, const std::string& p,
                  Hparams& hp) {
    hp.arch = Arch::kLlama;  // GQA attention + standard MoE forward
    if (hp.n_heads == 0 || hp.n_embd % hp.n_heads != 0) {
        throw gguf::Error("invalid head configuration");
    }
    hp.head_dim = hp.n_embd / hp.n_heads;
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = hp.n_ff;         // expert width = feed_forward_length
    hp.n_expert_shared = 0;        // no shared expert
    hp.expert_weights_norm = true;  // DBRX renormalizes the top-k
    hp.norm_type = NormType::kLayerNorm;  // DBRX uses LayerNorm
    hp.rope_neox = true;  // dbrx_attention ropes NEOX pairs
    hp.rms_eps =
        get_float(g, p + "attention.layer_norm_epsilon", 1e-5f);
    hp.kq_scale =
        1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

void dbrx_attention_tensors(const gguf::GgufFile& g,
                            const std::string& bp,
                            const Hparams& hp,
                            TransformerModel::Layer& lay) {
    const std::uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    // Fused Wqkv [n_embd -> n_embd + 2*kv_dim]; held in wq, split at
    // compute time (wk/wv stay empty). No projection bias.
    lay.wq = need_mat(g, bp + "attn_qkv.weight", hp.n_embd,
                      hp.n_embd + 2 * kv_dim);
    lay.wo = need_mat(g, bp + "attn_output.weight", hp.n_embd,
                      hp.n_embd);
    // DBRX names the pre-MoE norm attn_output_norm (vs ffn_norm);
    // attn_norm + output_norm load generically by common name.
    lay.ffn_norm =
        need_vec(g, bp + "attn_output_norm.weight", hp.n_embd);
}

// Fused-QKV GQA attention with clip_qkv clamp and NEOX rope. One
// matvec produces [q|k|v], clamped to +/-8 (DBRX clamp_kqv), then
// split; the rest mirrors llama_attention. llama_attention untouched.
void dbrx_attention(const TransformerModel& m,
                    const TransformerModel::Layer& lay,
                    kv::PagedKvCache& cache,
                    kv::PagedKvCache::Seq& seq,
                    TransformerModel::Workspace& ws, std::uint32_t l,
                    std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t hd = hp.head_dim;
    const std::size_t kv_dim =
        static_cast<std::size_t>(hp.n_kv_heads) * hd;
    const std::size_t q_dim =
        static_cast<std::size_t>(hp.n_heads) * hd;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    constexpr float kClamp = 8.0f;  // DBRX clamp_kqv (gguf-confirmed)
    const float rb = hp.rope_freq_base;

    std::vector<float> qkv(q_dim + 2 * kv_dim);
    matvec_mt(op, lay.wq, ws.xb, qkv);  // fused q|k|v
    for (float& v : qkv) {
        v = std::clamp(v, -kClamp, kClamp);
    }
    std::copy(qkv.begin(), qkv.begin() + q_dim, ws.q.begin());
    rope_neox_yarn(ws.q, hp.n_heads, hd, pos, rb, Yarn{});
    const float* ksrc = qkv.data() + q_dim;
    const float* vsrc = qkv.data() + q_dim + kv_dim;

    if (cache.quantized()) {
        std::vector<float> kbuf(ksrc, ksrc + kv_dim);
        std::vector<float> vbuf(vsrc, vsrc + kv_dim);
        rope_neox_yarn(kbuf, hp.n_kv_heads, hd, pos, rb, Yarn{});
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        attend_quantized(cache, seq, l, 0, pos, ws.q.data(), ws.out.data(),
                         hp, attend_isa(op));
        return;
    }
    float* krow = cache.k(seq, l, pos);
    float* vrow = cache.v(seq, l, pos);
    std::copy(ksrc, ksrc + kv_dim, krow);
    std::copy(vsrc, vsrc + kv_dim, vrow);
    rope_neox_yarn({krow, kv_dim}, hp.n_kv_heads, hd, pos, rb, Yarn{});
    auto krow_at = [&](std::uint32_t t) -> const float* {
        return cache.k(seq, l, t);
    };
    auto vrow_at = [&](std::uint32_t t) -> const float* {
        return cache.v(seq, l, t);
    };

    gqa_attend(ws.q.data(), ws.out.data(), hp.n_heads, hd, group, pos,
               hp.kq_scale, krow_at, vrow_at, kAttendMinWork,
               attend_isa(op));
}

/**
 * @returns The per-layer sliding-window flags of a
 *     sliding_window_pattern array: bools, or integers (non-zero means
 *     sliding), as converters write it (i#662).
 * @throws gguf::Error on another element type.
 */
std::vector<bool> swa_pattern(const std::vector<gguf::Value>& pat,
                              const char* arch) {
    std::vector<bool> out;
    out.reserve(pat.size());
    for (const auto& v : pat) {
        switch (v.type) {
            case gguf::ValueType::kBool:
                out.push_back(v.b);
                break;
            case gguf::ValueType::kUint8:
            case gguf::ValueType::kUint16:
            case gguf::ValueType::kUint32:
            case gguf::ValueType::kUint64:
            case gguf::ValueType::kInt8:
            case gguf::ValueType::kInt16:
            case gguf::ValueType::kInt32:
            case gguf::ValueType::kInt64:
                out.push_back(v.u != 0 || v.i != 0);
                break;
            default:
                throw gguf::Error(std::string(arch) +
                                  ": sliding_window_pattern is neither "
                                  "bools nor integers");
        }
    }
    return out;
}

// Muse Spark (Meta; muse-spark). GQA attention with a sigmoid output
// gate and a weightless per-head norm on its output; RoPE only on the
// sliding-window layers (the others are NoPE and global); norm-
// preserving residuals (stream * alpha + branch * beta) after
// weightless post-branch norms; and a latent MoE: the router reads
// the stream, the experts run in a moe_latent-wide space entered by
// ffn_latent_down and left by ffn_latent_up. Mirrors llama.cpp's
// llm_build_muse_spark graph.
void muse_spark_hparams(const gguf::GgufFile& g, const std::string& p,
                        Hparams& hp) {
    hp.arch = Arch::kLlama;
    hp.head_dim = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.key_length").value_or(0));
    const auto vlen = g.get_uint(p + "attention.value_length");
    if (hp.head_dim == 0 || (vlen && *vlen != hp.head_dim)) {
        throw gguf::Error("muse-spark: unsupported key/value lengths");
    }
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_feed_forward_length").value_or(0));
    hp.moe_latent = static_cast<std::uint32_t>(
        g.get_uint(p + "moe_latent_size").value_or(0));
    if (hp.n_expert == 0 || hp.n_ff_exp == 0 || hp.moe_latent == 0) {
        throw gguf::Error("muse-spark: missing latent MoE dims");
    }
    hp.n_expert_shared = 0;
    hp.gating = static_cast<GatingFunc>(
        g.get_uint(p + "expert_gating_func")
            .value_or(static_cast<std::uint64_t>(GatingFunc::kSigmoid)));
    hp.expert_weights_norm =
        g.get_bool(p + "expert_weights_norm").value_or(true);
    hp.expert_weights_scale =
        get_float(g, p + "expert_weights_scale", 1.0f);
    hp.post_norm_eps = get_float(g, p + "post_norm_epsilon", 1e-6f);
    hp.logit_scale = get_float(g, p + "logit_scale", 1.0f);
    hp.final_logit_softcap =
        get_float(g, p + "final_logit_softcapping", 0.0f);
    hp.swa_window = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.sliding_window").value_or(0));
    hp.rope_freq_base_swa =
        get_float(g, p + "rope.freq_base_swa", hp.rope_freq_base);
    const auto* pat = g.get_array(p + "attention.sliding_window_pattern");
    if (pat == nullptr || pat->size() != hp.n_layers ||
        hp.swa_window == 0) {
        throw gguf::Error("muse-spark: missing sliding-window layout");
    }
    hp.swa_layers = swa_pattern(*pat, "muse-spark");
    hp.embd_norm = true;
    hp.custom_layer = true;
    hp.q8k_default = true;  // the goldens are llama.cpp's
    hp.kq_scale = 1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

void muse_spark_attention_tensors(const gguf::GgufFile& g,
                                  const std::string& bp,
                                  const Hparams& hp,
                                  TransformerModel::Layer& lay) {
    const std::uint32_t q_dim = hp.n_heads * hp.head_dim;
    const std::uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    const std::uint32_t lat = hp.moe_latent;
    lay.wq = need_mat(g, bp + "attn_q.weight", hp.n_embd, q_dim);
    lay.wk = need_mat(g, bp + "attn_k.weight", hp.n_embd, kv_dim);
    lay.wv = need_mat(g, bp + "attn_v.weight", hp.n_embd, kv_dim);
    lay.wo = need_mat(g, bp + "attn_output.weight", q_dim, hp.n_embd);
    lay.attn_gate = need_mat(g, bp + "attn_gate.weight", hp.n_embd, q_dim);
    lay.attn_q_norm = need_vec(g, bp + "attn_q_norm.weight", hp.head_dim);
    lay.attn_k_norm = need_vec(g, bp + "attn_k_norm.weight", hp.head_dim);
    lay.attn_resid_alpha =
        need_vec(g, bp + "attn_resid_alpha.weight", hp.n_embd);
    lay.attn_resid_beta =
        need_vec(g, bp + "attn_resid_beta.weight", hp.n_embd);
    lay.ffn_resid_alpha =
        need_vec(g, bp + "ffn_resid_alpha.weight", hp.n_embd);
    lay.ffn_resid_beta =
        need_vec(g, bp + "ffn_resid_beta.weight", hp.n_embd);
    lay.post_ffw_norm = need_vec(g, bp + "post_ffw_norm.weight", hp.n_embd);
    lay.ffn_latent_down =
        need_mat(g, bp + "ffn_latent_down.weight", hp.n_embd, lat);
    lay.ffn_latent_up =
        need_mat(g, bp + "ffn_latent_up.weight", lat, hp.n_embd);
    lay.ffn_pre_exp_norm = need_vec(g, bp + "ffn_pre_exp_norm.weight", lat);
    lay.ffn_post_exp_norm =
        need_vec(g, bp + "ffn_post_exp_norm.weight", lat);
}

/** Unused: muse-spark runs muse_spark_layer (hp.custom_layer turns
 * off the batch paths that would call an attention hook alone). */
void muse_spark_attention(const TransformerModel&,
                          const TransformerModel::Layer&,
                          kv::PagedKvCache&, kv::PagedKvCache::Seq&,
                          TransformerModel::Workspace&, std::uint32_t,
                          std::uint32_t) {
    throw std::logic_error("muse-spark: attention runs in its layer body");
}

void muse_spark_layer(const TransformerModel& m,
                      const TransformerModel::Layer& lay,
                      kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                      TransformerModel::Workspace& ws, std::uint32_t l,
                      std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t E = hp.n_embd;
    const std::uint32_t hd = hp.head_dim;
    const std::size_t q_dim = std::size_t{hp.n_heads} * hd;
    const std::size_t kv_dim = std::size_t{hp.n_kv_heads} * hd;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    const std::uint32_t lat = hp.moe_latent;
    const bool swa = hp.swa_layers[l];
    // Scratch beyond the shared workspace: gate logits, latent
    // activation / expert output / accumulator.
    thread_local std::vector<float> gate, lx, ly, lacc;
    gate.resize(q_dim);
    lx.resize(lat);
    ly.resize(lat);
    lacc.resize(lat);
    auto head_norm = [&](std::span<float> x, std::uint32_t heads,
                         std::span<const float> w) {
        for (std::uint32_t h = 0; h < heads; ++h) {
            std::span<float> xh = x.subspan(std::size_t{h} * hd, hd);
            rmsnorm(xh, w, hp.rms_eps, xh);
        }
    };
    auto rope = [&](std::span<float> x, std::uint32_t heads) {
        if (swa) {  // the global layers are NoPE
            rope_norm_yarn(x, heads, hd, pos, hp.rope_freq_base_swa,
                           Yarn{});
        }
    };

    // Attention.
    rmsnorm(ws.x, lay.attn_norm, hp.rms_eps, ws.xb);
    std::span<float> q(ws.q.data(), q_dim);
    matvec_mt(op, lay.wq, ws.xb, q);
    matvec_mt(op, lay.attn_gate, ws.xb, gate);
    head_norm(q, hp.n_heads, lay.attn_q_norm);
    rope(q, hp.n_heads);
    std::vector<float> kbuf(kv_dim), vbuf(kv_dim);
    matvec_mt(op, lay.wk, ws.xb, kbuf);
    matvec_mt(op, lay.wv, ws.xb, vbuf);
    head_norm(kbuf, hp.n_kv_heads, lay.attn_k_norm);
    rope(kbuf, hp.n_kv_heads);
    // Sliding-window layers see the last swa_window positions
    // (llama.cpp's standard SWA mask: pos - t < window).
    const std::uint32_t t0 =
        swa && pos + 1 > hp.swa_window ? pos + 1 - hp.swa_window : 0;
    const std::uint32_t n = pos + 1 - t0;
    std::vector<float> kmat, vmat;
    const float* kbase = nullptr;
    const float* vbase = nullptr;
    if (cache.quantized()) {
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        kmat.resize(n * kv_dim);
        vmat.resize(n * kv_dim);
        for (std::uint32_t t = t0; t <= pos; ++t) {
            cache.load_row(seq, l, t, false,
                           {kmat.data() + (t - t0) * kv_dim, kv_dim});
            cache.load_row(seq, l, t, true,
                           {vmat.data() + (t - t0) * kv_dim, kv_dim});
        }
        kbase = kmat.data();
        vbase = vmat.data();
    } else {
        std::copy(kbuf.begin(), kbuf.end(), cache.k(seq, l, pos));
        std::copy(vbuf.begin(), vbuf.end(), cache.v(seq, l, pos));
    }
    auto krow_at = [&](std::uint32_t t) -> const float* {
        return kbase ? kbase + std::size_t{t - t0} * kv_dim
                     : cache.k(seq, l, t);
    };
    auto vrow_at = [&](std::uint32_t t) -> const float* {
        return vbase ? vbase + std::size_t{t - t0} * kv_dim
                     : cache.v(seq, l, t);
    };
    for (std::uint32_t h = 0; h < hp.n_heads; ++h) {
        const float* qh = q.data() + std::size_t{h} * hd;
        const std::size_t kvh = std::size_t{h / group} * hd;
        std::span<float> att(ws.att.data(), n);
        for (std::uint32_t t = t0; t <= pos; ++t) {
            const float* kt = krow_at(t) + kvh;
            float sc = 0.0f;
            for (std::uint32_t i = 0; i < hd; ++i) {
                sc += qh[i] * kt[i];
            }
            att[t - t0] = sc * hp.kq_scale;
        }
        softmax_inplace(att);
        std::span<float> oh(ws.out.data() + std::size_t{h} * hd, hd);
        std::fill(oh.begin(), oh.end(), 0.0f);
        for (std::uint32_t t = t0; t <= pos; ++t) {
            const float* vt = vrow_at(t) + kvh;
            const float a = att[t - t0];
            for (std::uint32_t i = 0; i < hd; ++i) {
                oh[i] += a * vt[i];
            }
        }
        // Weightless per-head norm, then the sigmoid output gate.
        rmsnorm_unit(oh, hp.rms_eps);
        for (std::uint32_t i = 0; i < hd; ++i) {
            const float gl = gate[std::size_t{h} * hd + i];
            oh[i] *= 1.0f / (1.0f + std::exp(-gl));
        }
    }
    matvec_mt(op, lay.wo, {ws.out.data(), q_dim}, ws.xb2);
    rmsnorm_unit(ws.xb2, hp.post_norm_eps);
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.x[i] = ws.x[i] * lay.attn_resid_alpha[i] +
                  ws.xb2[i] * lay.attn_resid_beta[i];
    }

    // Latent MoE: route on the normed stream, run the experts in the
    // latent space (each output scaled by post_exp_norm, then
    // normalized), and project the weighted sum back.
    rmsnorm(ws.x, lay.ffn_norm, hp.rms_eps, ws.xb);
    matvec_mt(op, lay.ffn_latent_down, ws.xb, lx);
    rmsnorm(lx, lay.ffn_pre_exp_norm, hp.rms_eps, lx);
    op.matvec(lay.gate_inp, ws.xb, ws.router);
    const auto picked = moe_select(hp, lay, ws.router);
    std::fill(lacc.begin(), lacc.end(), 0.0f);
    const std::uint32_t ff = hp.n_ff_exp;
    for (const auto& [e, wgt] : picked) {
        matvec_mt(op, lay.gate_exps.expert(e), lx, {ws.gate.data(), ff});
        matvec_mt(op, lay.up_exps.expert(e), lx, {ws.up.data(), ff});
        silu_mul({ws.gate.data(), ff}, {ws.up.data(), ff},
                 {ws.gate.data(), ff});
        matvec_mt(op, lay.down_exps.expert(e), {ws.gate.data(), ff}, ly);
        for (std::uint32_t i = 0; i < lat; ++i) {
            ly[i] *= lay.ffn_post_exp_norm[i];
        }
        rmsnorm_unit(ly, hp.post_norm_eps);
        for (std::uint32_t i = 0; i < lat; ++i) {
            lacc[i] += wgt * ly[i];
        }
    }
    matvec_mt(op, lay.ffn_latent_up, lacc, ws.xb2);
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.xb2[i] *= lay.post_ffw_norm[i];
    }
    rmsnorm_unit(ws.xb2, hp.post_norm_eps);
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.x[i] = ws.x[i] * lay.ffn_resid_alpha[i] +
                  ws.xb2[i] * lay.ffn_resid_beta[i];
    }
}

// Kolibri-1 (Aleph Alpha; kolibri1). GQA with per-head RMS norm on q
// and k; NEOX RoPE only on the sliding-window layers (the others are
// NoPE and global); RMS norms on the attention and FFN outputs before
// their residuals; every layer MoE: sigmoid routing whose selection
// adds exp_probs_b to the router logits while the weights are the
// sigmoid of the unbiased logits, plus one ungated shared expert.
// Mirrors llama.cpp's llama_model_kolibri1 graph.
void kolibri1_hparams(const gguf::GgufFile& g, const std::string& p,
                      Hparams& hp) {
    hp.arch = Arch::kLlama;
    hp.head_dim = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.key_length").value_or(0));
    if (hp.head_dim == 0 && hp.n_heads != 0) {
        hp.head_dim = hp.n_embd / hp.n_heads;
    }
    const auto vlen = g.get_uint(p + "attention.value_length");
    if (hp.head_dim == 0 || (vlen && *vlen != hp.head_dim)) {
        throw gguf::Error("kolibri1: unsupported key/value lengths");
    }
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_feed_forward_length").value_or(0));
    hp.n_expert_shared = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_shared_count").value_or(0));
    hp.n_ff_shexp = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_shared_feed_forward_length").value_or(0));
    if (hp.n_expert == 0 || hp.n_ff_exp == 0) {
        throw gguf::Error(
            "kolibri1: missing expert_count or a scalar "
            "expert_feed_forward_length");
    }
    if (hp.n_expert_shared != 1 || hp.n_ff_shexp == 0) {
        throw gguf::Error("kolibri1: needs one shared expert");
    }
    hp.gating = static_cast<GatingFunc>(
        g.get_uint(p + "expert_gating_func")
            .value_or(static_cast<std::uint64_t>(GatingFunc::kSigmoid)));
    if (hp.gating != GatingFunc::kSigmoid) {
        throw gguf::Error("kolibri1: needs sigmoid expert gating");
    }
    hp.expert_weights_norm =
        g.get_bool(p + "expert_weights_norm").value_or(false);
    hp.expert_weights_scale =
        get_float(g, p + "expert_weights_scale", 1.0f);
    hp.bias_on_logit = true;  // select by logit + exp_probs_b
    hp.custom_layer_gpu = true;  // the Vulkan decode forward runs it
    hp.swa_window = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.sliding_window").value_or(0));
    const auto* pat = g.get_array(p + "attention.sliding_window_pattern");
    if (pat == nullptr || pat->size() != hp.n_layers ||
        hp.swa_window == 0) {
        throw gguf::Error("kolibri1: missing sliding-window layout");
    }
    hp.swa_layers = swa_pattern(*pat, "kolibri1");
    hp.rope_freq_base_swa = hp.rope_freq_base;
    hp.rope_neox = true;
    hp.custom_layer = true;
    hp.kq_scale = 1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

void kolibri1_attention_tensors(const gguf::GgufFile& g,
                                const std::string& bp, const Hparams& hp,
                                TransformerModel::Layer& lay) {
    qwen3moe_attention_tensors(g, bp, hp, lay);
    lay.post_attn_norm =
        need_vec(g, bp + "post_attention_norm.weight", hp.n_embd);
    lay.post_ffw_norm = need_vec(g, bp + "post_ffw_norm.weight", hp.n_embd);
    if (g.find_tensor(bp + "exp_probs_b.bias") == nullptr) {
        throw gguf::Error("kolibri1: missing " + bp + "exp_probs_b.bias");
    }
}

/** Unused: kolibri1 runs kolibri1_layer. */
void kolibri1_attention(const TransformerModel&,
                        const TransformerModel::Layer&, kv::PagedKvCache&,
                        kv::PagedKvCache::Seq&, TransformerModel::Workspace&,
                        std::uint32_t, std::uint32_t) {
    throw std::logic_error("kolibri1: attention runs in its layer body");
}

/**
 * kolibri1's attention for one token at pos once its projections are
 * in: q / k RMS norms per head, RoPE on the sliding layers (the global
 * layers are NoPE), k and v into the cache, then GQA attention over the
 * window (or every position) into out (q_dim floats). Shared by the
 * per-token and batched layers, so both compute the same.
 */
void kolibri1_attend(const TransformerModel& m,
                     const TransformerModel::Layer& lay,
                     kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                     std::uint32_t l, std::uint32_t pos, std::span<float> q,
                     std::span<float> kbuf, std::span<float> vbuf,
                     float* out) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const std::uint32_t hd = hp.head_dim;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    const bool swa = hp.swa_layers[l];
    auto head_norm = [&](std::span<float> x, std::uint32_t heads,
                         std::span<const float> w) {
        for (std::uint32_t h = 0; h < heads; ++h) {
            std::span<float> xh = x.subspan(std::size_t{h} * hd, hd);
            rmsnorm(xh, w, hp.rms_eps, xh);
        }
    };
    auto rope = [&](std::span<float> x, std::uint32_t heads) {
        if (swa) {  // the global layers are NoPE
            rope_neox_yarn(x, heads, hd, pos, hp.rope_freq_base_swa,
                           Yarn{});
        }
    };
    head_norm(q, hp.n_heads, lay.attn_q_norm);
    rope(q, hp.n_heads);
    head_norm(kbuf, hp.n_kv_heads, lay.attn_k_norm);
    rope(kbuf, hp.n_kv_heads);
    // llama.cpp's standard SWA mask: key t is seen while pos - t <
    // window.
    const std::uint32_t t0 =
        swa && pos + 1 > hp.swa_window ? pos + 1 - hp.swa_window : 0;
    // The shared GQA attention (heads across the thread pool) over the
    // window's positions t0 .. pos (i#662).
    if (cache.quantized()) {
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        attend_quantized(cache, seq, l, t0, pos, q.data(), out, hp,
                         attend_isa(m.ops()));
        return;
    }
    std::copy(kbuf.begin(), kbuf.end(), cache.k(seq, l, pos));
    std::copy(vbuf.begin(), vbuf.end(), cache.v(seq, l, pos));
    gqa_attend(
        q.data(), out, hp.n_heads, hd, group, pos - t0, hp.kq_scale,
        [&](std::uint32_t t) -> const float* {
            return cache.k(seq, l, t0 + t);
        },
        [&](std::uint32_t t) -> const float* {
            return cache.v(seq, l, t0 + t);
        },
        kAttendMinWork, attend_isa(m.ops()));
}

/**
 * kolibri1's routing: the top k of logit + bias (the lowest index on a
 * tie), each weighed by the sigmoid of its unbiased logit (renormalized
 * when the GGUF says so), scaled.
 */
void kolibri1_route(const Hparams& hp, const TransformerModel::Layer& lay,
                    std::span<const float> router,
                    std::vector<std::uint32_t>& idx,
                    std::vector<float>& wgt) {
    idx.resize(hp.n_expert);
    for (std::uint32_t e = 0; e < hp.n_expert; ++e) idx[e] = e;
    auto sel = [&](std::uint32_t e) {
        return router[e] + lay.exp_probs_b[e];
    };
    std::partial_sort(idx.begin(), idx.begin() + hp.n_expert_used,
                      idx.end(), [&](std::uint32_t a, std::uint32_t b) {
                          return sel(a) > sel(b) || (sel(a) == sel(b) && a < b);
                      });
    wgt.resize(hp.n_expert_used);
    float wsum = 0.0f;
    for (std::uint32_t k = 0; k < hp.n_expert_used; ++k) {
        wgt[k] = 1.0f / (1.0f + std::exp(-router[idx[k]]));
        wsum += wgt[k];
    }
    for (float& w : wgt) {
        if (hp.expert_weights_norm) w /= wsum;
        w *= hp.expert_weights_scale;
    }
}

/** acc += w * r over n floats: one out-of-line body, so the per-token
 *  and batched layers round each mixture step the same way. */
[[gnu::noinline]] void kolibri1_add(float* acc, float w, const float* r,
                                    std::uint32_t n) {
    for (std::uint32_t i = 0; i < n; ++i) {
        acc[i] += w * r[i];
    }
}

void kolibri1_layer(const TransformerModel& m,
                    const TransformerModel::Layer& lay,
                    kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                    TransformerModel::Workspace& ws, std::uint32_t l,
                    std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t E = hp.n_embd;
    const std::size_t q_dim = std::size_t{hp.n_heads} * hp.head_dim;
    const std::size_t kv_dim = std::size_t{hp.n_kv_heads} * hp.head_dim;

    // Attention: q / k norms, then RoPE on the sliding layers.
    rmsnorm(ws.x, lay.attn_norm, hp.rms_eps, ws.xb);
    std::span<float> q(ws.q.data(), q_dim);
    matvec_mt(op, lay.wq, ws.xb, q);
    thread_local std::vector<float> kbuf, vbuf;
    kbuf.resize(kv_dim);
    vbuf.resize(kv_dim);
    matvec_mt(op, lay.wk, ws.xb, kbuf);
    matvec_mt(op, lay.wv, ws.xb, vbuf);
    kolibri1_attend(m, lay, cache, seq, l, pos, q, kbuf, vbuf,
                    ws.out.data());
    matvec_mt(op, lay.wo, {ws.out.data(), q_dim}, ws.xb2);
    rmsnorm(ws.xb2, lay.post_attn_norm, hp.rms_eps, ws.xb2);
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.x[i] += ws.xb2[i];
    }

    // MoE: the routed picks in order, then the shared expert.
    rmsnorm(ws.x, lay.ffn_norm, hp.rms_eps, ws.xb);
    op.matvec(lay.gate_inp, ws.xb, ws.router);
    thread_local std::vector<std::uint32_t> idx;
    thread_local std::vector<float> wgt;
    kolibri1_route(hp, lay, {ws.router.data(), hp.n_expert}, idx, wgt);
    std::span<float> acc(ws.moe_acc.data(), E);
    std::fill(acc.begin(), acc.end(), 0.0f);
    auto glu = [&](const Mat& g, const Mat& u, const Mat& d,
                   std::uint32_t ff, float w) {
        matvec_mt(op, g, ws.xb, {ws.gate.data(), ff});
        matvec_mt(op, u, ws.xb, {ws.up.data(), ff});
        silu_mul({ws.gate.data(), ff}, {ws.up.data(), ff},
                 {ws.gate.data(), ff});
        matvec_mt(op, d, {ws.gate.data(), ff}, ws.xb2);
        kolibri1_add(acc.data(), w, ws.xb2.data(), E);
    };
    for (std::uint32_t k = 0; k < hp.n_expert_used; ++k) {
        const std::uint32_t e = idx[k];
        glu(lay.gate_exps.expert(e), lay.up_exps.expert(e),
            lay.down_exps.expert(e), hp.n_ff_exp, wgt[k]);
    }
    glu(lay.gate_shexp, lay.up_shexp, lay.down_shexp, hp.n_ff_shexp, 1.0f);
    rmsnorm(acc, lay.post_ffw_norm, hp.rms_eps, acc);
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.x[i] += acc[i];
    }
}

/**
 * kolibri1_layer over n tokens at base .. base + n - 1 (x: their rows,
 * token-major), for the CPU batched prefill (i#739): the projections,
 * the routed experts (grouped by expert, so each is read once for the
 * tokens that picked it) and the shared expert as batched matvecs; the
 * norms, the attention (kolibri1_attend, token by token, each after
 * its own cache rows land) and the per-token mixture as kolibri1_layer.
 * Each token gets kolibri1_layer's result where the batched matvec
 * equals the per-token one.
 */
void kolibri1_layer_batch(const TransformerModel& m,
                          const TransformerModel::Layer& lay,
                          kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                          TransformerModel::Workspace& ws, std::uint32_t l,
                          std::uint32_t base, std::uint32_t n,
                          std::span<float> x) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t E = hp.n_embd;
    const std::size_t q_dim = std::size_t{hp.n_heads} * hp.head_dim;
    const std::size_t kv_dim = std::size_t{hp.n_kv_heads} * hp.head_dim;
    const std::uint32_t K = hp.n_expert_used;
    auto row = [E](std::vector<float>& v, std::uint32_t t) {
        return std::span<float>(v.data() + std::size_t{t} * E, E);
    };
    auto xrow = [&](std::uint32_t t) {
        return x.subspan(std::size_t{t} * E, E);
    };

    // Attention.
    std::vector<float> xb(std::size_t{n} * E);
    for (std::uint32_t t = 0; t < n; ++t) {
        rmsnorm(xrow(t), lay.attn_norm, hp.rms_eps, row(xb, t));
    }
    std::vector<float> q(n * q_dim), k(n * kv_dim), v(n * kv_dim),
        att(n * q_dim), o(std::size_t{n} * E);
    matvec_batch(op, lay.wq, xb, q, n);
    matvec_batch(op, lay.wk, xb, k, n);
    matvec_batch(op, lay.wv, xb, v, n);
    for (std::uint32_t t = 0; t < n; ++t) {
        kolibri1_attend(m, lay, cache, seq, l, base + t,
                        {q.data() + t * q_dim, q_dim},
                        {k.data() + t * kv_dim, kv_dim},
                        {v.data() + t * kv_dim, kv_dim},
                        att.data() + t * q_dim);
    }
    matvec_batch(op, lay.wo, att, o, n);
    for (std::uint32_t t = 0; t < n; ++t) {
        rmsnorm(row(o, t), lay.post_attn_norm, hp.rms_eps, row(o, t));
        const std::span<float> xt = xrow(t);
        const std::span<float> ot = row(o, t);
        for (std::uint32_t i = 0; i < E; ++i) {
            xt[i] += ot[i];
        }
    }

    // MoE: route every token, then each picked expert once over the
    // tokens that picked it.
    for (std::uint32_t t = 0; t < n; ++t) {
        rmsnorm(xrow(t), lay.ffn_norm, hp.rms_eps, row(xb, t));
    }
    std::vector<std::uint32_t> ids(std::size_t{n} * K);
    std::vector<float> wts(std::size_t{n} * K);
    {
        // The router logits for every token at once (the per-token
        // layer's op.matvec, batched).
        std::vector<float> logits(std::size_t{n} * hp.n_expert);
        matvec_batch(op, lay.gate_inp, xb, logits, n);
        std::vector<std::uint32_t> idx;
        std::vector<float> wgt;
        for (std::uint32_t t = 0; t < n; ++t) {
            kolibri1_route(hp, lay,
                           {logits.data() + std::size_t{t} * hp.n_expert,
                            hp.n_expert},
                           idx, wgt);
            std::copy_n(idx.begin(), K, ids.begin() + std::size_t{t} * K);
            std::copy_n(wgt.begin(), K, wts.begin() + std::size_t{t} * K);
        }
    }
    struct Use {
        std::uint32_t e, p;  // expert, pair t * K + slot
    };
    std::vector<Use> uses(std::size_t{n} * K);
    for (std::uint32_t p = 0; p < n * K; ++p) {
        uses[p] = {ids[p], p};
    }
    std::stable_sort(uses.begin(), uses.end(),
                     [](const Use& a, const Use& b) { return a.e < b.e; });
    const std::uint32_t ff = hp.n_ff_exp;
    std::vector<float> dn(std::size_t{n} * K * E);
    std::vector<float> xe, ge, ue, de;
    for (std::size_t u0 = 0; u0 < uses.size();) {
        std::size_t u1 = u0;
        while (u1 < uses.size() && uses[u1].e == uses[u0].e) ++u1;
        const auto ne = static_cast<std::uint32_t>(u1 - u0);
        const std::uint32_t e = uses[u0].e;
        xe.resize(std::size_t{ne} * E);
        for (std::uint32_t j = 0; j < ne; ++j) {
            const std::uint32_t t = uses[u0 + j].p / K;
            std::copy_n(xb.data() + std::size_t{t} * E, E,
                        xe.data() + std::size_t{j} * E);
        }
        ge.resize(std::size_t{ne} * ff);
        ue.resize(ge.size());
        de.resize(std::size_t{ne} * E);
        matvec_batch(op, lay.gate_exps.expert(e), xe, ge, ne);
        matvec_batch(op, lay.up_exps.expert(e), xe, ue, ne);
        for (std::uint32_t j = 0; j < ne; ++j) {
            const std::span<float> g(ge.data() + std::size_t{j} * ff, ff);
            silu_mul(g, {ue.data() + std::size_t{j} * ff, ff}, g);
        }
        matvec_batch(op, lay.down_exps.expert(e), ge, de, ne);
        for (std::uint32_t j = 0; j < ne; ++j) {
            std::copy_n(de.data() + std::size_t{j} * E, E,
                        dn.data() + std::size_t{uses[u0 + j].p} * E);
        }
        u0 = u1;
    }
    const std::uint32_t fs = hp.n_ff_shexp;
    std::vector<float> gs(std::size_t{n} * fs), us(gs.size()),
        sh(std::size_t{n} * E);
    matvec_batch(op, lay.gate_shexp, xb, gs, n);
    matvec_batch(op, lay.up_shexp, xb, us, n);
    for (std::uint32_t t = 0; t < n; ++t) {
        const std::span<float> g(gs.data() + std::size_t{t} * fs, fs);
        silu_mul(g, {us.data() + std::size_t{t} * fs, fs}, g);
    }
    matvec_batch(op, lay.down_shexp, gs, sh, n);
    std::span<float> acc(ws.moe_acc.data(), E);
    for (std::uint32_t t = 0; t < n; ++t) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (std::uint32_t s = 0; s < K; ++s) {
            const std::size_t p = std::size_t{t} * K + s;
            kolibri1_add(acc.data(), wts[p], dn.data() + p * E, E);
        }
        kolibri1_add(acc.data(), 1.0f, sh.data() + std::size_t{t} * E, E);
        rmsnorm(acc, lay.post_ffw_norm, hp.rms_eps, acc);
        const std::span<float> xt = xrow(t);
        for (std::uint32_t i = 0; i < E; ++i) {
            xt[i] += acc[i];
        }
    }
}

// gpt-oss (OpenAI; gpt-oss). GQA with q / k / v / output biases, NEOX
// YaRN rope on every layer, a learned sink logit per head in the
// attention softmax, and sliding-window layers (by default the even
// ones) between global ones. Every layer is MoE: the router (with a
// bias) picks the top k logits and weighs them by a softmax over those
// k; each expert has biases and the clamped SwiGLU below. Mirrors
// llama.cpp's llama_model_openai_moe graph.
void gpt_oss_hparams(const gguf::GgufFile& g, const std::string& p,
                     Hparams& hp) {
    hp.arch = Arch::kLlama;
    hp.head_dim = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.key_length").value_or(0));
    const auto vlen = g.get_uint(p + "attention.value_length");
    if (hp.head_dim == 0 || (vlen && *vlen != hp.head_dim)) {
        throw gguf::Error("gpt-oss: unsupported key/value lengths");
    }
    if (hp.n_kv_heads == 0 || hp.n_heads % hp.n_kv_heads != 0) {
        throw gguf::Error("invalid kv head configuration");
    }
    hp.n_ff_exp = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_feed_forward_length").value_or(0));
    if (hp.n_expert == 0 || hp.n_ff_exp == 0) {
        throw gguf::Error(
            "gpt-oss: missing expert_count or a scalar "
            "expert_feed_forward_length");
    }
    hp.n_expert_shared = 0;
    // llama.cpp skips a scale of 0 or 1.
    hp.expert_weights_scale =
        get_float(g, p + "expert_weights_scale", 1.0f);
    if (hp.expert_weights_scale == 0.0f) {
        hp.expert_weights_scale = 1.0f;
    }
    hp.swa_window = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.sliding_window").value_or(0));
    if (hp.swa_window == 0) {
        throw gguf::Error("gpt-oss: missing attention.sliding_window");
    }
    // As llama.cpp's load_swa_pattern(ml, 2): a per-layer array, else a
    // period n (layer l slides when l % n < n - 1), else 2.
    const std::string pk = p + "attention.sliding_window_pattern";
    if (const auto* pat = g.get_array(pk)) {
        if (pat->size() != hp.n_layers) {
            throw gguf::Error("gpt-oss: sliding_window_pattern length");
        }
        hp.swa_layers = swa_pattern(*pat, "gpt-oss");
    } else {
        const std::uint64_t n = g.get_uint(pk).value_or(2);
        hp.swa_layers.resize(hp.n_layers);
        for (std::uint32_t l = 0; l < hp.n_layers; ++l) {
            hp.swa_layers[l] = n == 0 || l % n < n - 1;
        }
    }
    hp.rope_freq_base_swa =
        get_float(g, p + "rope.freq_base_swa", hp.rope_freq_base);
    hp.rope_neox = true;
    // YaRN: llama.cpp cancels its attention factor and ggml then scales
    // cos and sin by 1 + 0.1 ln(factor); the scores keep 1 / sqrt(hd).
    const float factor = get_float(g, p + "rope.scaling.factor", 0.0f);
    if (g.get_string(p + "rope.scaling.type") == "yarn" && factor > 1.0f) {
        hp.yarn.freq_scale = 1.0f / factor;
        hp.yarn.n_ctx_orig = static_cast<std::uint32_t>(
            g.get_uint(p + "rope.scaling.original_context_length")
                .value_or(hp.n_ctx));
        hp.yarn.mscale = 1.0f + 0.1f * std::log(factor);
        hp.yarn.beta_fast =
            get_float(g, p + "rope.scaling.yarn_beta_fast", 32.0f);
        hp.yarn.beta_slow =
            get_float(g, p + "rope.scaling.yarn_beta_slow", 1.0f);
    }
    hp.custom_layer = true;
    hp.q8k_default = true;  // the goldens are llama.cpp's
    hp.kq_scale = 1.0f / std::sqrt(static_cast<float>(hp.head_dim));
}

void gpt_oss_attention_tensors(const gguf::GgufFile& g,
                               const std::string& bp, const Hparams& hp,
                               TransformerModel::Layer& lay) {
    const std::uint32_t q_dim = hp.n_heads * hp.head_dim;
    const std::uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    const std::uint32_t E = hp.n_embd;
    lay.wq = need_mat(g, bp + "attn_q.weight", E, q_dim);
    lay.wk = need_mat(g, bp + "attn_k.weight", E, kv_dim);
    lay.wv = need_mat(g, bp + "attn_v.weight", E, kv_dim);
    lay.wo = need_mat(g, bp + "attn_output.weight", q_dim, E);
    lay.wq_bias = need_vec(g, bp + "attn_q.bias", q_dim);
    lay.wk_bias = need_vec(g, bp + "attn_k.bias", kv_dim);
    lay.wv_bias = need_vec(g, bp + "attn_v.bias", kv_dim);
    lay.wo_bias = need_vec(g, bp + "attn_output.bias", E);
    lay.attn_sinks = need_vec(g, bp + "attn_sinks.weight", hp.n_heads);
    lay.ffn_norm = need_vec(g, bp + "post_attention_norm.weight", E);
    lay.gate_inp_bias = need_vec(g, bp + "ffn_gate_inp.bias", hp.n_expert);
    lay.gate_exps_bias =
        need_mat(g, bp + "ffn_gate_exps.bias", hp.n_ff_exp, hp.n_expert);
    lay.up_exps_bias =
        need_mat(g, bp + "ffn_up_exps.bias", hp.n_ff_exp, hp.n_expert);
    lay.down_exps_bias =
        need_mat(g, bp + "ffn_down_exps.bias", E, hp.n_expert);
}

/** Unused: gpt-oss runs gpt_oss_layer. */
void gpt_oss_attention(const TransformerModel&,
                       const TransformerModel::Layer&, kv::PagedKvCache&,
                       kv::PagedKvCache::Seq&, TransformerModel::Workspace&,
                       std::uint32_t, std::uint32_t) {
    throw std::logic_error("gpt-oss: attention runs in its layer body");
}

}  // namespace

void gpt_oss_route(const Hparams& hp, std::span<const float> logits,
                   std::vector<std::uint32_t>& idx,
                   std::vector<float>& wgt) {
    idx.resize(hp.n_expert);
    for (std::uint32_t e = 0; e < hp.n_expert; ++e) idx[e] = e;
    std::partial_sort(idx.begin(), idx.begin() + hp.n_expert_used,
                      idx.end(), [&](std::uint32_t a, std::uint32_t b) {
                          return logits[a] > logits[b] ||
                                 (logits[a] == logits[b] && a < b);
                      });
    idx.resize(hp.n_expert_used);
    wgt.resize(hp.n_expert_used);
    float mx = logits[idx[0]];
    double sum = 0.0;  // ggml sums the softmax in double
    for (std::uint32_t k = 0; k < hp.n_expert_used; ++k) {
        wgt[k] = std::exp(logits[idx[k]] - mx);
        sum += wgt[k];
    }
    const auto inv = static_cast<float>(1.0 / sum);
    for (float& w : wgt) {
        w = w * inv * hp.expert_weights_scale;
    }
}

void gpt_oss_swiglu(std::span<float> gate, std::span<const float> up) {
    constexpr float kAlpha = 1.702f, kLimit = 7.0f;
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const float x = std::min(gate[i], kLimit);
        const float y = std::clamp(up[i], -kLimit, kLimit);
        gate[i] = x / (1.0f + std::exp(kAlpha * (-x))) * (y + 1.0f);
    }
}

namespace {

/** x[i] += b[i]. */
void add_bias(std::span<float> x, std::span<const float> b) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] += b[i];
    }
}

/**
 * gpt-oss's attention for one token at pos once q, k and v are
 * projected (biases in): NEOX YaRN rope on q and k, k and v into the
 * cache, then per head a softmax over the window's scores and the
 * head's sink logit (the sink adds to the max and the sum, with no
 * value row), into out (q_dim floats).
 */
void gpt_oss_attend(const TransformerModel& m, kv::PagedKvCache& cache,
                    kv::PagedKvCache::Seq& seq,
                    const TransformerModel::Layer& lay, std::uint32_t l,
                    std::uint32_t pos, std::span<float> q,
                    std::span<float> kbuf, std::span<const float> vbuf,
                    float* out) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const std::uint32_t hd = hp.head_dim;
    const std::size_t kv_dim = std::size_t{hp.n_kv_heads} * hd;
    const std::uint32_t group = hp.n_heads / hp.n_kv_heads;
    const bool swa = hp.swa_layers[l];
    const float base = swa ? hp.rope_freq_base_swa : hp.rope_freq_base;
    rope_neox_yarn(q, hp.n_heads, hd, pos, base, hp.yarn);
    rope_neox_yarn(kbuf, hp.n_kv_heads, hd, pos, base, hp.yarn);
    const std::uint32_t t0 =
        swa && pos + 1 > hp.swa_window ? pos + 1 - hp.swa_window : 0;
    const std::uint32_t n = pos + 1 - t0;
    thread_local std::vector<float> kmat, vmat, att;
    const float* kbase = nullptr;
    const float* vbase = nullptr;
    if (cache.quantized()) {
        cache.store_row(seq, l, pos, false, kbuf);
        cache.store_row(seq, l, pos, true, vbuf);
        kmat.resize(n * kv_dim);
        vmat.resize(n * kv_dim);
        for (std::uint32_t t = t0; t <= pos; ++t) {
            cache.load_row(seq, l, t, false,
                           {kmat.data() + (t - t0) * kv_dim, kv_dim});
            cache.load_row(seq, l, t, true,
                           {vmat.data() + (t - t0) * kv_dim, kv_dim});
        }
        kbase = kmat.data();
        vbase = vmat.data();
    } else {
        std::copy(kbuf.begin(), kbuf.end(), cache.k(seq, l, pos));
        std::copy(vbuf.begin(), vbuf.end(), cache.v(seq, l, pos));
    }
    auto krow = [&](std::uint32_t t) -> const float* {
        return kbase ? kbase + std::size_t{t - t0} * kv_dim
                     : cache.k(seq, l, t);
    };
    auto vrow = [&](std::uint32_t t) -> const float* {
        return vbase ? vbase + std::size_t{t - t0} * kv_dim
                     : cache.v(seq, l, t);
    };
    att.resize(n);
    for (std::uint32_t h = 0; h < hp.n_heads; ++h) {
        const float* qh = q.data() + std::size_t{h} * hd;
        const std::size_t kvh = std::size_t{h / group} * hd;
        const float sink = lay.attn_sinks[h];
        float mx = sink;
        for (std::uint32_t t = t0; t <= pos; ++t) {
            const float* kt = krow(t) + kvh;
            float sc = 0.0f;
            for (std::uint32_t i = 0; i < hd; ++i) {
                sc += qh[i] * kt[i];
            }
            att[t - t0] = sc * hp.kq_scale;
            mx = std::max(mx, att[t - t0]);
        }
        double sum = 0.0;
        for (float& a : att) {
            a = std::exp(a - mx);
            sum += a;
        }
        sum += std::exp(sink - mx);
        const auto inv = static_cast<float>(1.0 / sum);
        float* oh = out + std::size_t{h} * hd;
        std::fill(oh, oh + hd, 0.0f);
        for (std::uint32_t t = t0; t <= pos; ++t) {
            const float* vt = vrow(t) + kvh;
            const float a = att[t - t0] * inv;
            for (std::uint32_t i = 0; i < hd; ++i) {
                oh[i] += a * vt[i];
            }
        }
    }
}

void gpt_oss_layer(const TransformerModel& m,
                   const TransformerModel::Layer& lay,
                   kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                   TransformerModel::Workspace& ws, std::uint32_t l,
                   std::uint32_t pos) {
    using namespace locus::backend;
    const Hparams& hp = m.hparams();
    const Ops op = m.ops();
    const std::uint32_t E = hp.n_embd;
    const std::size_t q_dim = std::size_t{hp.n_heads} * hp.head_dim;
    const std::size_t kv_dim = std::size_t{hp.n_kv_heads} * hp.head_dim;

    // Attention.
    rmsnorm(ws.x, lay.attn_norm, hp.rms_eps, ws.xb);
    std::span<float> q(ws.q.data(), q_dim);
    thread_local std::vector<float> kbuf, vbuf;
    kbuf.resize(kv_dim);
    vbuf.resize(kv_dim);
    matvec_mt(op, lay.wq, ws.xb, q);
    matvec_mt(op, lay.wk, ws.xb, kbuf);
    matvec_mt(op, lay.wv, ws.xb, vbuf);
    add_bias(q, lay.wq_bias);
    add_bias(kbuf, lay.wk_bias);
    add_bias(vbuf, lay.wv_bias);
    gpt_oss_attend(m, cache, seq, lay, l, pos, q, kbuf, vbuf,
                   ws.out.data());
    matvec_mt(op, lay.wo, {ws.out.data(), q_dim}, ws.xb2);
    add_bias(ws.xb2, lay.wo_bias);
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.x[i] += ws.xb2[i];
    }

    // MoE: biased router, softmax over the top k, biased experts.
    rmsnorm(ws.x, lay.ffn_norm, hp.rms_eps, ws.xb);
    std::span<float> logits(ws.router.data(), hp.n_expert);
    op.matvec(lay.gate_inp, ws.xb, logits);
    add_bias(logits, lay.gate_inp_bias);
    thread_local std::vector<std::uint32_t> idx;
    thread_local std::vector<float> wgt, bias;
    gpt_oss_route(hp, logits, idx, wgt);
    const std::uint32_t ff = hp.n_ff_exp;
    std::span<float> gate(ws.gate.data(), ff), up(ws.up.data(), ff);
    std::span<float> acc(ws.moe_acc.data(), E);
    bias.resize(std::max(ff, E));
    for (std::uint32_t k = 0; k < hp.n_expert_used; ++k) {
        const std::uint32_t e = idx[k];
        matvec_mt(op, lay.up_exps.expert(e), ws.xb, up);
        dequant_row(lay.up_exps_bias, e, {bias.data(), ff});
        add_bias(up, {bias.data(), ff});
        matvec_mt(op, lay.gate_exps.expert(e), ws.xb, gate);
        dequant_row(lay.gate_exps_bias, e, {bias.data(), ff});
        add_bias(gate, {bias.data(), ff});
        gpt_oss_swiglu(gate, up);
        matvec_mt(op, lay.down_exps.expert(e), gate, ws.xb2);
        dequant_row(lay.down_exps_bias, e, {bias.data(), E});
        add_bias(ws.xb2, {bias.data(), E});
        // llama.cpp's sum: the first weighted expert, then the others
        // added in order.
        for (std::uint32_t i = 0; i < E; ++i) {
            const float v = ws.xb2[i] * wgt[k];
            acc[i] = k == 0 ? v : acc[i] + v;
        }
    }
    for (std::uint32_t i = 0; i < E; ++i) {
        ws.x[i] += acc[i];
    }
}

const ArchSpec kArchs[] = {
    {"llama",
     "Llama family (dense or Mixtral-style MoE, GQA)",
     &llama_hparams, &llama_attention_tensors, &llama_attention,
     &llama_kv_dim, nullptr, nullptr, nullptr, true},
    // Granite Guardian 3.1 / 3.3 (i#1900): llama's attention, tensors and
    // batch paths; the GPU full forwards decline its scales.
    {"granite",
     "IBM Granite 3.x dense (llama plus embedding, residual, attention "
     "and logit scales)",
     &granite_hparams, &llama_attention_tensors, &llama_attention,
     &llama_kv_dim, nullptr, nullptr, nullptr, true},
    {"deepseek2",
     "DeepSeek-V2 family (MLA latent attention, DeepSeek MoE)",
     &deepseek2_hparams, &deepseek2_attention_tensors,
     &deepseek2_attention, &deepseek2_kv_dim},
    {"glm-dsa",
     "GLM-5.2 family (MLA + DeepSeek MoE + DSA lightning "
     "indexer beyond top_k tokens)",
     &glm_dsa_hparams, &glm_dsa_attention_tensors,
     &glm_dsa_attention, &glm_dsa_kv_dim},
    {"qwen2",
     "Qwen2 / Qwen2.5 dense (GQA + q/k/v bias, NEOX rope)",
     &qwen2_hparams, &qwen2moe_attention_tensors, &qwen2moe_attention,
     &llama_kv_dim, nullptr, nullptr, nullptr, false, true},
    {"qwen2vl",
     "Qwen2-VL / Qwen2.5-VL language model (qwen2 + M-RoPE)",
     &qwen2vl_hparams, &qwen2moe_attention_tensors, &qwen2moe_attention,
     &llama_kv_dim, nullptr, nullptr, nullptr, false, true},
    {"qwen2moe",
     "Qwen1.5/2 MoE (GQA + q/k/v bias, routed + gated shared "
     "expert)",
     &qwen2moe_hparams, &qwen2moe_attention_tensors,
     &qwen2moe_attention, &llama_kv_dim, nullptr, nullptr, nullptr, false,
     true},
    {"qwen3moe",
     "Qwen3 MoE / Qwen3-Coder (GQA + per-head q/k norm, routed "
     "experts)",
     &qwen3moe_hparams, &qwen3moe_attention_tensors,
     &qwen3moe_attention, &llama_kv_dim},
    // Dense Qwen3 (i#1106: Qwen3Guard): qwen3moe's attention and
    // hparams (with no experts, the layers take the dense SwiGLU FFN).
    {"qwen3",
     "Qwen3 dense (GQA + per-head q/k norm, NEOX rope)",
     &qwen3moe_hparams, &qwen3moe_attention_tensors,
     &qwen3moe_attention, &llama_kv_dim, nullptr, nullptr, nullptr, false,
     false, nullptr, true},
    {"qwen3vl",
     "Qwen3-VL language model (qwen3 + interleaved M-RoPE; text "
     "positions)",
     &qwen3vl_hparams, &qwen3moe_attention_tensors,
     &qwen3moe_attention, &llama_kv_dim, nullptr, nullptr, nullptr, false,
     false, nullptr, true},
    {"dbrx",
     "DBRX (GQA, fused QKV + clip_qkv, LayerNorm, fine-grained "
     "MoE 16x/4)",
     &dbrx_hparams, &dbrx_attention_tensors, &dbrx_attention,
     &llama_kv_dim},
    {"muse-spark",
     "Muse Spark (gated GQA, SWA / NoPE layers, norm-preserving "
     "residuals, latent MoE)",
     &muse_spark_hparams, &muse_spark_attention_tensors,
     &muse_spark_attention, &llama_kv_dim, &muse_spark_layer},
    {"kolibri1",
     "Kolibri-1 (GQA + q/k norm, SWA / NoPE layers, post norms, "
     "sigmoid MoE with logit-biased selection + shared expert)",
     &kolibri1_hparams, &kolibri1_attention_tensors, &kolibri1_attention,
     &llama_kv_dim, &kolibri1_layer, nullptr, nullptr, false, false,
     &kolibri1_layer_batch},
    {"gpt-oss",
     "gpt-oss (GQA + biases, attention sinks, SWA / global layers, "
     "YaRN, top-k softmax MoE with biased clamped-SwiGLU experts)",
     &gpt_oss_hparams, &gpt_oss_attention_tensors, &gpt_oss_attention,
     &llama_kv_dim, &gpt_oss_layer},
    {"deepseek41",
     "DeepSeek-V4.1-Flash (hyper-connections, MQA with compressed / "
     "indexed history and sinks, Engram, sqrt-softplus MoE)",
     &deepseek41::load_hparams, &deepseek41::load_layer,
     &deepseek41::attention, &deepseek41::kv_dim, nullptr,
     &deepseek41::forward, &deepseek41::cache_layers},
};

}  // namespace

std::span<const ArchSpec> archs() { return kArchs; }

const ArchSpec* find_arch(std::string_view name) {
    for (const ArchSpec& a : kArchs) {
        if (a.name == name) {
            return &a;
        }
    }
    return nullptr;
}

}  // namespace locus::model
