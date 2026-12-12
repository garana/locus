// CUDA forward of a plain llama model (i#517): each layer's activations
// stay on the GPU between the matvecs, the norms, RoPE, the attention
// over the device KV mirror and the residual adds.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string_view>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/model/arch.hpp"
#include "locus/model/transformer.hpp"

namespace locus::model {

namespace {

/** Grow-only device buffers of one thread's CUDA forward. */
struct DevBufs {
    float *x = nullptr, *xb = nullptr, *q = nullptr, *k = nullptr,
          *v = nullptr, *att = nullptr, *o = nullptr, *gate = nullptr,
          *up = nullptr, *scratch = nullptr, *logits = nullptr,
          *cs = nullptr, *stage = nullptr;
    void *rows = nullptr, *blocks = nullptr, *meta = nullptr;
    std::map<const void*, std::size_t> cap;

    /** Makes p hold at least n floats. @returns false when it cannot. */
    bool floats(float*& p, std::size_t n) {
        std::size_t& have = cap[&p];
        if (n <= have && p != nullptr) {
            return true;
        }
        backend::cuda_dev_free(p);
        p = backend::cuda_dev_alloc(n);
        have = p != nullptr ? n : 0;
        return p != nullptr;
    }
    bool bytes(void*& p, std::size_t n) {
        std::size_t& have = cap[&p];
        if (n <= have && p != nullptr) {
            return true;
        }
        backend::cuda_dev_free_bytes(p);
        p = backend::cuda_dev_alloc_bytes(n);
        have = p != nullptr ? n : 0;
        return p != nullptr;
    }
};

/** The KV attention of layer l over the mirror: the n queries in b.q
 *  (qd floats a row) into b.att, with the block and query tables on the
 *  host and their device copies in b. */
backend::KvAttend attend_args(const kv::PagedKvCache& cache,
                              std::uint32_t l, const void* mirror,
                              const std::vector<std::uint32_t>& blocks,
                              const std::vector<std::uint32_t>& meta,
                              std::uint32_t n, const Hparams& hp,
                              const DevBufs& b, std::size_t qd) {
    backend::KvAttend a;
    a.mirror = mirror;
    a.half = cache.mirror_half();
    a.blocks = blocks.data();
    a.n_blocks = static_cast<std::uint32_t>(blocks.size());
    a.block_stride = cache.block_floats();
    a.layer_off = cache.layer_offset(l);
    a.v_off = cache.layer_floats() / 2;
    a.block_tokens = cache.geometry().block_tokens;
    a.n_heads = hp.n_heads;
    a.n_kv_heads = hp.n_kv_heads;
    a.head_dim = hp.head_dim;
    a.kq_scale = hp.kq_scale;
    a.n_q = n;
    a.q_pos = meta.data();
    a.q_table = meta.data() + n;
    a.q = b.q;
    a.out = b.att;
    a.q_stride = qd;
    a.device_io = true;
    a.dev_blocks = b.blocks;
    a.dev_meta = b.meta;
    return a;
}

/** Copies the n tokens' new K and V rows of every layer (kvd floats
 *  each, from the device staging area `stage`) into the host pool,
 *  which stays the source of truth; an F16 pool rounds them as the
 *  scatter rounded the mirror's. */
void store_kv_rows(kv::PagedKvCache& cache,
                   std::span<kv::PagedKvCache::Seq* const> seqs,
                   std::span<const std::uint32_t> pos, std::uint32_t n,
                   const std::vector<float>& stage,
                   std::size_t stage_stride, std::size_t kvd,
                   std::uint32_t layers) {
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t l = 0; l < layers; ++l) {
            const float* src =
                stage.data() + t * stage_stride + std::size_t{l} * 2 * kvd;
            if (cache.quantized()) {
                cache.store_row(*seqs[t], l, pos[t], false, {src, kvd});
                cache.store_row(*seqs[t], l, pos[t], true,
                                {src + kvd, kvd});
                continue;
            }
            std::memcpy(cache.k(*seqs[t], l, pos[t]), src,
                        kvd * sizeof(float));
            std::memcpy(cache.v(*seqs[t], l, pos[t]), src + kvd,
                        kvd * sizeof(float));
        }
    }
}

}  // namespace

TransformerModel::PoolClaim::~PoolClaim() {
    backend::cuda_pool_forget(this);
}

bool TransformerModel::cuda_forward_supported() const {
    static const bool off = [] {
        const char* e = std::getenv("LOCUS_CUDA_FORWARD");
        return e != nullptr && std::string_view(e) == "0";
    }();
    // The plain llama attention, or qwen2's (q / k / v biases, NEOX
    // RoPE; not qwen2vl's M-RoPE, whose text positions are not the
    // sequence's), as Metal's forward takes (i#1196).
    const bool attn_ok =
        spec_->plain_attention ||
        (spec_->qwen2_attention && hp_.rope_sections[0] == 0);
    if (off || backend_->name != "cuda" || !attn_ok ||
        layer_begin_ != 0 || layer_end_ != hp_.n_layers ||
        hp_.norm_type != NormType::kRmsNorm || hp_.embd_norm ||
        hp_.n_kv_heads == 0 || out_w_.rows != hp_.n_vocab ||
        ops().kv_attend == nullptr) {
        return false;
    }
    for (const Layer& lay : layers_) {
        if (lay.is_moe()) {
            return false;
        }
    }
    // Weights the pool cannot keep resident page through it on every
    // step, and the per-op path is faster then (Orpheus 3B Q4_K_M on a
    // 2 GB card, i#1196: 2.08 GB of weights, an 0.83 GB budget):
    // decline. No margin: Llama 3.2 1B Q8_0 (1.31 GB) fills 96% of its
    // 1.37 GB budget and runs resident; a 10% margin sent it per op
    // (decode 25.8 to 23.6 tok/s). The pool first learns the weights,
    // so a card that holds them gets a budget that covers them (i#1407:
    // with a desktop's 276 MB taken, that model missed an 80% budget by
    // 115 MB and ran at 0.15x prefill, 0.30x decode).
    const backend::Ops& op = backend_->ops;
    if (op.pool_expect != nullptr) {
        op.pool_expect(pool_claim_.get(), weight_bytes_);
    }
    if (op.pool_budget != nullptr && weight_bytes_ > op.pool_budget()) {
        return false;
    }
    return true;
}

bool TransformerModel::cuda_forward(
    std::span<const tok::TokenId> toks,
    std::span<kv::PagedKvCache::Seq* const> seqs,
    std::span<const std::uint32_t> pos, kv::PagedKvCache& cache,
    Workspace& ws, std::span<float> logits, bool all_logits,
    std::span<const float* const> embd, LogitRows rows_out) const {
    using namespace locus::backend;
    const auto n = static_cast<std::uint32_t>(toks.size());
    // An F32 or F16 cache with its mirror (only those keep one).
    if (n == 0 || !cuda_forward_supported() ||
        cache.mirror_data() == nullptr) {
        return false;
    }
    // Empty logits: no head (a prompt chunk before its last, i#1440).
    const bool with_head = !logits.empty();
    if ((!embd.empty() && embd.size() != n) || (!with_head && all_logits)) {
        return false;
    }
    const auto embedded = [&](std::uint32_t t) {
        return !embd.empty() && embd[t] != nullptr;
    };
    for (std::uint32_t t = 0; t < n; ++t) {
        if ((!embedded(t) &&
             (toks[t] < 0 ||
              static_cast<std::uint32_t>(toks[t]) >= hp_.n_vocab)) ||
            pos[t] + 1 > hp_.n_ctx || pos[t] >= cache.capacity(*seqs[t])) {
            return false;  // the host path reports it
        }
    }
    const Ops op = ops();
    const std::uint32_t E = hp_.n_embd, hd = hp_.head_dim,
                        H = hp_.n_heads, KV = hp_.n_kv_heads,
                        ff = hp_.n_ff, V = hp_.n_vocab, L = hp_.n_layers;
    const std::size_t qd = std::size_t{H} * hd;
    const std::size_t kvd = std::size_t{KV} * hd;
    const std::uint32_t nh = all_logits ? n : 1;  // tokens with logits
    // The last layer's output is read only for the tokens with logits:
    // none in a chunk before the prompt's last, the last token in that
    // one. So past its K / V rows, that layer runs for those m tokens
    // only, from row t0 (as the CPU forward and llama.cpp's inp_out_ids;
    // i#1446, i#1448).
    const std::uint32_t m = with_head ? nh : 0;
    const std::uint32_t t0 = n - m;
    const std::uint32_t bt = cache.geometry().block_tokens;
    // The head rows to compute, [lo, lo + R) (speech needs only its own
    // tokens', i#689); the rest of each token's logits are -inf. A bad
    // range is checked before the subtraction, which would wrap.
    if (rows_out.end != 0 &&
        (rows_out.begin >= rows_out.end || rows_out.end > V)) {
        return false;  // the host path reports it
    }
    const std::uint32_t lo = rows_out.end == 0 ? 0 : rows_out.begin;
    const std::uint32_t R = (rows_out.end == 0 ? V : rows_out.end) - lo;
    const Mat head = R == V ? out_w_ : mat_rows(out_w_, lo, R);
    // qwen2_attention: NEOX RoPE (qwen2moe_attention's rope_neox_yarn).
    const bool neox = spec_->qwen2_attention;

    // Host tables: embeddings, RoPE (cos, sin) pairs, each token's row
    // offset in the mirror, and the attention's block tables (one per
    // distinct sequence) and query table (positions, then offsets).
    std::vector<float> xh(std::size_t{n} * E), cs(std::size_t{n} * hd);
    std::vector<std::uint64_t> rows(n);
    std::vector<std::uint32_t> blocks, meta(std::size_t{2} * n);
    std::map<const kv::PagedKvCache::Seq*, std::uint32_t> table_of;
    for (std::uint32_t t = 0; t < n; ++t) {
        const kv::PagedKvCache::Seq& s = *seqs[t];
        if (embedded(t)) {
            std::copy_n(embd[t], E, xh.data() + std::size_t{t} * E);
        } else {
            op.dequant_row(embd_, static_cast<std::uint32_t>(toks[t]),
                           {xh.data() + std::size_t{t} * E, E});
        }
        if (neox) {
            rope_neox_table(hd, pos[t], hp_.rope_freq_base, Yarn{},
                            {cs.data() + std::size_t{t} * hd, hd});
        } else {
            rope_norm_table(hd, pos[t], hp_.rope_freq_base, rope_factors(),
                            {cs.data() + std::size_t{t} * hd, hd});
        }
        rows[t] = std::uint64_t{s.blocks[pos[t] / bt]} * cache.block_floats() +
                  std::uint64_t{pos[t] % bt} * kvd;
        auto [it, fresh] = table_of.try_emplace(
            &s, static_cast<std::uint32_t>(blocks.size()));
        if (fresh) {
            blocks.insert(blocks.end(), s.blocks.begin(), s.blocks.end());
        }
        meta[t] = pos[t];
        meta[n + t] = it->second;
    }
    // The last layer's query table for rows t0 .. n - 1 (its m
    // positions, then their offsets), uploaded with the rest.
    if (m != 0 && m != n) {
        meta.resize(std::size_t{2} * (n + m));
        for (std::uint32_t i = 0; i < m; ++i) {
            meta[std::size_t{2} * n + i] = meta[t0 + i];
            meta[std::size_t{2} * n + m + i] = meta[n + t0 + i];
        }
    }

    thread_local DevBufs b;
    // The batch kernels' row-major slices go through scratch before the
    // transpose: rows * min(n, 32) floats for the widest weight.
    const std::size_t widest =
        std::max<std::size_t>({qd, E, ff, all_logits ? R : 0});
    const std::size_t stage_stride = std::size_t{L} * 2 * kvd;
    if (!b.floats(b.x, std::size_t{n} * E) ||
        !b.floats(b.xb, std::size_t{n} * E) ||
        !b.floats(b.q, std::size_t{n} * qd) ||
        !b.floats(b.k, std::size_t{n} * kvd) ||
        !b.floats(b.v, std::size_t{n} * kvd) ||
        !b.floats(b.att, std::size_t{n} * qd) ||
        !b.floats(b.o, std::size_t{n} * E) ||
        !b.floats(b.gate, std::size_t{n} * ff) ||
        !b.floats(b.up, std::size_t{n} * ff) ||
        !b.floats(b.scratch, widest * std::min<std::uint32_t>(n, 32)) ||
        !b.floats(b.logits, std::size_t{nh} * R) ||
        !b.floats(b.cs, cs.size()) ||
        !b.floats(b.stage, std::size_t{n} * stage_stride) ||
        !b.bytes(b.rows, rows.size() * sizeof(std::uint64_t)) ||
        !b.bytes(b.blocks, blocks.size() * sizeof(std::uint32_t)) ||
        !b.bytes(b.meta, meta.size() * sizeof(std::uint32_t))) {
        return false;
    }
    if (!cuda_dev_upload(b.x, xh.data(), xh.size()) ||
        !cuda_dev_upload(b.cs, cs.data(), cs.size()) ||
        !cuda_dev_upload_bytes(b.rows, rows.data(),
                               rows.size() * sizeof(std::uint64_t)) ||
        !cuda_dev_upload_bytes(b.blocks, blocks.data(),
                               blocks.size() * sizeof(std::uint32_t)) ||
        !cuda_dev_upload_bytes(b.meta, meta.data(),
                               meta.size() * sizeof(std::uint32_t))) {
        return false;
    }

    void* mirror = const_cast<void*>(cache.mirror_data());
    const float eps = hp_.rms_eps;
    // From here every exit goes through cuda_dev_finish, which unpins.
    bool ok = true;
    for (std::uint32_t l = 0; ok && l < L; ++l) {
        const Layer& lay = layers_[l];
        const float* an = cuda_dev_const(lay.attn_norm.data(), E);
        const float* fn = cuda_dev_const(lay.ffn_norm.data(), E);
        // qwen2's q / k / v biases, added after each projection as
        // qwen2moe_attention does; a missing one adds nothing.
        const auto bias = [&](float* d, std::span<const float> bh,
                              std::size_t width, std::uint32_t rows) {
            if (bh.empty()) {
                return true;
            }
            const float* db = cuda_dev_const(bh.data(), bh.size());
            return db != nullptr && bh.size() == width &&
                   cuda_dev_add_rows(d, db, width, rows);
        };
        // Every layer writes K and V for all n tokens. The rest runs on r
        // rows from r0: all n, or in the last layer the m from t0, whose
        // x rows are the only ones read after (x's rows below t0 keep the
        // layer's input there, never read).
        const std::uint32_t r = l + 1 == L ? m : n;
        const std::uint32_t r0 = n - r;
        float* q0 = b.q + std::size_t{r0} * qd;
        float* att0 = b.att + std::size_t{r0} * qd;
        float* x0 = b.x + std::size_t{r0} * E;
        float* xb0 = b.xb + std::size_t{r0} * E;
        ok = an != nullptr && fn != nullptr &&
             cuda_dev_rmsnorm(b.x, an, eps, b.xb, E, n) &&
             cuda_dev_matvec_batch(lay.wk, b.xb, b.k, n, b.scratch) &&
             cuda_dev_matvec_batch(lay.wv, b.xb, b.v, n, b.scratch) &&
             bias(b.k, lay.wk_bias, kvd, n) && bias(b.v, lay.wv_bias, kvd, n) &&
             cuda_dev_rope(b.k, b.cs, KV, hd, kvd, n, neox) &&
             cuda_dev_kv_scatter(
                 b.k, b.v, n, static_cast<std::uint32_t>(kvd),
                 static_cast<const std::uint64_t*>(b.rows),
                 cache.layer_offset(l), cache.layer_floats() / 2, mirror,
                 cache.mirror_half(), b.stage, stage_stride, std::size_t{l} * 2 * kvd);
        if (!ok || r == 0) {
            continue;
        }
        backend::KvAttend att =
            attend_args(cache, l, mirror, blocks, meta, n, hp_, b, qd);
        if (r != n) {
            // The m-row query table past the first 2n entries of meta.
            const std::size_t tail = std::size_t{2} * n;
            att.n_q = r;
            att.q_pos = meta.data() + tail;
            att.q_table = meta.data() + tail + r;
            att.q = q0;
            att.out = att0;
            att.dev_meta = static_cast<const std::uint32_t*>(b.meta) + tail;
        }
        ok = cuda_dev_matvec_batch(lay.wq, xb0, q0, r, b.scratch) &&
             bias(q0, lay.wq_bias, qd, r) &&
             cuda_dev_rope(q0, b.cs + std::size_t{r0} * hd, H, hd, qd, r,
                           neox) &&
             op.kv_attend(att) &&
             cuda_dev_matvec_batch(lay.wo, att0, b.o, r, b.scratch) &&
             cuda_dev_add(x0, b.o, std::size_t{r} * E) &&
             cuda_dev_rmsnorm(x0, fn, eps, xb0, E, r) &&
             cuda_dev_matvec_batch(lay.w_gate, xb0, b.gate, r, b.scratch) &&
             cuda_dev_matvec_batch(lay.w_up, xb0, b.up, r, b.scratch) &&
             cuda_dev_silu_mul(b.gate, b.up, std::size_t{r} * ff) &&
             cuda_dev_matvec_batch(lay.w_down, b.gate, b.o, r, b.scratch) &&
             cuda_dev_add(x0, b.o, std::size_t{r} * E);
    }
    // The output norm and the head for the nh tokens with logits only
    // (the rows the last layer's FFN wrote); nothing without a head.
    if (ok && with_head) {
        const float* on = cuda_dev_const(out_norm_.data(), E);
        const std::size_t h0 = std::size_t{n - nh} * E;
        ok = on != nullptr &&
             cuda_dev_rmsnorm(b.x + h0, on, eps, b.xb + h0, E, nh) &&
             (all_logits
                  ? cuda_dev_matvec_batch(head, b.xb, b.logits, n, b.scratch)
                  : cuda_dev_matvec(head, b.xb + h0, b.logits));
    }
    ok = cuda_dev_finish() && ok;
    std::vector<float> stage(std::size_t{n} * stage_stride);
    // The whole head lands in logits as is; a row range lands in a
    // packed buffer, then at its rows.
    std::vector<float> packed(R == V || !with_head ? 0
                                                   : std::size_t{nh} * R);
    if (!ok ||
        (with_head &&
         !cuda_dev_download(R == V ? logits.data() : packed.data(), b.logits,
                            std::size_t{nh} * R)) ||
        !cuda_dev_download(stage.data(), b.stage, stage.size()) ||
        (with_head &&
         !cuda_dev_download(ws.xb.data(), b.xb + std::size_t{n - 1} * E,
                            E))) {
        return false;
    }
    store_kv_rows(cache, seqs, pos, n, stage, stage_stride, kvd, L);
    const float ninf = -std::numeric_limits<float>::infinity();
    for (std::uint32_t t = 0; with_head && t < nh; ++t) {
        const std::span<float> row = logits.subspan(std::size_t{t} * V, V);
        if (R != V) {
            std::fill(row.begin(), row.begin() + lo, ninf);
            std::copy_n(packed.data() + std::size_t{t} * R, R,
                        row.begin() + lo);
            std::fill(row.begin() + lo + R, row.end(), ninf);
        }
        scale_logits(row.subspan(lo, R));
    }
    return true;
}

}  // namespace locus::model
