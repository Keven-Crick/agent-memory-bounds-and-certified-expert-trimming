// Copyright (c) 2026 Keven Crick
// SPDX-License-Identifier: Apache-2.0
//
// Forward passes of four public language models, layer by layer, weights read in place from the model files.
//   olmoe     OLMoE-1B-7B: 16 layers, attention, 64 routed experts, 8 of them per token; router weights are not renormalized
//   qwen35    Qwen3.5-2B: 24 layers, 18 of them gated delta networks, dense gated MLPs
//   qwen4     Qwen4-35B-A3B: 40 layers, four residual streams, one n-gram layer, 256 routed experts, 8 per token, renormalized, one shared expert
//   glimmer   Muse-Glimmer-1.5-30B: 52 layers, attention, dense gated MLPs
// A model knows its token mixers and how a layer's MLP reads and writes the state. The MLPs themselves are run by the caller, who may cut parts of them.
#pragma once
#include "det.hpp"

namespace trim {

struct Seg { int seq; int64_t pos, n, row; };      // n rows of a text, from position pos on, at row `row` of the batch
struct LState { std::vector<float> S, hist, ple; std::vector<std::vector<float>> K, V; };      // what one layer remembers of one text
struct States { virtual ~States() = default; virtual LState& get(int layer, int seq) = 0; };
using Texts = std::vector<std::vector<int32_t>>;
struct Mlp { W g, u, d; };

// groups of whole segments with about `cap` rows, so that the scratch matrices stay small; with `apart`, no text shares a group with the prefix that it continues
inline std::vector<std::vector<Seg>> pack(const std::vector<Seg>& sg, int64_t cap = 384, bool apart = false) {
    std::vector<std::vector<Seg>> r; int64_t n = 0; bool begins = false;
    for (const Seg& s : sg) { if (r.empty() || n + s.n > cap || (apart && begins && s.pos > 0)) { r.emplace_back(); n = 0; begins = false; } r.back().push_back(s); n += s.n; begins |= s.pos == 0; }
    return r;
}
inline void copy_rows(const Mat& X, const std::vector<Seg>& g, Mat& o) { int64_t n = 0; for (const Seg& s : g) n += s.n; o.size(n, X.C); int64_t r = 0; for (const Seg& s : g) { std::copy(X[s.row], X[s.row] + s.n * X.C, o[r]); r += s.n; } }

struct Net {
    const Store& st; int L = 0, E = 0, k = 0; int64_t D = 0, F = 0, width = 0, vocab = 0; bool renorm = false;
    W gate, shgate; std::vector<Mlp> mlp; bool shared = false; Mlp sh;      // the MLPs of the layer that was loaded last; E = 0: one dense MLP
    explicit Net(const Store& s) : st(s) {}
    virtual ~Net() = default;
    virtual void embed(const int32_t* t, int64_t R, Mat& X) = 0;
    virtual void load(int l) = 0;
    virtual void mix(int l, Mat& X, const std::vector<Seg>& sg, const Texts& tx, States& s) = 0;      // adds the output of the token mixer to the state
    virtual void read(const Mat& X, Mat& u, Mat& inj) = 0;                  // input of the MLP, and per-stream gains where the model has them
    virtual void write(Mat& X, const Mat& y, const Mat& inj) = 0;           // adds the output of the MLP
    virtual void last(const Mat& X, Mat& o) = 0;                            // the row in front of the output head
    virtual W head() const = 0;
    virtual double score(double z) const { return z; }                     // from the inner product to the logit
    static void add(Mat& X, const Mat& y) { for (int64_t i = 0; i < X.R * X.C; ++i) X.v[size_t(i)] += y.v[size_t(i)]; }
};

// ---- parts that Qwen3.5 and Qwen4 share --------------------------------------------------------------------------------------------------------------
struct Gdn { W qkv, z, a, b, out; std::vector<float> conv, rate, dt, nw; int vh = 0; bool sig = false; };      // gated delta network, 16 key heads, vh value heads
struct Qsa { W q, k, v, o; std::vector<float> qn, kn; int nq = 0; };                                           // gated attention, 2 key heads of 256

inline Gdn gdn(const Store& s, const std::string& A, int64_t D, int vh, bool sig) {
    Gdn g; g.vh = vh; g.sig = sig; const int64_t VD = 128 * vh, C = 4096 + VD; g.qkv = bf(s, A + "in_proj_qkv.weight", C, D); g.z = bf(s, A + "in_proj_z.weight", VD, D); g.a = bf(s, A + "in_proj_a.weight", vh, D); g.b = bf(s, A + "in_proj_b.weight", vh, D); g.out = bf(s, A + "out_proj.weight", D, VD);
    g.conv = s.vec(A + "conv1d.weight", 4 * C); g.rate = s.vec(A + "A_log", vh); for (float& x : g.rate) x = float(dexp(double(x))); g.dt = s.vec(A + "dt_bias", vh); g.nw = s.vec(A + "norm.weight", 128); return g;
}
inline Qsa qsa(const Store& s, const std::string& A, int64_t D, int nq) {
    Qsa q; q.nq = nq; q.q = bf(s, A + "q_proj.weight", 512 * nq, D); q.k = bf(s, A + "k_proj.weight", 512, D); q.v = bf(s, A + "v_proj.weight", 512, D); q.o = bf(s, A + "o_proj.weight", D, 256 * nq); q.qn = s.vec(A + "q_norm.weight", 256, 1.f); q.kn = s.vec(A + "k_norm.weight", 256, 1.f); return q;
}

struct Mixers {
    Mat a1, a2, a3, a4, y1; std::vector<float> tmp, c, Q; Rope rope{1e7, 32, 1024};
    void gdn_row(const Gdn& g, LState& st, const float* x, const float* z, const float* a, const float* b, float* out) {
        const int64_t C = 4096 + 128 * g.vh; c.resize(size_t(C)); float* h = st.hist.data(); const float* w = g.conv.data();
        for (int64_t i = 0; i < C; ++i) c[size_t(i)] = ((w[4 * i] * h[i] + w[4 * i + 1] * h[C + i]) + w[4 * i + 2] * h[2 * C + i]) + w[4 * i + 3] * x[i];
        silu(c.data(), C); std::memmove(h, h + C, size_t(2 * C) * 4); std::memcpy(h + 2 * C, x, size_t(C) * 4);
        float q[2048], k[2048];
        for (int i = 0; i < 16; ++i) { const float *cq = &c[size_t(128 * i)], *ck = cq + 2048; const float rq = float(1.0 / std::sqrt((sumsq(cq, 128) + 1e-6) * 128.0)), rk = float(1.0 / std::sqrt(sumsq(ck, 128) + 1e-6)); for (int j = 0; j < 128; ++j) { q[128 * i + j] = cq[j] * rq; k[128 * i + j] = ck[j] * rk; } }
        for (int i = 0; i < g.vh; ++i) {
            const float dec = float(dexp(-double(g.rate[size_t(i)]) * dsoftplus(double(a[i]) + double(g.dt[size_t(i)])))), beta = sigmoid1(b[i]);
            float* s = &st.S[size_t(i) * 128 * 128]; const int kh = i * 16 / g.vh; const float *kk = k + 128 * kh, *qq = q + 128 * kh, *v = &c[size_t(4096 + 128 * i)]; float mem[128] = {}, dl[128], o[128] = {};
            for (int m = 0; m < 128; ++m) { float* r = s + 128 * m; const float ki = kk[m]; for (int j = 0; j < 128; ++j) { r[j] *= dec; mem[j] += r[j] * ki; } }
            for (int j = 0; j < 128; ++j) dl[j] = (v[j] - mem[j]) * beta;
            for (int m = 0; m < 128; ++m) { float* r = s + 128 * m; const float ki = kk[m], qi = qq[m]; for (int j = 0; j < 128; ++j) { r[j] += ki * dl[j]; o[j] += r[j] * qi; } }
            rms(o, g.nw.data(), 128, out + 128 * i, 1e-6); for (int j = 0; j < 128; ++j) out[128 * i + j] *= z[128 * i + j];
        }
    }
    void run(const Gdn& g, int l, const Mat& X, const std::vector<Seg>& sg, States& s, Mat& Y) {
        const int64_t C = 4096 + 128 * g.vh; gemm(X, g.qkv, a1); gemm(X, g.z, a2); gemm(X, g.a, a3); gemm(X, g.b, a4); y1.size(X.R, 128 * g.vh); if (g.sig) sigmoid(a2.v.data(), a2.R * a2.C); else silu(a2.v.data(), a2.R * a2.C);
        int64_t r = 0; for (const Seg& q : sg) { LState& t = s.get(l, q.seq); if (t.S.empty()) { t.S.assign(size_t(g.vh) * 128 * 128, 0.f); t.hist.assign(size_t(3 * C), 0.f); } for (int64_t i = 0; i < q.n; ++i, ++r) gdn_row(g, t, a1[r], a2[r], a3[r], a4[r], y1[r]); }
        gemm(y1, g.out, Y);
    }
    void run(const Qsa& q, int l, const Mat& X, const std::vector<Seg>& sg, States& s, Mat& Y) {
        gemm(X, q.q, a1); gemm(X, q.k, a2); gemm(X, q.v, a3); y1.size(X.R, 256 * q.nq); Q.resize(256); int64_t r = 0;
        for (const Seg& g : sg) {
            LState& t = s.get(l, g.seq); t.K.resize(2); t.V.resize(2);
            for (int64_t i = 0; i < g.n; ++i, ++r) {
                const int64_t p = g.pos + i; need(int64_t(t.K[0].size()) == 256 * p && p < 1024, "position in the attention cache");
                for (int h = 0; h < 2; ++h) { auto &K = t.K[size_t(h)], &Vv = t.V[size_t(h)]; K.resize(size_t(256 * (p + 1))); rms(a2[r] + 256 * h, q.kn.data(), 256, &K[size_t(256 * p)], 1e-6); rope.turn(&K[size_t(256 * p)], p); Vv.insert(Vv.end(), a3[r] + 256 * h, a3[r] + 256 * h + 256); }
                for (int h = 0; h < q.nq; ++h) { const size_t kh = size_t(h * 2 / q.nq); float* gt = a1[r] + 512 * h + 256; rms(a1[r] + 512 * h, q.qn.data(), 256, Q.data(), 1e-6); rope.turn(Q.data(), p); float* o = y1[r] + 256 * h; attend(Q.data(), t.K[kh].data(), t.V[kh].data(), p + 1, 256, 1.f / 16.f, o, tmp); sigmoid(gt, 256); for (int j = 0; j < 256; ++j) o[j] *= gt[j]; }
            }
        }
        gemm(y1, q.o, Y);
    }
};

// ---- Qwen3.5-2B ----------------------------------------------------------------------------------------------------------------------------------------
struct Qwen35 : Net {
    const std::string M = "model.language_model."; Mixers mx; std::vector<float> n1, n2, nf; Gdn g; Qsa q; Mat a, y;
    explicit Qwen35(const Store& s) : Net(s) { L = 24; D = width = 2048; F = 6144; vocab = 248320; nf = s.vec(M + "norm.weight", D, 1.f); }
    void embed(const int32_t* t, int64_t R, Mat& X) override { const W e = head(); X.size(R, D); for (int64_t r = 0; r < R; ++r) e.row(t[r], X[r]); }
    void load(int l) override {
        const std::string P = M + "layers." + std::to_string(l) + "."; n1 = st.vec(P + "input_layernorm.weight", D, 1.f); n2 = st.vec(P + "post_attention_layernorm.weight", D, 1.f);
        if (l % 4 != 3) g = gdn(st, P + "linear_attn.", D, 16, false); else q = qsa(st, P + "self_attn.", D, 8);
        mlp.assign(1, Mlp{bf(st, P + "mlp.gate_proj.weight", F, D), bf(st, P + "mlp.up_proj.weight", F, D), bf(st, P + "mlp.down_proj.weight", D, F)});
    }
    void mix(int l, Mat& X, const std::vector<Seg>& sg, const Texts&, States& s) override {
        for (const auto& c : pack(sg)) { copy_rows(X, c, a); for (int64_t r = 0; r < a.R; ++r) rms(a[r], n1.data(), D, a[r], 1e-6); if (l % 4 != 3) mx.run(g, l, a, c, s, y); else mx.run(q, l, a, c, s, y); int64_t r = 0; for (const Seg& e : c) for (int64_t i = 0; i < e.n; ++i, ++r) for (int64_t d = 0; d < D; ++d) X[e.row + i][d] += y[r][d]; }
    }
    void read(const Mat& X, Mat& u, Mat&) override { u.size(X.R, D); for (int64_t r = 0; r < X.R; ++r) rms(X[r], n2.data(), D, u[r], 1e-6); }
    void write(Mat& X, const Mat& y_, const Mat&) override { add(X, y_); }
    void last(const Mat& X, Mat& o) override { o.size(X.R, D); for (int64_t r = 0; r < X.R; ++r) rms(X[r], nf.data(), D, o[r], 1e-6); }
    W head() const override { return bf(st, M + "embed_tokens.weight", vocab, D); }
};

// ---- OLMoE-1B-7B -----------------------------------------------------------------------------------------------------------------------------------------
struct Olmoe : Net {
    std::vector<float> n1, n2, nf, qn, kn, tmp; W q, kk, v, o; Mat a, Q, K, Vv, O, y; Rope rope{1e4, 64, 1024};
    explicit Olmoe(const Store& s) : Net(s) { L = 16; E = 64; k = 8; D = width = 2048; F = 1024; vocab = 50304; nf = s.vec("model.norm.weight", D); }
    void embed(const int32_t* t, int64_t R, Mat& X) override { const W e = bf(st, "model.embed_tokens.weight", vocab, D); X.size(R, D); for (int64_t r = 0; r < R; ++r) e.row(t[r], X[r]); }
    void load(int l) override {
        const std::string P = "model.layers." + std::to_string(l) + ".", A = P + "self_attn."; n1 = st.vec(P + "input_layernorm.weight", D); n2 = st.vec(P + "post_attention_layernorm.weight", D); qn = st.vec(A + "q_norm.weight", D); kn = st.vec(A + "k_norm.weight", D);
        q = bf(st, A + "q_proj.weight", D, D); kk = bf(st, A + "k_proj.weight", D, D); v = bf(st, A + "v_proj.weight", D, D); o = bf(st, A + "o_proj.weight", D, D); gate = bf(st, P + "mlp.gate.weight", E, D); mlp.resize(size_t(E));
        for (int e = 0; e < E; ++e) { const std::string X = P + "mlp.experts." + std::to_string(e) + "."; mlp[size_t(e)] = Mlp{bf(st, X + "gate_proj.weight", F, D), bf(st, X + "up_proj.weight", F, D), bf(st, X + "down_proj.weight", D, F)}; }
    }
    void mix(int l, Mat& X, const std::vector<Seg>& sg, const Texts&, States& s) override {
        const float scale = float(1.0 / std::sqrt(128.0));
        for (const auto& c : pack(sg)) {
            copy_rows(X, c, a); for (int64_t r = 0; r < a.R; ++r) rms(a[r], n1.data(), D, a[r], 1e-5); gemm(a, q, Q); gemm(a, kk, K); gemm(a, v, Vv); O.size(a.R, D); int64_t r = 0;
            for (const Seg& e : c) { LState& t = s.get(l, e.seq); t.K.resize(16); t.V.resize(16);
                for (int64_t i = 0; i < e.n; ++i, ++r) { const int64_t p = e.pos + i; need(int64_t(t.K[0].size()) == 128 * p && p < 1024, "position in the attention cache"); rms(Q[r], qn.data(), D, Q[r], 1e-5); rms(K[r], kn.data(), D, K[r], 1e-5);
                    for (int h = 0; h < 16; ++h) { float *qq = Q[r] + 128 * h, *k1 = K[r] + 128 * h; rope.turn(qq, p); rope.turn(k1, p); auto &KK = t.K[size_t(h)], &VV = t.V[size_t(h)]; KK.insert(KK.end(), k1, k1 + 128); VV.insert(VV.end(), Vv[r] + 128 * h, Vv[r] + 128 * h + 128); attend(qq, KK.data(), VV.data(), p + 1, 128, scale, O[r] + 128 * h, tmp); } } }
            gemm(O, o, y); r = 0; for (const Seg& e : c) for (int64_t i = 0; i < e.n; ++i, ++r) for (int64_t d = 0; d < D; ++d) X[e.row + i][d] += y[r][d];
        }
    }
    void read(const Mat& X, Mat& u, Mat&) override { u.size(X.R, D); for (int64_t r = 0; r < X.R; ++r) rms(X[r], n2.data(), D, u[r], 1e-5); }
    void write(Mat& X, const Mat& y_, const Mat&) override { add(X, y_); }
    void last(const Mat& X, Mat& o_) override { o_.size(X.R, D); for (int64_t r = 0; r < X.R; ++r) rms(X[r], nf.data(), D, o_[r], 1e-5); }
    W head() const override { return bf(st, "lm_head.weight", vocab, D); }
};

// ---- Qwen4-35B-A3B in NVFP4 --------------------------------------------------------------------------------------------------------------------------------
struct Qwen4 : Net {
    static constexpr int64_t NS = 4, H = 8192; static constexpr int32_t kEos = 248044;
    struct Hc { std::vector<float> n; W down, up, inj; bool w = false; };
    const std::string M = "model.language_model."; Mixers mx; Hc att, ff, fin; Gdn g; Qsa q; Mat nrm, low, gt, a, y, in, part, u1;
    struct { W key, value; std::vector<float> nk, nq, nc, conv; const uint8_t* shard[128]; int64_t rows = 0; float scale = 0; int64_t mult[3], voc[16], off[16]; } ple;
    Hc hc(const std::string& n, bool inj) { Hc h; h.n = st.vec(n + ".hc_norm.weight", H, 1.f); h.down = bf(st, n + ".input_mix_weight_down.weight", 256, H); h.up = bf(st, n + ".input_mix_weight_up.weight", H, 256); h.w = inj; if (inj) h.inj = bf(st, n + ".block_inject_weight.weight", 4, H); return h; }
    explicit Qwen4(const Store& s) : Net(s) {
        L = 40; E = 256; k = 8; D = 2048; width = H; F = 512; vocab = 248320; renorm = shared = true; fin = hc(M + "hyper_connection_mixer", false);
        const std::string Q = M + "layers.1.ple.", N = Q + "ple_embedding."; ple.key = bf(s, Q + "key_proj.weight", H, D); ple.value = bf(s, Q + "value_proj.weight", D, D); ple.nk = s.vec(Q + "norm_key.weight", H, 1.f); ple.nq = s.vec(Q + "norm_query.weight", H, 1.f); ple.nc = s.vec(Q + "norm_conv.weight", H, 1.f); ple.conv = s.vec(Q + "conv1d.weight", 4 * H);
        for (int i = 0; i < 128; ++i) { const Tensor& t = s.at(N + "ngram_embedding.shard_" + std::to_string(i) + ".weight"); need(t.type == "F8_E4M3" && t.dim(1) == 128, "n-gram table"); if (!i) ple.rows = t.dim(0); need(t.dim(0) == ple.rows, "n-gram rows"); ple.shard[i] = t.p; }
        std::memcpy(&ple.scale, s.at(N + "ngram_embedding.weight_scale").p, 4); std::memcpy(ple.mult, s.at(N + "layer_multipliers").p, 24); std::memcpy(ple.voc, s.at(N + "ngram_heads_vocab_sizes").p, 128); std::memcpy(ple.off, s.at(N + "ngram_heads_offsets").p, 128);
    }
    void embed(const int32_t* t, int64_t R, Mat& X) override { const W e = bf(st, M + "embed_tokens.weight", vocab, D); X.size(R, H); for (int64_t r = 0; r < R; ++r) { e.row(t[r], X[r]); for (int64_t c = 1; c < NS; ++c) std::copy(X[r], X[r] + D, X[r] + c * D); } }
    void load(int l) override {
        const std::string P = M + "layers." + std::to_string(l) + ".", X = P + "mlp."; att = hc(P + "attn_hyper_connection", true); ff = hc(P + "mlp_hyper_connection", true); if (l % 4 != 3) g = gdn(st, P + "linear_attn.", D, 32, true); else q = qsa(st, P + "self_attn.", D, 16);
        gate = bf(st, X + "gate.weight", E, D); shgate = bf(st, X + "shared_expert_gate.weight", 1, D); sh = Mlp{bf(st, X + "shared_expert.gate_proj.weight", F, D), bf(st, X + "shared_expert.up_proj.weight", F, D), bf(st, X + "shared_expert.down_proj.weight", D, F)}; mlp.resize(size_t(E));
        for (int e = 0; e < E; ++e) { const std::string Y = X + "experts." + std::to_string(e) + "."; mlp[size_t(e)] = Mlp{nv(st, Y + "gate_proj", F, D), nv(st, Y + "up_proj", F, D), nv(st, Y + "down_proj", D, F)}; }
    }
    // a block reads one mixture of the four streams; with `inj` it also gets the gain with which each stream takes the block's output
    void hc_read(const Hc& h, const Mat& S, Mat& out, Mat* inj) {
        nrm.size(S.R, H); for (int64_t r = 0; r < S.R; ++r) for (int64_t s = 0; s < NS; ++s) rms(S[r] + s * D, &h.n[size_t(s * D)], D, nrm[r] + s * D, 1e-6);
        gemm(nrm, h.down, low); silu(low.v.data(), low.R * low.C, 0.25f); gemm(low, h.up, gt); sigmoid(gt.v.data(), gt.R * gt.C); out.size(S.R, D);
        for (int64_t r = 0; r < S.R; ++r) { const float *w = gt[r], *n = nrm[r]; float* o = out[r]; for (int64_t d = 0; d < D; ++d) o[d] = 0.25f * ((w[d] * n[d] + w[D + d] * n[D + d]) + (w[2 * D + d] * n[2 * D + d] + w[3 * D + d] * n[3 * D + d])); }
        if (inj) { gemm(nrm, h.inj, *inj); for (int64_t r = 0; r < S.R; ++r) for (int s = 0; s < 4; ++s) (*inj)[r][s] = 2.f * sigmoid1((*inj)[r][s] * 0.25f); }
    }
    static void back(float* S, const float* y, const float* w) { for (int64_t s = 0; s < NS; ++s) for (int64_t d = 0; d < D_; ++d) S[s * D_ + d] += w[s] * y[d]; }
    static constexpr int64_t D_ = 2048;
    void ngram(Mat& S, const std::vector<Seg>& sg, const Texts& tx, States& st_) {
        const float* T = e4m3(); a.size(S.R, D); int64_t r = 0;
        for (const Seg& s : sg) { const auto& t = tx[size_t(s.seq)]; auto tk = [&](int64_t i) -> int64_t { return i < 0 ? kEos : t[size_t(i)]; };
            for (int64_t i = 0; i < s.n; ++i, ++r) { const int64_t p = s.pos + i, t0 = tk(p), t1 = tk(p - 1), t2 = t1 == kEos ? kEos : tk(p - 2), two = (t0 * ple.mult[0]) ^ (t1 * ple.mult[1]), three = two ^ (t2 * ple.mult[2]);
                for (int h = 0; h < 16; ++h) { const int64_t id = (h < 8 ? two : three) % ple.voc[h] + ple.off[h]; const uint8_t* e = ple.shard[id / ple.rows] + (id % ple.rows) * 128; for (int j = 0; j < 128; ++j) a[r][128 * h + j] = T[e[j]] * ple.scale; } } }
        for (const uint8_t* p : ple.shard) Store::release(p, size_t(ple.rows) * 128);
        Mat key, val; gemm(a, ple.key, key); gemm(a, ple.value, val); std::vector<float> kn(static_cast<size_t>(H)), qn(kn), gv(kn), gn(kn), c(kn); r = 0;
        for (const Seg& s : sg) { LState& w = st_.get(1, s.seq); if (w.ple.empty()) w.ple.assign(size_t(9 * H), 0.f); float* hist = w.ple.data();
            for (int64_t i = 0; i < s.n; ++i, ++r) {
                for (int64_t k1 = 0; k1 < NS; ++k1) { const size_t o = size_t(k1 * D); rms(key[r] + o, &ple.nk[o], D, &kn[o], 1e-6); rms(S[r] + o, &ple.nq[o], D, &qn[o], 1e-6); double v = 0; for (int64_t d = 0; d < D; ++d) v += double(kn[o + size_t(d)]) * qn[o + size_t(d)]; v /= std::sqrt(double(D)); v = (v < 0 ? -1.0 : v > 0 ? 1.0 : 0.0) * std::sqrt(std::max(std::fabs(v), 1e-6)); const float f = sigmoid1(float(v)); for (int64_t d = 0; d < D; ++d) gv[o + size_t(d)] = f * val[r][d]; rms(&gv[o], &ple.nc[o], D, &gn[o], 1e-6); }
                const float* cv = ple.conv.data(); for (int64_t d = 0; d < H; ++d) c[size_t(d)] = ((cv[4 * d] * hist[d] + cv[4 * d + 1] * hist[3 * H + d]) + cv[4 * d + 2] * hist[6 * H + d]) + cv[4 * d + 3] * gn[size_t(d)];
                silu(c.data(), H); float* o = S[r]; for (int64_t d = 0; d < H; ++d) o[d] += gv[size_t(d)] + c[size_t(d)];
                std::memmove(hist, hist + H, size_t(8 * H) * 4); std::memcpy(hist + 8 * H, gn.data(), size_t(H) * 4); } }
    }
    // State of layer 1: the n-gram step and the token mixer share one LState, so the caller hands out the same object twice. The states of a group are taken before the group is read; a prefix has to be complete by then.
    void mix(int l, Mat& X, const std::vector<Seg>& sg, const Texts& tx, States& s) override {
        for (const auto& c : pack(sg, 192, true)) {
            copy_rows(X, c, part); struct One : States { std::vector<LState> v; std::unordered_map<int, size_t> at; LState& get(int, int seq) override { return v[at.at(seq)]; } } one; std::vector<LState*> home;
            if (l == 1) { for (const Seg& e : c) { LState& t = s.get(l, e.seq); one.at[e.seq] = one.v.size(); one.v.push_back(t); home.push_back(&t); } ngram(part, c, tx, one); }
            hc_read(att, part, u1, &in); States& use = l == 1 ? static_cast<States&>(one) : s; if (l % 4 != 3) mx.run(g, l, u1, c, use, y); else mx.run(q, l, u1, c, use, y);
            if (l == 1) for (size_t i = 0; i < c.size(); ++i) *home[i] = one.v[i];
            int64_t r = 0; for (const Seg& e : c) for (int64_t i = 0; i < e.n; ++i, ++r) { back(part[r], y[r], in[r]); std::copy(part[r], part[r] + H, X[e.row + i]); }
        }
    }
    void read(const Mat& X, Mat& u, Mat& inj) override { u.size(X.R, D); inj.size(X.R, 4); for (int64_t b = 0; b < X.R; b += 256) { const int64_t n = std::min<int64_t>(256, X.R - b); part.size(n, H); std::copy(X[b], X[b] + n * H, part[0]); hc_read(ff, part, u1, &in); std::copy(u1[0], u1[0] + n * D, u[b]); std::copy(in[0], in[0] + 4 * n, inj[b]); } }
    void write(Mat& X, const Mat& y_, const Mat& inj) override { for (int64_t r = 0; r < X.R; ++r) back(X[r], y_[r], inj[r]); }
    void last(const Mat& X, Mat& o) override { o.size(X.R, D); for (int64_t b = 0; b < X.R; b += 256) { const int64_t n = std::min<int64_t>(256, X.R - b); part.size(n, H); std::copy(X[b], X[b] + n * H, part[0]); hc_read(fin, part, u1, nullptr); std::copy(u1[0], u1[0] + n * D, o[b]); } }
    W head() const override { return bf(st, "lm_head.weight", vocab, D); }
};

// ---- Muse-Glimmer-1.5-30B in NVFP4 ------------------------------------------------------------------------------------------------------------------------------
struct Glimmer : Net {
    std::vector<float> n1, n2, n3, n4, nf, tmp, v; W qk, o; bool local = false; Mat a, q, O, y; Rope rope{500000.0, 64, 1024}; mutable W hd;
    explicit Glimmer(const Store& s) : Net(s) { L = 52; D = width = 6656; F = 19968; vocab = 202048; nf = s.vec("output_norm.weight", D); hd = planes(s, "output", 202112, D).part(0, vocab); }
    void embed(const int32_t* t, int64_t R, Mat& X) override { const W e = planes(st, "token_embd", st.at("token_embd.weight").dim(0), D); X.size(R, D); for (int64_t r = 0; r < R; ++r) { e.row(t[r], X[r]); rms(X[r], nullptr, D, X[r], 1e-5); } }
    void load(int l) override {
        const std::string P = "blk." + std::to_string(l) + "."; n1 = st.vec(P + "attn_norm.weight", D, 1.f); n2 = st.vec(P + "post_attention_norm.weight", D, 1.f); n3 = st.vec(P + "ffn_norm.weight", D, 1.f); n4 = st.vec(P + "post_ffw_norm.weight", D, 1.f); local = l % 4 != 3;
        qk = planes(st, P + "attn_qgkv", 8704, D); o = planes(st, P + "attn_output", D, 4096); mlp.assign(1, Mlp{planes(st, P + "ffn_gate", F, D), planes(st, P + "ffn_up", F, D), planes(st, P + "ffn_down", D, F)});
    }
    void mix(int l, Mat& X, const std::vector<Seg>& sg, const Texts&, States& s) override {
        const float scale = float(1.0 / std::sqrt(128.0)); v.resize(size_t(D));
        for (const auto& c : pack(sg)) {
            copy_rows(X, c, a); for (int64_t r = 0; r < a.R; ++r) rms(a[r], n1.data(), D, a[r], 1e-5); gemm(a, qk, q); O.size(a.R, 4096); int64_t r = 0;
            for (const Seg& e : c) { LState& t = s.get(l, e.seq); t.K.resize(2); t.V.resize(2);
                for (int64_t i = 0; i < e.n; ++i, ++r) { const int64_t p = e.pos + i; need(int64_t(t.K[0].size()) == 128 * p && p < 1024, "position in the attention cache"); float* z = q[r];
                    for (int h = 0; h < 2; ++h) { float* k1 = z + 8192 + 128 * h; rms(k1, nullptr, 128, k1, 1e-5); if (local) rope.turn(k1, p); auto &KK = t.K[size_t(h)], &VV = t.V[size_t(h)]; KK.insert(KK.end(), k1, k1 + 128); VV.insert(VV.end(), z + 8448 + 128 * h, z + 8576 + 128 * h); }
                    sigmoid(z + 4096, 4096); for (int h = 0; h < 32; ++h) { float *qq = z + 128 * h, *w = O[r] + 128 * h; rms(qq, nullptr, 128, qq, 1e-5, 3.87f); if (local) rope.turn(qq, p); attend(qq, t.K[size_t(h / 16)].data(), t.V[size_t(h / 16)].data(), p + 1, 128, scale, w, tmp); for (int j = 0; j < 128; ++j) w[j] *= z[4096 + 128 * h + j]; } } }
            gemm(O, o, y); r = 0; for (const Seg& e : c) for (int64_t i = 0; i < e.n; ++i, ++r) { rms(y[r], n2.data(), D, v.data(), 1e-8); for (int64_t d = 0; d < D; ++d) X[e.row + i][d] += v[size_t(d)]; }
        }
    }
    void read(const Mat& X, Mat& u, Mat&) override { u.size(X.R, D); for (int64_t r = 0; r < X.R; ++r) rms(X[r], n3.data(), D, u[r], 1e-5); }
    void write(Mat& X, const Mat& y_, const Mat&) override { v.resize(size_t(D)); for (int64_t r = 0; r < X.R; ++r) { rms(y_[r], n4.data(), D, v.data(), 1e-8); for (int64_t d = 0; d < D; ++d) X[r][d] += v[size_t(d)]; } }
    void last(const Mat& X, Mat& o_) override { o_.size(X.R, D); for (int64_t r = 0; r < X.R; ++r) rms(X[r], nf.data(), D, o_[r], 1e-5); }
    W head() const override { return hd; }
    double score(double z) const override { return 20 * dtanh(z * 0.1961161345243454 / 20); }
};

inline std::unique_ptr<Net> make(const std::string& n, const Store& s) {
    if (n == "olmoe") return std::make_unique<Olmoe>(s);
    if (n == "qwen35") return std::make_unique<Qwen35>(s);
    if (n == "qwen4") return std::make_unique<Qwen4>(s);
    if (n == "glimmer") return std::make_unique<Glimmer>(s);
    die("unknown model " + n);
}

}  // namespace trim
