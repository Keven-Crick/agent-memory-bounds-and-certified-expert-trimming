// Copyright (c) 2026 Keven Crick
// SPDX-License-Identifier: Apache-2.0
//
// What does a language model lose when parts of its MLPs are cut out?
//
//   trim self                                             checks the arithmetic against plain reference code
//   trim run INDEX MODEL PROMPTS ARMS OUT [key=value...]  reads all texts once with the whole model and once with every cut, and compares
//   trim gen INDEX MODEL PROMPTS ARMS OUT arm=NAME        writes greedy continuations; arm=- is the whole model
//
// PROMPTS  tok, start, prefix, group, score, dump; for gen also maxnew, stopmode, stop. A text may continue another one (its prefix), which is read once.
// ARMS     cut.NAME: one byte for each layer and unit (expert, or neuron of a dense MLP), 1 = cut. proj.NAME: directions that are taken out of the inputs
//          of the last MLP matrix. A cut expert is never chosen; the best remaining one takes its place. Its row of the router stays, so where no cut
//          expert would have been chosen the network computes the very same numbers. A cut neuron gives zero.
#include "model.hpp"
#include <ctime>

using namespace trim;

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) + 1e-9 * double(t.tv_nsec); }

// The k best of E scores among the experts that are not cut, best first; of equal scores the smaller index wins.
static void route(const float* g, int E, int k, const uint8_t* cut, int* id) {
    int n = 0;
    for (int e = 0; e < E; ++e) {
        if (cut && cut[e]) continue;
        if (n == k && !(g[e] > g[id[n - 1]])) continue;
        int i = n < k ? n++ : k - 1;
        for (; i > 0 && g[e] > g[id[i - 1]]; --i) id[i] = id[i - 1];
        id[i] = e;
    }
    need(n == k, "fewer than k experts are left in a layer");
}
// weights of the chosen experts: softmax over all experts, or renormalized over the chosen ones
static void weights(const float* g, int E, int k, const int* id, bool renorm, float* w) {
    double z = 0; const double m = g[id[0]];
    if (renorm) for (int i = 0; i < k; ++i) z += dexp(double(g[id[i]]) - m); else for (int e = 0; e < E; ++e) z += dexp(double(g[e]) - m);
    for (int i = 0; i < k; ++i) w[i] = float(dexp(double(g[id[i]]) - m) / z);
}

struct Arm { std::string name; std::vector<uint8_t> cut; std::vector<float> Q; int64_t nq = 0; };

struct Prompts {
    std::vector<int32_t> tok, prefix, group; std::vector<int64_t> start; std::vector<uint8_t> score, dump; Texts text; std::vector<Seg> sg; int64_t R = 0; int n = 0;
    std::vector<int32_t> maxnew; std::vector<uint8_t> stopmode, stop;
    explicit Prompts(const char* path) {
        auto a = read_arrays(path); auto i32 = [&](const char* k) { const Array& x = a.at(k); need(x.type == "I32", k); return std::vector<int32_t>(x.as<int32_t>(), x.as<int32_t>() + x.n()); };
        tok = i32("tok"); prefix = i32("prefix"); group = i32("group"); const Array& s = a.at("start"); start.assign(s.as<int64_t>(), s.as<int64_t>() + s.n()); score = a.at("score").b; dump = a.at("dump").b; n = int(prefix.size()); R = int64_t(tok.size());
        need(int64_t(start.size()) == n + 1 && int64_t(score.size()) == R && int64_t(dump.size()) == n && int64_t(group.size()) == n && start[size_t(n)] == R, "prompts");
        for (int i = 0; i < n; ++i) { const int p = prefix[size_t(i)]; need(p < i && (p < 0 || prefix[size_t(p)] < 0), "a prefix comes first and has no prefix itself"); std::vector<int32_t> t; if (p >= 0) t = text[size_t(p)]; const int64_t b = int64_t(t.size()), m = start[size_t(i + 1)] - start[size_t(i)]; t.insert(t.end(), tok.begin() + start[size_t(i)], tok.begin() + start[size_t(i + 1)]); need(m > 0 && t.size() < 1024, "length of a text"); text.push_back(std::move(t)); sg.push_back({i, b, m, start[size_t(i)]}); }
        if (a.count("maxnew")) { maxnew = i32("maxnew"); stopmode = a.at("stopmode").b; stop = a.at("stop").b; }
    }
};

static std::vector<Arm> read_arms(const char* path, const Net& N) {
    std::vector<Arm> r(1); r[0].name = "-"; if (!std::strcmp(path, "-")) return r;
    const size_t U = size_t(N.L) * size_t(N.E ? N.E : N.F);
    for (auto& [k, a] : read_arrays(path)) {
        Arm x; x.name = k.substr(k.find('.') + 1);
        if (!k.rfind("cut.", 0)) { need(a.type == "U8" && a.b.size() == U, "size of " + k); x.cut = a.b; }
        else if (!k.rfind("proj.", 0)) { need(a.type == "F32" && a.shape.size() == 3 && !N.E && a.shape[0] == N.L && a.shape[2] == N.F, "size of " + k); x.nq = a.shape[1]; x.Q.assign(a.as<float>(), a.as<float>() + a.n()); }
        else continue;
        r.push_back(std::move(x));
    }
    return r;
}

// States of one layer while a batch of whole texts passes through it: those of the prefixes are kept until the texts that continue them are done.
struct Passing : States {
    const Prompts& P; std::vector<LState> pre; LState one;
    explicit Passing(const Prompts& p) : P(p), pre(size_t(p.n)) {}
    LState& get(int, int s) override { const int p = P.prefix[size_t(s)]; bool is = p < 0; if (is) { pre[size_t(s)] = LState{}; return pre[size_t(s)]; } one = pre[size_t(p)]; return one; }
};
// States of all layers, kept while text is being written.
struct Kept : States {
    const Prompts& P; std::vector<std::vector<LState>> v; std::vector<std::vector<char>> on;
    Kept(const Prompts& p, int L) : P(p), v(size_t(L), std::vector<LState>(size_t(p.n))), on(size_t(L), std::vector<char>(size_t(p.n), 0)) {}
    LState& get(int l, int s) override { auto& x = v[size_t(l)]; char& o = on[size_t(l)][size_t(s)]; const int p = P.prefix[size_t(s)]; if (!o && p >= 0) x[size_t(s)] = x[size_t(p)]; o = 1; return x[size_t(s)]; }
};

struct Stats {      // of the whole model: for each group of texts, unscored and scored positions apart
    int G = 0; int64_t U = 0; int L = 0; std::vector<int32_t> of; std::vector<uint8_t> kind; std::vector<double> count, mass, norm;      // experts: chosen, sum of weights, sum of weight times length of output; neurons: count of positions, sum |a|, sum a^2
    std::vector<uint8_t> ids; std::vector<float> w; std::vector<float> router; std::vector<float> rnorm; std::vector<int64_t> dumped;
    std::vector<double> len;      // dense MLPs: squared length of what each neuron writes
    std::vector<float> gap;       // experts: smallest lead of the last chosen expert over each expert, for each group of texts; not positive if it was ever chosen (or tied)
    size_t at(int64_t r, int l, int64_t u) const { return ((size_t(of[size_t(r)]) * 2 + kind[size_t(r)]) * size_t(L) + size_t(l)) * size_t(U) + size_t(u); }
};

// One pass of rows through all layers for all arms. X[a] holds the states of arm a.
static void forward(Net& N, const std::vector<Seg>& sg, const Texts& tx, std::vector<Mat>& X, const std::vector<Arm>& arms, const std::vector<States*>& st, Stats* S, bool talk) {
    const size_t A = arms.size(); const int64_t R = X[0].R; std::vector<Mat> u(A), inj(A), Y(A); Mat G, g, h, y; const int k = N.k; const double t0 = now(); double tm = 0;
    struct Use { uint32_t arm; int64_t row; float w; }; std::vector<std::vector<Use>> use(size_t(N.E));
    for (int l = 0; l < N.L; ++l) {
        N.load(l);
        for (size_t a = 0; a < A; ++a) { N.mix(l, X[a], sg, tx, *st[a]); N.read(X[a], u[a], inj[a]); Y[a].size(R, N.D); }
        const double t1 = now();
        if (N.E) {
            for (auto& v : use) v.clear();
            int id[16]; float w[16];
            for (size_t a = 0; a < A; ++a) {
                gemm(u[a], N.gate, G); std::fill(Y[a].v.begin(), Y[a].v.begin() + R * N.D, 0.f); const uint8_t* cut = arms[a].cut.empty() ? nullptr : &arms[a].cut[size_t(l) * size_t(N.E)];
                for (int64_t r = 0; r < R; ++r) {
                    route(G[r], N.E, k, cut, id); weights(G[r], N.E, k, id, N.renorm, w); for (int i = 0; i < k; ++i) use[size_t(id[i])].push_back({uint32_t(a), r, w[i]});
                    if (S && !a) for (int i = 0; i < k; ++i) { S->ids[size_t((r * N.L + l) * k + i)] = uint8_t(id[i]); S->w[size_t((r * N.L + l) * k + i)] = w[i]; }
                    if (S && !a) { float* q = &S->gap[(size_t(S->of[size_t(r)]) * size_t(N.L) + size_t(l)) * size_t(N.E)]; const float m = G[r][id[k - 1]]; for (int e = 0; e < N.E; ++e) q[e] = std::min(q[e], m - G[r][e]); }
                }
                if (S && !a) for (size_t d = 0; d < S->dumped.size(); ++d) { const int64_t r = S->dumped[d]; std::copy(G[r], G[r] + N.E, &S->router[(d * size_t(N.L) + size_t(l)) * size_t(N.E)]); S->rnorm[d * size_t(N.L) + size_t(l)] = float(std::sqrt(sumsq(u[a][r], N.D))); }
            }
            for (int e = 0; e < N.E; ++e) {
                const auto& q = use[size_t(e)]; const Mlp& x = N.mlp[size_t(e)];
                for (size_t b = 0; b < q.size(); b += 2048) {
                    const int64_t m = int64_t(std::min<size_t>(2048, q.size() - b)); std::vector<const float*> in(static_cast<size_t>(m)); std::vector<float*> o1(in.size()), o2(in.size()); g.size(m, N.F); h.size(m, N.F);
                    for (int64_t i = 0; i < m; ++i) { const Use& z = q[b + size_t(i)]; in[size_t(i)] = u[z.arm][z.row]; o1[size_t(i)] = g[i]; o2[size_t(i)] = h[i]; }
                    gemm(in.data(), m, x.g, o1.data()); gemm(in.data(), m, x.u, o2.data()); silu(g.v.data(), m * N.F); for (int64_t i = 0; i < m * N.F; ++i) g.v[size_t(i)] *= h.v[size_t(i)];
                    gemm(g, x.d, y);
                    for (int64_t i = 0; i < m; ++i) { const Use& z = q[b + size_t(i)]; float* o = Y[z.arm][z.row]; const float* v = y[i]; for (int64_t d = 0; d < N.D; ++d) o[d] += z.w * v[d]; if (S && !z.arm) { const size_t c = S->at(z.row, l, e); S->count[c] += 1; S->mass[c] += double(z.w); S->norm[c] += double(z.w) * std::sqrt(sumsq(v, N.D)); } }
                }
                if (!q.empty()) { x.g.give_back(); x.u.give_back(); x.d.give_back(); }
            }
            if (N.shared) for (size_t a = 0; a < A; ++a) { gemm(u[a], N.sh.g, g); gemm(u[a], N.sh.u, h); silu(g.v.data(), R * N.F); for (int64_t i = 0; i < R * N.F; ++i) g.v[size_t(i)] *= h.v[size_t(i)]; gemm(g, N.sh.d, y); gemm(u[a], N.shgate, h); for (int64_t r = 0; r < R; ++r) { const float w1 = sigmoid1(h[r][0]); for (int64_t d = 0; d < N.D; ++d) Y[a][r][d] += w1 * y[r][d]; } }
        } else for (size_t a = 0; a < A; ++a) {
            if (S && !a) { std::vector<float> v(static_cast<size_t>(N.F)); double* q = &S->len[size_t(l) * size_t(N.F)]; for (int64_t j = 0; j < N.D; ++j) { N.mlp[0].d.row(j, v.data()); for (int64_t f = 0; f < N.F; ++f) q[f] += double(v[size_t(f)]) * v[size_t(f)]; } }
            const Mlp& x = N.mlp[0]; const uint8_t* cut = arms[a].cut.empty() ? nullptr : &arms[a].cut[size_t(l) * size_t(N.F)]; const float* Q = arms[a].nq ? &arms[a].Q[size_t(l) * size_t(arms[a].nq * N.F)] : nullptr;
            for (int64_t b = 0; b < R; b += 384) {
                const int64_t m = std::min<int64_t>(384, R - b); std::vector<const float*> in(static_cast<size_t>(m)); std::vector<float*> o1(in.size()), o2(in.size()), o3(in.size()); g.size(m, N.F); h.size(m, N.F);
                for (int64_t i = 0; i < m; ++i) { in[size_t(i)] = u[a][b + i]; o1[size_t(i)] = g[i]; o2[size_t(i)] = h[i]; o3[size_t(i)] = Y[a][b + i]; }
                gemm(in.data(), m, x.g, o1.data()); gemm(in.data(), m, x.u, o2.data()); silu(g.v.data(), m * N.F); for (int64_t i = 0; i < m * N.F; ++i) g.v[size_t(i)] *= h.v[size_t(i)];
                if (S && !a) for (int64_t i = 0; i < m; ++i) { const size_t c = S->at(b + i, l, 0); const float* z = g[i]; S->count[c] += 1; for (int64_t f = 0; f < N.F; ++f) { S->mass[c + size_t(f)] += double(std::fabs(z[f])); S->norm[c + size_t(f)] += double(z[f]) * z[f]; } }
                for (int64_t i = 0; i < m; ++i) { float* z = g[i]; if (cut) for (int64_t f = 0; f < N.F; ++f) if (cut[f]) z[f] = 0.f; if (Q) for (int64_t q = 0; q < arms[a].nq; ++q) { const float* v = Q + q * N.F; const float c = dot(v, z, N.F); for (int64_t f = 0; f < N.F; ++f) z[f] -= c * v[f]; } }
                for (int64_t i = 0; i < m; ++i) o1[size_t(i)] = g[i];
                gemm(const_cast<const float* const*>(o1.data()), m, x.d, o3.data());
            }
        }
        for (size_t a = 0; a < A; ++a) N.write(X[a], Y[a], inj[a]);
        N.st.drop();
        tm += now() - t1; if (talk && (l % 4 == 3 || l + 1 == N.L)) { std::fprintf(stderr, "layer %d of %d, %.0f s, MLPs %.0f s\n", l + 1, N.L, now() - t0, tm); std::fflush(stderr); }
    }
}

struct Judged { std::vector<int32_t> top; std::vector<float> nll, p, lead, kl; };
// Distribution over the whole vocabulary for the given final rows of every arm. F[a] has one row for each judged position.
static std::vector<Judged> judge(const Net& N, const std::vector<Mat>& F, const std::vector<int32_t>& want) {
    const size_t A = F.size(); const int64_t n = F[0].R, B = 2048; const W H = N.head(); std::vector<Judged> J(A); std::vector<Mat> Z(A); std::vector<std::vector<double>> mx(A, std::vector<double>(size_t(n), -1e300)), se(A, std::vector<double>(size_t(n), 0)), sum(A, std::vector<double>(size_t(n), 0)), at(A, std::vector<double>(size_t(n), 0)), kl(A, std::vector<double>(size_t(n), 0));
    for (auto& j : J) j.top.assign(size_t(n), -1);
    for (int64_t b = 0; b < N.vocab; b += B) {
        const int64_t m = std::min(B, N.vocab - b); const W h = H.part(b, m); for (size_t a = 0; a < A; ++a) { gemm(F[a], h, Z[a]); if (N.score(1.0) != 1.0) for (int64_t i = 0; i < n * m; ++i) Z[a].v[size_t(i)] = float(N.score(double(Z[a].v[size_t(i)]))); }
        std::vector<float> e(static_cast<size_t>(m));
        for (int64_t i = 0; i < n; ++i) for (size_t a = 0; a < A; ++a) {
            const float* z = Z[a][i]; const size_t s = size_t(i); double &M = mx[a][s], &M2 = se[a][s]; float bm = z[0]; for (int64_t j = 1; j < m; ++j) bm = std::max(bm, z[j]);
            const double M0 = M; for (int64_t j = 0; j < m; ++j) if (double(z[j]) > M2) { if (double(z[j]) > M) { M2 = M; M = double(z[j]); J[a].top[s] = int32_t(b + j); } else M2 = double(z[j]); }
            if (M > M0) { const double f = M0 < -1e299 ? 0 : dexp(M0 - M); sum[a][s] *= f; if (!a) for (size_t c = 1; c < A; ++c) kl[c][s] *= f; }
            std::copy(z, z + m, e.begin()); const float Mf = float(M); map4(e.data(), m, [&](V v) { return vexp(vsub(v, vset(Mf))); }); for (int64_t j = 0; j < m; ++j) sum[a][s] += double(e[size_t(j)]);
            if (!a) for (size_t c = 1; c < A; ++c) { const float* y = Z[c][i]; double d = 0; for (int64_t j = 0; j < m; ++j) d += double(e[size_t(j)]) * (double(z[j]) - double(y[j])); kl[c][s] += d; }
            if (want[s] >= b && want[s] < b + m) at[a][s] = double(z[want[s] - b]);
        }
        if (h.kind == W::BF) Store::release(h.p, size_t(2 * m * h.K));
    }
    for (size_t a = 0; a < A; ++a) for (int64_t i = 0; i < n; ++i) { const size_t s = size_t(i); const double L = mx[a][s] + dlog(sum[a][s]), L0 = mx[0][s] + dlog(sum[0][s]); J[a].nll.push_back(want[s] < 0 ? 0.f : float(L - at[a][s])); J[a].p.push_back(float(dexp(mx[a][s] - L))); J[a].lead.push_back(float(mx[a][s] - se[a][s])); J[a].kl.push_back(a ? float(kl[a][s] / sum[0][s] - L0 + L) : 0.f); }
    return J;
}

static int run(int argc, char** argv) {
    need(argc >= 7, "usage"); Store st; st.load(argv[2]); auto N = make(argv[3], st); const Prompts P(argv[4]); const auto arms = read_arms(argv[5], *N); const size_t A = arms.size(); const int64_t R = P.R; const double t0 = now(); const int L = N->L, k = N->k; const int64_t U = N->E ? N->E : N->F;
    std::vector<int64_t> rows; std::vector<int32_t> want; for (const Seg& s : P.sg) for (int64_t i = 0; i < s.n; ++i) if (P.score[size_t(s.row + i)]) { need(i + 1 < s.n, "the last token of a text has no successor"); rows.push_back(s.row + i); want.push_back(P.tok[size_t(s.row + i + 1)]); }
    Stats S; S.L = L; S.U = U; S.kind = P.score; for (const Seg& s : P.sg) for (int64_t i = 0; i < s.n; ++i) { S.of.push_back(P.group[size_t(s.seq)]); S.G = std::max(S.G, P.group[size_t(s.seq)] + 1); if (P.dump[size_t(s.seq)] && N->E) S.dumped.push_back(s.row + i); }
    const size_t cells = size_t(S.G) * 2 * size_t(L) * size_t(U); S.count.assign(cells, 0); S.mass.assign(cells, 0); S.norm.assign(cells, 0); S.ids.assign(size_t(R * L * k), 0); S.w.assign(size_t(R * L * k), 0.f); S.router.assign(S.dumped.size() * size_t(L) * size_t(N->E), 0.f); S.rnorm.assign(S.dumped.size() * size_t(L), 0.f); S.gap.assign(size_t(S.G) * size_t(L) * size_t(N->E), INFINITY); if (!N->E) S.len.assign(size_t(L) * size_t(U), 0);
    std::vector<Mat> X(A), F(A), Fs(A); N->embed(P.tok.data(), R, X[0]); for (size_t a = 1; a < A; ++a) { X[a].size(X[0].R, X[0].C); std::copy(X[0].v.begin(), X[0].v.begin() + X[0].R * X[0].C, X[a].v.begin()); }
    std::vector<std::unique_ptr<Passing>> ps; std::vector<States*> sp; for (size_t a = 0; a < A; ++a) { ps.push_back(std::make_unique<Passing>(P)); sp.push_back(ps.back().get()); }
    forward(*N, P.sg, P.text, X, arms, sp, &S, true); Out o(argv[6]);
    for (size_t a = 0; a < A; ++a) { N->last(X[a], F[a]); X[a] = Mat{}; Fs[a].size(int64_t(rows.size()), N->D); for (size_t i = 0; i < rows.size(); ++i) std::copy(F[a][rows[i]], F[a][rows[i]] + N->D, Fs[a][int64_t(i)]); }
    const auto J = judge(*N, Fs, want); const int64_t n = int64_t(rows.size());
    o.put("rows", "I64", {n}, rows); o.put("want", "I32", {n}, want);
    auto f32 = [](const std::vector<double>& v) { std::vector<float> r(v.size()); for (size_t i = 0; i < v.size(); ++i) r[i] = float(v[i]); return r; };
    if (N->E) o.put("use.count", "F32", {S.G, 2, L, U}, f32(S.count)); else { for (double& v : S.len) v = std::sqrt(v); o.put("unit.len", "F32", {L, U}, f32(S.len)); }
    o.put("use.mass", "F32", {S.G, 2, L, U}, f32(S.mass)); o.put("use.norm", "F32", {S.G, 2, L, U}, f32(S.norm));
    if (N->E) { o.put("use.gap", "F32", {S.G, L, U}, S.gap); o.put("route", "U8", {R, L, k}, S.ids); o.put("route.w", "F32", {R, L, k}, S.w); if (!S.dumped.empty()) { o.put("dump.row", "I64", {int64_t(S.dumped.size())}, S.dumped); o.put("dump.router", "F32", {int64_t(S.dumped.size()), L, N->E}, S.router); o.put("dump.norm", "F32", {int64_t(S.dumped.size()), L}, S.rnorm); } }
    int64_t broken = 0;
    for (size_t a = 0; a < A; ++a) {
        const std::string m = arms[a].name + "."; o.put(m + "top", "I32", {n}, J[a].top); o.put(m + "nll", "F32", {n}, J[a].nll); o.put(m + "p", "F32", {n}, J[a].p); o.put(m + "lead", "F32", {n}, J[a].lead); if (!a) continue;
        // where no cut expert was chosen at or before a position, the final row has to have the same bits
        std::vector<uint8_t> same(static_cast<size_t>(R)); std::vector<int32_t> hit(size_t(P.n), 0); std::vector<float> mass(static_cast<size_t>(R), 0.f); int64_t clean = 0, bad = 0, also = 0;
        for (int64_t r = 0; r < R; ++r) { same[size_t(r)] = !std::memcmp(F[0][r], F[a][r], size_t(N->D) * 4); if (N->E && !arms[a].cut.empty()) { double q = 0; for (int l = 0; l < L; ++l) for (int i = 0; i < k; ++i) { const size_t c = size_t((r * L + l) * k + i); if (arms[a].cut[size_t(l) * size_t(N->E) + S.ids[c]]) q += double(S.w[c]); } mass[size_t(r)] = float(q); } }
        if (N->E) for (const Seg& s : P.sg) { const int p = P.prefix[size_t(s.seq)]; int64_t i = p >= 0 && hit[size_t(p)] < P.sg[size_t(p)].n ? 0 : s.n; for (int64_t j = 0; j < i; ++j) if (mass[size_t(s.row + j)] > 0.f) i = j; hit[size_t(s.seq)] = int32_t(i); for (int64_t j = 0; j < s.n; ++j) { const bool e = same[size_t(s.row + j)]; if (j < i) { ++clean; bad += !e; } else also += e; } }
        broken += bad; o.put(m + "kl", "F32", {n}, J[a].kl); o.put(m + "same", "U8", {R}, same); o.put(m + "hit", "I32", {P.n}, hit); if (N->E) o.put(m + "mass", "F32", {R}, mass);
        double kl = 0; int64_t eq = 0; for (int64_t i = 0; i < n; ++i) { kl += double(J[a].kl[size_t(i)]); eq += J[a].top[size_t(i)] == J[0].top[size_t(i)]; }
        std::printf("{\"arm\":\"%s\",\"scored\":%lld,\"same_top\":%.4f,\"kl\":%.5f,\"rows\":%lld,\"untouched_rows\":%lld,\"untouched_rows_with_other_bits\":%lld,\"touched_rows_with_equal_bits\":%lld}\n", arms[a].name.c_str(), static_cast<long long>(n), double(eq) / double(std::max<int64_t>(1, n)), kl / double(std::max<int64_t>(1, n)), static_cast<long long>(R), static_cast<long long>(clean), static_cast<long long>(bad), static_cast<long long>(also)); std::fflush(stdout);
    }
    o.close(); std::printf("{\"mode\":\"run\",\"model\":\"%s\",\"arms\":%zu,\"rows\":%lld,\"seconds\":%.1f}\n", argv[3], A, static_cast<long long>(R), now() - t0); return broken ? 1 : 0;
}

static int gen(int argc, char** argv) {
    need(argc >= 8 && !std::strncmp(argv[7], "arm=", 4), "usage"); Store st; st.load(argv[2]); auto N = make(argv[3], st); Prompts P(argv[4]); need(!P.maxnew.empty(), "maxnew"); const double t0 = now(); std::vector<Arm> arm; for (auto& a : read_arms(argv[5], *N)) if (a.name == argv[7] + 4) arm.push_back(a); need(arm.size() == 1, "arm");
    Kept ks(P, N->L); const std::vector<States*> sp{&ks}; int32_t mx = 0; for (int32_t v : P.maxnew) mx = std::max(mx, v); std::vector<int32_t> out(size_t(P.n) * size_t(mx), -1); std::vector<float> lead(out.size(), 0.f); std::vector<Mat> X(1), F(1), Fs(1); N->embed(P.tok.data(), P.R, X[0]);
    std::vector<Seg> sg = P.sg; std::vector<int> live; for (int i = 0; i < P.n; ++i) if (P.maxnew[size_t(i)] > 0) live.push_back(i); std::vector<int64_t> last; for (int i : live) last.push_back(P.sg[size_t(i)].row + P.sg[size_t(i)].n - 1); int64_t written = 0;
    for (int32_t t = 0; t < mx && !live.empty(); ++t) {
        forward(*N, sg, P.text, X, arm, sp, nullptr, t == 0); N->last(X[0], F[0]); Fs[0].size(int64_t(live.size()), N->D); for (size_t i = 0; i < live.size(); ++i) std::copy(F[0][last[i]], F[0][last[i]] + N->D, Fs[0][int64_t(i)]);
        const auto J = judge(*N, Fs, std::vector<int32_t>(live.size(), -1)); std::vector<int> on; std::vector<int32_t> next; sg.clear();
        for (size_t i = 0; i < live.size(); ++i) { const int s = live[i]; const int32_t id = J[0].top[i]; out[size_t(s) * size_t(mx) + size_t(t)] = id; lead[size_t(s) * size_t(mx) + size_t(t)] = J[0].lead[i]; ++written; const uint8_t stop = P.stop[size_t(id)]; P.text[size_t(s)].push_back(id); if (t + 1 < P.maxnew[size_t(s)] && !(stop & 1) && !((stop & 2) && P.stopmode[size_t(s)])) { sg.push_back({s, int64_t(P.text[size_t(s)].size()) - 1, 1, int64_t(on.size())}); on.push_back(s); next.push_back(id); } }
        live = on; last.clear(); for (size_t i = 0; i < live.size(); ++i) last.push_back(int64_t(i)); if (!live.empty()) N->embed(next.data(), int64_t(next.size()), X[0]); if (t % 8 == 7) { std::fprintf(stderr, "%d tokens each, %zu texts go on, %.0f s\n", t + 1, live.size(), now() - t0); std::fflush(stderr); }
    }
    Out o(argv[6]); o.put("gen", "I32", {P.n, mx}, out); o.put("lead", "F32", {P.n, mx}, lead); o.close(); std::printf("{\"mode\":\"gen\",\"model\":\"%s\",\"arm\":\"%s\",\"read\":%lld,\"written\":%lld,\"seconds\":%.1f}\n", argv[3], argv[7] + 4, static_cast<long long>(P.R), static_cast<long long>(written), now() - t0); return 0;
}

// ---- self-test: everything against plain code, and planted faults that have to be noticed ------------------------------------------------------------------
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return uint32_t(rs >> 32); }
static float rf() { return (float(rnd() & 0xffffff) / 8388608.f - 1.f) * std::ldexp(1.f, int(rnd() % 7) - 3); }
static int self() {
    int bad = 0; auto check = [&](const char* n, bool ok, double v = 0) { std::printf("{\"check\":\"%s\",\"ok\":%s,\"value\":%.3g}\n", n, ok ? "true" : "false", v); bad += !ok; };
    uint64_t h = 1469598103934665603ull; auto mixin = [&](const void* p, size_t n) { const uint8_t* b = static_cast<const uint8_t*>(p); for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull; };
    double e = 0; for (int i = 0; i < 20000; ++i) { const double x = double(rf()) * 20; const double y = dexp(x); mixin(&y, 8); e = std::max(e, std::fabs(y / std::exp(x) - 1)); } check("exp in binary64", e < 1e-15, e);
    e = 0; for (int i = 0; i < 20000; ++i) { const double x = std::fabs(double(rf())) * 100 + 1e-9, y = dlog(x); mixin(&y, 8); e = std::max(e, std::fabs(y - std::log(x)) / std::max(1.0, std::fabs(std::log(x)))); } check("log in binary64", e < 1e-15, e);
    e = 0; for (int i = 0; i < 20000; ++i) { const double x = std::fabs(double(rf())) * 250; double s, c; dsincos(x, s, c); mixin(&s, 8); mixin(&c, 8); e = std::max({e, std::fabs(s - std::sin(x)), std::fabs(c - std::cos(x))}); } check("sine and cosine", e < 1e-14, e);
    e = 0; for (int i = 0; i < 20000; ++i) { const double x = double(rf()), y = dtanh(x), s = dsoftplus(x); mixin(&y, 8); mixin(&s, 8); e = std::max({e, std::fabs(y - std::tanh(x)), std::fabs(s - std::log1p(std::exp(x)))}); } check("tanh and softplus", e < 1e-14, e);
    std::vector<float> x(4096); for (float& v : x) v = rf() * 10; std::vector<float> y = x; map4(y.data(), 4095, [](V v) { return vexp(v); }); mixin(y.data(), y.size() * 4); e = 0; for (size_t i = 0; i < 4095; ++i) e = std::max(e, std::fabs(double(y[i]) / std::exp(double(x[i])) - 1)); check("exp in binary32", e < 2.5e-7, e);
    // matrix product against one accumulator of four lanes for each pair, written with std::fma
    const int64_t K = 1284; std::vector<uint8_t> wb(size_t(37 * K * 2)); for (size_t i = 0; i < wb.size() / 2; ++i) { const uint16_t u = to_bf16(rf()); std::memcpy(&wb[2 * i], &u, 2); } W w; w.p = wb.data(); w.N = 37; w.K = K; Mat m, r; m.size(101, K); for (float& v : m.v) v = rf(); gemm(m, w, r); int64_t diff = 0; std::vector<float> row(static_cast<size_t>(K)); bool fault = false;
    for (int64_t j = 0; j < 37; ++j) { w.row(j, row.data()); for (int64_t i = 0; i < 101; ++i) { float l[4] = {}; for (int64_t q = 0; q < K; ++q) l[q & 3] = std::fma(m[i][q], row[size_t(q)], l[q & 3]); const float s = (l[0] + l[1]) + (l[2] + l[3]); diff += std::memcmp(&s, &r[i][j], 4) != 0; float p = 0; for (int64_t q = 0; q < K; ++q) p = std::fma(m[i][q], row[size_t(q)], p); fault |= p != s; } } mixin(r.v.data(), size_t(r.R * r.C) * 4); check("matrix product: bits of the plain loop", diff == 0, double(diff)); check("planted fault noticed: another order of the additions", fault);
    std::vector<uint8_t> codes(256), scales(16); for (auto& c : codes) c = uint8_t(rnd()); for (auto& s : scales) s = uint8_t(rnd() % 120 + 1); std::vector<float> d(256), d2(d.size()); nvfp4_row(codes.data(), scales.data(), 0.37f, 256, d.data()); for (int64_t i = 0; i < 256; ++i) d2[size_t(i)] = float(kE2M1x2[i & 1 ? codes[size_t(i / 2)] >> 4 : codes[size_t(i / 2)] & 15]) * (e4m3()[scales[size_t(i / 16)]] * 0.37f * 0.5f); mixin(d.data(), 1024); check("NVFP4 row", !std::memcmp(d.data(), d2.data(), 1024)); std::swap(d2[3], d2[4]); check("planted fault noticed: two entries exchanged", std::memcmp(d.data(), d2.data(), 1024) != 0 || d2[3] == d2[4]);
    // choice of experts against a full sort; a cut that touches no chosen expert changes nothing
    int64_t wrong = 0, kept = 0, moved = 0, tie = 0; for (int t = 0; t < 4000; ++t) { float g[64]; for (float& v : g) v = float(int(rnd() % 40)) / 8.f; uint8_t cut[64] = {}; for (auto& c : cut) c = rnd() % 5 == 0; int a[8], b[8], s[64]; route(g, 64, 8, nullptr, a); route(g, 64, 8, cut, b); for (int i = 0; i < 64; ++i) s[i] = i; std::sort(s, s + 64, [&](int i, int j) { return g[i] != g[j] ? g[i] > g[j] : i < j; }); wrong += !std::equal(a, a + 8, s); tie += g[s[7]] == g[s[8]]; int n = 0; bool ok = true; for (int i = 0; i < 64 && n < 8; ++i) if (!cut[s[i]]) ok &= b[n++] == s[i]; wrong += !ok; bool touched = false; for (int i : a) touched |= cut[i]; if (!touched) { ++kept; wrong += !std::equal(a, a + 8, b); } else moved += !std::equal(a, a + 8, b); mixin(b, sizeof b); } check("choice of experts equals a full sort, with ties", wrong == 0 && tie > 100, double(tie)); check("a cut without a chosen expert keeps the choice", kept > 100, double(kept)); check("a cut with a chosen expert changes it", moved > 100, double(moved));
    { float g[4] = {1, 0, 0, -1}, a[2], b[2]; int id[2]; route(g, 4, 2, nullptr, id); weights(g, 4, 2, id, false, a); float g2[4] = {1, 0, 0, -INFINITY}; weights(g2, 4, 2, id, false, b); check("planted fault noticed: a cut expert taken out of the softmax changes the weights of the others", a[0] != b[0]); }
    std::printf("{\"mode\":\"self\",\"failed\":%d,\"digest\":\"%016llx\"}\n", bad, static_cast<unsigned long long>(h)); return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    const std::string m = argc > 1 ? argv[1] : "";
    if (m == "self") return self();
    if (m == "run") return run(argc, argv);
    if (m == "gen") return gen(argc, argv);
    die("usage: trim self | run | gen");
}
