// Copyright (c) 2026 Keven Crick
// SPDX-License-Identifier: Apache-2.0
//
// Arithmetic with the same bits on x86_64 and aarch64: only IEEE operations in a fixed order, explicit fused multiply-adds, no function of
// the C library that may round differently. Compile with -ffp-contract=off. Every (row, output) pair of a matrix product owns one 4-lane
// accumulator that runs over the inputs in order, so a result does not depend on which other rows or outputs share the call.
#pragma once
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(GENERIC)
#elif defined(__aarch64__)
#include <arm_neon.h>
#define NEON 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define AVX 1
#endif

namespace trim {

[[noreturn]] inline void die(const std::string& m) { std::fprintf(stderr, "FATAL %s\n", m.c_str()); std::exit(3); }
inline void need(bool ok, const std::string& m) { if (!ok) die(m); }

// ---- double precision functions -----------------------------------------------------------------------------------------------------
inline double dexp(double x) {
    if (x < -700) return 0;
    if (x > 700) x = 700;
    const double k = std::nearbyint(x * 1.4426950408889634);
    const double r = std::fma(-k, 1.9082149292705877e-10, std::fma(-k, 6.93147180369123816490e-01, x));
    double p = 1.0 / 6227020800.0, f = 479001600.0;
    for (int i = 12; i >= 1; --i) { p = std::fma(p, r, 1.0 / f); f /= i; }
    return std::ldexp(std::fma(p, r, 1.0), int(k));
}
inline double dlog(double x) {
    int e; double m = std::frexp(x, &e);
    if (m < 0.70710678118654752) { m *= 2; --e; }
    const double t = (m - 1) / (m + 1), s = t * t;
    double p = 0;
    for (int i = 27; i >= 1; i -= 2) p = std::fma(p, s, 1.0 / i);
    return std::fma(double(e), 6.93147180369123816490e-01, std::fma(double(e), 1.9082149292705877e-10, 2 * t * p));
}
inline double dsoftplus(double x) { return x > 0 ? x + dlog(1 + dexp(-x)) : dlog(1 + dexp(x)); }
inline double dtanh(double x) { const double e = dexp(-2 * std::fabs(x)), t = (1 - e) / (1 + e); return x < 0 ? -t : t; }
inline void dsincos(double a, double& s, double& c) {      // |a| up to about 10^5
    const double n = std::nearbyint(a * 0.63661977236758134);
    const double r = std::fma(-n, 6.123233995736766e-17, std::fma(-n, 1.5707963267948966, a)), q = r * r;
    double sn = 0, cs = 0, ts = r, tc = 1;      // Taylor series on |r| <= pi/4
    for (int i = 1; i <= 12; ++i) { sn += ts; cs += tc; ts = -ts * q / double((2 * i) * (2 * i + 1)); tc = -tc * q / double((2 * i - 1) * (2 * i)); }
    const int64_t k = int64_t(n) & 3;
    s = k == 0 ? sn : k == 1 ? cs : k == 2 ? -sn : -cs;
    c = k == 0 ? cs : k == 1 ? -sn : k == 2 ? -cs : sn;
}

// ---- four lanes of binary32 -------------------------------------------------------------------------------------------------------------
#if defined(NEON)
using V = float32x4_t;
inline V vset(float x) { return vdupq_n_f32(x); }
inline V vld(const float* p) { return vld1q_f32(p); }
inline void vst(float* p, V a) { vst1q_f32(p, a); }
inline V vadd(V a, V b) { return vaddq_f32(a, b); }
inline V vsub(V a, V b) { return vsubq_f32(a, b); }
inline V vmul(V a, V b) { return vmulq_f32(a, b); }
inline V vdiv(V a, V b) { return vdivq_f32(a, b); }
inline V vfma(V a, V b, V c) { return vfmaq_f32(c, a, b); }       // a b + c
inline V vfnma(V a, V b, V c) { return vfmsq_f32(c, a, b); }      // c - a b
inline V vclamp(V a, float lo, float hi) { return vminq_f32(vmaxq_f32(a, vset(lo)), vset(hi)); }
inline V vrnd(V a) { return vrndnq_f32(a); }
inline V vscale2(V p, V n) { return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23))); }
inline float vsum(V a) { return vaddvq_f32(a); }
#elif defined(AVX)
using V = __m128;
inline V vset(float x) { return _mm_set1_ps(x); }
inline V vld(const float* p) { return _mm_loadu_ps(p); }
inline void vst(float* p, V a) { _mm_storeu_ps(p, a); }
inline V vadd(V a, V b) { return _mm_add_ps(a, b); }
inline V vsub(V a, V b) { return _mm_sub_ps(a, b); }
inline V vmul(V a, V b) { return _mm_mul_ps(a, b); }
inline V vdiv(V a, V b) { return _mm_div_ps(a, b); }
inline V vfma(V a, V b, V c) { return _mm_fmadd_ps(a, b, c); }
inline V vfnma(V a, V b, V c) { return _mm_fnmadd_ps(a, b, c); }
inline V vclamp(V a, float lo, float hi) { return _mm_min_ps(_mm_max_ps(a, vset(lo)), vset(hi)); }
inline V vrnd(V a) { return _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline V vscale2(V p, V n) { return _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(p), _mm_slli_epi32(_mm_cvtps_epi32(n), 23))); }
inline float vsum(V a) { float f[4]; vst(f, a); return (f[0] + f[1]) + (f[2] + f[3]); }
#else
struct V { float f[4]; };
template <class F> inline V each(F g) { V r; for (int i = 0; i < 4; ++i) r.f[i] = g(i); return r; }
inline V vset(float x) { return each([&](int) { return x; }); }
inline V vld(const float* p) { return each([&](int i) { return p[i]; }); }
inline void vst(float* p, V a) { for (int i = 0; i < 4; ++i) p[i] = a.f[i]; }
inline V vadd(V a, V b) { return each([&](int i) { return a.f[i] + b.f[i]; }); }
inline V vsub(V a, V b) { return each([&](int i) { return a.f[i] - b.f[i]; }); }
inline V vmul(V a, V b) { return each([&](int i) { return a.f[i] * b.f[i]; }); }
inline V vdiv(V a, V b) { return each([&](int i) { return a.f[i] / b.f[i]; }); }
inline V vfma(V a, V b, V c) { return each([&](int i) { return std::fma(a.f[i], b.f[i], c.f[i]); }); }
inline V vfnma(V a, V b, V c) { return each([&](int i) { return std::fma(-a.f[i], b.f[i], c.f[i]); }); }
inline V vclamp(V a, float lo, float hi) { return each([&](int i) { return std::min(std::max(a.f[i], lo), hi); }); }
inline V vrnd(V a) { return each([&](int i) { return std::nearbyintf(a.f[i]); }); }
inline V vscale2(V p, V n) { return each([&](int i) { int32_t b; std::memcpy(&b, &p.f[i], 4); b += int32_t(n.f[i]) * (1 << 23); float r; std::memcpy(&r, &b, 4); return r; }); }
inline float vsum(V a) { return (a.f[0] + a.f[1]) + (a.f[2] + a.f[3]); }
#endif

inline V vexp(V x) {      // about one unit in the last place
    x = vclamp(x, -87.3f, 88.3f);
    const V n = vrnd(vmul(x, vset(1.44269504088896341f)));
    V r = vfnma(n, vset(0.693145751953125f), x); r = vfnma(n, vset(1.428606765330187e-06f), r);
    V p = vset(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f}) p = vfma(p, r, vset(c));
    p = vadd(vadd(vmul(p, vmul(r, r)), r), vset(1.f));
    return vscale2(p, n);
}
inline V vsigm(V x) { return vdiv(vset(1.f), vadd(vset(1.f), vexp(vsub(vset(0.f), x)))); }
// f applied to n numbers, the last ones padded with zeros
template <class F> inline void map4(float* x, int64_t n, F f) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) vst(x + i, f(vld(x + i)));
    if (i < n) { float t[4] = {}; std::copy(x + i, x + n, t); vst(t, f(vld(t))); std::copy(t, t + (n - i), x + i); }
}
inline void silu(float* x, int64_t n, float gain = 1.f) { map4(x, n, [&](V v) { v = vmul(v, vset(gain)); return vmul(v, vsigm(v)); }); }
inline void sigmoid(float* x, int64_t n) { map4(x, n, [](V v) { return vsigm(v); }); }
inline float sigmoid1(float x) { sigmoid(&x, 1); return x; }
inline float dot(const float* a, const float* b, int64_t n) { V s = vset(0.f); for (int64_t i = 0; i < n; i += 4) s = vfma(vld(a + i), vld(b + i), s); return vsum(s); }      // n divisible by 4
inline double sumsq(const float* x, int64_t n) { double a[4] = {}; for (int64_t i = 0; i < n; i += 4) for (int q = 0; q < 4; ++q) a[q] += double(x[i + q]) * x[i + q]; return (a[0] + a[1]) + (a[2] + a[3]); }
// root mean square normalization; w is the full multiplier or null
inline void rms(const float* x, const float* w, int64_t n, float* o, double eps, float gain = 1.f) {
    const float r = float(1.0 / std::sqrt(sumsq(x, n) / double(n) + eps)) * gain;
    if (w) for (int64_t i = 0; i < n; ++i) o[i] = x[i] * r * w[i]; else for (int64_t i = 0; i < n; ++i) o[i] = x[i] * r;
}

struct Rope {      // rotates the first 2 * half channels, first half against second half
    int64_t half; std::vector<float> c, s;
    Rope(double theta, int64_t half_, int64_t T) : half(half_), c(size_t(T * half_)), s(size_t(T * half_)) {
        double b = theta; for (int64_t h = half; h > 1; h /= 2) b = std::sqrt(b);
        double f = 1;
        for (int64_t i = 0; i < half; ++i, f /= b) for (int64_t p = 0; p < T; ++p) { double x, y; dsincos(double(p) * f, x, y); s[size_t(p * half + i)] = float(x); c[size_t(p * half + i)] = float(y); }
    }
    void turn(float* x, int64_t p) const {
        const float *cc = &c[size_t(p * half)], *ss = &s[size_t(p * half)];
        for (int64_t i = 0; i < half; ++i) { const float a = x[i], b = x[i + half]; x[i] = a * cc[i] - b * ss[i]; x[i + half] = b * cc[i] + a * ss[i]; }
    }
};

// attention of one query over keys 0..T-1
inline void attend(const float* q, const float* K, const float* Vv, int64_t T, int64_t d, float scale, float* o, std::vector<float>& a) {
    a.resize(size_t(T)); float m = -INFINITY;
    for (int64_t p = 0; p < T; ++p) { a[size_t(p)] = dot(q, K + p * d, d) * scale; m = std::max(m, a[size_t(p)]); }
    map4(a.data(), T, [&](V v) { return vexp(vsub(v, vset(m))); });
    double z = 0; for (float v : a) z += v;
    const float iz = float(1.0 / z); std::fill(o, o + d, 0.f);
    for (int64_t p = 0; p < T; ++p) { const float w = a[size_t(p)] * iz; const float* v = Vv + p * d; for (int64_t i = 0; i < d; ++i) o[i] += w * v[i]; }
}

// ---- stored formats -------------------------------------------------------------------------------------------------------------------------
inline float bf16(uint16_t v) { const uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); if ((u & 0x7f800000u) == 0x7f800000u) return uint16_t(u >> 16); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
inline const float* e4m3() {
    static const std::vector<float> t = [] { std::vector<float> v(256); for (int i = 0; i < 256; ++i) { const int e = (i >> 3) & 15, m = i & 7; const float s = i & 128 ? -1.f : 1.f; v[size_t(i)] = e == 15 && m == 7 ? NAN : e ? s * std::ldexp(float(8 + m), e - 10) : s * std::ldexp(float(m), -9); } return v; }();
    return t.data();
}
inline constexpr int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};      // twice the value of each code

// one row of NVFP4: codes with the low nibble first, one E4M3 scale for 16 entries, one factor for all
inline void nvfp4_row(const uint8_t* codes, const uint8_t* scales, float g, int64_t K, float* o) {
    const float* T = e4m3();
    for (int64_t b = 0; b < K / 16; ++b, o += 16) {
        const float s = T[scales[b]] * g * 0.5f; const uint8_t* c = codes + 8 * b;
#if defined(NEON)
        const uint8x8_t v = vld1_u8(c); const uint8x8x2_t z = vzip_u8(vand_u8(v, vdup_n_u8(15)), vshr_n_u8(v, 4));
        const int8x16_t q = vqtbl1q_s8(vld1q_s8(kE2M1x2), vcombine_u8(z.val[0], z.val[1])); const int16x8_t l = vmovl_s8(vget_low_s8(q)), h = vmovl_high_s8(q);
        vst1q_f32(o, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), s)); vst1q_f32(o + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(l)), s));
        vst1q_f32(o + 8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), s)); vst1q_f32(o + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(h)), s));
#elif defined(AVX)
        const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c)), lo = _mm_and_si128(v, _mm_set1_epi8(15)), hi = _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(15));
        const __m128i q = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2)), _mm_unpacklo_epi8(lo, hi)); const __m256 S = _mm256_set1_ps(s);
        _mm256_storeu_ps(o, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), S)); _mm256_storeu_ps(o + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), S));
#else
        for (int j = 0; j < 8; ++j) { o[2 * j] = float(kE2M1x2[c[j] & 15]) * s; o[2 * j + 1] = float(kE2M1x2[c[j] >> 4]) * s; }
#endif
    }
}

// ---- tensors on disk ----------------------------------------------------------------------------------------------------------------------------
struct Tensor { const uint8_t* p = nullptr; size_t bytes = 0; std::string type; std::vector<int64_t> shape; int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 1; } };
struct Store {      // index lines: name, path, offset, bytes, type, shape
    struct File { const uint8_t* base = nullptr; size_t n = 0; };
    std::unordered_map<std::string, File> files; std::unordered_map<std::string, Tensor> t; mutable std::vector<const Tensor*> used;
    void load(const char* index) {
        FILE* f = std::fopen(index, "r"); need(f, std::string("open ") + index); std::vector<char> line(1 << 16);
        while (std::fgets(line.data(), int(line.size()), f)) {
            std::vector<std::string> c(1); for (char* q = line.data(); *q && *q != '\n'; ++q) { if (*q == '\t') c.emplace_back(); else c.back() += *q; }
            need(c.size() == 6, "index columns"); File& fl = files[c[1]];
            if (!fl.base) { const int fd = ::open(c[1].c_str(), O_RDONLY); struct stat st {}; need(fd >= 0 && !::fstat(fd, &st), "open " + c[1]); fl.n = size_t(st.st_size); void* m = ::mmap(nullptr, fl.n, PROT_READ, MAP_SHARED, fd, 0); need(m != MAP_FAILED, "map " + c[1]); fl.base = static_cast<const uint8_t*>(m); ::close(fd); }
            Tensor x; const size_t off = std::strtoull(c[2].c_str(), nullptr, 10); x.bytes = std::strtoull(c[3].c_str(), nullptr, 10); need(off + x.bytes <= fl.n, "range of " + c[0]); x.p = fl.base + off; x.type = c[4];
            for (const char* q = c[5].c_str(); *q;) { char* e; x.shape.push_back(std::strtoll(q, &e, 10)); q = *e ? e + 1 : e; }
            t.emplace(c[0], std::move(x));
        }
        std::fclose(f);
    }
    const Tensor& at(const std::string& n) const { const auto i = t.find(n); need(i != t.end(), "missing tensor " + n); used.push_back(&i->second); return i->second; }
    std::vector<float> vec(const std::string& n, int64_t len, float add = 0.f) const {
        const Tensor& x = at(n); std::vector<float> v(static_cast<size_t>(len)); const bool half = x.type == "BF16"; need((half || x.type == "F32") && int64_t(x.bytes) == (half ? 2 : 4) * len, "vector " + n);
        for (int64_t i = 0; i < len; ++i) { if (half) { uint16_t u; std::memcpy(&u, x.p + 2 * i, 2); v[size_t(i)] = bf16(u); } else std::memcpy(&v[size_t(i)], x.p + 4 * i, 4); v[size_t(i)] += add; }
        return v;
    }
    void drop() const { for (const Tensor* x : used) release(x->p, x->bytes); used.clear(); }      // of all tensors that were looked up since the last time
    static void release(const uint8_t* p, size_t n) { const size_t pg = 4096, a = (reinterpret_cast<size_t>(p) + pg - 1) / pg * pg, b = (reinterpret_cast<size_t>(p) + n) / pg * pg; if (b > a) ::madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED); }      // gives mapped pages back, so that they do not count as memory of this process
};

struct W {      // weight matrix, N outputs by K inputs
    enum Kind { BF, NV } kind = BF; const uint8_t *p = nullptr, *q = nullptr; float g = 0; int64_t N = 0, K = 0; std::shared_ptr<std::vector<uint8_t>> own;
    void row(int64_t j, float* o) const {
        if (kind == NV) { nvfp4_row(p + j * K / 2, q + j * K / 16, g, K, o); return; }
        const uint8_t* r = p + 2 * j * K; int64_t k = 0;
#if defined(NEON)
        for (; k + 8 <= K; k += 8) { const uint16x8_t v = vreinterpretq_u16_u8(vld1q_u8(r + 2 * k)), z = vdupq_n_u16(0); vst1q_f32(o + k, vreinterpretq_f32_u16(vzip1q_u16(z, v))); vst1q_f32(o + k + 4, vreinterpretq_f32_u16(vzip2q_u16(z, v))); }
#elif defined(AVX)
        for (; k + 8 <= K; k += 8) _mm256_storeu_ps(o + k, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + 2 * k))), 16)));
#endif
        for (; k < K; ++k) { uint16_t u; std::memcpy(&u, r + 2 * k, 2); const uint32_t w = uint32_t(u) << 16; std::memcpy(o + k, &w, 4); }
    }
    void give_back() const { if (kind == NV) { Store::release(p, size_t(N * K / 2)); if (!own) Store::release(q, size_t(N * K / 16)); } else Store::release(p, size_t(2 * N * K)); }      // its mapped pages, once they are not needed any more
    W part(int64_t j, int64_t n) const { W w = *this; need(j + n <= N, "part"); w.N = n; if (kind == NV) { w.p += j * K / 2; w.q += j * K / 16; } else w.p += 2 * j * K; return w; }
};
inline W bf(const Store& s, const std::string& n, int64_t N, int64_t K) { const Tensor& t = s.at(n); need(t.type == "BF16" && t.dim(0) == N && t.dim(1) == K, "shape of " + n); W w; w.p = t.p; w.N = N; w.K = K; return w; }
inline W nv(const Store& s, const std::string& n, int64_t N, int64_t K) {
    const Tensor &c = s.at(n + ".weight"), &k = s.at(n + ".weight_scale"), &g = s.at(n + ".weight_scale_2"); need(c.type == "U8" && k.type == "F8_E4M3" && g.type == "F32" && c.dim(0) == N && 2 * c.dim(1) == K && k.dim(0) == N && 16 * k.dim(1) == K, "shape of " + n);
    W w; w.kind = W::NV; w.p = c.p; w.q = k.p; std::memcpy(&w.g, g.p, 4); w.N = N; w.K = K; return w;
}
inline W planes(const Store& s, const std::string& n, int64_t N, int64_t K) {      // the packed layout: scales in tiles of 128 rows by 4 groups
    const Tensor& t = s.at(n + ".weight"); need(t.type == "NVFP4_PLANES" && t.dim(0) == N && t.dim(1) == K && int64_t(t.bytes) == N * K / 2 + N * K / 16 && N % 128 == 0 && K % 64 == 0, "shape of " + n);
    W w; w.kind = W::NV; w.p = t.p; std::memcpy(&w.g, s.at(n + ".scale").p, 4); w.N = N; w.K = K; const uint8_t* q = t.p + N * K / 2; const int64_t G = K / 16; w.own = std::make_shared<std::vector<uint8_t>>(size_t(N * G));
    for (int64_t r = 0; r < N; ++r) for (int64_t b = 0; b < G; ++b) (*w.own)[size_t(r * G + b)] = q[((r / 128) * (K / 64) + b / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + b % 4];
    w.q = w.own->data(); return w;
}

// ---- matrix products ------------------------------------------------------------------------------------------------------------------------------
constexpr int NJ = 8;
// Continues the accumulators c (NI rows, NJ outputs, 4 lanes) over n inputs. P holds n/4 blocks of NJ outputs by 4 inputs.
template <int NI> inline void kernel(const float* const* x, int64_t k0, int64_t n, const float* P, float* c) {
#if defined(NEON)
    float32x4_t a[NI][NJ]; for (int i = 0; i < NI; ++i) for (int j = 0; j < NJ; ++j) a[i][j] = vld1q_f32(c + 4 * (i * NJ + j));
    for (int64_t k = 0; k < n; k += 4, P += 4 * NJ) { float32x4_t v[NI]; for (int i = 0; i < NI; ++i) v[i] = vld1q_f32(x[i] + k0 + k); for (int j = 0; j < NJ; ++j) { const float32x4_t w = vld1q_f32(P + 4 * j); for (int i = 0; i < NI; ++i) a[i][j] = vfmaq_f32(a[i][j], v[i], w); } }
    for (int i = 0; i < NI; ++i) for (int j = 0; j < NJ; ++j) vst1q_f32(c + 4 * (i * NJ + j), a[i][j]);
#elif defined(AVX)
    __m256 a[NI][NJ / 2]; for (int i = 0; i < NI; ++i) for (int j = 0; j < NJ / 2; ++j) a[i][j] = _mm256_loadu_ps(c + 4 * i * NJ + 8 * j);      // each register holds the lanes of two outputs
    for (int64_t k = 0; k < n; k += 4, P += 4 * NJ) { __m256 v[NI]; for (int i = 0; i < NI; ++i) v[i] = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x[i] + k0 + k)); for (int j = 0; j < NJ / 2; ++j) { const __m256 w = _mm256_loadu_ps(P + 8 * j); for (int i = 0; i < NI; ++i) a[i][j] = _mm256_fmadd_ps(v[i], w, a[i][j]); } }
    for (int i = 0; i < NI; ++i) for (int j = 0; j < NJ / 2; ++j) _mm256_storeu_ps(c + 4 * i * NJ + 8 * j, a[i][j]);
#else
    for (int i = 0; i < NI; ++i) for (int j = 0; j < NJ; ++j) { V s = vld(c + 4 * (i * NJ + j)); for (int64_t k = 0; k < n; k += 4) s = vfma(vld(x[i] + k0 + k), vld(P + k * NJ + 4 * j), s); vst(c + 4 * (i * NJ + j), s); }
#endif
}

struct Mat {      // rows of binary32
    int64_t R = 0, C = 0; std::vector<float> v;
    void size(int64_t r, int64_t c) { R = r; C = c; if (int64_t(v.size()) < r * c) v.resize(size_t(r * c)); }
    float* operator[](int64_t i) { return v.data() + i * C; }
    const float* operator[](int64_t i) const { return v.data() + i * C; }
};

// y[i][j] = x[i] . row j of w, for M rows
inline void gemm(const float* const* x, int64_t M, const W& w, float* const* y) {
    constexpr int64_t PN = 128, PM = 96, PK = 512, BL = 3 * NJ * 4; need(w.K % 4 == 0, "inputs divisible by 4"); if (!M) return;
    static std::vector<float> P, buf, acc(size_t((PM / 3) * (PN / NJ) * BL)); const int64_t K = w.K; buf.resize(size_t(NJ * K));
    for (int64_t j0 = 0; j0 < w.N; j0 += PN) {
        const int64_t n = std::min(PN, w.N - j0), nb = (n + NJ - 1) / NJ; if (int64_t(P.size()) < nb * NJ * K) P.resize(size_t(nb * NJ * K));
        for (int64_t b = 0; b < nb; ++b) {
            for (int64_t q = 0; q < NJ; ++q) { if (b * NJ + q < n) w.row(j0 + b * NJ + q, &buf[size_t(q * K)]); else std::fill_n(&buf[size_t(q * K)], K, 0.f); }
            float* p = &P[size_t(b * NJ * K)]; for (int64_t k = 0; k < K; k += 4) for (int64_t q = 0; q < NJ; ++q, p += 4) std::memcpy(p, &buf[size_t(q * K + k)], 16);
        }
        for (int64_t i0 = 0; i0 < M; i0 += PM) {
            const int64_t m = std::min(PM, M - i0), t = (m + 2) / 3; std::fill(acc.begin(), acc.begin() + t * nb * BL, 0.f);
            for (int64_t k0 = 0; k0 < K; k0 += PK) for (int64_t b = 0; b < nb; ++b) {
                const float* p = &P[size_t((b * K + k0) * NJ)]; const int64_t kn = std::min(PK, K - k0);
                for (int64_t i = 0; i < m; i += 3) { float* c = &acc[size_t((i / 3 * nb + b) * BL)]; const float* const* r = x + i0 + i; const int64_t ni = std::min<int64_t>(3, m - i); if (ni == 3) kernel<3>(r, k0, kn, p, c); else if (ni == 2) kernel<2>(r, k0, kn, p, c); else kernel<1>(r, k0, kn, p, c); }
            }
            for (int64_t i = 0; i < m; ++i) for (int64_t j = 0; j < n; ++j) { const float* c = &acc[size_t((i / 3 * nb + j / NJ) * BL + (i % 3 * NJ + j % NJ) * 4)]; y[i0 + i][j0 + j] = (c[0] + c[1]) + (c[2] + c[3]); }
        }
    }
}
inline void gemm(const Mat& x, const W& w, Mat& y) {
    y.size(x.R, w.N); need(x.C == w.K, "inner size"); std::vector<const float*> a(static_cast<size_t>(x.R)); std::vector<float*> b(static_cast<size_t>(x.R));
    for (int64_t i = 0; i < x.R; ++i) { a[size_t(i)] = x[i]; b[size_t(i)] = y[i]; }
    gemm(a.data(), x.R, w, b.data());
}

// ---- files of named arrays: name, type, shape, number of bytes, then the bytes ---------------------------------------------------------------------
struct Array { std::string type; std::vector<int64_t> shape; std::vector<uint8_t> b; template <class T> const T* as() const { return reinterpret_cast<const T*>(b.data()); } int64_t n() const { int64_t k = 1; for (int64_t d : shape) k *= d; return k; } };
inline std::map<std::string, Array> read_arrays(const char* path) {
    FILE* f = std::fopen(path, "rb"); need(f, std::string("open ") + path); std::map<std::string, Array> m; std::string h; int c;
    while ((c = std::fgetc(f)) != EOF) {
        if (c != '\n') { h += char(c); continue; }
        std::vector<std::string> p(1); for (char x : h) { if (x == '\t') p.emplace_back(); else p.back() += x; } need(p.size() == 4, "array header"); Array a; a.type = p[1];
        for (const char* q = p[2].c_str(); *q;) { char* e; a.shape.push_back(std::strtoll(q, &e, 10)); q = *e ? e + 1 : e; }
        a.b.resize(std::strtoull(p[3].c_str(), nullptr, 10)); need(std::fread(a.b.data(), 1, a.b.size(), f) == a.b.size(), "array bytes"); m.emplace(p[0], std::move(a)); h.clear();
    }
    std::fclose(f); return m;
}
struct Out {
    FILE* f = nullptr;
    explicit Out(const char* p) : f(std::fopen(p, "wb")) { need(f, std::string("open ") + p); }
    template <class T> void put(const std::string& name, const char* type, std::vector<int64_t> shape, const std::vector<T>& v) {
        size_t n = 1; std::string h = name + "\t" + type + "\t"; for (size_t i = 0; i < shape.size(); ++i) { h += (i ? "," : "") + std::to_string(shape[i]); n *= size_t(shape[i]); } need(n == v.size(), "shape of " + name);
        h += "\t" + std::to_string(n * sizeof(T)) + "\n"; need(std::fwrite(h.data(), 1, h.size(), f) == h.size() && std::fwrite(v.data(), sizeof(T), n, f) == n, "write " + name);
    }
    void close() { need(!std::fclose(f), "close"); f = nullptr; }
};

}  // namespace trim
