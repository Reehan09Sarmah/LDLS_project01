#include "ssm.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>

struct job {
    float * state;
    float * out;
    const float * x;
    const float * dt;
    const float * a;
    const float * b;
    const float * c;
    float * y;
    const int * ids;
    int d_state;
    int head_dim;
    int n_head;
    int n_group;
    int n_seq;
};

typedef void (*rows_fn)(const float *, float *, const float *, float, float, const float *, const float *, float *, int, int);

int ssm_ftz = 0;  // shared with mamba3.cpp

static inline float softplus(float v)
{
    return (v > 20.0f) ? v : logf(1 + expf(v));
}

static inline float tail(const float * s0, float * s1, float da, float xdt, const float * b, const float * c,
                         int from, int to, float sum)
{
    for (int i = from; i < to; i++) {
        const float v = fmaf(s0[i], da, b[i] * xdt);
        sum = fmaf(v, c[i], sum);
        s1[i] = v;
    }
    return sum;
}

static float row_scalar(const float * s0, float * s1, float da, float xdt, const float * b, const float * c, int d_state)
{
    const int np = d_state & ~31;
    float acc[32] = {0.0f};
    for (int i = 0; i < np; i += 32) {
        for (int k = 0; k < 32; k++) {
            const float v = fmaf(s0[i + k], da, b[i + k] * xdt);
            acc[k] = fmaf(v, c[i + k], acc[k]);
            s1[i + k] = v;
        }
    }
    for (int l = 0; l < 8; l++) {
        acc[l] = acc[l] + acc[16 + l];
        acc[8 + l] = acc[8 + l] + acc[24 + l];
    }
    for (int l = 0; l < 8; l++) {
        acc[l] = acc[l] + acc[8 + l];
    }
    const float h0 = acc[0] + acc[4];
    const float h1 = acc[1] + acc[5];
    const float h2 = acc[2] + acc[6];
    const float h3 = acc[3] + acc[7];
    return tail(s0, s1, da, xdt, b, c, np, d_state, (h0 + h1) + (h2 + h3));
}

static void rows_scalar(const float * src, float * dst, const float * x, float dts, float da,
                        const float * b, const float * c, float * y, int d_state, int head_dim)
{
    for (int r = 0; r < head_dim; r++) {
        const size_t o = (size_t) r * d_state;
        y[r] = row_scalar(src + o, dst + o, da, x[r] * dts, b, c, d_state);
    }
}

#if defined(__AVX2__) && defined(__FMA__)

static inline float reduce(__m256 * sum)
{
    sum[0] = _mm256_add_ps(sum[0], sum[2]);
    sum[1] = _mm256_add_ps(sum[1], sum[3]);
    sum[0] = _mm256_add_ps(sum[0], sum[1]);
    const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(sum[0]), _mm256_extractf128_ps(sum[0], 1));
    const __m128 half = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(_mm_hadd_ps(half, half));
}

static inline void row_avx2(const float * s0, float * s1, float xdt, float da, const float * b, const float * c,
                            float * y, int d_state)
{
    const int np = d_state & ~31;
    const __m256 vda = _mm256_set1_ps(da);
    const __m256 vx = _mm256_set1_ps(xdt);
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < np; i += 32) {
        for (int j = 0; j < 4; j++) {
            const int k = i + j * 8;
            const __m256 q = _mm256_mul_ps(_mm256_loadu_ps(b + k), vx);
            const __m256 p = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + k), vda, q);
            sum[j] = _mm256_fmadd_ps(p, _mm256_loadu_ps(c + k), sum[j]);
            _mm256_storeu_ps(s1 + k, p);
        }
    }
    *y = tail(s0, s1, da, xdt, b, c, np, d_state, reduce(sum));
}

static inline void row2_avx2(const float * s0, const float * t0, float * s1, float * t1, float xa, float xb, float da,
                             const float * b, const float * c, float * ya, float * yb, int d_state)
{
    const int np = d_state & ~31;
    const __m256 vda = _mm256_set1_ps(da);
    const __m256 va = _mm256_set1_ps(xa);
    const __m256 vb = _mm256_set1_ps(xb);
    __m256 sa[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 sb[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < np; i += 32) {
        for (int j = 0; j < 4; j++) {
            const int k = i + j * 8;
            const __m256 bk = _mm256_loadu_ps(b + k);
            const __m256 ck = _mm256_loadu_ps(c + k);
            const __m256 p = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + k), vda, _mm256_mul_ps(bk, va));
            const __m256 q = _mm256_fmadd_ps(_mm256_loadu_ps(t0 + k), vda, _mm256_mul_ps(bk, vb));
            sa[j] = _mm256_fmadd_ps(p, ck, sa[j]);
            sb[j] = _mm256_fmadd_ps(q, ck, sb[j]);
            _mm256_storeu_ps(s1 + k, p);
            _mm256_storeu_ps(t1 + k, q);
        }
    }
    *ya = tail(s0, s1, da, xa, b, c, np, d_state, reduce(sa));
    *yb = tail(t0, t1, da, xb, b, c, np, d_state, reduce(sb));
}

static void rows_avx2(const float * src, float * dst, const float * x, float dts, float da,
                      const float * b, const float * c, float * y, int d_state, int head_dim)
{
    for (int r = 0; r < head_dim; r++) {
        const size_t o = (size_t) r * d_state;
        row_avx2(src + o, dst + o, x[r] * dts, da, b, c, y + r, d_state);
    }
}

static void rows_pair(const float * src, float * dst, const float * x, float dts, float da,
                      const float * b, const float * c, float * y, int d_state, int head_dim)
{
    int r = 0;
    for (; r + 1 < head_dim; r += 2) {
        const size_t o = (size_t) r * d_state;
        row2_avx2(src + o, src + o + d_state, dst + o, dst + o + d_state, x[r] * dts, x[r + 1] * dts, da,
                  b, c, y + r, y + r + 1, d_state);
    }
    for (; r < head_dim; r++) {
        const size_t o = (size_t) r * d_state;
        row_avx2(src + o, dst + o, x[r] * dts, da, b, c, y + r, d_state);
    }
}

#else

static void rows_avx2(const float * src, float * dst, const float * x, float dts, float da,
                      const float * b, const float * c, float * y, int d_state, int head_dim)
{
    rows_scalar(src, dst, x, dts, da, b, c, y, d_state, head_dim);
}

static void rows_pair(const float * src, float * dst, const float * x, float dts, float da,
                      const float * b, const float * c, float * y, int d_state, int head_dim)
{
    rows_scalar(src, dst, x, dts, da, b, c, y, d_state, head_dim);
}

#endif

static rows_fn pick(int kind)
{
    if (kind == SSM_SCALAR) {
        return rows_scalar;
    }
    if (kind == SSM_AVX2) {
        return rows_avx2;
    }
    return rows_pair;
}

static void run_range(int kind, const job & w, int h0, int h1)
{
    const rows_fn fn = pick(kind);
    const size_t head = (size_t) w.d_state * w.head_dim;
    const size_t seq = head * w.n_head;
    const int per_group = w.n_head / w.n_group;
    for (int q = 0; q < w.n_seq; q++) {
        const float * src = w.state + (size_t) w.ids[q] * seq;
        float * dst = kind == SSM_FUSED ? w.state + (size_t) w.ids[q] * seq : w.out + (size_t) q * seq;
        const float * x = w.x + (size_t) q * w.n_head * w.head_dim;
        const float * dt = w.dt + (size_t) q * w.n_head;
        const float * b = w.b + (size_t) q * w.n_group * w.d_state;
        const float * c = w.c + (size_t) q * w.n_group * w.d_state;
        float * y = w.y + (size_t) q * w.n_head * w.head_dim;
        for (int h = h0; h < h1; h++) {
            const float dts = softplus(dt[h]);
            const float da = expf(dts * w.a[h]);
            const int g = h / per_group;
            fn(src + h * head, dst + h * head, x + (size_t) h * w.head_dim, dts, da,
               b + (size_t) g * w.d_state, c + (size_t) g * w.d_state, y + (size_t) h * w.head_dim,
               w.d_state, w.head_dim);
        }
    }
}

static void split(int n_head, int & h0, int & h1)
{
    const int nth = omp_get_num_threads();
    const int ith = omp_get_thread_num();
    const int dh = (n_head + nth - 1) / nth;
    h0 = std::min(dh * ith, n_head);
    h1 = std::min(h0 + dh, n_head);
}

static void apply_ftz()
{
    const unsigned int bits = 0x8040;
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(ssm_ftz ? (csr | bits) : (csr & ~bits));
}

extern "C" void ssm_step(int kind, float * state, float * out, const float * x, const float * dt, const float * a,
                         const float * b, const float * c, float * y, const int * ids,
                         int d_state, int head_dim, int n_head, int n_group, int n_seq, int threads)
{
    const job w = {state, out, x, dt, a, b, c, y, ids, d_state, head_dim, n_head, n_group, n_seq};
    #pragma omp parallel num_threads(threads)
    {
        apply_ftz();
        int h0 = 0;
        int h1 = 0;
        split(n_head, h0, h1);
        run_range(kind, w, h0, h1);
    }
}

extern "C" void ssm_layers(int kind, int n_layer, float ** states, float * out, const float * x, const float * dt,
                           const float * a, const float * b, const float * c, float * y, const int * ids,
                           int d_state, int head_dim, int n_head, int n_group, int n_seq, int threads)
{
    #pragma omp parallel num_threads(threads)
    {
        apply_ftz();
        int h0 = 0;
        int h1 = 0;
        split(n_head, h0, h1);
        for (int l = 0; l < n_layer; l++) {
            const job w = {states[l], out, x, dt, a, b, c, y, ids, d_state, head_dim, n_head, n_group, n_seq};
            run_range(kind, w, h0, h1);
            #pragma omp barrier
        }
    }
}

extern "C" void ssm_set_ftz(int on)
{
    ssm_ftz = on;
}

extern "C" int ssm_has_avx2(void)
{
#if defined(__AVX2__) && defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}
