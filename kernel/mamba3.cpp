// Mamba-3 decode step (SISO at rank 1, MIMO at rank > 1) on CPU, following mamba3_siso_step_ref and
// mamba3_MIMO_step_ref (bench/ref_mamba3.py): trapezoidal update, rotary (complex) state through rotated q and k,
// skip term D, no Z gate. Every state is updated in place. The angle state is a running sum over the whole sequence,
// so it is kept in float64: in fp32 its rounding error grows with every step and broke the tolerance after ~650 steps.
#include "ssm.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

extern int ssm_ftz;

namespace {

const double PI = 3.14159265358979323846;
const double TWO_PI = 6.28318530717958647692;

struct m3_job {
    float * ssm;
    double * ang;
    float * kst;
    float * vst;
    float * y;
    const float * q;
    const float * k;
    const float * qb;
    const float * kb;
    const float * x;
    const float * adt;
    const float * dt;
    const float * trap;
    const float * angles;
    const float * d;
    const float * mv;
    const float * mo;
    int n_head, head_dim, d_state, n_angle, n_group, rank;
};

// one row p of the state: s = alpha*s + sum_r bv[r]*kprev[r] + sum_r gv[r]*kcur[r]; acc[r] = s . qrot[r]
void row_scalar(float * s, const float * kprev, const float * kcur, const float * qrot, float alpha,
                const float * bv, const float * gv, float * acc, int n, int rank)
{
    // 8 partial sums per rank, like the 8 AVX2 lanes: one long serial sum rounds too much at large dt (mimo-E05-dt3)
    float part[8][8] = {};
    for (int i = 0; i < n; i++) {
        float v = alpha * s[i];  // fmaf, as in the Mamba-2 row_scalar: one rounding per multiply-add
        for (int r = 0; r < rank; r++) {
            v = fmaf(bv[r], kprev[(size_t) r * n + i], v);
        }
        for (int r = 0; r < rank; r++) {
            v = fmaf(gv[r], kcur[(size_t) r * n + i], v);
        }
        s[i] = v;
        for (int r = 0; r < rank; r++) {
            part[r][i & 7] = fmaf(v, qrot[(size_t) r * n + i], part[r][i & 7]);
        }
    }
    for (int r = 0; r < rank; r++) {
        acc[r] = ((part[r][0] + part[r][4]) + (part[r][1] + part[r][5])) + ((part[r][2] + part[r][6]) + (part[r][3] + part[r][7]));
    }
}

#if defined(__AVX2__) && defined(__FMA__)

inline float hsum(__m256 v)
{
    const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 half = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(_mm_hadd_ps(half, half));
}

// U independent accumulators per rank so that SISO also has 4 dot-product chains, like the Mamba-2 kernel
template <int R>
void row_avx2(float * s, const float * kprev, const float * kcur, const float * qrot, float alpha,
              const float * bv, const float * gv, float * acc, int n)
{
    constexpr int U = R >= 4 ? 1 : 4 / R;
    const int np = n & ~(8 * U - 1);
    const __m256 va = _mm256_set1_ps(alpha);
    __m256 vb[R], vg[R], sum[R][U];
    for (int r = 0; r < R; r++) {
        vb[r] = _mm256_set1_ps(bv[r]);
        vg[r] = _mm256_set1_ps(gv[r]);
        for (int u = 0; u < U; u++) {
            sum[r][u] = _mm256_setzero_ps();
        }
    }
    for (int i = 0; i < np; i += 8 * U) {
        for (int u = 0; u < U; u++) {
            const int j = i + 8 * u;
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(s + j), va);
            for (int r = 0; r < R; r++) {
                v = _mm256_fmadd_ps(vb[r], _mm256_loadu_ps(kprev + (size_t) r * n + j), v);
            }
            for (int r = 0; r < R; r++) {
                v = _mm256_fmadd_ps(vg[r], _mm256_loadu_ps(kcur + (size_t) r * n + j), v);
            }
            _mm256_storeu_ps(s + j, v);
            for (int r = 0; r < R; r++) {
                sum[r][u] = _mm256_fmadd_ps(v, _mm256_loadu_ps(qrot + (size_t) r * n + j), sum[r][u]);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        for (int u = 1; u < U; u++) {
            sum[r][0] = _mm256_add_ps(sum[r][0], sum[r][u]);
        }
        acc[r] = hsum(sum[r][0]);
    }
    for (int i = np; i < n; i++) {
        float v = alpha * s[i];
        for (int r = 0; r < R; r++) {
            v = fmaf(bv[r], kprev[(size_t) r * n + i], v);
        }
        for (int r = 0; r < R; r++) {
            v = fmaf(gv[r], kcur[(size_t) r * n + i], v);
        }
        s[i] = v;
        for (int r = 0; r < R; r++) {
            acc[r] = fmaf(v, qrot[(size_t) r * n + i], acc[r]);
        }
    }
}

bool row_fast(float * s, const float * kprev, const float * kcur, const float * qrot, float alpha,
              const float * bv, const float * gv, float * acc, int n, int rank)
{
    switch (rank) {
        case 1: row_avx2<1>(s, kprev, kcur, qrot, alpha, bv, gv, acc, n); return true;
        case 2: row_avx2<2>(s, kprev, kcur, qrot, alpha, bv, gv, acc, n); return true;
        case 4: row_avx2<4>(s, kprev, kcur, qrot, alpha, bv, gv, acc, n); return true;
        default: return false;
    }
}

#else

bool row_fast(float *, const float *, const float *, const float *, float, const float *, const float *, float *, int, int)
{
    return false;
}

#endif

// q or k for one head: add the bias, then rotate the first n_angle pairs by the head's cumulative angles
void rotate(float * out, const float * in, const float * bias, const float * c, const float * sn, int n, int n_angle)
{
    for (int i = 0; i < n; i++) {
        out[i] = in[i] + bias[i];
    }
    for (int j = 0; j < n_angle; j++) {
        const float a = out[2 * j];
        const float b = out[2 * j + 1];
        out[2 * j] = a * c[j] - b * sn[j];
        out[2 * j + 1] = a * sn[j] + b * c[j];
    }
}

void head(int kind, const m3_job & w, int h, std::vector<float> & buf)
{
    const int P = w.head_dim, N = w.d_state, A = w.n_angle, R = w.rank;
    const int g = h / (w.n_head / w.n_group);
    float * S = w.ssm + (size_t) h * P * N;
    double * ang = w.ang + (size_t) h * A;
    float * kst = w.kst + (size_t) h * R * N;
    float * vst = w.vst + (size_t) h * R * P;
    float * qrot = buf.data();
    float * krot = qrot + (size_t) R * N;
    float * vcur = krot + (size_t) R * N;
    float * cs = vcur + (size_t) R * P;
    float * sn = cs + A;
    float * out = sn + A;
    const float dt = w.dt[h];

    for (int j = 0; j < A; j++) {
        const double raw = w.angles[(size_t) h * A + j];
        if (R == 1) {  // the SISO reference scales by pi first and wraps the angle into [0, 2 pi)
            double a = ang[j] + tanh(raw) * PI * dt;
            a = a - TWO_PI * floor(a / TWO_PI);
            ang[j] = a;
        } else {  // the MIMO reference does not wrap
            ang[j] = ang[j] + tanh(raw) * dt * PI;
        }
        cs[j] = (float) cos(ang[j]);
        sn[j] = (float) sin(ang[j]);
    }
    for (int r = 0; r < R; r++) {
        const size_t src = ((size_t) g * R + r) * N;
        const size_t bias = ((size_t) h * R + r) * N;
        rotate(qrot + (size_t) r * N, w.q + src, w.qb + bias, cs, sn, N, A);
        rotate(krot + (size_t) r * N, w.k + src, w.kb + bias, cs, sn, N, A);
        for (int p = 0; p < P; p++) {
            const float x = w.x[(size_t) h * P + p];
            vcur[(size_t) r * P + p] = R == 1 ? x : x * w.mv[((size_t) h * R + r) * P + p];
        }
    }

    const float trap = 1.0f / (1.0f + expf(-w.trap[h]));
    const float alpha = expf(w.adt[h]);
    const float beta = (1.0f - trap) * dt * alpha;
    const float gamma = trap * dt;
    float bv[8], gv[8], acc[8];
    for (int p = 0; p < P; p++) {
        for (int r = 0; r < R; r++) {
            bv[r] = beta * vst[(size_t) r * P + p];
            gv[r] = gamma * vcur[(size_t) r * P + p];
        }
        float * s = S + (size_t) p * N;
        if (kind == M3_SCALAR || !row_fast(s, kst, krot, qrot, alpha, bv, gv, acc, N, R)) {
            row_scalar(s, kst, krot, qrot, alpha, bv, gv, acc, N, R);
        }
        for (int r = 0; r < R; r++) {
            out[(size_t) r * P + p] = acc[r] + w.d[h] * vcur[(size_t) r * P + p];
        }
    }
    for (int p = 0; p < P; p++) {
        float v = out[p];
        if (R > 1) {
            v = 0.0f;
            for (int r = 0; r < R; r++) {
                v = v + out[(size_t) r * P + p] * w.mo[((size_t) h * R + r) * P + p];
            }
        }
        w.y[(size_t) h * P + p] = v;
    }
    std::copy(krot, krot + (size_t) R * N, kst);
    std::copy(vcur, vcur + (size_t) R * P, vst);
}

void split(int n_head, int & h0, int & h1)
{
    const int nth = omp_get_num_threads();
    const int ith = omp_get_thread_num();
    const int dh = (n_head + nth - 1) / nth;
    h0 = std::min(dh * ith, n_head);
    h1 = std::min(h0 + dh, n_head);
}

void apply_ftz()
{
    const unsigned int bits = 0x8040;
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(ssm_ftz ? (csr | bits) : (csr & ~bits));
}

}  // namespace

extern "C" int m3_valid(int n_head, int d_state, int n_angle, int n_group, int rank)
{
    return rank >= 1 && rank <= 8 && n_group >= 1 && n_head % n_group == 0 && 2 * n_angle <= d_state;
}

extern "C" int m3_layers(int kind, int n_layer, float ** ssm, double ** ang, float ** kst, float ** vst, float * y,
                         const float * q, const float * k, const float * qb, const float * kb, const float * x,
                         const float * adt, const float * dt, const float * trap, const float * angles,
                         const float * d, const float * mv, const float * mo, int n_head, int head_dim, int d_state,
                         int n_angle, int n_group, int rank, int threads)
{
    if (!m3_valid(n_head, d_state, n_angle, n_group, rank)) {
        return 1;
    }
    #pragma omp parallel num_threads(threads)
    {
        apply_ftz();
        std::vector<float> buf((size_t) 2 * rank * d_state + 2 * rank * head_dim + 2 * n_angle);
        int h0 = 0;
        int h1 = 0;
        split(n_head, h0, h1);
        for (int l = 0; l < n_layer; l++) {
            const m3_job w = {ssm[l], ang[l], kst[l], vst[l], y, q, k, qb, kb, x, adt, dt, trap, angles, d, mv, mo,
                              n_head, head_dim, d_state, n_angle, n_group, rank};
            for (int h = h0; h < h1; h++) {
                head(kind, w, h, buf);
            }
            #pragma omp barrier
        }
    }
    return 0;
}

// One layer, heads [h0, h1), no threading of its own: for callers that split the heads themselves (the ggml operator).
extern "C" void m3_range(int kind, float * ssm, double * ang, float * kst, float * vst, float * y, const float * q,
                         const float * k, const float * qb, const float * kb, const float * x, const float * adt,
                         const float * dt, const float * trap, const float * angles, const float * d, const float * mv,
                         const float * mo, int n_head, int head_dim, int d_state, int n_angle, int n_group, int rank,
                         int h0, int h1)
{
    std::vector<float> buf((size_t) 2 * rank * d_state + 2 * rank * head_dim + 2 * n_angle);
    const m3_job w = {ssm, ang, kst, vst, y, q, k, qb, kb, x, adt, dt, trap, angles, d, mv, mo,
                      n_head, head_dim, d_state, n_angle, n_group, rank};
    for (int h = h0; h < h1; h++) {
        head(kind, w, h, buf);
    }
}
