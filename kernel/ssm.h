#pragma once

#ifdef __cplusplus
extern "C" {
#endif

enum ssm_kind {
    SSM_SCALAR = 0,
    SSM_AVX2 = 1,
    SSM_PAIR = 2,
    SSM_FUSED = 3,
};

void ssm_step(int kind, float * state, float * out, const float * x, const float * dt, const float * a,
              const float * b, const float * c, float * y, const int * ids,
              int d_state, int head_dim, int n_head, int n_group, int n_seq, int threads);

void ssm_layers(int kind, int n_layer, float ** states, float * out, const float * x, const float * dt,
                const float * a, const float * b, const float * c, float * y, const int * ids,
                int d_state, int head_dim, int n_head, int n_group, int n_seq, int threads);

void ssm_set_ftz(int on);
int ssm_has_avx2(void);

enum m3_kind {
    M3_SCALAR = 0,
    M3_AVX2 = 1,
};

// Mamba-3 decode step for n_layer layers, states updated in place; returns 1 on invalid sizes.
// Layouts: ssm [n_head][head_dim][d_state], ang [n_head][n_angle] (float64), kst [n_head][rank][d_state],
// vst [n_head][rank][head_dim]; q, k [n_group][rank][d_state]; qb, kb [n_head][rank][d_state];
// x, y [n_head][head_dim]; adt, dt, trap, d [n_head]; angles [n_head][n_angle]; mv, mo [n_head][rank][head_dim].
int m3_layers(int kind, int n_layer, float ** ssm, double ** ang, float ** kst, float ** vst, float * y,
              const float * q, const float * k, const float * qb, const float * kb, const float * x,
              const float * adt, const float * dt, const float * trap, const float * angles,
              const float * d, const float * mv, const float * mo, int n_head, int head_dim, int d_state,
              int n_angle, int n_group, int rank, int threads);

int m3_valid(int n_head, int d_state, int n_angle, int n_group, int rank);
void m3_range(int kind, float * ssm, double * ang, float * kst, float * vst, float * y, const float * q,
              const float * k, const float * qb, const float * kb, const float * x, const float * adt,
              const float * dt, const float * trap, const float * angles, const float * d, const float * mv,
              const float * mo, int n_head, int head_dim, int d_state, int n_angle, int n_group, int rank, int h0, int h1);

// The Mamba-3 step as a ggml custom operator (kernel/m3ggml.cpp): one op per layer in a ggml graph on the CPU backend.
void * m3g_new(int kind, int n_head, int head_dim, int d_state, int n_angle, int n_group, int rank, int n_layer,
               int threads, const float * qb, const float * kb, const float * d, const float * mv, const float * mo);
void m3g_set_inputs(void * handle, const float * q, const float * k, const float * x, const float * adt,
                    const float * dt, const float * trap, const float * angles);
void m3g_set_state(void * handle, int layer, const float * ssm, const double * ang, const float * kst, const float * vst);
void m3g_run(void * handle);
void m3g_get(void * handle, int layer, float * y, float * ssm, double * ang, float * kst, float * vst);
void m3g_free(void * handle);

void * gscan_new(int d_state, int head_dim, int n_head, int n_group, int n_seq, int n_layer, int copy, int threads);
void gscan_set(void * handle, int layer, const float * state, const float * x, const float * dt, const float * a,
               const float * b, const float * c, const int * ids);
void gscan_run(void * handle);
void gscan_get(void * handle, int layer, float * y, float * state);
void gscan_free(void * handle);

#ifdef __cplusplus
}
#endif
