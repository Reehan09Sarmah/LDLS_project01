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

void * gscan_new(int d_state, int head_dim, int n_head, int n_group, int n_seq, int n_layer, int copy, int threads);
void gscan_set(void * handle, int layer, const float * state, const float * x, const float * dt, const float * a,
               const float * b, const float * c, const int * ids);
void gscan_run(void * handle);
void gscan_get(void * handle, int layer, float * y, float * state);
void gscan_free(void * handle);

#ifdef __cplusplus
}
#endif
