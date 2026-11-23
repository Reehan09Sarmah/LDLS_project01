// The Mamba-3 decode step as a ggml custom operator (the bonus stretch goal): one GGML_OP_CUSTOM node per layer in a
// ggml graph, run by the CPU backend. Each node gets ggml's thread index and splits the heads itself, as ggml's own
// operators do, and calls the same per-head code as m3_layers (m3_range). States are updated in place in their tensors.
#include "ssm.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <vector>

namespace {

// fixed per-layer parameters; ggml allows 10 sources per node, so they travel as user data
struct m3_params {
    int kind, n_head, head_dim, d_state, n_angle, n_group, rank;
    std::vector<float> qb, kb, d, mv, mo;
};

struct m3g {
    m3_params p;
    ggml_context * wctx = nullptr;
    ggml_context * gctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * sc = nullptr;  // [n_head][3]: adt, dt, trap
    ggml_tensor * angles = nullptr;
    std::vector<ggml_tensor *> ssm, ang, kst, vst, y;
};

// src: 0 ssm, 1 ang (f64), 2 kst, 3 vst, 4 q, 5 k, 6 x, 7 sc, 8 angles; dst: y
void m3_op(ggml_tensor * dst, int ith, int nth, void * userdata)
{
    const m3_params & p = *(const m3_params *) userdata;
    ggml_tensor ** s = dst->src;
    const int dh = (p.n_head + nth - 1) / nth;
    const int h0 = std::min(dh * ith, p.n_head);
    const int h1 = std::min(h0 + dh, p.n_head);
    const float * sc = (const float *) s[7]->data;
    m3_range(p.kind, (float *) s[0]->data, (double *) s[1]->data, (float *) s[2]->data, (float *) s[3]->data,
             (float *) dst->data, (const float *) s[4]->data, (const float *) s[5]->data, p.qb.data(), p.kb.data(),
             (const float *) s[6]->data, sc, sc + p.n_head, sc + 2 * p.n_head, (const float *) s[8]->data, p.d.data(),
             p.mv.data(), p.mo.data(), p.n_head, p.head_dim, p.d_state, p.n_angle, p.n_group, p.rank, h0, h1);
}

}  // namespace

extern "C" void * m3g_new(int kind, int n_head, int head_dim, int d_state, int n_angle, int n_group, int rank, int n_layer,
                          int threads, const float * qb, const float * kb, const float * d, const float * mv, const float * mo)
{
    if (!m3_valid(n_head, d_state, n_angle, n_group, rank)) {
        return nullptr;
    }
    m3g * g = new m3g();
    const size_t rn = (size_t) rank * d_state * n_head, rp = (size_t) rank * head_dim * n_head;
    g->p = {kind, n_head, head_dim, d_state, n_angle, n_group, rank,
            std::vector<float>(qb, qb + rn), std::vector<float>(kb, kb + rn), std::vector<float>(d, d + n_head),
            std::vector<float>(mv, mv + rp), std::vector<float>(mo, mo + rp)};
    const size_t count = 16 + 8 * (size_t) n_layer;

    ggml_init_params wp = {ggml_tensor_overhead() * count, nullptr, true};
    g->wctx = ggml_init(wp);
    g->q = ggml_new_tensor_3d(g->wctx, GGML_TYPE_F32, d_state, rank, n_group);
    g->k = ggml_new_tensor_3d(g->wctx, GGML_TYPE_F32, d_state, rank, n_group);
    g->x = ggml_new_tensor_2d(g->wctx, GGML_TYPE_F32, head_dim, n_head);
    g->sc = ggml_new_tensor_2d(g->wctx, GGML_TYPE_F32, n_head, 3);
    g->angles = ggml_new_tensor_2d(g->wctx, GGML_TYPE_F32, n_angle, n_head);
    for (int l = 0; l < n_layer; l++) {
        g->ssm.push_back(ggml_new_tensor_3d(g->wctx, GGML_TYPE_F32, d_state, head_dim, n_head));
        g->ang.push_back(ggml_new_tensor_2d(g->wctx, GGML_TYPE_F64, n_angle, n_head));
        g->kst.push_back(ggml_new_tensor_3d(g->wctx, GGML_TYPE_F32, d_state, rank, n_head));
        g->vst.push_back(ggml_new_tensor_3d(g->wctx, GGML_TYPE_F32, head_dim, rank, n_head));
    }
    g->backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(g->backend, threads);
    g->buf = ggml_backend_alloc_ctx_tensors(g->wctx, g->backend);

    ggml_init_params gp = {ggml_tensor_overhead() * count + ggml_graph_overhead_custom(count, false), nullptr, true};
    g->gctx = ggml_init(gp);
    g->graph = ggml_new_graph_custom(g->gctx, count, false);
    for (int l = 0; l < n_layer; l++) {
        ggml_tensor * args[9] = {g->ssm[l], g->ang[l], g->kst[l], g->vst[l], g->q, g->k, g->x, g->sc, g->angles};
        ggml_tensor * y = ggml_custom_4d(g->gctx, GGML_TYPE_F32, head_dim, n_head, 1, 1, args, 9, m3_op,
                                         GGML_N_TASKS_MAX, &g->p);
        ggml_set_output(y);
        ggml_build_forward_expand(g->graph, y);
        g->y.push_back(y);
    }
    g->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g->backend));
    ggml_gallocr_alloc_graph(g->galloc, g->graph);
    return g;
}

extern "C" void m3g_set_inputs(void * handle, const float * q, const float * k, const float * x, const float * adt,
                               const float * dt, const float * trap, const float * angles)
{
    m3g * g = (m3g *) handle;
    const size_t h = (size_t) g->p.n_head * sizeof(float);
    ggml_backend_tensor_set(g->q, q, 0, ggml_nbytes(g->q));
    ggml_backend_tensor_set(g->k, k, 0, ggml_nbytes(g->k));
    ggml_backend_tensor_set(g->x, x, 0, ggml_nbytes(g->x));
    ggml_backend_tensor_set(g->sc, adt, 0, h);
    ggml_backend_tensor_set(g->sc, dt, h, h);
    ggml_backend_tensor_set(g->sc, trap, 2 * h, h);
    ggml_backend_tensor_set(g->angles, angles, 0, ggml_nbytes(g->angles));
}

extern "C" void m3g_set_state(void * handle, int layer, const float * ssm, const double * ang, const float * kst,
                              const float * vst)
{
    m3g * g = (m3g *) handle;
    ggml_backend_tensor_set(g->ssm[layer], ssm, 0, ggml_nbytes(g->ssm[layer]));
    ggml_backend_tensor_set(g->ang[layer], ang, 0, ggml_nbytes(g->ang[layer]));
    ggml_backend_tensor_set(g->kst[layer], kst, 0, ggml_nbytes(g->kst[layer]));
    ggml_backend_tensor_set(g->vst[layer], vst, 0, ggml_nbytes(g->vst[layer]));
}

extern "C" void m3g_run(void * handle)
{
    m3g * g = (m3g *) handle;
    ggml_backend_graph_compute(g->backend, g->graph);
}

extern "C" void m3g_get(void * handle, int layer, float * y, float * ssm, double * ang, float * kst, float * vst)
{
    m3g * g = (m3g *) handle;
    if (y) {
        ggml_backend_tensor_get(g->y[layer], y, 0, ggml_nbytes(g->y[layer]));
    }
    if (ssm) {
        ggml_backend_tensor_get(g->ssm[layer], ssm, 0, ggml_nbytes(g->ssm[layer]));
    }
    if (ang) {
        ggml_backend_tensor_get(g->ang[layer], ang, 0, ggml_nbytes(g->ang[layer]));
    }
    if (kst) {
        ggml_backend_tensor_get(g->kst[layer], kst, 0, ggml_nbytes(g->kst[layer]));
    }
    if (vst) {
        ggml_backend_tensor_get(g->vst[layer], vst, 0, ggml_nbytes(g->vst[layer]));
    }
}

extern "C" void m3g_free(void * handle)
{
    m3g * g = (m3g *) handle;
    ggml_gallocr_free(g->galloc);
    ggml_backend_buffer_free(g->buf);
    ggml_backend_free(g->backend);
    ggml_free(g->gctx);
    ggml_free(g->wctx);
    delete g;
}
