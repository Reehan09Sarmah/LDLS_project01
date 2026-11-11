#include "ssm.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <vector>

struct gscan {
    ggml_context * wctx = nullptr;
    ggml_context * gctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * dt = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * c = nullptr;
    ggml_tensor * ids = nullptr;
    std::vector<ggml_tensor *> s;
    std::vector<ggml_tensor *> out;
    int copy = 0;
};

extern "C" void * gscan_new(int d_state, int head_dim, int n_head, int n_group, int n_seq, int n_layer, int copy, int threads)
{
    gscan * g = new gscan();
    g->copy = copy;
    const size_t count = 64 + 8 * (size_t) n_layer;

    ggml_init_params wp = {ggml_tensor_overhead() * count, nullptr, true};
    g->wctx = ggml_init(wp);
    g->x = ggml_new_tensor_4d(g->wctx, GGML_TYPE_F32, head_dim, n_head, 1, n_seq);
    g->dt = ggml_new_tensor_3d(g->wctx, GGML_TYPE_F32, n_head, 1, n_seq);
    g->a = ggml_new_tensor_2d(g->wctx, GGML_TYPE_F32, 1, n_head);
    g->b = ggml_new_tensor_4d(g->wctx, GGML_TYPE_F32, d_state, n_group, 1, n_seq);
    g->c = ggml_new_tensor_4d(g->wctx, GGML_TYPE_F32, d_state, n_group, 1, n_seq);
    g->ids = ggml_new_tensor_1d(g->wctx, GGML_TYPE_I32, n_seq);
    for (int l = 0; l < n_layer; l++) {
        g->s.push_back(ggml_new_tensor_4d(g->wctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seq));
    }
    g->backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(g->backend, threads);
    g->buf = ggml_backend_alloc_ctx_tensors(g->wctx, g->backend);

    ggml_init_params gp = {ggml_tensor_overhead() * count + ggml_graph_overhead_custom(count, false), nullptr, true};
    g->gctx = ggml_init(gp);
    g->graph = ggml_new_graph_custom(g->gctx, count, false);
    const int64_t n = (int64_t) d_state * head_dim * n_head * n_seq;
    for (int l = 0; l < n_layer; l++) {
        ggml_tensor * out = ggml_ssm_scan(g->gctx, g->s[l], g->x, g->dt, g->a, g->b, g->c, g->ids, 1);
        if (n_layer == 1) {
            ggml_set_output(out);
        }
        if (copy) {
            ggml_tensor * st = ggml_view_1d(g->gctx, out, n, ggml_nelements(g->x) * sizeof(float));
            ggml_build_forward_expand(g->graph, ggml_cpy(g->gctx, st, ggml_view_1d(g->gctx, g->s[l], n, 0)));
        } else {
            ggml_build_forward_expand(g->graph, out);
        }
        g->out.push_back(out);
    }
    g->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g->backend));
    ggml_gallocr_alloc_graph(g->galloc, g->graph);
    return g;
}

extern "C" void gscan_set(void * handle, int layer, const float * state, const float * x, const float * dt, const float * a,
                          const float * b, const float * c, const int * ids)
{
    gscan * g = (gscan *) handle;
    if (state) {
        ggml_backend_tensor_set(g->s[layer], state, 0, ggml_nbytes(g->s[layer]));
    }
    if (x) {
        ggml_backend_tensor_set(g->x, x, 0, ggml_nbytes(g->x));
    }
    if (dt) {
        ggml_backend_tensor_set(g->dt, dt, 0, ggml_nbytes(g->dt));
    }
    if (a) {
        ggml_backend_tensor_set(g->a, a, 0, ggml_nbytes(g->a));
    }
    if (b) {
        ggml_backend_tensor_set(g->b, b, 0, ggml_nbytes(g->b));
    }
    if (c) {
        ggml_backend_tensor_set(g->c, c, 0, ggml_nbytes(g->c));
    }
    if (ids) {
        ggml_backend_tensor_set(g->ids, ids, 0, ggml_nbytes(g->ids));
    }
}

extern "C" void gscan_run(void * handle)
{
    gscan * g = (gscan *) handle;
    ggml_backend_graph_compute(g->backend, g->graph);
}

extern "C" void gscan_get(void * handle, int layer, float * y, float * state)
{
    gscan * g = (gscan *) handle;
    const size_t ny = ggml_nbytes(g->x);
    if (y) {
        ggml_backend_tensor_get(g->out[layer], y, 0, ny);
    }
    if (state) {
        if (g->copy) {
            ggml_backend_tensor_get(g->s[layer], state, 0, ggml_nbytes(g->s[layer]));
        } else {
            ggml_backend_tensor_get(g->out[layer], state, ny, ggml_nbytes(g->s[layer]));
        }
    }
}

extern "C" void gscan_free(void * handle)
{
    gscan * g = (gscan *) handle;
    ggml_gallocr_free(g->galloc);
    ggml_backend_buffer_free(g->buf);
    ggml_backend_free(g->backend);
    ggml_free(g->gctx);
    ggml_free(g->wctx);
    delete g;
}
