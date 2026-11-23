#include "ssm.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv)
{
    std::string kind = "avx2";
    int d_state = 128;
    int head_dim = 64;
    int n_head = 64;
    int n_group = 1;
    int n_layer = 1;
    int threads = 4;
    int steps = 1000;
    int warmup = 100;
    int ftz = 0;
    float scale = 1.0f;
    unsigned int seed = 20261112;
    int rank = 1;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const char * val = argv[i + 1];
        if (key == "--kind") {
            kind = val;
        } else if (key == "--d_state") {
            d_state = atoi(val);
        } else if (key == "--head_dim") {
            head_dim = atoi(val);
        } else if (key == "--n_head") {
            n_head = atoi(val);
        } else if (key == "--n_group") {
            n_group = atoi(val);
        } else if (key == "--n_layer") {
            n_layer = atoi(val);
        } else if (key == "--threads") {
            threads = atoi(val);
        } else if (key == "--steps") {
            steps = atoi(val);
        } else if (key == "--warmup") {
            warmup = atoi(val);
        } else if (key == "--ftz") {
            ftz = atoi(val);
        } else if (key == "--scale") {
            scale = (float) atof(val);
        } else if (key == "--seed") {
            seed = (unsigned int) atol(val);
        } else if (key == "--rank") {
            rank = atoi(val);
        } else {
            fprintf(stderr, "unknown option %s\n", key.c_str());
            return 1;
        }
    }

    const size_t size = (size_t) d_state * head_dim * n_head;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> any(-1.0f, 1.0f);
    std::uniform_real_distribution<float> decay(-1.0f, -0.5f);

    std::vector<float> x((size_t) head_dim * n_head);
    std::vector<float> dt(n_head);
    std::vector<float> a(n_head);
    std::vector<float> b((size_t) d_state * n_group);
    std::vector<float> c((size_t) d_state * n_group);
    std::vector<float> y((size_t) head_dim * n_head);
    std::vector<float> out(size);
    for (float & v : x) {
        v = any(rng) * scale;
    }
    for (float & v : dt) {
        v = any(rng);
    }
    for (float & v : a) {
        v = decay(rng);
    }
    for (float & v : b) {
        v = any(rng);
    }
    for (float & v : c) {
        v = any(rng);
    }
    std::vector<std::vector<float>> states(n_layer, std::vector<float>(size));
    for (auto & s : states) {
        for (float & v : s) {
            v = any(rng) * scale;
        }
    }
    std::vector<float *> ptrs;
    for (auto & s : states) {
        ptrs.push_back(s.data());
    }
    const int ids = 0;

    ssm_set_ftz(ftz);
    double seconds = 0.0;
    auto now = [] { return std::chrono::steady_clock::now(); };

    if (kind == "ggml" || kind == "ggml_copy") {
        void * g = gscan_new(d_state, head_dim, n_head, n_group, 1, n_layer, kind == "ggml_copy", threads);
        for (int l = 0; l < n_layer; l++) {
            gscan_set(g, l, states[l].data(), x.data(), dt.data(), a.data(), b.data(), c.data(), &ids);
        }
        for (int i = 0; i < warmup; i++) {
            gscan_run(g);
        }
        const auto t0 = now();
        for (int i = 0; i < steps; i++) {
            gscan_run(g);
        }
        seconds = std::chrono::duration<double>(now() - t0).count();
        gscan_get(g, n_layer - 1, y.data(), nullptr);
        gscan_free(g);
    } else if (kind == "m3scalar" || kind == "m3avx2" || kind == "m3ggml") {
        // Mamba-3: per layer an ssm state (the same size as Mamba-2's) plus small angle, k and v states
        const int n_angle = d_state / 4;
        auto fill = [&](size_t n, float lo, float hi) {
            std::uniform_real_distribution<float> u(lo, hi);
            std::vector<float> v(n);
            for (float & e : v) {
                e = u(rng);
            }
            return v;
        };
        const size_t rn = (size_t) rank * d_state;
        const auto q = fill(rn * n_group, -1, 1), k = fill(rn * n_group, -1, 1);
        const auto qb = fill(rn * n_head, -0.5f, 0.5f), kb = fill(rn * n_head, -0.5f, 0.5f);
        const auto mv = fill((size_t) rank * head_dim * n_head, -1, 1), mo = fill((size_t) rank * head_dim * n_head, -1, 1);
        const auto m3dt = fill(n_head, 0.001f, 0.1f), trap = fill(n_head, -3, 3), d = fill(n_head, -1, 1);
        const auto angles = fill((size_t) n_head * n_angle, -2, 2);
        std::vector<float> adt(n_head);
        for (int h = 0; h < n_head; h++) {
            adt[h] = a[h] * m3dt[h];
        }
        std::vector<std::vector<double>> ang(n_layer);
        std::vector<std::vector<float>> kst(n_layer), vst(n_layer);
        std::vector<double *> pa;
        std::vector<float *> pk, pv;
        for (int l = 0; l < n_layer; l++) {
            const auto a0 = fill((size_t) n_head * n_angle, 0, 6.2831853f);
            ang[l].assign(a0.begin(), a0.end());
            kst[l] = fill(rn * n_head, -1, 1);
            vst[l] = fill((size_t) rank * head_dim * n_head, -1, 1);
            pa.push_back(ang[l].data());
            pk.push_back(kst[l].data());
            pv.push_back(vst[l].data());
        }
        const int k3 = kind == "m3scalar" ? M3_SCALAR : M3_AVX2;
        void * g = nullptr;  // m3ggml: the same AVX2 step as a ggml custom operator, one graph node per layer
        if (kind == "m3ggml") {
            g = m3g_new(M3_AVX2, n_head, head_dim, d_state, n_angle, n_group, rank, n_layer, threads, qb.data(), kb.data(),
                        d.data(), mv.data(), mo.data());
            if (!g) {
                fprintf(stderr, "invalid Mamba-3 sizes\n");
                return 1;
            }
            for (int l = 0; l < n_layer; l++) {
                m3g_set_state(g, l, ptrs[l], pa[l], pk[l], pv[l]);
            }
            m3g_set_inputs(g, q.data(), k.data(), x.data(), adt.data(), m3dt.data(), trap.data(), angles.data());
        }
        auto step = [&] {
            if (g) {
                m3g_run(g);
                return 0;
            }
            return m3_layers(k3, n_layer, ptrs.data(), pa.data(), pk.data(), pv.data(), y.data(), q.data(), k.data(),
                             qb.data(), kb.data(), x.data(), adt.data(), m3dt.data(), trap.data(), angles.data(),
                             d.data(), mv.data(), mo.data(), n_head, head_dim, d_state, n_angle, n_group, rank, threads);
        };
        if (step() != 0) {
            fprintf(stderr, "invalid Mamba-3 sizes\n");
            return 1;
        }
        for (int i = 1; i < warmup; i++) {
            step();
        }
        const auto t0 = now();
        for (int i = 0; i < steps; i++) {
            step();
        }
        seconds = std::chrono::duration<double>(now() - t0).count();
        if (g) {
            m3g_get(g, n_layer - 1, y.data(), nullptr, nullptr, nullptr, nullptr);
            m3g_free(g);
        }
    } else {
        int k = -1;
        if (kind == "scalar") {
            k = SSM_SCALAR;
        } else if (kind == "avx2") {
            k = SSM_AVX2;
        } else if (kind == "pair") {
            k = SSM_PAIR;
        } else if (kind == "fused") {
            k = SSM_FUSED;
        }
        if (k < 0) {
            fprintf(stderr, "unknown kind %s\n", kind.c_str());
            return 1;
        }
        for (int i = 0; i < warmup; i++) {
            ssm_layers(k, n_layer, ptrs.data(), out.data(), x.data(), dt.data(), a.data(), b.data(), c.data(), y.data(),
                       &ids, d_state, head_dim, n_head, n_group, 1, threads);
        }
        const auto t0 = now();
        for (int i = 0; i < steps; i++) {
            ssm_layers(k, n_layer, ptrs.data(), out.data(), x.data(), dt.data(), a.data(), b.data(), c.data(), y.data(),
                       &ids, d_state, head_dim, n_head, n_group, 1, threads);
        }
        seconds = std::chrono::duration<double>(now() - t0).count();
    }

    double check = 0.0;
    for (float v : y) {
        check += v;
    }
    const double per_step = seconds / steps * 1e6;
    printf("{\"kind\": \"%s\", \"d_state\": %d, \"head_dim\": %d, \"n_head\": %d, \"n_group\": %d, \"n_layer\": %d, "
           "\"threads\": %d, \"steps\": %d, \"warmup\": %d, \"ftz\": %d, \"scale\": %g, \"seconds\": %.9f, "
           "\"us_per_step\": %.6f, \"us_per_layer\": %.6f, \"check\": %.9g, \"rank\": %d}\n",
           kind.c_str(), d_state, head_dim, n_head, n_group, n_layer, threads, steps, warmup, ftz, scale, seconds,
           per_step, per_step / n_layer, check, rank);
    return 0;
}
