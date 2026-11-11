#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct capture {
    std::set<int> layers;
    int n_layer = 0;
    long seen = 0;
    bool decoding = false;
    int step = 0;
    std::string dir;
    std::vector<FILE *> files;
    std::vector<bool> started;
    std::vector<std::vector<float>> last_state;
};

static void read_f32(const ggml_tensor * t, std::vector<float> & out, size_t extra = 0)
{
    out.resize((size_t) ggml_nelements(t));
    const char * base = (const char *) t->data + extra;
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    out[k++] = *(const float *) (base + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
                }
            }
        }
    }
}

static void put(FILE * f, const std::vector<float> & v)
{
    fwrite(v.data(), sizeof(float), v.size(), f);
}

static bool observe(ggml_tensor * t, bool ask, void * user)
{
    capture * c = (capture *) user;
    if (t->op != GGML_OP_SSM_SCAN) {
        return false;
    }
    const bool decode = t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1;
    if (ask) {
        c->seen++;
        const int layer = (int) ((c->seen - 1) % c->n_layer);
        return c->decoding && decode && c->layers.count(layer) > 0;
    }
    const int layer = (int) ((c->seen - 1) % c->n_layer);
    if (!c->decoding || !decode || c->layers.count(layer) == 0) {
        return true;
    }
    const ggml_tensor * s = t->src[0];
    const int32_t slot = *(const int32_t *) t->src[6]->data;
    const int64_t n_state = s->ne[0] * s->ne[1] * s->ne[2];
    FILE * f = c->files[layer];
    if (!c->started[layer]) {
        int32_t dims[4] = {(int32_t) s->ne[0], (int32_t) s->ne[1], (int32_t) s->ne[2], (int32_t) t->src[4]->ne[1]};
        fwrite(dims, sizeof(int32_t), 4, f);
        std::vector<float> state((size_t) n_state);
        memcpy(state.data(), (const char *) s->data + (size_t) slot * s->nb[3], (size_t) n_state * sizeof(float));
        put(f, state);
        std::vector<float> a;
        read_f32(t->src[3], a);
        put(f, a);
        c->started[layer] = true;
    }
    std::vector<float> x, dt, b, cc, y, next;
    read_f32(t->src[1], x);
    read_f32(t->src[2], dt);
    read_f32(t->src[4], b);
    read_f32(t->src[5], cc);
    y.assign((const float *) t->data, (const float *) t->data + ggml_nelements(t->src[1]));
    next.assign((const float *) t->data + ggml_nelements(t->src[1]), (const float *) t->data + ggml_nelements(t->src[1]) + n_state);
    put(f, x);
    put(f, dt);
    put(f, b);
    put(f, cc);
    put(f, y);
    c->last_state[layer] = next;
    return true;
}

int main(int argc, char ** argv)
{
    std::string model_path;
    std::string prompt = "The history of the city";
    std::string dir = "results/raw/capture";
    std::string layers = "0,24,47";
    int n_predict = 64;
    int threads = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string val = argv[i + 1];
        if (key == "-m") {
            model_path = val;
        } else if (key == "-p") {
            prompt = val;
        } else if (key == "-n") {
            n_predict = atoi(val.c_str());
        } else if (key == "-t") {
            threads = atoi(val.c_str());
        } else if (key == "--layers") {
            layers = val;
        } else if (key == "--out") {
            dir = val;
        } else {
            fprintf(stderr, "unknown option %s\n", key.c_str());
            return 1;
        }
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", model_path.c_str());
        return 1;
    }
    capture c;
    c.dir = dir;
    c.n_layer = llama_model_n_layer(model);
    for (size_t at = 0; at < layers.size();) {
        const size_t comma = layers.find(',', at);
        c.layers.insert(atoi(layers.substr(at, comma - at).c_str()));
        at = comma == std::string::npos ? layers.size() : comma + 1;
    }
    c.files.assign(c.n_layer, nullptr);
    c.started.assign(c.n_layer, false);
    c.last_state.assign(c.n_layer, {});
    for (int l : c.layers) {
        c.files[l] = fopen((dir + "/layer" + std::to_string(l) + ".bin").c_str(), "wb");
        if (!c.files[l]) {
            fprintf(stderr, "cannot write to %s\n", dir.c_str());
            return 1;
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.cb_eval = observe;
    cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(prompt.size() + 8);
    const int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), tokens.data(), (int) tokens.size(), true, false);
    tokens.resize(n);
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), n)) != 0) {
        fprintf(stderr, "prompt decode failed\n");
        return 1;
    }
    llama_sampler * greedy = llama_sampler_init_greedy();
    std::vector<llama_token> out;
    std::string text;
    c.decoding = true;
    llama_token next = llama_sampler_sample(greedy, ctx, -1);
    for (int i = 0; i < n_predict; i++) {
        out.push_back(next);
        char piece[256];
        const int len = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, true);
        text.append(piece, len > 0 ? len : 0);
        if (llama_decode(ctx, llama_batch_get_one(&next, 1)) != 0) {
            fprintf(stderr, "decode failed at step %d\n", i);
            return 1;
        }
        c.step++;
        next = llama_sampler_sample(greedy, ctx, -1);
    }

    for (int l : c.layers) {
        put(c.files[l], c.last_state[l]);
        fclose(c.files[l]);
    }
    FILE * meta = fopen((dir + "/meta.json").c_str(), "w");
    fprintf(meta, "{\"model\": \"%s\", \"n_layer\": %d, \"layers\": [", model_path.c_str(), c.n_layer);
    bool first = true;
    for (int l : c.layers) {
        fprintf(meta, "%s%d", first ? "" : ", ", l);
        first = false;
    }
    fprintf(meta, "], \"decode_steps\": %d, \"threads\": %d, \"prompt_tokens\": [", n_predict, threads);
    for (int i = 0; i < n; i++) {
        fprintf(meta, "%s%d", i ? ", " : "", tokens[i]);
    }
    fprintf(meta, "], \"generated_tokens\": [");
    for (size_t i = 0; i < out.size(); i++) {
        fprintf(meta, "%s%d", i ? ", " : "", out[i]);
    }
    fprintf(meta, "]}\n");
    fclose(meta);
    FILE * txt = fopen((dir + "/generated.txt").c_str(), "w");
    fprintf(txt, "%s%s\n", prompt.c_str(), text.c_str());
    fclose(txt);
    printf("captured %d decode steps for %zu layers into %s\n", n_predict, c.layers.size(), dir.c_str());

    llama_sampler_free(greedy);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
