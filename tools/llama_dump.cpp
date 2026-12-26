// Dump selected intermediate tensors from llama.cpp using the public eval callback.
// Usage: llama_dump MODEL TOKENS_CSV OUT_PREFIX NAME1 [NAME2 ...]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Ctx {
    std::vector<std::string> names;
    std::string prefix;
    int dumped = 0;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    Ctx * c = (Ctx *) user_data;
    bool wanted = false;
    if (t && t->name) {
        for (auto & n : c->names) {
            if (n == t->name) { wanted = true; break; }
        }
    }
    if (ask) return wanted || true; // observe all to keep callback order simple
    if (!wanted) return true;
    const size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
    } else {
        std::fprintf(stderr, "tensor %s has non-F32 type %d\n", t->name, (int) t->type);
        return true;
    }
    std::string path = c->prefix + "_" + t->name + ".bin";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (f) {
        std::fwrite(buf.data(), sizeof(float), n, f);
        std::fclose(f);
        std::fprintf(stderr, "dumped %s (%zu floats) op=%d ne=[%lld,%lld,%lld,%lld]\n", t->name, n, (int)t->op,
            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    }
    c->dumped++;
    return true;
}

static std::vector<llama_token> parse_csv(const char * s) {
    std::vector<llama_token> out;
    const char * p = s;
    while (*p) {
        char * end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) { if (*p == ',') { ++p; continue; } break; }
        out.push_back((llama_token) v);
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL TOKENS_CSV OUT_PREFIX NAME...\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> tokens = parse_csv(argv[2]);
    Ctx c;
    c.prefix = argv[3];
    for (int i = 4; i < argc; i++) c.names.push_back(argv[i]);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (tokens.size() + 16);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = cp.n_ctx;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.no_perf = true;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_batch batch = llama_batch_get_one(tokens.data(), (int32_t) tokens.size());
    int rc = llama_decode(ctx, batch);
    std::fprintf(stderr, "decode rc=%d dumped=%d\n", rc, c.dumped);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
