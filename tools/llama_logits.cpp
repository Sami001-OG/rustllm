// Reference logits dumper built against the system libllama (llama.cpp).
// Usage: llama_logits MODEL TOKENS_CSV OUT_F32 [THREADS] [KV=f16|q8_0]
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<llama_token> parse_csv(const char * s) {
    std::vector<llama_token> out;
    const char * p = s;
    while (*p) {
        char * end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) {
            if (*p == ',') { ++p; continue; }
            std::fprintf(stderr, "invalid token list near: %s\n", p);
            std::exit(2);
        }
        out.push_back((llama_token) v);
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL TOKENS_CSV OUT_F32 [THREADS] [f16|q8_0]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    std::vector<llama_token> tokens = parse_csv(argv[2]);
    const char * out_path = argv[3];
    int threads = argc > 4 ? std::atoi(argv[4]) : 4;
    const char * kv = argc > 5 ? argv[5] : "f16";
    if (tokens.empty()) {
        std::fprintf(stderr, "empty token list\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (std::getenv("LLAMA_NO_EXTRA_BUFFERS")) mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (tokens.size() + 16);
    cp.n_batch = (uint32_t) (tokens.size() + 16);
    cp.n_ubatch = (uint32_t) (tokens.size() + 16);
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.no_perf = true;
    if (std::strcmp(kv, "q8_0") == 0) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        return 1;
    }

    std::vector<llama_token> toks = tokens;
    llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    int rc = llama_decode(ctx, batch);
    if (rc != 0) {
        std::fprintf(stderr, "llama_decode failed: %d\n", rc);
        return 1;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        std::fprintf(stderr, "no logits returned\n");
        return 1;
    }
    FILE * f = std::fopen(out_path, "wb");
    if (!f) {
        std::fprintf(stderr, "failed to open output\n");
        return 1;
    }
    std::fwrite(logits, sizeof(float), (size_t) n_vocab, f);
    std::fclose(f);
    std::fprintf(stderr, "llama.cpp (%s) wrote %d logits for %zu tokens to %s\n", kv, n_vocab, toks.size(), out_path);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
