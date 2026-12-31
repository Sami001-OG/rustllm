// Matched llama.cpp CPU greedy runner for rustllm memory trials.
//
// Fixed workload: CPU only, mmap, no extra bufts (no weight repacking), F16 K/V,
// no warmup, greedy sampling. Prompt token IDs are supplied by the caller so
// both engines consume exactly the same tokenizer output.
//
// Usage:
//   llama-run --model MODEL --tokens CSV [--n-gen N] [--threads N] [--ctx N]
//             [--eog-ids CSV]
//
// Output is one JSON object on stdout. Progress and errors go to stderr.

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LLAMA_RUN_COMMIT
#define LLAMA_RUN_COMMIT "unknown"
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kDefaultNGene = 16;
constexpr int kDefaultThreads = 4;
constexpr uint32_t kDefaultCtx = 2048;
constexpr uint32_t kMaxBatch = 2048;
constexpr uint32_t kMaxUbatch = 512;

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Args {
    std::string model;
    std::vector<llama_token> tokens;
    std::vector<llama_token> eog_ids;
    bool has_eog_ids = false;
    int n_gen = kDefaultNGene;
    int threads = kDefaultThreads;
    uint32_t ctx = kDefaultCtx;
    bool help = false;
    bool version = false;
};

static void progress(const char * fmt, ...) {
    std::fprintf(stderr, "[llama-run] ");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

static void print_usage(FILE * out) {
    std::fprintf(out,
        "Usage: llama-run --model PATH --tokens CSV [options]\n"
        "\n"
        "Matched llama.cpp CPU greedy runner for rustllm comparisons.\n"
        "\n"
        "Required:\n"
        "  --model PATH       GGUF model path\n"
        "  --tokens CSV       Prompt token IDs (from `rustllm tokenize --ids-only`), comma-separated\n"
        "\n"
        "Optional:\n"
        "  --n-gen N          Generate up to N tokens (default: %d)\n"
        "  --threads N        Threads for decode and batch (default: %d)\n"
        "  --ctx N            Context size and KV capacity (default: %u)\n"
        "  --eog-ids CSV      Override EOG token IDs (default: llama_vocab_is_eog)\n"
        "  --help             Show this help\n"
        "  --version          Show version and pinned llama.cpp metadata\n"
        "\n"
        "Fixed: CPU only (n_gpu_layers=0), mmap, no extra bufts, F16 K/V,\n"
        "no warmup, greedy. Sampled EOG tokens are not counted or emitted,\n"
        "matching `rustllm run`.\n"
        "Output: one JSON object on stdout; progress and errors on stderr.\n",
        kDefaultNGene, kDefaultThreads, kDefaultCtx);
}

static int64_t parse_int64(const std::string & text, const char * what) {
    if (text.empty()) {
        throw UsageError(std::string(what) + " is empty");
    }
    errno = 0;
    char * end = nullptr;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || end == nullptr || *end != '\0') {
        throw UsageError(std::string("invalid ") + what + ": " + text);
    }
    if (value < std::numeric_limits<int64_t>::min() || value > std::numeric_limits<int64_t>::max()) {
        throw UsageError(std::string(what) + " is out of range: " + text);
    }
    return static_cast<int64_t>(value);
}

static std::vector<llama_token> parse_id_csv(const std::string & text, const char * what) {
    if (text.empty()) {
        throw UsageError(std::string(what) + " is empty");
    }
    std::vector<llama_token> ids;
    size_t start = 0;
    while (true) {
        const size_t comma = text.find(',', start);
        const size_t end = comma == std::string::npos ? text.size() : comma;
        size_t lo = start;
        size_t hi = end;
        while (lo < hi && std::isspace(static_cast<unsigned char>(text[lo]))) {
            ++lo;
        }
        while (hi > lo && std::isspace(static_cast<unsigned char>(text[hi - 1]))) {
            --hi;
        }
        if (lo == hi) {
            throw UsageError(std::string(what) + " contains an empty token ID");
        }
        const std::string part = text.substr(lo, hi - lo);
        const int64_t value = parse_int64(part, what);
        if (value < 0 || value > INT32_MAX) {
            throw UsageError(std::string(what) + " token ID out of range: " + part);
        }
        ids.push_back(static_cast<llama_token>(value));
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return ids;
}

static Args parse_args(int argc, char ** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char * name) -> std::string {
            if (i + 1 >= argc) {
                throw UsageError(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            args.help = true;
        } else if (arg == "--version") {
            args.version = true;
        } else if (arg == "--model") {
            args.model = need_value("--model");
        } else if (arg == "--tokens") {
            args.tokens = parse_id_csv(need_value("--tokens"), "--tokens");
        } else if (arg == "--n-gen") {
            const int64_t value = parse_int64(need_value("--n-gen"), "--n-gen");
            if (value < 1 || value > 1000000) {
                throw UsageError("--n-gen must be between 1 and 1000000");
            }
            args.n_gen = static_cast<int>(value);
        } else if (arg == "--threads") {
            const int64_t value = parse_int64(need_value("--threads"), "--threads");
            if (value < 1 || value > 1024) {
                throw UsageError("--threads must be between 1 and 1024");
            }
            args.threads = static_cast<int>(value);
        } else if (arg == "--ctx") {
            const int64_t value = parse_int64(need_value("--ctx"), "--ctx");
            if (value < 1 || value > 1048576) {
                throw UsageError("--ctx must be between 1 and 1048576");
            }
            args.ctx = static_cast<uint32_t>(value);
        } else if (arg == "--eog-ids") {
            args.eog_ids = parse_id_csv(need_value("--eog-ids"), "--eog-ids");
            args.has_eog_ids = true;
        } else {
            throw UsageError("unknown argument: " + arg);
        }
    }

    if (args.help || args.version) {
        return args;
    }
    if (args.model.empty()) {
        throw UsageError("--model is required");
    }
    if (args.tokens.empty()) {
        throw UsageError("--tokens is required");
    }
    if (args.tokens.size() > args.ctx) {
        throw UsageError("prompt length " + std::to_string(args.tokens.size()) +
                         " exceeds context size " + std::to_string(args.ctx));
    }
    if (static_cast<uint64_t>(args.tokens.size()) +
            static_cast<uint64_t>(args.n_gen) > args.ctx) {
        throw UsageError("prompt length + --n-gen exceeds context size");
    }
    return args;
}

static std::string json_escape(const std::string & in) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : in) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned int>(c) << std::dec;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    out << '"';
    return out.str();
}

static std::string hex_encode(const std::vector<unsigned char> & bytes) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (unsigned char b : bytes) {
        out.push_back(digits[(b >> 4) & 0x0f]);
        out.push_back(digits[b & 0x0f]);
    }
    return out;
}

static std::string join_ids(const std::vector<llama_token> & ids) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << ids[i];
    }
    out << ']';
    return out.str();
}

static double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static double safe_rate(double tokens, double ms) {
    return ms > 0.0 ? tokens / (ms / 1000.0) : 0.0;
}

static double safe_ms_per_token(double ms, double tokens) {
    return tokens > 0.0 ? ms / tokens : 0.0;
}

static uint64_t file_size_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return 0;
    }
    const std::streampos end = in.tellg();
    return end > 0 ? static_cast<uint64_t>(end) : 0;
}

static bool set_batch(llama_batch_ext * batch,
                      const llama_token * tokens,
                      size_t n_tokens,
                      llama_pos pos0) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            return false;
        }
        const llama_pos pos = pos0 + static_cast<llama_pos>(i);
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
    }
    return n_tokens > 0 &&
           llama_batch_ext_set_output_logits(batch, static_cast<int32_t>(n_tokens - 1), true);
}

static bool is_eog_token(const llama_vocab * vocab,
                         llama_token token,
                         const Args & args) {
    if (args.has_eog_ids) {
        return std::find(args.eog_ids.begin(), args.eog_ids.end(), token) != args.eog_ids.end();
    }
    return llama_vocab_is_eog(vocab, token);
}

static void append_token_bytes(const llama_vocab * vocab,
                               llama_token token,
                               std::vector<unsigned char> & out) {
    if (llama_vocab_is_control(vocab, token)) {
        return;
    }
    char stack_buf[256];
    int n = llama_token_to_piece(vocab, token, stack_buf, sizeof(stack_buf), 0, false);
    if (n < 0) {
        const int needed = -n;
        if (needed <= 0 || needed > 1024 * 1024) {
            throw std::runtime_error("invalid token piece length for token " + std::to_string(token));
        }
        std::vector<char> buf(static_cast<size_t>(needed));
        n = llama_token_to_piece(vocab, token, buf.data(), needed, 0, false);
        if (n < 0) {
            throw std::runtime_error("failed to decode token piece for token " + std::to_string(token));
        }
        out.insert(out.end(),
                   reinterpret_cast<unsigned char *>(buf.data()),
                   reinterpret_cast<unsigned char *>(buf.data()) + n);
        return;
    }
    if (n > 0) {
        out.insert(out.end(),
                   reinterpret_cast<unsigned char *>(stack_buf),
                   reinterpret_cast<unsigned char *>(stack_buf) + n);
    }
}

struct BackendGuard {
    BackendGuard() { llama_backend_init(); }
    ~BackendGuard() { llama_backend_free(); }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

struct ModelDeleter {
    void operator()(llama_model * p) const { llama_model_free(p); }
};
struct ContextDeleter {
    void operator()(llama_context * p) const { llama_free(p); }
};
struct BatchDeleter {
    void operator()(llama_batch_ext * p) const { llama_batch_ext_free(p); }
};
struct SamplerDeleter {
    void operator()(llama_sampler * p) const { llama_sampler_free(p); }
};

static int run(const Args & args) {
    const auto t_run_start = Clock::now();

    BackendGuard backend;

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_device == nullptr) {
        progress("error: CPU backend device is not available");
        return 1;
    }
    ggml_backend_dev_t devices[2] = { cpu_device, nullptr };
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;

    progress("loading model %s (cpu, mmap, no extra bufts, no warmup)", args.model.c_str());
    const auto t_load0 = Clock::now();
    std::unique_ptr<llama_model, ModelDeleter> model(
        llama_model_load_from_file(args.model.c_str(), mp));
    const auto t_load1 = Clock::now();
    if (!model) {
        progress("error: failed to load model: %s", args.model.c_str());
        return 1;
    }
    const double load_ms = elapsed_ms(t_load0, t_load1);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    char desc_buf[256];
    desc_buf[0] = '\0';
    llama_model_desc(model.get(), desc_buf, sizeof(desc_buf));
    const std::string model_desc(desc_buf);

    for (const llama_token id : args.tokens) {
        if (id < 0 || id >= n_vocab) {
            progress("error: prompt token ID %d is outside vocabulary [0, %d)", id, n_vocab);
            return 1;
        }
    }
    if (args.has_eog_ids) {
        for (const llama_token id : args.eog_ids) {
            if (id < 0 || id >= n_vocab) {
                progress("error: EOG token ID %d is outside vocabulary [0, %d)", id, n_vocab);
                return 1;
            }
        }
    }
    progress("loaded in %.1f ms: %s (vocab=%d, tensors=%.1f MiB, file=%.1f MiB)",
             load_ms, model_desc.c_str(), n_vocab,
             static_cast<double>(llama_model_size(model.get())) / (1024.0 * 1024.0),
             static_cast<double>(file_size_bytes(args.model)) / (1024.0 * 1024.0));

    const uint32_t n_batch = std::min<uint32_t>(args.ctx, kMaxBatch);
    const uint32_t n_ubatch = std::min<uint32_t>(n_batch, kMaxUbatch);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = args.ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_ubatch;
    cp.n_threads = args.threads;
    cp.n_threads_batch = args.threads;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = false;
    cp.no_perf = true;

    progress("creating context: ctx=%u batch=%u ubatch=%u threads=%d kv=f16",
             args.ctx, n_batch, n_ubatch, args.threads);
    const auto t_ctx0 = Clock::now();
    std::unique_ptr<llama_context, ContextDeleter> ctx(llama_init_from_model(model.get(), cp));
    const auto t_ctx1 = Clock::now();
    if (!ctx) {
        progress("error: failed to create llama context");
        return 1;
    }
    const double context_init_ms = elapsed_ms(t_ctx0, t_ctx1);
    const uint32_t actual_ctx = llama_n_ctx(ctx.get());
    const uint32_t actual_batch = llama_n_batch(ctx.get());
    const uint32_t actual_ubatch = llama_n_ubatch(ctx.get());
    const int32_t actual_threads = llama_n_threads(ctx.get());
    const int32_t actual_threads_batch = llama_n_threads_batch(ctx.get());
    progress("context ready in %.1f ms (actual ctx=%u batch=%u ubatch=%u threads=%d/%d)",
             context_init_ms, actual_ctx, actual_batch, actual_ubatch,
             actual_threads, actual_threads_batch);

    std::unique_ptr<llama_batch_ext, BatchDeleter> batch(llama_batch_ext_init(ctx.get()));
    if (!batch) {
        progress("error: failed to allocate llama batch");
        return 1;
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * raw_sampler = llama_sampler_chain_init(sparams);
    if (raw_sampler == nullptr) {
        progress("error: failed to create sampler chain");
        return 1;
    }
    llama_sampler_chain_add(raw_sampler, llama_sampler_init_greedy());
    std::unique_ptr<llama_sampler, SamplerDeleter> sampler(raw_sampler);

    // Prefill the real prompt token IDs as one logical batch. Only the last
    // prompt position needs logits; llama.cpp handles ubatch splitting.
    progress("prefill start: %zu prompt tokens", args.tokens.size());
    const auto t_gen0 = Clock::now();
    if (!set_batch(batch.get(), args.tokens.data(), args.tokens.size(), 0)) {
        progress("error: failed to build prompt batch");
        return 1;
    }
    int32_t rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
        progress("error: llama_process prefill failed: rc=%d", rc);
        return 1;
    }
    const auto t_prefill_done = Clock::now();
    const double prefill_ms = elapsed_ms(t_gen0, t_prefill_done);
    progress("prefill done in %.1f ms (%.2f tok/s)",
             prefill_ms, safe_rate(static_cast<double>(args.tokens.size()), prefill_ms));

    llama_token token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
    if (token == LLAMA_TOKEN_NULL) {
        progress("error: greedy sampling returned LLAMA_TOKEN_NULL after prefill");
        return 1;
    }
    llama_sampler_accept(sampler.get(), token);
    const auto t_first = Clock::now();
    const double first_sample_ms = elapsed_ms(t_prefill_done, t_first);
    const double ttft_ms = elapsed_ms(t_gen0, t_first);
    const double load_inclusive_ttft_ms = elapsed_ms(t_run_start, t_first);
    progress("first token sampled: id=%d post_load_ttft=%.1f ms load_inclusive=%.1f ms",
             token, ttft_ms, load_inclusive_ttft_ms);

    std::vector<llama_token> generated_ids;
    generated_ids.reserve(static_cast<size_t>(args.n_gen));
    std::vector<unsigned char> generated_bytes;
    bool stopped_on_eog = false;
    llama_token eog_token = LLAMA_TOKEN_NULL;
    size_t decode_calls = 0;

    auto t_last = t_first;
    for (int step = 0; step < args.n_gen; ++step) {
        // Matches rustllm run: an EOG sample stops before it is counted,
        // decoded, or emitted.
        if (is_eog_token(vocab, token, args)) {
            stopped_on_eog = true;
            eog_token = token;
            progress("EOG token=%d after %zu generated tokens; stopping", token, generated_ids.size());
            break;
        }

        generated_ids.push_back(token);
        append_token_bytes(vocab, token, generated_bytes);
        progress("generated %zu/%d: token=%d bytes=%zu",
                 generated_ids.size(), args.n_gen, token, generated_bytes.size());

        if (static_cast<int>(generated_ids.size()) >= args.n_gen) {
            break;
        }

        // Decode the accepted token at its absolute KV position. The first
        // generated token sits immediately after the prompt tokens.
        const llama_pos pos = static_cast<llama_pos>(
            args.tokens.size() + generated_ids.size() - 1);
        const llama_token decode_token = token;
        if (!set_batch(batch.get(), &decode_token, 1, pos)) {
            progress("error: failed to build decode batch at pos=%d", pos);
            return 1;
        }
        rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        ++decode_calls;
        if (rc != 0) {
            progress("error: llama_process decode failed at step %zu: rc=%d",
                     generated_ids.size(), rc);
            return 1;
        }
        token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (token == LLAMA_TOKEN_NULL) {
            progress("error: greedy sampling returned LLAMA_TOKEN_NULL after step %zu",
                     generated_ids.size());
            return 1;
        }
        llama_sampler_accept(sampler.get(), token);
        t_last = Clock::now();
    }

    const auto t_run_end = Clock::now();
    const double decode_ms = decode_calls > 0 ? elapsed_ms(t_first, t_last) : 0.0;
    const double total_ms = elapsed_ms(t_run_start, t_run_end);
    const size_t generated_count = generated_ids.size();
    // Rustllm's run stats define generated tokens and measured decode tokens
    // as generated and generated - 1 respectively.
    const size_t decode_tokens_measured = generated_count > 0 ? generated_count - 1 : 0;
    const double prefill_tok_s = safe_rate(static_cast<double>(args.tokens.size()), prefill_ms);
    const double decode_tok_s = safe_rate(static_cast<double>(decode_tokens_measured), decode_ms);
    const double decode_ms_per_tok = safe_ms_per_token(decode_ms, static_cast<double>(decode_tokens_measured));
    const std::string generated_hex = hex_encode(generated_bytes);
    const std::string stop_reason = stopped_on_eog ? "eog" : "max_tokens";

    progress("done: generated=%zu decode_calls=%zu decode_measured=%zu stopped_on_eog=%s total=%.1f ms",
             generated_count, decode_calls, decode_tokens_measured,
             stopped_on_eog ? "true" : "false", total_ms);

    std::ostringstream js;
    js.setf(std::ios::fixed);
    js << std::setprecision(3);
    js << "{"
       << "\"schema\":1,"
       << "\"engine\":\"llama.cpp\","
       << "\"llama_version\":" << json_escape(llama_version()) << ","
       << "\"llama_commit\":" << json_escape(LLAMA_RUN_COMMIT) << ","
       << "\"model\":" << json_escape(args.model) << ","
       << "\"model_desc\":" << json_escape(model_desc) << ","
       << "\"model_file_bytes\":" << file_size_bytes(args.model) << ","
       << "\"model_tensor_bytes\":" << llama_model_size(model.get()) << ","
       << "\"model_params\":" << llama_model_n_params(model.get()) << ","
       << "\"prompt_token_ids\":" << join_ids(args.tokens) << ","
       << "\"prompt_tokens\":" << args.tokens.size() << ","
       << "\"n_gen_requested\":" << args.n_gen << ","
       << "\"generated_token_ids\":" << join_ids(generated_ids) << ","
       << "\"generated_tokens\":" << generated_count << ","
       << "\"generated_bytes_hex\":" << json_escape(generated_hex) << ","
       << "\"generated_bytes_len\":" << generated_bytes.size() << ","
       << "\"stopped_on_eog\":" << (stopped_on_eog ? "true" : "false") << ","
       << "\"eog_token\":";
    if (eog_token == LLAMA_TOKEN_NULL) {
        js << "null";
    } else {
        js << eog_token;
    }
    js << ",\"stop_reason\":" << json_escape(stop_reason)
       << ",\"eog_source\":" << json_escape(args.has_eog_ids ? "explicit" : "llama_vocab_is_eog")
       << ",\"decode_calls\":" << decode_calls
       << ",\"decode_tokens_measured\":" << decode_tokens_measured
       << ",\"ctx_size_requested\":" << args.ctx
       << ",\"ctx_size\":" << actual_ctx
       << ",\"batch_size_requested\":" << n_batch
       << ",\"batch_size\":" << actual_batch
       << ",\"ubatch_size_requested\":" << n_ubatch
       << ",\"ubatch_size\":" << actual_ubatch
       << ",\"threads\":" << actual_threads
       << ",\"threads_batch\":" << actual_threads_batch
       << ",\"kv_cache\":\"f16\""
       << ",\"gpu_layers\":0"
       << ",\"devices\":\"cpu\""
       << ",\"load_mode\":\"mmap\""
       << ",\"lazy_mode\":\"off\""
       << ",\"use_extra_bufts\":false"
       << ",\"warmup\":false"
       << ",\"greedy\":true"
       << ",\"load_ms\":" << load_ms
       << ",\"context_init_ms\":" << context_init_ms
       << ",\"prefill_ms\":" << prefill_ms
       << ",\"first_sample_ms\":" << first_sample_ms
       << ",\"ttft_ms\":" << ttft_ms
       << ",\"post_load_ttft_ms\":" << ttft_ms
       << ",\"load_inclusive_ttft_ms\":" << load_inclusive_ttft_ms
       << ",\"decode_ms\":" << decode_ms
       << ",\"total_ms\":" << total_ms
       << ",\"prefill_tok_s\":" << prefill_tok_s
       << ",\"decode_tok_s\":" << decode_tok_s
       << ",\"decode_ms_per_tok\":" << decode_ms_per_tok
       << "}";
    std::printf("%s\n", js.str().c_str());
    std::fflush(stdout);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const Args args = parse_args(argc, argv);
        if (args.help) {
            print_usage(stdout);
            return 0;
        }
        if (args.version) {
            std::printf("llama-run 1; llama.cpp %s; commit %s\n",
                        llama_version(), LLAMA_RUN_COMMIT);
            return 0;
        }
        return run(args);
    } catch (const UsageError & e) {
        std::fprintf(stderr, "llama-run: %s\n", e.what());
        std::fprintf(stderr, "Try `llama-run --help`.\n");
        return 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "llama-run: error: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "llama-run: error: unknown failure\n");
        return 1;
    }
}
