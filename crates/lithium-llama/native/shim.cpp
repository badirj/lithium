#include "shim.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama-ext.h"
#include "llama.h"

#ifndef NDEBUG
#error "Build with NDEBUG: otherwise llama.cpp aborts the process on errors, and the flags are probably not optimised"
#endif

// Buffer type for expert weights. It owns no memory: tensors are placed where the host says.
struct expert_buft {
    lth_expert_host host;
    // While loading, the type claims not to be host memory, so that llama.cpp never writes to
    // addresses that have no memory yet.
    bool loading = true;
    // Tensors and their names, which are hidden until the model is loaded: llama.cpp looks up by name
    // where the data of a tensor is in the file, and skips tensors that it does not find. So the experts
    // are not read at all.
    std::vector<std::pair<ggml_tensor *, std::string>> hidden;
    ggml_backend_buffer_type type;
};

struct lth_model {
    llama_model * inner = nullptr;
    const llama_vocab * vocab = nullptr;
    std::unique_ptr<expert_buft> experts;
};

struct lth_ctx {
    llama_context * inner = nullptr;
    ggml_threadpool * pool = nullptr;
    int32_t pool_threads = 0;
    uint32_t poll = 0;
    llama_batch_ext * batch = nullptr;
    lth_expert_host host = {};
    ggml_backend_buffer_type_t experts = nullptr;
    bool read_failed = false;
    // See lth_ctx_kv and lth_ctx_scratch.
    std::vector<lth_range> kv;
    std::vector<lth_range> scratch;
    bool kv_complete = false;
    bool kv_rows = false;
    lth_abort_fn abort = nullptr;
    void * abort_user = nullptr;
    std::vector<int32_t> ids;
    std::vector<float> row;
    std::vector<float> scores;
};

struct lth_sampler {
    // No sampler chain: take the most likely token.
    llama_sampler * inner = nullptr;
};

namespace {

void set_error(char * err, size_t cap, const char * text) {
    if (err && cap) {
        std::snprintf(err, cap, "%s", text);
    }
}

// ggml destroys its devices when the process exits. A model that is still loaded then makes Metal
// abort, and a generation on another thread would use freed objects. Applications do both when the
// user closes them, so an exit handler stops running calls and frees what is left before ggml does.
std::atomic<bool> g_exiting{false};
std::atomic<int> g_active{0};
std::mutex g_live_mutex;
std::vector<lth_model *> g_models;
std::vector<lth_ctx *> g_ctxs;

// Every function that touches llama.cpp holds one of these and gives up if `ok` is false.
struct call {
    const bool ok;
    call() : ok((g_active.fetch_add(1), !g_exiting.load())) {}
    ~call() { g_active.fetch_sub(1); }
    call(const call &) = delete;
    call & operator=(const call &) = delete;
};

void release(lth_model * m) {
    llama_model_free(m->inner);
    m->inner = nullptr;
}

void release(lth_ctx * ctx) {
    if (ctx->batch) {
        llama_batch_ext_free(ctx->batch);
    }
    if (ctx->inner) {
        llama_free(ctx->inner);
    }
    if (ctx->pool) {
        ggml_threadpool_free(ctx->pool);
    }
    ctx->batch = nullptr;
    ctx->inner = nullptr;
    ctx->pool = nullptr;
}

void on_exit() {
    g_exiting = true;
    for (int i = 0; g_active.load() > 0; ++i) {
        if (i == 5000) {
            return; // probably exit() inside one of our callbacks
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const std::lock_guard<std::mutex> lock(g_live_mutex);
    for (lth_ctx * c : g_ctxs) {
        release(c);
    }
    for (lth_model * m : g_models) {
        release(m);
    }
    g_ctxs.clear();
    g_models.clear();
}

template <typename T> void add_live(std::vector<T *> & live, T * x) {
    const std::lock_guard<std::mutex> lock(g_live_mutex);
    live.push_back(x);
#ifndef _WIN32
    // Handlers run in reverse order, mixed with the destructors of static objects. ggml creates some
    // of those on first use, so one registration at the start would run too late. Windows has ended
    // all other threads when the handlers of a DLL run, and waiting for them would hang.
    static int registered = 0;
    if (registered < 16 && std::atexit(on_exit) == 0) {
        ++registered;
    }
#endif
}

template <typename T> void remove_live(std::vector<T *> & live, T * x) {
    const std::lock_guard<std::mutex> lock(g_live_mutex);
    live.erase(std::remove(live.begin(), live.end(), x), live.end());
}

bool on_abort(void * user) {
    const auto * ctx = static_cast<const lth_ctx *>(user);
    return g_exiting.load() || (ctx->abort && ctx->abort(ctx->abort_user));
}

lth_log_fn g_log = nullptr;
void * g_log_user = nullptr;

void log_bridge(ggml_log_level level, const char * text, void *) {
    if (g_log) {
        g_log(static_cast<int32_t>(level), text, g_log_user);
    }
}

// Without an attached pool, ggml starts and joins threads for every graph it computes. With streamed
// experts that is once per layer.
void attach_pool(lth_ctx * ctx, int32_t threads) {
    ggml_threadpool_params tp = ggml_threadpool_params_default(threads);
    tp.poll = ctx->poll;
    if (ggml_threadpool * pool = ggml_threadpool_new(&tp)) {
        llama_attach_threadpool(ctx->inner, pool, pool);
        if (ctx->pool) {
            ggml_threadpool_free(ctx->pool);
        }
        ctx->pool = pool;
        ctx->pool_threads = threads;
    }
}

// "ffn_moe_topk-12" -> 12, or -1 if the name has another prefix.
int layer_of(const char * name, const char * prefix) {
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0 || name[n] != '-') {
        return -1;
    }
    return std::atoi(name + n + 1);
}

// Router scores behind a top-k node, averaged over the tokens. They are read before the next node
// runs, so the allocator cannot have reused their memory. False if the graph has another shape.
bool read_scores(lth_ctx * ctx, const ggml_tensor * topk) {
    const ggml_tensor * sorted = topk->view_src;
    const ggml_tensor * s = sorted && sorted->op == GGML_OP_ARGSORT ? sorted->src[0] : nullptr;
    if (!s || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || ggml_nrows(s) != ggml_nrows(topk)) {
        return false;
    }
    const size_t n = static_cast<size_t>(s->ne[0]);
    const size_t rows = static_cast<size_t>(ggml_nrows(s));
    ctx->row.resize(n * rows);
    ctx->scores.assign(n, 0.0f);
    ggml_backend_tensor_get(s, ctx->row.data(), 0, n * rows * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t e = 0; e < n; ++e) {
            ctx->scores[e] += ctx->row[r * n + e] / static_cast<float>(rows);
        }
    }
    return true;
}

// Wait until the experts that this node reads are in memory. True if the node should be computed on its
// own, because other experts are still on their way.
bool wait_for_experts(lth_ctx * ctx, const ggml_tensor * t) {
    bool stop = false;
    for (const ggml_tensor * s : t->src) {
        if (!s) {
            continue;
        }
        const ggml_tensor * w = s->view_src ? s->view_src : s;
        if (w->buffer && ggml_backend_buffer_get_type(w->buffer) == ctx->experts) {
            const int32_t r = ctx->host.wait(w->data, ctx->host.user);
            ctx->read_failed |= r < 0;
            stop |= r != 0;
        }
    }
    return stop;
}

// Remember the buffers behind a node.
void note_buffers(lth_ctx * ctx, const ggml_tensor * t) {
    const auto add = [](std::vector<lth_range> & to, const lth_range & r) {
        if (std::none_of(to.begin(), to.end(), [&](const lth_range & o) { return o.data == r.data; })) {
            to.push_back(r);
        }
    };
    const auto note = [&](const ggml_tensor * s) {
        const ggml_tensor * w = s && s->view_src ? s->view_src : s;
        if (!w || !w->buffer) {
            return;
        }
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            add(ctx->scratch, { ggml_backend_buffer_get_base(w->buffer), ggml_backend_buffer_get_size(w->buffer), 1 });
        } else if (!ctx->kv_complete && w->ne[2] == 1 && w->ne[3] == 1 &&
                   (std::strncmp(w->name, "cache_k_l", 9) == 0 || std::strncmp(w->name, "cache_v_l", 9) == 0)) {
            add(ctx->kv, { w->data, w->nb[1], static_cast<uint64_t>(w->ne[1]) });
        }
    };
    note(t);
    for (const ggml_tensor * s : t->src) {
        note(s);
    }
    // Without flash attention, the values are stored transposed: a row then belongs to no cell.
    ctx->kv_rows |= t->op == GGML_OP_FLASH_ATTN_EXT;
}

size_t copy_ranges(const std::vector<lth_range> & from, lth_range * out, size_t cap) {
    std::copy_n(from.begin(), std::min(cap, from.size()), out);
    return from.size();
}

// The scheduler asks about every node before computing it, and computes all nodes up to the first one
// for which we say yes. Stopping at the top-k node of a layer tells us which experts are needed. A node
// that uses experts waits for its own tensor only, so the others are read while it computes.
bool on_eval(ggml_tensor * t, bool ask, void * user) {
    auto * ctx = static_cast<lth_ctx *>(user);
    const int layer = layer_of(t->name, "ffn_moe_topk");
    if (ask) {
        note_buffers(ctx, t);
        return layer >= 0 || wait_for_experts(ctx, t);
    }
    if (ctx->read_failed) {
        ctx->read_failed = false;
        return false;
    }
    if (layer < 0) {
        return true;
    }
    if (t->type != GGML_TYPE_I32) {
        return false;
    }
    // The node is a view into the full argsort result, so rows are nb[1] apart and not contiguous.
    const size_t k = static_cast<size_t>(t->ne[0]);
    const size_t rows = static_cast<size_t>(ggml_nrows(t));
    ctx->ids.resize(k * rows);
    for (size_t r = 0; r < rows; ++r) {
        ggml_backend_tensor_get(t, ctx->ids.data() + r * k, r * t->nb[1], k * sizeof(int32_t));
    }
    const bool scored = ctx->host.want_scores && read_scores(ctx, t);
    return ctx->host.route(layer, ctx->ids.data(), ctx->ids.size(), scored ? ctx->scores.data() : nullptr,
                           scored ? ctx->scores.size() : 0, ctx->host.user);
}

const char * expert_buft_name(ggml_backend_buffer_type_t) { return "Lithium_Experts"; }
size_t expert_buft_alignment(ggml_backend_buffer_type_t) { return 32; }
bool expert_buft_is_host(ggml_backend_buffer_type_t t) { return !static_cast<expert_buft *>(t->context)->loading; }

// Never dereferenced; ggml only checks that tensor addresses lie inside the buffer it assigned.
void * expert_buf_base(ggml_backend_buffer_t) { return reinterpret_cast<void *>(uintptr_t{0x10000}); }

ggml_status expert_buf_init(ggml_backend_buffer_t buf, ggml_tensor * t) {
    if (t->view_src) {
        return GGML_STATUS_SUCCESS;
    }
    auto * type = static_cast<expert_buft *>(buf->context);
    t->data = type->host.place(t->name, ggml_nbytes(t), type->host.user);
    if (!t->data) {
        return GGML_STATUS_FAILED;
    }
    if (type->loading) {
        type->hidden.emplace_back(t, t->name);
        ggml_set_name(t, "streamed");
    }
    return GGML_STATUS_SUCCESS;
}

// Never called, unless an update of llama.cpp reads the experts after all. Every streamed model fails
// to load then, so that the tests notice.
void expert_buf_set(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {
    throw std::logic_error("llama.cpp has read an expert tensor that should be streamed");
}
void expert_buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const char *>(t->data) + offset, size);
}
void expert_buf_clear(ggml_backend_buffer_t, uint8_t) {}

ggml_backend_buffer_t expert_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_i i = {};
    i.get_base = expert_buf_base;
    i.init_tensor = expert_buf_init;
    i.set_tensor = expert_buf_set;
    i.get_tensor = expert_buf_get;
    i.clear = expert_buf_clear;
    return ggml_backend_buffer_init(buft, i, buft->context, size);
}

std::unique_ptr<expert_buft> make_expert_buft(const lth_expert_host & host) {
    auto b = std::make_unique<expert_buft>();
    b->host = host;
    b->type = {};
    b->type.iface.get_name = expert_buft_name;
    b->type.iface.alloc_buffer = expert_buft_alloc;
    b->type.iface.get_alignment = expert_buft_alignment;
    b->type.iface.is_host = expert_buft_is_host;
    b->type.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    b->type.context = b.get();
    return b;
}

} // namespace

extern "C" {

void lth_init(lth_log_fn log, void * user) {
    static std::once_flag once;
    std::call_once(once, [&] {
        g_log = log;
        g_log_user = user;
        llama_log_set(log_bridge, nullptr);
        llama_backend_init();
    });
}

const char * lth_system_info(void) {
    // llama.cpp writes its answer into the same string at every call, so two threads that ask at the
    // same time corrupt the heap. C++ initialises this copy once.
    static const std::string info = llama_print_system_info();
    return info.c_str();
}

size_t lth_devices(lth_device * out, size_t cap) {
    const call c;
    if (!c.ok) {
        return 0;
    }
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n && i < cap; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        lth_device & d = out[i];
        std::memset(&d, 0, sizeof(d));
        std::snprintf(d.name, sizeof(d.name), "%s", ggml_backend_dev_name(dev));
        std::snprintf(d.description, sizeof(d.description), "%s", ggml_backend_dev_description(dev));
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        d.memory_free = free;
        d.memory_total = total;
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:  d.kind = 0; break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:  d.kind = 1; break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU: d.kind = 2; break;
            default:                            d.kind = 3; break;
        }
    }
    return n;
}

lth_model * lth_model_load(const char * path, const lth_model_params * p, char * err, size_t err_cap) {
    const call c;
    if (!c.ok) {
        set_error(err, err_cap, "the process is exiting");
        return nullptr;
    }
    try {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = p->n_gpu_layers;
        mp.load_mode = static_cast<llama_load_mode>(p->load_mode);
        mp.use_extra_bufts = p->repack;
        mp.progress_callback = p->progress;
        mp.progress_callback_user_data = p->progress_user;
        auto model = std::make_unique<lth_model>();
        llama_model_tensor_buft_override overrides[] = {
            { "\\.ffn_(up|down|gate|gate_up)_exps\\.weight$", nullptr },
            { nullptr, nullptr },
            { nullptr, nullptr },
        };
        ggml_backend_dev_t no_devices[] = { nullptr };
        // No layers on a GPU means the CPU alone. Otherwise llama.cpp still gives large prompt steps to
        // a GPU backend that is built in. That takes a second set of scratch memory, which the planner
        // does not know of, changes the logits and, with streamed experts, reads pages that are not
        // there.
        if (p->experts || p->n_gpu_layers == 0) {
            mp.devices = no_devices;
        }
        if (p->experts) {
            model->experts = make_expert_buft(*p->experts);
            overrides[0].buft = &model->experts->type;
            if (p->experts->lookup) {
                overrides[1] = { "^token_embd\\.weight$", &model->experts->type };
            }
            mp.tensor_buft_overrides = overrides;
        }
        model->inner = llama_model_load_from_file(path, mp);
        if (!model->inner) {
            set_error(err, err_cap, "llama.cpp could not load the model (see log)");
            return nullptr;
        }
        if (model->experts) {
            model->experts->loading = false;
            for (const auto & [tensor, name] : model->experts->hidden) {
                ggml_set_name(tensor, name.c_str());
            }
            model->experts->hidden.clear();
        }
        model->vocab = llama_model_get_vocab(model->inner);
        add_live(g_models, model.get());
        return model.release();
    } catch (const std::exception & e) {
        set_error(err, err_cap, e.what());
    } catch (...) {
        set_error(err, err_cap, "unknown C++ exception");
    }
    return nullptr;
}

void lth_model_free(lth_model * m) {
    const call c;
    if (m && c.ok) {
        remove_live(g_models, m);
        release(m);
        delete m;
    }
}

void lth_model_get_info(const lth_model * m, lth_model_info * out) {
    *out = {};
    const call c;
    if (!c.ok) {
        return;
    }
    out->n_ctx_train = llama_model_n_ctx_train(m->inner);
    out->n_embd = llama_model_n_embd(m->inner);
    out->n_layer = llama_model_n_layer(m->inner);
    out->n_vocab = llama_vocab_n_tokens(m->vocab);
    out->n_params = llama_model_n_params(m->inner);
    out->size_bytes = llama_model_size(m->inner);
    out->has_encoder = llama_model_has_encoder(m->inner);
    out->has_decoder = llama_model_has_decoder(m->inner);
    out->can_rewind = !llama_model_is_recurrent(m->inner) && !llama_model_is_hybrid(m->inner);
    out->n_expert = 0;
    char arch[64] = {}, value[32] = {};
    if (llama_model_meta_val_str(m->inner, "general.architecture", arch, sizeof(arch)) > 0) {
        const std::string key = std::string(arch) + ".expert_count";
        if (llama_model_meta_val_str(m->inner, key.c_str(), value, sizeof(value)) > 0) {
            out->n_expert = std::atoi(value);
        }
    }
}

int32_t lth_tokenize(const lth_model * m, const char * text, int32_t len, int32_t * out, int32_t cap, bool special) {
    const call c;
    return !c.ok ? 0 : llama_tokenize(m->vocab, text, len, out, cap, special, true);
}

int32_t lth_token_piece(const lth_model * m, int32_t token, char * out, int32_t cap, bool special) {
    const call c;
    return !c.ok ? 0 : llama_token_to_piece(m->vocab, token, out, cap, 0, special);
}

bool lth_token_is_eog(const lth_model * m, int32_t token) {
    const call c;
    return !c.ok || llama_vocab_is_eog(m->vocab, token);
}

int32_t lth_chat_format(const lth_model * m, const char * const * roles, const char * const * contents, size_t n, bool add_assistant, char * out, int32_t cap) {
    const call c;
    const char * tmpl = c.ok ? llama_model_chat_template(m->inner, nullptr) : nullptr;
    if (!tmpl) {
        return -1;
    }
    try {
        std::vector<llama_chat_message> msgs(n);
        for (size_t i = 0; i < n; ++i) {
            msgs[i] = { roles[i], contents[i] };
        }
        return llama_chat_apply_template(tmpl, msgs.data(), n, add_assistant, out, cap);
    } catch (...) {
        return -1;
    }
}

lth_ctx * lth_ctx_new(lth_model * m, const lth_ctx_params * p, char * err, size_t err_cap) {
    const call c;
    if (!c.ok) {
        set_error(err, err_cap, "the process is exiting");
        return nullptr;
    }
    lth_ctx * ctx = nullptr;
    try {
        ctx = new lth_ctx();
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = p->n_ctx;
        cp.n_batch = p->n_batch;
        cp.n_ubatch = p->n_ubatch;
        cp.n_seq_max = 1;
        cp.n_outputs_max = p->n_outputs_max;
        cp.n_threads = p->n_threads;
        cp.n_threads_batch = p->n_threads_batch;
        cp.type_k = static_cast<ggml_type>(p->type_k);
        cp.type_v = static_cast<ggml_type>(p->type_v);
        cp.flash_attn_type = static_cast<llama_flash_attn_type>(p->flash_attn);
        cp.embeddings = p->embeddings;
        cp.offload_kqv = p->offload_kqv;
        ctx->abort = p->abort;
        ctx->abort_user = p->abort_user;
        cp.abort_callback = on_abort;
        cp.abort_callback_data = ctx;
        cp.no_perf = true;
        if (m->experts) {
            ctx->host = m->experts->host;
            ctx->experts = &m->experts->type;
            cp.cb_eval = on_eval;
            cp.cb_eval_user_data = ctx;
        }
        ctx->inner = llama_init_from_model(m->inner, cp);
        if (!ctx->inner) {
            set_error(err, err_cap, "llama.cpp could not create a context (see log)");
            delete ctx;
            return nullptr;
        }
        ctx->poll = p->poll;
        attach_pool(ctx, std::max(p->n_threads, p->n_threads_batch));
        ctx->batch = llama_batch_ext_init(ctx->inner);
        add_live(g_ctxs, ctx);
        return ctx;
    } catch (const std::exception & e) {
        set_error(err, err_cap, e.what());
    } catch (...) {
        set_error(err, err_cap, "unknown C++ exception");
    }
    lth_ctx_free(ctx);
    return nullptr;
}

void lth_ctx_free(lth_ctx * ctx) {
    const call c;
    if (ctx && c.ok) {
        remove_live(g_ctxs, ctx);
        release(ctx);
        delete ctx;
    }
}

uint32_t lth_ctx_size(const lth_ctx * ctx) {
    const call c;
    return c.ok ? llama_n_ctx(ctx->inner) : 0;
}

void lth_ctx_set_threads(lth_ctx * ctx, int32_t n, int32_t n_batch) {
    const call c;
    if (!c.ok) {
        return;
    }
    if (std::max(n, n_batch) > ctx->pool_threads) {
        attach_pool(ctx, std::max(n, n_batch));
    }
    llama_set_n_threads(ctx->inner, n, n_batch);
}

int32_t lth_decode(lth_ctx * ctx, const int32_t * tokens, int32_t n, int32_t pos0, bool all_logits) {
    const call c;
    if (!c.ok) {
        return 2;
    }
    ctx->scratch.clear();
    try {
        llama_batch_ext_clear(ctx->batch);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(ctx->batch, 0, tokens[i]);
            if (idx < 0) {
                return -100 + idx;
            }
            const llama_pos pos = pos0 + i;
            llama_batch_ext_set_pos(ctx->batch, idx, &pos);
            llama_batch_ext_set_output_logits(ctx->batch, idx, all_logits || i == n - 1);
        }
        const int32_t rc = llama_process(ctx->inner, LLAMA_PROCESS_TYPE_DECODE, ctx->batch);
        ctx->kv_complete |= rc == 0 && !ctx->kv.empty();
        return rc;
    } catch (...) {
        return -99;
    }
}

const float * lth_logits(lth_ctx * ctx, int32_t index) {
    const call c;
    return c.ok ? llama_get_logits_ith(ctx->inner, index) : nullptr;
}

const float * lth_embeddings(lth_ctx * ctx) {
    const call c;
    if (!c.ok) {
        return nullptr;
    }
    const float * pooled = llama_get_embeddings_seq(ctx->inner, 0);
    return pooled ? pooled : llama_get_embeddings_ith(ctx->inner, -1);
}

bool lth_memory_truncate(lth_ctx * ctx, int32_t from_pos) {
    const call c;
    llama_memory_t mem = c.ok ? llama_get_memory(ctx->inner) : nullptr;
    if (!mem) {
        return true;
    }
    if (from_pos <= 0) {
        llama_memory_clear(mem, false);
        return true;
    }
    return llama_memory_seq_rm(mem, 0, from_pos, -1);
}

bool lth_ctx_save(lth_ctx * ctx, const char * path, const int32_t * tokens, size_t n) {
    const call c;
    return c.ok && llama_state_seq_save_file(ctx->inner, path, 0, tokens, n) > 0;
}

bool lth_ctx_restore(lth_ctx * ctx, const char * path, int32_t * tokens, size_t n) {
    const call c;
    size_t found = 0;
    return c.ok && llama_state_seq_load_file(ctx->inner, path, 0, tokens, n, &found) > 0 && found == n;
}

void lth_ctx_memory(const lth_ctx * ctx, lth_memory * out) {
    *out = {};
    const call c;
    if (!c.ok) {
        return;
    }
    try {
        for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx->inner)) {
            if (buft->iface.get_name == expert_buft_name) {
                continue; // address space, not memory
            }
            const bool host = ggml_backend_buft_is_host(buft) ||
                ggml_backend_dev_type(ggml_backend_buft_get_device(buft)) == GGML_BACKEND_DEVICE_TYPE_CPU;
            (host ? out->host_weights : out->device_weights) += mb.model;
            (host ? out->host_context : out->device_context) += mb.context;
            (host ? out->host_compute : out->device_compute) += mb.compute;
        }
    } catch (...) {
        *out = {};
    }
}

size_t lth_ctx_kv(const lth_ctx * ctx, lth_range * out, size_t cap) {
    return ctx->kv_complete && ctx->kv_rows ? copy_ranges(ctx->kv, out, cap) : 0;
}

size_t lth_ctx_scratch(const lth_ctx * ctx, lth_range * out, size_t cap) {
    return copy_ranges(ctx->scratch, out, cap);
}

lth_sampler * lth_sampler_new(const lth_model * m, const lth_sampler_params * p) {
    const call c;
    if (!c.ok) {
        return nullptr;
    }
    try {
        const bool penalties = p->repeat_penalty > 0.0f && p->repeat_penalty != 1.0f;
        if (p->temperature <= 0.0f && !p->grammar && !penalties) {
            return new lth_sampler{};
        }
        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (p->grammar) {
            llama_sampler * g = llama_sampler_init_grammar(m->vocab, p->grammar, "root");
            if (!g) {
                llama_sampler_free(chain);
                return nullptr;
            }
            llama_sampler_chain_add(chain, g);
        }
        if (penalties) {
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(llama_vocab_n_tokens(m->vocab), p->repeat_last_n, p->repeat_penalty, 0.0f, 0.0f));
        }
        if (p->temperature <= 0.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(p->top_k));
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(p->top_p, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(p->min_p, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(p->temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(p->seed));
        }
        return new lth_sampler{ chain };
    } catch (...) {
        return nullptr;
    }
}

void lth_sampler_free(lth_sampler * s) {
    if (s) {
        if (s->inner) {
            llama_sampler_free(s->inner);
        }
        delete s;
    }
}

int32_t lth_sample(lth_sampler * s, lth_ctx * ctx, int32_t index) {
    const call c;
    if (!c.ok) {
        return -1;
    }
    try {
        if (!s->inner) {
            const float * logits = llama_get_logits_ith(ctx->inner, index);
            if (!logits) {
                return -1;
            }
            const int32_t n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx->inner)));
            return static_cast<int32_t>(std::max_element(logits, logits + n) - logits);
        }
        return llama_sampler_sample(s->inner, ctx->inner, index);
    } catch (...) {
        return -1;
    }
}

} // extern "C"
