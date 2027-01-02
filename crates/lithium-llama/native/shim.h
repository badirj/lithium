// Stable C boundary between Lithium (Rust) and llama.cpp.
//
// Rust never sees a llama.cpp struct. Everything that crosses this header is an opaque pointer or
// a plain struct defined here, so an upstream layout change breaks the C++ build and not the ABI.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lth_model lth_model;
typedef struct lth_ctx lth_ctx;
typedef struct lth_sampler lth_sampler;

typedef void (*lth_log_fn)(int32_t level, const char * text, void * user);
typedef bool (*lth_progress_fn)(float progress, void * user);
typedef bool (*lth_abort_fn)(void * user);

// Hosts the expert weights of a mixture-of-experts model outside llama.cpp's own buffers.
typedef struct {
    // Address for the named tensor, or NULL to fail the load. The memory behind it need not be
    // committed until `route` has announced the experts.
    void * (*place)(const char * name, size_t size, void * user);
    // The router of `layer` picked these experts (duplicates included) and their weights are about
    // to be read. `scores` holds the router's score of every expert, averaged over the tokens. It
    // is NULL unless `want_scores` is set and the graph shows it. Returning false stops the
    // evaluation.
    bool (*route)(int32_t layer, const int32_t * ids, size_t n_ids, const float * scores, size_t n_scores, void * user);
    // The tensor at `address` is about to be read by the next nodes. Returns 0 if it is ready and
    // nothing else is being read, 1 if it is ready but other tensors of the layer are not, so that it
    // pays to compute the next node on its own, and -1 to stop the evaluation.
    int32_t (*wait)(const void * address, void * user);
    bool want_scores;
    // Also place the table of token embeddings, of which an evaluation reads only a few rows.
    bool lookup;
    void * user;
} lth_expert_host;

typedef struct {
    int32_t n_gpu_layers;   // negative = all
    int32_t load_mode;      // llama_load_mode; -1 = auto
    bool    repack;         // allow CPU weight repacking (copies weights out of the mapping)
    lth_progress_fn progress;
    void *  progress_user;
    const lth_expert_host * experts; // NULL: experts are loaded like any other weight
} lth_model_params;

typedef struct {
    uint32_t n_ctx, n_batch, n_ubatch;
    uint32_t n_outputs_max; // most tokens of a micro-batch that produce logits
    int32_t  n_threads, n_threads_batch;
    uint32_t poll; // 0 to 100: how long idle workers spin before they sleep
    int32_t  type_k, type_v; // ggml_type
    int32_t  flash_attn;     // -1 auto, 0 off, 1 on
    bool     embeddings;
    bool     offload_kqv;
    lth_abort_fn abort;
    void *   abort_user;
} lth_ctx_params;

// Buffer sizes in bytes. Streamed experts are not included.
typedef struct {
    uint64_t host_weights, host_context, host_compute;
    uint64_t device_weights, device_context, device_compute;
} lth_memory;

// Memory of a context, in rows of equal size.
typedef struct {
    void * data;
    uint64_t row_bytes, rows;
} lth_range;

typedef struct {
    int32_t n_ctx_train, n_embd, n_layer, n_vocab, n_expert;
    uint64_t n_params, size_bytes;
    bool has_encoder, has_decoder;
    bool can_rewind; // no recurrent state
} lth_model_info;

typedef struct {
    float temperature, top_p, min_p, repeat_penalty;
    int32_t top_k, repeat_last_n;
    uint32_t seed;
    const char * grammar; // GBNF, may be NULL
} lth_sampler_params;

typedef struct {
    char name[64];
    char description[128];
    int32_t kind; // 0 cpu, 1 gpu, 2 integrated gpu, 3 other accelerator
    uint64_t memory_free, memory_total;
} lth_device;

void         lth_init(lth_log_fn log, void * user);
const char * lth_system_info(void);
size_t       lth_devices(lth_device * out, size_t cap);

lth_model *  lth_model_load(const char * path, const lth_model_params * params, char * err, size_t err_cap);
void         lth_model_free(lth_model * model);
void         lth_model_get_info(const lth_model * model, lth_model_info * out);
int32_t      lth_tokenize(const lth_model * model, const char * text, int32_t len, int32_t * out, int32_t cap, bool special);
int32_t      lth_token_piece(const lth_model * model, int32_t token, char * out, int32_t cap, bool special);
bool         lth_token_is_eog(const lth_model * model, int32_t token);
// Returns the formatted size, or a negative value if the model's template is missing or unknown.
int32_t      lth_chat_format(const lth_model * model, const char * const * roles, const char * const * contents, size_t n, bool add_assistant, char * out, int32_t cap);

lth_ctx *    lth_ctx_new(lth_model * model, const lth_ctx_params * params, char * err, size_t err_cap);
void         lth_ctx_free(lth_ctx * ctx);
uint32_t     lth_ctx_size(const lth_ctx * ctx);
void         lth_ctx_set_threads(lth_ctx * ctx, int32_t n_threads, int32_t n_threads_batch);
// 0 ok, 1 no KV slot, 2 aborted, negative = error. Logits are produced for the last token, or for
// every token if all_logits is set.
int32_t      lth_decode(lth_ctx * ctx, const int32_t * tokens, int32_t n, int32_t pos0, bool all_logits);
const float * lth_logits(lth_ctx * ctx, int32_t index);
const float * lth_embeddings(lth_ctx * ctx);
bool         lth_memory_truncate(lth_ctx * ctx, int32_t from_pos);
// Write the sequence and its tokens to a file, or replace the sequence by the one in a file.
bool         lth_ctx_save(lth_ctx * ctx, const char * path, const int32_t * tokens, size_t n);
bool         lth_ctx_restore(lth_ctx * ctx, const char * path, int32_t * tokens, size_t n);
void         lth_ctx_memory(const lth_ctx * ctx, lth_memory * out);
// Only for models with an expert host, and empty before the first evaluation has succeeded. Both return
// the number of ranges and write at most `cap`.
// Tensors of the KV cache with one row per cell. Rows that hold no token may be handed back to the system
// as long as they stay readable. Empty if the layout has no such rows.
size_t       lth_ctx_kv(const lth_ctx * ctx, lth_range * out, size_t cap);
// Buffers for intermediate results. They hold nothing of value between evaluations, and may move in the
// next one.
size_t       lth_ctx_scratch(const lth_ctx * ctx, lth_range * out, size_t cap);

lth_sampler * lth_sampler_new(const lth_model * model, const lth_sampler_params * params);
void          lth_sampler_free(lth_sampler * sampler);
int32_t       lth_sample(lth_sampler * sampler, lth_ctx * ctx, int32_t index);

#ifdef __cplusplus
}
#endif
