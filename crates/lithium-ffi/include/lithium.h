/* Lithium C ABI.
 *
 * - Strings are UTF-8 and NUL-terminated. Arguments and results that carry structure are JSON;
 *   docs/sdk/c.md lists their fields. NULL or "" stands for defaults.
 * - Functions that return char * give an owned string: release it with lithium_string_free().
 * - On failure, functions return NULL (or -1) and lithium_last_error() describes the problem.
 * - Calls block. Run them on a background thread in applications with a user interface.
 * - An engine and its models may be used from several threads. Calls on one session take turns;
 *   only lithium_session_cancel() acts at once.
 *
 * The ABI may change until version 1.0.
 */
#ifndef LITHIUM_H
#define LITHIUM_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lithium_engine  lithium_engine;
typedef struct lithium_model   lithium_model;
typedef struct lithium_session lithium_session;

/* `text` is valid only during the call. Return false to stop the generation. */
typedef bool (*lithium_text_callback)(const char * text, void * user);
/* Return false to stop the download. Downloading again resumes it. */
typedef bool (*lithium_progress_callback)(uint64_t done, uint64_t total, void * user);

const char * lithium_version(void);
/* Last failure on this thread; valid until the next one. */
const char * lithium_last_error(void);
void         lithium_string_free(char * s);

/* config: {"home": "/path/for/models", "memory_limit": 1500000000} */
lithium_engine * lithium_engine_new(const char * config_json);
void             lithium_engine_free(lithium_engine * engine);
/* Methods: device.inspect, device.benchmark, engine.status, engine.relieve_pressure,
 * models.catalog, models.search, models.list, models.inspect, models.import, models.remove,
 * models.verify, models.unload */
char *           lithium_engine_call(const lithium_engine * engine, const char * method, const char * params_json);

char *          lithium_model_download(const lithium_engine * engine, const char * model, lithium_progress_callback progress, void * user);
/* model: installed id or path of a GGUF file. request: {"profile": "auto", "context": 4096, ...} */
lithium_model * lithium_model_load(const lithium_engine * engine, const char * model, const char * request_json);
/* The chosen configuration and the reasons for it. */
char *          lithium_model_plan(const lithium_model * model);
void            lithium_model_free(lithium_model * model);

lithium_session * lithium_session_new(const lithium_model * model);
/* input: one of "message" (the session keeps the conversation), "messages" and "prompt", and
 * optional "options": {"max_tokens": 256, "stop": [], "sampling": {"temperature": 0.7, ...}} */
char *            lithium_session_generate(const lithium_session * session, const char * input_json, lithium_text_callback on_text, void * user);
/* JSON array; needs a model loaded with {"embeddings": true}. */
char *            lithium_session_embed(const lithium_session * session, const char * text);
int               lithium_session_cancel(const lithium_session * session);
int               lithium_session_reset(const lithium_session * session);
/* Write the conversation to a file, and continue it later from there, also in another process.
 * Restoring needs the same model, KV cache type and library version, and otherwise fails; the session
 * is then empty. The file contains the conversation in readable form. Both return 0 or -1. */
int               lithium_session_save(const lithium_session * session, const char * path);
int               lithium_session_restore(const lithium_session * session, const char * path);
void              lithium_session_free(lithium_session * session);

#ifdef __cplusplus
}
#endif

#endif
