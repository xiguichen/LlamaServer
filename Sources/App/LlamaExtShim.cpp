// LlamaExtShim.cpp
//
// Bridges the llama.cpp nextn/MTP helpers into a stable C ABI that Swift can
// call through the bridging header (LlamaServer-Bridging-Header.h).
//
// WHY THIS FILE EXISTS
// --------------------
// The helpers are public C functions: they live in the `extern "C"` block of
// llama.h and the shipped `llama.framework` exports them unmangled
// (`_llama_set_embeddings_nextn`, ...). Declaring them here inside `extern "C"`
// matches that ABI. They must NOT be declared in C++ linkage, which would
// reference mangled names (`__Z26llama_set_embeddings_nextnP13llama_contextbb`)
// that the framework does not export.
//
// We deliberately do NOT include llama.h here, so this file stays independent
// of the framework headers; the prototypes below must stay in sync with
// llama.h.
//
// The context parameter is passed as `void *` across the C boundary so the
// Swift side can hand over its `OpaquePointer` (imported as
// `UnsafeMutableRawPointer`) without a type-identity clash against the
// `llama_context` type already imported from the `llama` module.

#include <cstdint>

// Forward-declare the opaque llama context in the GLOBAL namespace.
struct llama_context;

extern "C" {

// Signatures must match include/llama.h:
//   void           llama_set_embeddings_nextn    (llama_context *, bool value, bool masked);
//   float *        llama_get_embeddings_nextn    (llama_context *);
//   float *        llama_get_embeddings_nextn_ith(llama_context *, int32_t i);
//   llama_context *llama_get_ctx_other           (llama_context *);
void           llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked);
float *        llama_get_embeddings_nextn(llama_context * ctx);
float *        llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i);
llama_context *llama_get_ctx_other(llama_context * ctx);

void cllama_set_embeddings_nextn(void * ctx, bool value, bool masked) {
    if (ctx == nullptr) { return; }
    llama_set_embeddings_nextn(static_cast<llama_context *>(ctx), value, masked);
}

const float * cllama_get_embeddings_nextn(void * ctx) {
    if (ctx == nullptr) { return nullptr; }
    return llama_get_embeddings_nextn(static_cast<llama_context *>(ctx));
}

const float * cllama_get_embeddings_nextn_ith(void * ctx, int32_t i) {
    if (ctx == nullptr) { return nullptr; }
    return llama_get_embeddings_nextn_ith(static_cast<llama_context *>(ctx), i);
}

void * cllama_get_ctx_other(void * ctx) {
    if (ctx == nullptr) { return nullptr; }
    return static_cast<void *>(llama_get_ctx_other(static_cast<llama_context *>(ctx)));
}

} // extern "C"
