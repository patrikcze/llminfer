/* Pure C11 integration test for the experimental llminfer C ABI (zero C++, zero HTTP server). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llminfer/c_api.h"

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

struct stream_ctx {
    int deltas;
    int cancel_after;
    llminfer_cancel_token_t* cancel_tok;
};

static bool on_event(const llminfer_event_t* ev, void* user_data) {
    struct stream_ctx* ctx = (struct stream_ctx*)user_data;
    if (ev->type == LLMINFER_EVENT_TEXT_DELTA && ev->text_len > 0) {
        ctx->deltas++;
        if (ctx->cancel_after > 0 && ctx->deltas >= ctx->cancel_after && ctx->cancel_tok) {
            llminfer_cancel_token_cancel(ctx->cancel_tok);
            return false;
        }
    }
    return true;
}

int main(void) {
    /* 1. Version & ABI checks */
    CHECK(llminfer_abi_version() == LLMINFER_C_ABI_VERSION_PACKED);
    const char* lib_ver = llminfer_library_version();
    CHECK(lib_ver != NULL && strlen(lib_ver) > 0);
    printf("[C ABI] library=%s abi=0x%08x\n", lib_ver, llminfer_abi_version());

    /* 2. ABI mismatch must fail explicitly */
    {
        llminfer_runtime_options_t bad_opts = llminfer_runtime_options_default();
        bad_opts.abi_version = 0xDEADBEEFU;
        llminfer_runtime_t* rt = NULL;
        llminfer_error_t* err = NULL;
        llminfer_status_t st = llminfer_runtime_create(&bad_opts, &rt, &err);
        CHECK(st == LLMINFER_STATUS_ABI_MISMATCH);
        CHECK(rt == NULL);
        CHECK(err != NULL && llminfer_error_code(err) == LLMINFER_STATUS_ABI_MISMATCH);
        llminfer_error_free(err);
    }

    /* 3. Repeated create/destroy lifecycle safety */
    for (int i = 0; i < 3; ++i) {
        llminfer_runtime_options_t opts = llminfer_runtime_options_default();
        llminfer_runtime_t* rt = NULL;
        llminfer_error_t* err = NULL;
        CHECK(llminfer_runtime_create(&opts, &rt, &err) == LLMINFER_STATUS_OK);
        CHECK(rt != NULL && err == NULL);
        CHECK(!llminfer_runtime_is_ready(rt));

        char* caps = NULL;
        CHECK(llminfer_runtime_capabilities_json(rt, false, &caps, &err) == LLMINFER_STATUS_OK);
        CHECK(caps != NULL && strstr(caps, "gguf") != NULL);
        llminfer_string_free(caps);

        llminfer_runtime_destroy(rt);
    }

    /* 3b. Simultaneous multi-runtime lifecycle (verifies refcounted backend init/teardown) */
    {
        llminfer_runtime_options_t opts = llminfer_runtime_options_default();
        llminfer_runtime_t* rt1 = NULL;
        llminfer_runtime_t* rt2 = NULL;
        llminfer_error_t* err = NULL;
        CHECK(llminfer_runtime_create(&opts, &rt1, &err) == LLMINFER_STATUS_OK);
        CHECK(llminfer_runtime_create(&opts, &rt2, &err) == LLMINFER_STATUS_OK);
        /* Destroy rt1 first; rt2 must remain fully usable */
        llminfer_runtime_destroy(rt1);
        char* caps = NULL;
        CHECK(llminfer_runtime_capabilities_json(rt2, false, &caps, &err) == LLMINFER_STATUS_OK);
        CHECK(caps != NULL && strstr(caps, "gguf") != NULL);
        llminfer_string_free(caps);

        /* Reject invalid message roles explicitly (must not silently map to user) */
        llminfer_generate_options_t bad_role = llminfer_generate_options_default();
        bad_role.messages_json_utf8 = "[{\"role\":\"bogus_role\",\"content\":\"hi\"}]";
        llminfer_generation_result_t* res = NULL;
        llminfer_status_t bst = llminfer_generate(rt2, &bad_role, NULL, NULL, NULL, &res, &err);
        CHECK(bst == LLMINFER_STATUS_INVALID_ARGUMENT);
        CHECK(res == NULL);
        CHECK(err != NULL && llminfer_error_code(err) == LLMINFER_STATUS_INVALID_ARGUMENT);
        llminfer_error_free(err);
        err = NULL;

        llminfer_runtime_destroy(rt2);
    }

    /* 4. Real model loading, streaming generation, cancellation, and recovery (when fixture available) */
    const char* model_path = getenv("LLMINFER_TEST_GGUF_MODEL");
    if (model_path && *model_path) {
        llminfer_runtime_options_t ropts = llminfer_runtime_options_default();
        llminfer_runtime_t* rt = NULL;
        llminfer_error_t* err = NULL;
        CHECK(llminfer_runtime_create(&ropts, &rt, &err) == LLMINFER_STATUS_OK);

        llminfer_model_options_t mopts = llminfer_model_options_default();
        mopts.gpu_layers = 0; /* deterministic CPU path works everywhere */
        mopts.context_size = 256;
        CHECK(llminfer_model_load(rt, model_path, &mopts, &err) == LLMINFER_STATUS_OK);
        CHECK(llminfer_runtime_is_ready(rt));

        /* Normal streaming generation */
        llminfer_generate_options_t gopts = llminfer_generate_options_default();
        gopts.prompt_utf8 = "Praha je";
        gopts.is_raw_completion = true;
        gopts.max_tokens = 12;
        gopts.temperature = 0.0f;
        gopts.session_boundary_id = "c-api-test";

        struct stream_ctx sctx = {0, 0, NULL};
        llminfer_generation_result_t* res = NULL;
        CHECK(llminfer_generate(rt, &gopts, NULL, on_event, &sctx, &res, &err) == LLMINFER_STATUS_OK);
        CHECK(res != NULL);
        CHECK(sctx.deltas > 0);
        CHECK(llminfer_result_completion_tokens(res) == 12);
        CHECK(strlen(llminfer_result_text(res)) > 0);
        printf("[C ABI] Generated (%u tok, %.1f tok/s): %s\n",
               llminfer_result_completion_tokens(res),
               llminfer_result_gen_tok_per_sec(res),
               llminfer_result_text(res));
        llminfer_result_free(res);

        /* Mid-generation cancellation + clean recovery */
        llminfer_cancel_token_t* ctok = llminfer_cancel_token_create();
        CHECK(ctok != NULL);
        gopts.max_tokens = 64;
        struct stream_ctx cctx = {0, 2, ctok};
        llminfer_generation_result_t* cres = NULL;
        llminfer_status_t cst = llminfer_generate(rt, &gopts, ctok, on_event, &cctx, &cres, &err);
        CHECK(cst == LLMINFER_STATUS_CANCELLED);
        CHECK(llminfer_cancel_token_is_cancelled(ctok));
        CHECK(cres == NULL);
        llminfer_error_free(err);
        err = NULL;
        llminfer_cancel_token_destroy(ctok);

        /* Follow-up generation must succeed cleanly */
        gopts.max_tokens = 6;
        struct stream_ctx fctx = {0, 0, NULL};
        CHECK(llminfer_generate(rt, &gopts, NULL, on_event, &fctx, &res, &err) == LLMINFER_STATUS_OK);
        CHECK(res != NULL && llminfer_result_completion_tokens(res) == 6);
        llminfer_result_free(res);

        CHECK(llminfer_model_unload(rt, &err) == LLMINFER_STATUS_OK);
        CHECK(!llminfer_runtime_is_ready(rt));
        llminfer_runtime_destroy(rt);
        printf("[C ABI] Real model generation + cancellation + recovery PASSED\n");
    } else {
        printf("[C ABI] Smoke checks passed (set LLMINFER_TEST_GGUF_MODEL to run real-model C ABI inference)\n");
    }
    return 0;
}
