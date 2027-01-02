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

        /* A successful call must clear stale errors, including with no models loaded. */
        char* list = NULL;
        err = (llminfer_error_t*)rt;
        CHECK(llminfer_models_list_json(rt, &list, &err) == LLMINFER_STATUS_OK);
        CHECK(list != NULL && err == NULL);
        llminfer_string_free(list);
        llminfer_generation_result_t* invalid = (llminfer_generation_result_t*)rt;
        CHECK(llminfer_generate_v3(rt, NULL, NULL, NULL, NULL, &invalid, &err) == LLMINFER_STATUS_INVALID_ARGUMENT);
        CHECK(invalid == NULL && err != NULL);
        llminfer_error_free(err);
        err = NULL;

        char* caps = NULL;
        CHECK(llminfer_runtime_capabilities_json(rt, false, &caps, &err) == LLMINFER_STATUS_OK);
        CHECK(caps != NULL && strstr(caps, "gguf") != NULL);
        CHECK(strstr(caps, "supports_prefix_cache") != NULL);
        CHECK(strstr(caps, "supports_structured_output") != NULL);
        CHECK(strstr(caps, "supports_native_json_schema") != NULL);
        CHECK(strstr(caps, "supports_grammar") != NULL);
        llminfer_string_free(caps);

        /* v2 options default & ABI / validation checks without a loaded model */
        llminfer_generate_v2_options_t v2def = llminfer_generate_v2_options_default();
        CHECK(v2def.struct_size == sizeof(llminfer_generate_v2_options_t));
        CHECK(v2def.abi_version == LLMINFER_C_ABI_VERSION_PACKED);
        CHECK(v2def.prefix_cache_policy == LLMINFER_PREFIX_CACHE_OFF);
        CHECK(v2def.response_format_json == false);
        CHECK(v2def.json_schema_utf8 == NULL);
        CHECK(v2def.tool_choice_json_utf8 == NULL);
        CHECK(v2def.chat_template_override == NULL);

        llminfer_generate_v2_options_t bad_v2 = llminfer_generate_v2_options_default();
        bad_v2.struct_size = 4;
        llminfer_generation_result_t* v2_res = NULL;
        CHECK(llminfer_generate_ex(rt, &bad_v2, NULL, NULL, NULL, &v2_res, &err) == LLMINFER_STATUS_ABI_MISMATCH);
        CHECK(v2_res == NULL && err != NULL && llminfer_error_code(err) == LLMINFER_STATUS_ABI_MISMATCH);
        llminfer_error_free(err);
        err = NULL;

        bad_v2 = llminfer_generate_v2_options_default();
        bad_v2.abi_version = 0xDEADBEEFU;
        CHECK(llminfer_generate_ex(rt, &bad_v2, NULL, NULL, NULL, &v2_res, &err) == LLMINFER_STATUS_ABI_MISMATCH);
        CHECK(err != NULL);
        llminfer_error_free(err);
        err = NULL;

        bad_v2 = llminfer_generate_v2_options_default();
        bad_v2.prompt_utf8 = "hi";
        bad_v2.is_raw_completion = true;
        bad_v2.prefix_cache_policy = (llminfer_prefix_cache_policy_t)99;
        CHECK(llminfer_generate_ex(rt, &bad_v2, NULL, NULL, NULL, &v2_res, &err) == LLMINFER_STATUS_INVALID_ARGUMENT);
        CHECK(err != NULL);
        llminfer_error_free(err);
        err = NULL;

        bad_v2 = llminfer_generate_v2_options_default();
        bad_v2.prompt_utf8 = "hi";
        bad_v2.is_raw_completion = true;
        bad_v2.tool_choice_json_utf8 = "{bad json";
        CHECK(llminfer_generate_ex(rt, &bad_v2, NULL, NULL, NULL, &v2_res, &err) == LLMINFER_STATUS_INVALID_ARGUMENT);
        CHECK(err != NULL);
        llminfer_error_free(err);
        err = NULL;

        bad_v2.tool_choice_json_utf8 = "{\"type\":\"function\",\"function\":{\"name\":\"undeclared_fn\"}}";
        CHECK(llminfer_generate_ex(rt, &bad_v2, NULL, NULL, NULL, &v2_res, &err) == LLMINFER_STATUS_INVALID_ARGUMENT);
        CHECK(err != NULL);
        llminfer_error_free(err);
        err = NULL;

        uint32_t tok_cnt = 0;
        CHECK(llminfer_runtime_count_tokens_json(rt, "[{\"role\":\"user\",\"content\":\"hi\"}]", NULL, &tok_cnt, &err) == LLMINFER_STATUS_MODEL_NOT_FOUND);
        CHECK(err != NULL);
        llminfer_error_free(err);
        err = NULL;

        CHECK(llminfer_runtime_count_tokens_json(rt, "{bad", NULL, &tok_cnt, &err) == LLMINFER_STATUS_INVALID_ARGUMENT);
        CHECK(err != NULL);
        llminfer_error_free(err);
        err = NULL;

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
        mopts.context_size = 512;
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

        /* 4b. Additive v2 C ABI: count_tokens_json, generate_ex (prefix cache, json_object, json_schema, tool_choice, chat_template_override) */
        {
            uint32_t n_toks = 0;
            const char* msgs_json = "[{\"role\":\"user\",\"content\":\"Praha je hlavni mesto.\"}]";
            const char* tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";
            CHECK(llminfer_runtime_count_tokens_json(rt, msgs_json, tools_json, &n_toks, &err) == LLMINFER_STATUS_OK);
            CHECK(n_toks > 0);

            /* Reset context and test v2 prefix cache policy Off vs SessionScoped */
            CHECK(llminfer_session_reset(rt, &err) == LLMINFER_STATUS_OK);

            llminfer_generate_v2_options_t v2 = llminfer_generate_v2_options_default();
            v2.prompt_utf8 = "Praha je hlavni a soucasne nejvetsi mesto Ceske republiky.";
            v2.is_raw_completion = true;
            v2.max_tokens = 4;
            v2.temperature = 0.0f;
            v2.session_boundary_id = "c-api-v2-boundary";
            v2.prefix_cache_policy = LLMINFER_PREFIX_CACHE_OFF;

            llminfer_generation_result_t* r_off = NULL;
            CHECK(llminfer_generate_ex(rt, &v2, NULL, NULL, NULL, &r_off, &err) == LLMINFER_STATUS_OK);
            CHECK(r_off != NULL);
            CHECK(llminfer_result_cached_tokens(r_off) == 0);
            CHECK(llminfer_result_prefix_cache_reused(r_off) == false);
            llminfer_result_free(r_off);

            v2.prefix_cache_policy = LLMINFER_PREFIX_CACHE_SESSION_SCOPED;
            llminfer_generation_result_t* r_seed = NULL;
            CHECK(llminfer_generate_ex(rt, &v2, NULL, NULL, NULL, &r_seed, &err) == LLMINFER_STATUS_OK);
            CHECK(r_seed != NULL);
            CHECK(llminfer_result_cached_tokens(r_seed) == 0);
            CHECK(llminfer_result_prefix_cache_reused(r_seed) == false);
            llminfer_result_free(r_seed);

            v2.prompt_utf8 = "Praha je hlavni a soucasne nejvetsi mesto Ceske republiky. Lezi na Vltave.";
            llminfer_generation_result_t* r_warm = NULL;
            CHECK(llminfer_generate_ex(rt, &v2, NULL, NULL, NULL, &r_warm, &err) == LLMINFER_STATUS_OK);
            CHECK(r_warm != NULL);
            CHECK(llminfer_result_cached_tokens(r_warm) > 0);
            CHECK(llminfer_result_prefix_cache_reused(r_warm) == true);
            llminfer_result_free(r_warm);

            /* response_format_json = true */
            llminfer_generate_v2_options_t v2_json = llminfer_generate_v2_options_default();
            v2_json.prompt_utf8 = "JSON:";
            v2_json.is_raw_completion = true;
            v2_json.max_tokens = 24;
            v2_json.temperature = 0.0f;
            v2_json.response_format_json = true;
            llminfer_generation_result_t* r_json = NULL;
            CHECK(llminfer_generate_ex(rt, &v2_json, NULL, NULL, NULL, &r_json, &err) == LLMINFER_STATUS_OK);
            CHECK(r_json != NULL);
            CHECK(strchr(llminfer_result_text(r_json), '{') != NULL);
            llminfer_result_free(r_json);

            /* json_schema_utf8 */
            llminfer_generate_v2_options_t v2_sch = llminfer_generate_v2_options_default();
            v2_sch.prompt_utf8 = "JSON:";
            v2_sch.is_raw_completion = true;
            v2_sch.max_tokens = 32;
            v2_sch.temperature = 0.0f;
            v2_sch.json_schema_utf8 = "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"],\"additionalProperties\":false}";
            llminfer_generation_result_t* r_sch = NULL;
            CHECK(llminfer_generate_ex(rt, &v2_sch, NULL, NULL, NULL, &r_sch, &err) == LLMINFER_STATUS_OK);
            CHECK(r_sch != NULL);
            CHECK(strstr(llminfer_result_text(r_sch), "\"ok\"") != NULL);
            llminfer_result_free(r_sch);

            /* tool_choice_json_utf8 */
            llminfer_generate_v2_options_t v2_chat = llminfer_generate_v2_options_default();
            v2_chat.prompt_utf8 = "Praha";
            v2_chat.is_raw_completion = false;
            v2_chat.max_tokens = 6;
            v2_chat.temperature = 0.0f;
            v2_chat.tools_json_utf8 = tools_json;
            v2_chat.tool_choice_json_utf8 = "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}";
            llminfer_generation_result_t* r_chat = NULL;
            CHECK(llminfer_generate_ex(rt, &v2_chat, NULL, NULL, NULL, &r_chat, &err) == LLMINFER_STATUS_OK);
            CHECK(r_chat != NULL);
            llminfer_result_free(r_chat);

            /* chat_template_override (without tools) */
            llminfer_generate_v2_options_t v2_ov = llminfer_generate_v2_options_default();
            v2_ov.prompt_utf8 = "Praha";
            v2_ov.is_raw_completion = false;
            v2_ov.max_tokens = 6;
            v2_ov.temperature = 0.0f;
            v2_ov.chat_template_override = "chatml";
            llminfer_generation_result_t* r_ov = NULL;
            CHECK(llminfer_generate_ex(rt, &v2_ov, NULL, NULL, NULL, &r_ov, &err) == LLMINFER_STATUS_OK);
            CHECK(r_ov != NULL);
            CHECK(llminfer_result_completion_tokens(r_ov) > 0);
            llminfer_result_free(r_ov);

            /* chat_template_override combined with tools returns UNSUPPORTED explicitly */
            v2_chat.chat_template_override = "chatml";
            llminfer_generation_result_t* r_unsup = NULL;
            CHECK(llminfer_generate_ex(rt, &v2_chat, NULL, NULL, NULL, &r_unsup, &err) == LLMINFER_STATUS_UNSUPPORTED);
            CHECK(r_unsup == NULL && err != NULL);
            llminfer_error_free(err);
            err = NULL;
            /* Phase IV/V additive multi-model v3 API (zero HTTP server) */
            char* models_json = NULL;
            CHECK(llminfer_models_list_json(rt, &models_json, &err) == LLMINFER_STATUS_OK);
            CHECK(models_json != NULL);
            CHECK(strstr(models_json, "\"resident\"") != NULL);
            CHECK(strstr(models_json, "\"registered\"") != NULL);
            llminfer_string_free(models_json);

            /* Register named chat model A and embedding model B via JSON */
            char reg_a[1024];
            char reg_b[1024];
            snprintf(reg_a, sizeof(reg_a),
                     "{\"id\":\"c-model-a\",\"aliases\":[\"alpha\"],\"path\":\"%s\",\"gpu_layers\":0,\"context_size\":256}",
                     model_path);
            snprintf(reg_b, sizeof(reg_b),
                     "{\"id\":\"c-model-b\",\"path\":\"%s\",\"gpu_layers\":0,\"context_size\":256,\"embeddings\":true}",
                     model_path);
            CHECK(llminfer_model_register_json(rt, reg_a, &err) == LLMINFER_STATUS_OK);
            CHECK(llminfer_model_register_json(rt, reg_b, &err) == LLMINFER_STATUS_OK);

            /* Generate against named model A via alias "alpha" using v3 options */
            llminfer_generate_v3_options_t v3 = llminfer_generate_v3_options_default();
            v3.model_id = "alpha";
            v3.prompt_utf8 = "Praha je";
            v3.is_raw_completion = true;
            v3.max_tokens = 6;
            v3.temperature = 0.0f;
            llminfer_generation_result_t* r_v3 = NULL;
            CHECK(llminfer_generate_v3(rt, &v3, NULL, NULL, NULL, &r_v3, &err) == LLMINFER_STATUS_OK);
            CHECK(r_v3 != NULL);
            CHECK(llminfer_result_completion_tokens(r_v3) > 0);
            llminfer_result_free(r_v3);

            /* Compute embeddings against named model B */
            char* emb_json = NULL;
            CHECK(llminfer_embed_json(rt, "c-model-b", "[\"Praha\"]", NULL, &emb_json, &err) == LLMINFER_STATUS_OK);
            CHECK(emb_json != NULL);
            CHECK(strstr(emb_json, "\"embeddings\"") != NULL);
            llminfer_string_free(emb_json);

            /* Unload idle named models cleanly */
            CHECK(llminfer_model_unload_named(rt, "c-model-a", &err) == LLMINFER_STATUS_OK);
            CHECK(llminfer_model_unload_named(rt, "c-model-b", &err) == LLMINFER_STATUS_OK);
        }

        CHECK(llminfer_model_unload(rt, &err) == LLMINFER_STATUS_OK);
        CHECK(!llminfer_runtime_is_ready(rt));
        llminfer_runtime_destroy(rt);
        printf("[C ABI] Real model generation + cancellation + recovery PASSED\n");
    } else {
        printf("[C ABI] Smoke checks passed (set LLMINFER_TEST_GGUF_MODEL to run real-model C ABI inference)\n");
    }
    return 0;
}
