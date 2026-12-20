// Minimal Go/CGO embedding example for LLMinfer's experimental C ABI (zero HTTP server).
//
// Build & run from the repository root after building with -DLLMINFER_BUILD_C_API=ON:
//   cd examples/go-cgo
//   CGO_LDFLAGS="-L../../build/macos-arm64-core-only-release -lllminfer -Wl,-rpath,../../build/macos-arm64-core-only-release" \
//     go run . -model /path/to/model.gguf -prompt "Praha je" -raw
package main

/*
#cgo CFLAGS: -I../../include
#include <stdlib.h>
#include "llminfer/c_api.h"

extern bool goStreamCallback(llminfer_event_t* ev, void* user_data);

static inline bool c_event_trampoline(const llminfer_event_t* ev, void* user_data) {
    return goStreamCallback((llminfer_event_t*)ev, user_data);
}

static inline llminfer_status_t c_generate_bridge(
    llminfer_runtime_t* rt,
    const llminfer_generate_options_t* opts,
    llminfer_cancel_token_t* cancel,
    void* user_data,
    llminfer_generation_result_t** out_res,
    llminfer_error_t** out_err) {
    return llminfer_generate(rt, opts, cancel, c_event_trampoline, user_data, out_res, out_err);
}

static inline llminfer_status_t c_generate_ex_bridge(
    llminfer_runtime_t* rt,
    const llminfer_generate_v2_options_t* opts,
    llminfer_cancel_token_t* cancel,
    void* user_data,
    llminfer_generation_result_t** out_res,
    llminfer_error_t** out_err) {
    return llminfer_generate_ex(rt, opts, cancel, c_event_trampoline, user_data, out_res, out_err);
}
*/
import "C"

import (
	"flag"
	"fmt"
	"os"
	"runtime/cgo"
	"unsafe"
)

type streamHandler struct {
	deltas      int
	cancelAfter int
	cancelTok   *C.llminfer_cancel_token_t
}

//export goStreamCallback
func goStreamCallback(ev *C.llminfer_event_t, userData unsafe.Pointer) C.bool {
	h := cgo.Handle(userData).Value().(*streamHandler)
	if ev._type == C.LLMINFER_EVENT_TEXT_DELTA && ev.text_len > 0 {
		chunk := C.GoStringN(ev.text_utf8, C.int(ev.text_len))
		fmt.Print(chunk)
		h.deltas++
		if h.cancelAfter > 0 && h.deltas >= h.cancelAfter && h.cancelTok != nil {
			C.llminfer_cancel_token_cancel(h.cancelTok)
			return C.bool(false)
		}
	}
	return C.bool(true)
}

func checkErr(st C.llminfer_status_t, err *C.llminfer_error_t, op string) {
	if st != C.LLMINFER_STATUS_OK {
		msg := "unknown error"
		if err != nil {
			msg = C.GoString(C.llminfer_error_message(err))
			C.llminfer_error_free(err)
		}
		fmt.Fprintf(os.Stderr, "[go-cgo] %s failed (status=%d): %s\n", op, int(st), msg)
		os.Exit(1)
	}
	if err != nil {
		C.llminfer_error_free(err)
	}
}

func main() {
	modelPath := flag.String("model", "", "Path to local GGUF or MLX model")
	prompt := flag.String("prompt", "Explain TCP in one sentence.", "Prompt text")
	raw := flag.Bool("raw", false, "Use raw completion mode (skip chat template)")
	gpuLayers := flag.Int("gpu-layers", 0, "GPU layers (-1 = all, 0 = CPU)")
	maxTokens := flag.Int("max-tokens", 24, "Max tokens to generate")
	testCancel := flag.Bool("test-cancel", true, "Run mid-generation cancellation + recovery check")
	testV2 := flag.Bool("test-v2", true, "Exercise v2 C ABI options, count_tokens_json, and prefix cache accessors")
	flag.Parse()

	if *modelPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: go run . -model /path/to/model.gguf [-prompt ...] [-raw]")
		os.Exit(2)
	}

	fmt.Printf("[go-cgo] Embedded libllminfer v%s (C ABI 0x%08x, zero HTTP server)\n",
		C.GoString(C.llminfer_library_version()), uint32(C.llminfer_abi_version()))

	ropts := C.llminfer_runtime_options_default()
	var rt *C.llminfer_runtime_t
	var cerr *C.llminfer_error_t
	checkErr(C.llminfer_runtime_create(&ropts, &rt, &cerr), cerr, "runtime_create")
	defer C.llminfer_runtime_destroy(rt)

	cModel := C.CString(*modelPath)
	defer C.free(unsafe.Pointer(cModel))
	mopts := C.llminfer_model_options_default()
	mopts.gpu_layers = C.int32_t(*gpuLayers)
	mopts.context_size = 512
	checkErr(C.llminfer_model_load(rt, cModel, &mopts, &cerr), cerr, "model_load")
	defer func() {
		var uerr *C.llminfer_error_t
		C.llminfer_model_unload(rt, &uerr)
		if uerr != nil {
			C.llminfer_error_free(uerr)
		}
	}()

	// 1. Live streamed generation
	cPrompt := C.CString(*prompt)
	defer C.free(unsafe.Pointer(cPrompt))
	cBoundary := C.CString("go-cgo-example")
	defer C.free(unsafe.Pointer(cBoundary))

	gopts := C.llminfer_generate_options_default()
	gopts.prompt_utf8 = cPrompt
	gopts.prompt_len = C.size_t(len(*prompt))
	gopts.session_boundary_id = cBoundary
	gopts.is_raw_completion = C.bool(*raw)
	gopts.max_tokens = C.int32_t(*maxTokens)
	gopts.temperature = 0.0

	handler := &streamHandler{}
	h := cgo.NewHandle(handler)
	defer h.Delete()

	var res *C.llminfer_generation_result_t
	fmt.Print("[go-cgo] Stream: ")
	checkErr(C.c_generate_bridge(rt, &gopts, nil, unsafe.Pointer(h), &res, &cerr), cerr, "generate")
	fmt.Printf("\n[go-cgo] Completed: prompt=%d completion=%d speed=%.1f tok/s\n",
		uint32(C.llminfer_result_prompt_tokens(res)),
		uint32(C.llminfer_result_completion_tokens(res)),
		float64(C.llminfer_result_gen_tok_per_sec(res)))
	C.llminfer_result_free(res)

	// 2. Cooperative cancellation & recovery
	if *testCancel {
		ctok := C.llminfer_cancel_token_create()
		defer C.llminfer_cancel_token_destroy(ctok)

		gopts.max_tokens = 64
		cancelHandler := &streamHandler{cancelAfter: 2, cancelTok: ctok}
		ch := cgo.NewHandle(cancelHandler)
		defer ch.Delete()

		var cres *C.llminfer_generation_result_t
		fmt.Print("[go-cgo] Cancel test stream: ")
		st := C.c_generate_bridge(rt, &gopts, ctok, unsafe.Pointer(ch), &cres, &cerr)
		fmt.Println()
		if st != C.LLMINFER_STATUS_CANCELLED {
			fmt.Fprintf(os.Stderr, "[go-cgo] expected CANCELLED (7), got %d\n", int(st))
			os.Exit(1)
		}
		if cerr != nil {
			C.llminfer_error_free(cerr)
			cerr = nil
		}

		// Follow-up recovery generation
		gopts.max_tokens = 8
		recHandler := &streamHandler{}
		rh := cgo.NewHandle(recHandler)
		defer rh.Delete()
		fmt.Print("[go-cgo] Post-cancel recovery stream: ")
		checkErr(C.c_generate_bridge(rt, &gopts, nil, unsafe.Pointer(rh), &res, &cerr), cerr, "recovery generate")
		fmt.Printf("\n[go-cgo] Recovery OK (%d tokens)\n", uint32(C.llminfer_result_completion_tokens(res)))
		C.llminfer_result_free(res)
	}

	// 3. Additive v2 C ABI: count_tokens_json, generate_ex (prefix cache + json_schema), and cache accessors
	if *testV2 {
		cMsgs := C.CString(`[{"role":"user","content":"Praha je hlavni mesto Ceske republiky."}]`)
		defer C.free(unsafe.Pointer(cMsgs))
		var tokCount C.uint32_t
		checkErr(C.llminfer_runtime_count_tokens_json(rt, cMsgs, nil, &tokCount, &cerr), cerr, "count_tokens_json")
		fmt.Printf("[go-cgo] count_tokens_json: %d tokens\n", uint32(tokCount))

		checkErr(C.llminfer_session_reset(rt, &cerr), cerr, "session_reset")

		cSeed := C.CString("Praha je hlavni a soucasne nejvetsi mesto Ceske republiky.")
		defer C.free(unsafe.Pointer(cSeed))
		cFollow := C.CString("Praha je hlavni a soucasne nejvetsi mesto Ceske republiky. Lezi na Vltave.")
		defer C.free(unsafe.Pointer(cFollow))
		cV2Boundary := C.CString("go-cgo-v2-cache")
		defer C.free(unsafe.Pointer(cV2Boundary))

		v2 := C.llminfer_generate_v2_options_default()
		v2.prompt_utf8 = cSeed
		v2.is_raw_completion = C.bool(true)
		v2.session_boundary_id = cV2Boundary
		v2.prefix_cache_policy = C.LLMINFER_PREFIX_CACHE_SESSION_SCOPED
		v2.max_tokens = 4
		v2.temperature = 0.0

		var rSeed *C.llminfer_generation_result_t
		checkErr(C.llminfer_generate_ex(rt, &v2, nil, nil, nil, &rSeed, &cerr), cerr, "generate_ex seed")
		C.llminfer_result_free(rSeed)

		v2.prompt_utf8 = cFollow
		var rWarm *C.llminfer_generation_result_t
		warmHandler := &streamHandler{}
		wh := cgo.NewHandle(warmHandler)
		defer wh.Delete()
		fmt.Print("[go-cgo] v2 warm stream: ")
		checkErr(C.c_generate_ex_bridge(rt, &v2, nil, unsafe.Pointer(wh), &rWarm, &cerr), cerr, "generate_ex warm")
		fmt.Printf("\n[go-cgo] v2 cache: cached_tokens=%d reused=%v\n",
			uint32(C.llminfer_result_cached_tokens(rWarm)),
			bool(C.llminfer_result_prefix_cache_reused(rWarm)))
		if !bool(C.llminfer_result_prefix_cache_reused(rWarm)) || uint32(C.llminfer_result_cached_tokens(rWarm)) == 0 {
			fmt.Fprintln(os.Stderr, "[go-cgo] expected v2 prefix cache reuse on warm continuation")
			os.Exit(1)
		}
		C.llminfer_result_free(rWarm)
	}
}
