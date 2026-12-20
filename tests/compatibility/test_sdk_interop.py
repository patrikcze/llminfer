#!/usr/bin/env python3
"""Official OpenAI & Anthropic Python SDK interoperability test suite against live llminfer serve."""

from __future__ import annotations

import os
import sys
import json
import time
import subprocess
import tempfile
from pathlib import Path

import httpx
from openai import OpenAI
from anthropic import Anthropic


def wait_ready(base_url: str, ca_cert: str | None, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    verify = ca_cert if ca_cert else True
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/health/ready", verify=verify, timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout}s")


def discover_local_mlx_model() -> str:
    """Finds a locally cached MLX chat model via HF cache without hardcoding user paths."""
    hf_hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    if hf_hub.is_dir():
        for repo in sorted(hf_hub.glob("models--mlx-community--*")):
            snaps = repo / "snapshots"
            if snaps.is_dir():
                for snap in sorted(snaps.iterdir()):
                    if (snap / "config.json").is_file() and any(snap.glob("*.safetensors")):
                        return str(snap)
    raise RuntimeError("Set LLMINFER_SDK_TEST_MODEL to a local MLX or GGUF model path")


def main() -> int:
    llminfer_bin = os.environ.get("LLMINFER_BIN", "./build/macos-arm64-mlx-release/llminfer")
    model_path = os.environ.get("LLMINFER_SDK_TEST_MODEL") or discover_local_mlx_model()
    backend = os.environ.get("LLMINFER_SDK_TEST_BACKEND", "mlx")
    port = int(os.environ.get("LLMINFER_SDK_TEST_PORT", "18443"))
    api_key = "llminfer-sdk-interop-key-0123456789abcdef"

    with tempfile.TemporaryDirectory(prefix="llminfer_sdk_") as tmpdir:
        tmp = Path(tmpdir)
        key_file = tmp / "api.key"
        key_file.write_text(api_key + "\n")
        os.chmod(key_file, 0o600)

        cert_file = tmp / "server.crt"
        priv_file = tmp / "server.key"
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(priv_file), "-out", str(cert_file),
                "-days", "1", "-subj", "/CN=127.0.0.1",
                "-addext", "subjectAltName=IP:127.0.0.1,DNS:localhost",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        cmd = [
            llminfer_bin, "serve",
            "--model", model_path,
            "--backend", backend,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key-file", str(key_file),
            "--tls-cert", str(cert_file),
            "--tls-key", str(priv_file),
            "--metrics",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            base_url = f"https://127.0.0.1:{port}"
            wait_ready(base_url, str(cert_file))
            print(f"[OK] HTTPS server ready at {base_url}")

            http_client = httpx.Client(verify=str(cert_file), timeout=60.0)

            # 1. Official OpenAI Python SDK
            oai = OpenAI(base_url=f"{base_url}/v1", api_key=api_key, http_client=http_client)
            models = oai.models.list()
            assert len(models.data) == 1, f"Expected 1 model, got {models.data}"
            model_id = models.data[0].id
            print(f"[OK] OpenAI SDK models.list() -> {model_id}")

            # 1a. Chat Completions (non-streaming)
            chat = oai.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "What is the capital of France? One word."}],
                max_tokens=24,
                temperature=0.0,
            )
            assert "Paris" in (chat.choices[0].message.content or ""), chat
            assert chat.usage.prompt_tokens > 0 and chat.usage.completion_tokens > 0
            print(f"[OK] OpenAI SDK chat.completions (non-stream): {chat.choices[0].message.content!r}")

            # 1b. Chat Completions (streaming)
            stream_chunks = []
            with oai.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "Count from 1 to 3."}],
                max_tokens=24,
                temperature=0.0,
                stream=True,
                stream_options={"include_usage": True},
            ) as stream:
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        stream_chunks.append(chunk.choices[0].delta.content)
            assert "".join(stream_chunks).strip(), "Empty OpenAI stream"
            print(f"[OK] OpenAI SDK chat.completions (stream): {''.join(stream_chunks)!r}")

            # 1c. Chat Completions (tool calling - non-streaming + streaming deduplication)
            tools_spec = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }]
            tc_resp = oai.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "Call get_weather for Prague."}],
                tools=tools_spec,
                tool_choice="required",
                max_tokens=96,
                temperature=0.0,
            )
            assert tc_resp.choices[0].finish_reason == "tool_calls", tc_resp
            assert tc_resp.choices[0].message.tool_calls
            tc0 = tc_resp.choices[0].message.tool_calls[0]
            assert tc0.function.name == "get_weather"
            parsed_args = json.loads(tc0.function.arguments)
            assert "city" in parsed_args
            print(f"[OK] OpenAI SDK tool call preserved: {tc0.function.name}({parsed_args})")

            streamed_tc_by_idx: dict[int, dict[str, str]] = {}
            with oai.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "Call get_weather for Brno."}],
                tools=tools_spec,
                tool_choice="required",
                max_tokens=96,
                temperature=0.0,
                stream=True,
            ) as tc_stream:
                for chunk in tc_stream:
                    if not chunk.choices:
                        continue
                    tcs = chunk.choices[0].delta.tool_calls or []
                    for tc_delta in tcs:
                        entry = streamed_tc_by_idx.setdefault(tc_delta.index, {"id": "", "name": "", "args": ""})
                        if tc_delta.id:
                            assert not entry["id"], f"Duplicate tool call id for index {tc_delta.index}"
                            entry["id"] = tc_delta.id
                        if tc_delta.function and tc_delta.function.name:
                            entry["name"] += tc_delta.function.name
                        if tc_delta.function and tc_delta.function.arguments:
                            entry["args"] += tc_delta.function.arguments
            assert len(streamed_tc_by_idx) == 1, f"Expected exactly 1 streamed tool call, got {streamed_tc_by_idx}"
            assert streamed_tc_by_idx[0]["name"] == "get_weather"
            assert "city" in json.loads(streamed_tc_by_idx[0]["args"])
            print(f"[OK] OpenAI SDK tool call SSE deduplicated: {streamed_tc_by_idx[0]}")

            # 1c-2. Chat Completions structured output (json_schema)
            rf_resp = oai.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "Return JSON with city=Prague and ok=true."}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "city_check",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "ok": {"type": "boolean"},
                            },
                            "required": ["city", "ok"],
                            "additionalProperties": False,
                        },
                    },
                },
                max_tokens=48,
                temperature=0.0,
            )
            rf_obj = json.loads(rf_resp.choices[0].message.content or "")
            assert isinstance(rf_obj.get("city"), str) and isinstance(rf_obj.get("ok"), bool), rf_obj
            print(f"[OK] OpenAI SDK structured json_schema: {rf_obj}")

            # 1c-3. Legacy /v1/completions (non-streaming + SSE)
            cmpl = oai.completions.create(
                model=model_id,
                prompt="The capital of Czech Republic is",
                max_tokens=12,
                temperature=0.0,
            )
            assert cmpl.choices and cmpl.choices[0].text is not None
            cmpl_chunks = []
            with oai.completions.create(
                model=model_id,
                prompt="1, 2, 3,",
                max_tokens=8,
                temperature=0.0,
                stream=True,
                stream_options={"include_usage": True},
            ) as cstream:
                for ch in cstream:
                    if ch.choices and ch.choices[0].text:
                        cmpl_chunks.append(ch.choices[0].text)
            assert "".join(cmpl_chunks), "Empty /v1/completions SSE stream"
            print(f"[OK] OpenAI SDK /v1/completions (sync + SSE): {''.join(cmpl_chunks)!r}")

            # 1d. OpenAI Responses API (non-streaming + streaming + structured text.format)
            resp = oai.responses.create(
                model=model_id,
                input="Say hello in 3 words.",
                max_output_tokens=24,
                temperature=0.0,
            )
            assert resp.output_text.strip(), resp
            print(f"[OK] OpenAI SDK responses.create(): {resp.output_text!r}")

            resp_struct = oai.responses.create(
                model=model_id,
                input="Return JSON with status='ok'.",
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "status_obj",
                        "schema": {
                            "type": "object",
                            "properties": {"status": {"const": "ok"}},
                            "required": ["status"],
                            "additionalProperties": False,
                        },
                    }
                },
                max_output_tokens=32,
                temperature=0.0,
            )
            assert json.loads(resp_struct.output_text)["status"] == "ok", resp_struct.output_text
            print(f"[OK] OpenAI SDK responses.create(text.format=json_schema): {resp_struct.output_text!r}")

            resp_deltas = []
            with oai.responses.create(
                model=model_id,
                input="Say OK.",
                max_output_tokens=16,
                temperature=0.0,
                stream=True,
            ) as rstream:
                for ev in rstream:
                    if getattr(ev, "type", "") == "response.output_text.delta":
                        resp_deltas.append(ev.delta)
            assert "".join(resp_deltas).strip(), "Empty Responses stream"
            print(f"[OK] OpenAI SDK responses.create(stream=True): {''.join(resp_deltas)!r}")

            # 2. Official Anthropic Python SDK
            anth = Anthropic(base_url=base_url, api_key=api_key, http_client=http_client)

            # 2a. count_tokens
            tok_cnt = anth.messages.count_tokens(
                model=model_id,
                system="Be concise.",
                messages=[{"role": "user", "content": "Hello from Anthropic SDK!"}],
            )
            assert tok_cnt.input_tokens > 0
            print(f"[OK] Anthropic SDK messages.count_tokens() -> {tok_cnt.input_tokens} tokens")

            # 2b. messages.create (non-streaming)
            msg = anth.messages.create(
                model=model_id,
                max_tokens=24,
                temperature=0.0,
                system="Answer in one word.",
                messages=[{"role": "user", "content": "What is the capital of Germany?"}],
            )
            assert msg.role == "assistant"
            assert any("Berlin" in getattr(b, "text", "") for b in msg.content), msg
            assert msg.usage.input_tokens > 0 and msg.usage.output_tokens > 0
            print(f"[OK] Anthropic SDK messages.create(): {msg.content[0].text!r}")

            # 2c. messages.stream (SSE)
            anth_text = []
            with anth.messages.stream(
                model=model_id,
                max_tokens=24,
                temperature=0.0,
                messages=[{"role": "user", "content": "Reply with: pong"}],
            ) as astream:
                for text in astream.text_stream:
                    anth_text.append(text)
                final_msg = astream.get_final_message()
                assert final_msg.stop_reason in ("end_turn", "max_tokens")
            assert "".join(anth_text).strip(), "Empty Anthropic stream"
            print(f"[OK] Anthropic SDK messages.stream(): {''.join(anth_text)!r}")

            # 2d. Anthropic tool use (non-streaming + streaming deduplication + thinking toggle)
            anth_tools = [{
                "name": "get_weather",
                "description": "Get weather for a city",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }]
            anth_tool = anth.messages.create(
                model=model_id,
                max_tokens=96,
                temperature=0.0,
                tools=anth_tools,
                tool_choice={"type": "any"},
                messages=[{"role": "user", "content": "Call get_weather for Vienna."}],
            )
            assert anth_tool.stop_reason == "tool_use", anth_tool
            tool_blocks = [b for b in anth_tool.content if b.type == "tool_use"]
            assert len(tool_blocks) == 1 and tool_blocks[0].name == "get_weather"
            print(f"[OK] Anthropic SDK tool_use preserved: {tool_blocks[0].name}({tool_blocks[0].input})")

            with anth.messages.stream(
                model=model_id,
                max_tokens=96,
                temperature=0.0,
                tools=anth_tools,
                tool_choice={"type": "any"},
                messages=[{"role": "user", "content": "Call get_weather for Ostrava."}],
            ) as anth_tstream:
                final_tmsg = anth_tstream.get_final_message()
                assert final_tmsg.stop_reason == "tool_use", final_tmsg
                stream_tool_blocks = [b for b in final_tmsg.content if b.type == "tool_use"]
                assert len(stream_tool_blocks) == 1, f"Duplicate or missing tool_use in SSE: {final_tmsg.content}"
                assert stream_tool_blocks[0].name == "get_weather"
            print(f"[OK] Anthropic SDK streaming tool_use deduplicated: {stream_tool_blocks[0].input}")

            with anth.messages.stream(
                model=model_id,
                max_tokens=32,
                temperature=0.0,
                thinking={"type": "enabled", "budget_tokens": 16},
                messages=[{"role": "user", "content": "What is 3 + 4? Reply concisely."}],
            ) as anth_think_stream:
                final_think = anth_think_stream.get_final_message()
                assert final_think.content and final_think.stop_reason in ("end_turn", "max_tokens")
            print("[OK] Anthropic SDK thinking={type:'enabled'} SSE completed cleanly")

            print("\nALL OFFICIAL OPENAI & ANTHROPIC SDK INTEROP TESTS PASSED OVER HTTPS!")
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
