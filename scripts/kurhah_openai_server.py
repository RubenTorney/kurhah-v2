#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping Kurhah v2 (`kurhah-serve`) for DeepSeek-V4.1-Flash-1214.

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE & non-streaming)

Ready out of the box for OpenCode, Cursor, Cline, Continue, and curl.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class KurhahEngine:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.ready_info: dict[str, Any] = {}

        # Load tokenizer (from --tokenizer path or HF repo deepseek-ai/DeepSeek-V4.1-Flash)
        from transformers import AutoTokenizer

        tok_src = args.tokenizer or "deepseek-ai/DeepSeek-V4.1-Flash"
        print(f"[kurhah-openai] Loading tokenizer from {tok_src} ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
        self.eos_ids = []
        if self.tok.eos_token_id is not None:
            if isinstance(self.tok.eos_token_id, list):
                self.eos_ids.extend(int(x) for x in self.tok.eos_token_id)
            else:
                self.eos_ids.append(int(self.tok.eos_token_id))
        for tok_str in ("<｜end▁of▁sentence｜>", "<|eos|>", "</s>"):
            tid = self.tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid not in self.eos_ids:
                self.eos_ids.append(tid)

        cmd = [
            args.bin,
            args.model,
            "--max-cells", str(args.max_cells),
            "--ram-headroom-gib", str(args.ram_headroom_gib),
            "--arena-drop-cache", "1",
            "--disk-swapin", "1",
            "--disk-promote", "1",
            "--disk-ring", str(args.disk_ring),
            "--prefill-min", str(args.prefill_min),
            "--stage-rows", str(args.stage_rows),
        ]
        if args.tarkh_experts:
            cmd += ["--tarkh-experts", args.tarkh_experts]
        if args.profile:
            cmd += ["--profile", args.profile]
        if args.split_gpu > 0:
            cmd += ["--ds-split-gpu", str(args.split_gpu)]
        if args.dspark_gguf:
            cmd += ["--ds-dspark-gguf", args.dspark_gguf]
        if args.engram_file:
            for ef in args.engram_file:
                cmd += ["--engram-file", ef]

        print("[kurhah-openai] Launching:", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            ev = json.loads(line)
            if ev.get("event") == "ready":
                self.ready_info = ev
                print(
                    f"[kurhah-openai] READY: slots={ev.get('cache_slots')} "
                    f"(gpu0={ev.get('cache_slots_gpu0', '?')}, gpu1={ev.get('cache_slots_gpu1', '?')}) "
                    f"vram_used={ev.get('vram_used', 0)/(1024**3):.2f} GiB",
                    flush=True,
                )
                return
            if ev.get("event") == "error":
                raise RuntimeError(f"kurhah-serve failed to start: {ev.get('message')}")
        raise RuntimeError("kurhah-serve exited before emitting ready event")

    def encode_messages(self, messages: list[dict[str, Any]], enable_thinking: bool = False) -> list[int]:
        try:
            ids = self.tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            elif not isinstance(ids, list):
                ids = ids["input_ids"]
            return [int(x) for x in ids]
        except Exception:
            text = ""
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                text += f"<|{role}|>\n{content}\n"
            text += "<|assistant|>\n"
            return [int(x) for x in self.tok.encode(text)]

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        enable_thinking: bool = False,
        on_delta=None,
    ) -> dict[str, Any]:
        ids = self.encode_messages(messages, enable_thinking=enable_thinking)
        req: dict[str, Any] = {
            "ids": ids,
            "max_new": int(max_tokens),
            "stop": self.eos_ids,
            "reset": True,
            "temp": float(temperature),
            "top_p": float(top_p),
        }
        gen_ids: list[int] = []
        emitted_text = ""
        finish_reason = "length"
        t0 = time.monotonic()
        t_first = None

        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()

            for line in self.proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                ev = json.loads(line)
                et = ev.get("event")
                if et == "token":
                    phase = ev.get("phase")
                    is_first_gen = (phase == "prompt" and int(ev.get("pos", -1)) == len(ids) - 1)
                    if phase != "gen" and not is_first_gen:
                        continue
                    tid = int(ev["out"])
                    if tid in self.eos_ids or len(gen_ids) >= int(max_tokens):
                        continue
                    if t_first is None:
                        t_first = time.monotonic()
                    gen_ids.append(tid)
                    full_now = self.tok.decode(gen_ids, skip_special_tokens=True)
                    if len(full_now) > len(emitted_text):
                        delta = full_now[len(emitted_text):]
                        emitted_text = full_now
                        if on_delta is not None:
                            on_delta(delta)
                elif et == "done":
                    reason = ev.get("reason", "stop")
                    finish_reason = "stop" if reason == "stop" else "length"
                    break
                elif et == "error":
                    raise RuntimeError(ev.get("message", "unknown engine error"))

        t1 = time.monotonic()
        gen_s = max(1e-6, t1 - (t_first or t0))
        return {
            "text": emitted_text,
            "finish_reason": finish_reason,
            "prompt_tokens": len(ids),
            "completion_tokens": len(gen_ids),
            "tg_tps": len(gen_ids) / gen_s if gen_ids else 0.0,
        }


def make_handler(engine: KurhahEngine, model_alias: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % a}\n")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                return self._send_json(200, {"status": "ok", "model": model_alias, "ready": engine.ready_info})
            if self.path in ("/v1/models", "/models"):
                return self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_alias,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "kurhah-v2",
                    }],
                })
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                return self._send_json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            stream = bool(body.get("stream", False))
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_chunk(delta: dict[str, Any], fin: str | None = None) -> None:
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                send_chunk({"role": "assistant"})
                res = engine.generate(
                    messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                    on_delta=lambda txt: send_chunk({"content": txt}),
                )
                send_chunk({}, fin=res["finish_reason"])
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                res = engine.generate(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_alias,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": res["text"]},
                        "finish_reason": res["finish_reason"],
                    }],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "timings": {"predicted_per_second": round(res["tg_tps"], 2)},
                })

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Kurhah v2 OpenAI-compatible HTTP server (DeepSeek-V4.1-Flash-1214)")
    ap.add_argument("--bin", default="./build/kurhah-serve", help="Path to kurhah-serve binary")
    ap.add_argument("--model", required=True, help="Path to DeepSeek-V4.1-Flash-1214 base GGUF (shard 1)")
    ap.add_argument("--tarkh-experts", default="", help="Path to TKEX0001 v2 .tkex (shard 0; auto-opens .shard1..N)")
    ap.add_argument("--profile", default="", help="Path to deepseek41-flash-1214-native.chrp")
    ap.add_argument("--dspark-gguf", "--ds-dspark-gguf", dest="dspark_gguf", default="", help="Optional DSpark-5 Q8_0 speculative draft GGUF")
    ap.add_argument("--engram-file", action="append", default=[], help="Optional external Engram GGUF file(s)")
    ap.add_argument("--tokenizer", default="", help="Local tokenizer dir or HF repo id")
    ap.add_argument("--split-gpu", "--ds-split-gpu", dest="split_gpu", type=int, default=20, help="Dual-GPU layer split (20 for 2x3090, 0 for 1xGPU)")
    ap.add_argument("--max-cells", type=int, default=65536)
    ap.add_argument("--stage-rows", type=int, default=5)
    ap.add_argument("--disk-ring", type=int, default=192)
    ap.add_argument("--ram-headroom-gib", type=int, default=8)
    ap.add_argument("--prefill-min", type=int, default=1024)
    ap.add_argument("--model-alias", default="deepseek-v4.1-flash-kurhah")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    engine = KurhahEngine(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.model_alias))
    print(f"[kurhah-openai] Listening on http://{args.host}:{args.port}/v1 (model={args.model_alias})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.proc.terminate()


if __name__ == "__main__":
    main()
