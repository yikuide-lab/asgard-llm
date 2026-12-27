#!/usr/bin/env python3
"""Asgard-LLM V3 Zero-Dependency OpenAI-Compatible Endosymbiotic Server & CLI.

Serves a frozen HuggingFace Base Core with hot-swappable LoRA plasmids and B1-ZeroLag Token-0
auto-routing using only Python's standard library (`http.server`) + `torch`/`transformers`/`safetensors`.

Endpoints:
  - `GET  /health`               : Runtime status, VRAM footprint, active plasmid, SHA-256 integrity.
  - `GET  /v1/models`            : Exposes `asgard-auto`, `__base_core__`, and all loaded plasmids.
  - `POST /v1/chat/completions`  : OpenAI-compatible Chat Completions with `asgard_telemetry`.
  - `POST /v1/asgard/switch`     : Manual O(1) plasmid switch or dormancy (`__base_core__`).

Examples:
  # One-shot CLI inference:
  python3 scripts/asgard_serve.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
      --plasmid code=runs/p1b_t4_v4/cum/lora_gen_3 --prompt "Write a Python prime sieve."

  # Start OpenAI-compatible local server:
  python3 scripts/asgard_serve.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
      --plasmid code=runs/p1b_t4_v4/cum/lora_gen_3 --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

MAX_REQUEST_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB request payload guard

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from asgard_runtime import (  # noqa: E402
    AUTO_ROUTE_ID,
    BASE_CORE_ID,
    AsgardEndosymbioticRuntime,
    SerializableB1ZeroLagRouter,
)


def parse_plasmid_specs(specs: List[str]) -> List[Tuple[str, str]]:
    """
    @brief Parse CLI `--plasmid name=/path/to/adapter` arguments into validated `(name, path)` pairs.
    @param specs [IN] Raw CLI `--plasmid` strings.
    @invariant Raises ValueError on malformed entries missing `=`.
    """
    out: List[Tuple[str, str]] = []
    for item in specs:
        if "=" not in item:
            raise ValueError(f"Invalid --plasmid spec '{item}'; expected 'name=/path/to/adapter_dir'.")
        name, path = item.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


def build_http_handler(runtime: AsgardEndosymbioticRuntime):
    """
    @brief Bind a `BaseHTTPRequestHandler` class to a live `AsgardEndosymbioticRuntime` instance.
    @param runtime [IN] Initialized, thread-safe endosymbiotic runtime.
    @invariant Never mutates base weights; all generation calls serialize cleanly via `runtime._lock`.
    """

    class AsgardHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Structured concise logging to stderr
            sys.stderr.write(f"[asgard_serve] {self.address_string()} - {format % args}\n")

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_REQUEST_BODY_BYTES:
                raise ValueError(f"Request Content-Length {length} out of allowed bounds [0, {MAX_REQUEST_BODY_BYTES}].")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object.")
            return parsed

        def do_GET(self) -> None:
            parsed_url = urllib.parse.urlsplit(self.path)
            route_path = parsed_url.path
            query = urllib.parse.parse_qs(parsed_url.query)

            if route_path == "/health":
                snap = runtime.status_snapshot()
                live_verify = query.get("verify", ["0"])[0].lower() in ("1", "true", "yes")
                snap["base_integrity"] = runtime.verify_base_integrity() if live_verify else runtime.get_cached_integrity()
                snap["integrity_mode"] = "live_sha256" if live_verify else "cached"
                self._send_json(HTTPStatus.OK, snap)
                return

            if route_path == "/v1/models":
                now = int(time.time())
                model_ids = [AUTO_ROUTE_ID, BASE_CORE_ID] + sorted(runtime.plasmids.keys())
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [{"id": mid, "object": "model", "created": now, "owned_by": "asgard-llm-v3"} for mid in model_ids],
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {route_path}"})

        def do_POST(self) -> None:
            route_path = urllib.parse.urlsplit(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return

            if route_path == "/v1/asgard/switch":
                target = body.get("plasmid", BASE_CORE_ID)
                try:
                    sw_ms = runtime.switch_plasmid(target)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "active_plasmid": runtime.dispatch_state.active_plasmid or BASE_CORE_ID,
                            "switch_ms": round(sw_ms, 5),
                        },
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if route_path == "/v1/asgard/visual_step":
                vis_feats = body.get("visual_features")
                if not isinstance(vis_feats, list) or not vis_feats:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'visual_features' must be a non-empty numeric 1D or 2D list."})
                    return
                qry_feats = body.get("query_features")
                reset_flag = bool(body.get("reset", False))
                try:
                    dec = runtime.step_visual_monitor(vis_feats, query_feats=qry_feats, reset=reset_flag)
                    self._send_json(HTTPStatus.OK, dec)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if route_path == "/v1/chat/completions":
                if bool(body.get("stream", False)):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "SSE streaming (stream=true) is not supported; pass stream=false."},
                    )
                    return

                messages = body.get("messages") or []
                if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'messages' must be a non-empty list of role/content objects."})
                    return

                # Preserve full multi-turn history for generation; extract latest user message for Token-0 routing
                user_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
                route_prompt = user_msgs[-1] if user_msgs else str(messages[-1].get("content", ""))

                req_model = str(body.get("model", AUTO_ROUTE_ID))
                try:
                    max_tokens = int(body.get("max_tokens", 256))
                    temperature = float(body.get("temperature", 0.0))
                    top_p = float(body.get("top_p", 0.95))
                    best_of_n = int(body.get("best_of_n", body.get("asgard_best_of_n", 1)))
                    audit_mode = str(body.get("audit_mode", body.get("asgard_audit_mode", "frozen_core")))
                except (TypeError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid numeric parameter: {exc}"})
                    return
                if max_tokens < 1 or max_tokens > 8192:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"max_tokens must be in [1, 8192], got {max_tokens}"})
                    return
                if temperature < 0.0 or temperature > 2.0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"temperature must be in [0.0, 2.0], got {temperature}"})
                    return
                if top_p <= 0.0 or top_p > 1.0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"top_p must be in (0.0, 1.0], got {top_p}"})
                    return
                if best_of_n < 1 or best_of_n > 16:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"best_of_n must be in [1, 16], got {best_of_n}"})
                    return
                if audit_mode not in ("frozen_core", "active", "hybrid"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"audit_mode must be 'frozen_core', 'active', or 'hybrid', got '{audit_mode}'"})
                    return

                try:
                    res = runtime.generate(
                        prompt=route_prompt,
                        plasmid=req_model,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        messages=messages,
                        best_of_n=best_of_n,
                        top_p=top_p,
                        audit_mode=audit_mode,
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": res.selected_plasmid,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res.text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.tokens_generated,
                            "total_tokens": res.prompt_tokens + res.tokens_generated,
                        },
                        "asgard_telemetry": {
                            "requested_plasmid": res.requested_plasmid,
                            "selected_plasmid": res.selected_plasmid,
                            "route_margin": res.route_margin,
                            "ood_surprise": res.ood_surprise,
                            "route_scores": res.route_scores,
                            "route_ms": res.route_ms,
                            "switch_ms": res.switch_ms,
                            "gen_ms": res.gen_ms,
                            "tok_per_sec": res.tok_per_sec,
                            "best_of_n": res.best_of_n,
                            "audit_mode": res.audit_mode,
                            "audit_ms": res.audit_ms,
                            "audit_selected_index": res.audit_selected_index,
                            "audit_scores": res.audit_scores,
                        },
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {route_path}"})

    return AsgardHTTPHandler


def _self_test() -> None:
    """
    @brief Deterministic CPU HTTP smoke test verifying `/health` (cached & `?verify=1`), `/v1/models`,
           `/v1/asgard/switch`, multi-turn `assistant` history preservation, and `stream=true` HTTP 400 rejection.
    @invariant Zero external downloads; runs on ephemeral localhost port bypassing environment proxies.
    """
    captured_prompts: List[str] = []

    class _StubBlock(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)

    class _StubLM(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(64, d)
            self.model.layers = nn.ModuleList([_StubBlock(d)])
            self.lm_head = nn.Linear(d, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
            h = self.model.embed(input_ids)
            h = self.model.layers[0].self_attn.q_proj(h)
            logits = self.lm_head(h)
            # Strongly favor token 9 over 7/8 so Frozen-Core Self-Audit selection is deterministic
            logits = logits.clone()
            logits[..., 9] += 8.0
            return type("Out", (), {"logits": logits})()

        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, num_return_sequences: int = 1, **_kw: Any) -> torch.Tensor:
            n_seq = int(num_return_sequences)
            rows = []
            tok_choices = [7, 9, 8]
            for i in range(n_seq):
                tok_id = tok_choices[i % len(tok_choices)]
                tail = torch.full((input_ids.shape[0], min(max_new_tokens, 3)), tok_id, dtype=torch.long, device=input_ids.device)
                rows.append(torch.cat([input_ids, tail], dim=1))
            return torch.cat(rows, dim=0)

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 1
        chat_template = "stub"

        def apply_chat_template(self, msgs: List[Dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            rendered = " | ".join(f"{m['role']}={m['content']}" for m in msgs)
            captured_prompts.append(rendered)
            return rendered

        def __call__(self, text: str, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
            ids = torch.tensor([[2, 3, 4]], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return f"ok:{int(ids.numel())}"

    rt = AsgardEndosymbioticRuntime(_StubLM(), _StubTok(), model_id="stub-cpu", target_suffixes=("q_proj",))
    px = next(iter(rt.proxies.values()))
    rt.register_plasmid_factors("code_stub", {px.module_name: (torch.zeros(16, 2), torch.zeros(2, 16))}, scaling=1.0)

    srv = start_server(rt, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    def _req(path: str, body: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        if body is None:
            r = urllib.request.Request(base + path, method="GET")
        else:
            r = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with opener.open(r, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    try:
        st, h1 = _req("/health")
        assert st == 200 and h1["integrity_mode"] == "cached" and h1["base_integrity"]["integrity_ok"] is True
        st, h2 = _req("/health?verify=1")
        assert st == 200 and h2["integrity_mode"] == "live_sha256" and h2["base_integrity"]["integrity_ok"] is True

        st, m = _req("/v1/models")
        assert st == 200 and "code_stub" in [x["id"] for x in m["data"]]

        st, sw = _req("/v1/asgard/switch", {"plasmid": "code_stub"})
        assert st == 200 and sw["active_plasmid"] == "code_stub"

        # Verify full multi-turn history (including assistant turn) reaches chat template intact
        st, chat = _req(
            "/v1/chat/completions",
            {
                "model": "code_stub",
                "messages": [
                    {"role": "system", "content": "SYS_RULE"},
                    {"role": "user", "content": "TURN_1"},
                    {"role": "assistant", "content": "ASSISTANT_MEMO"},
                    {"role": "user", "content": "TURN_2"},
                ],
                "max_tokens": 8,
            },
        )
        assert st == 200 and chat["choices"][0]["message"]["content"] == "ok:3"
        assert "ood_surprise" in chat["asgard_telemetry"]
        assert captured_prompts and "assistant=ASSISTANT_MEMO" in captured_prompts[-1] and "user=TURN_1" in captured_prompts[-1]

        # Verify Gate J2/J3 Self-Audit (`best_of_n=3`, `frozen_core` & `hybrid`) picks favored candidate idx=1 & restores plasmid
        for amode in ("frozen_core", "hybrid"):
            st_bon, chat_bon = _req(
                "/v1/chat/completions",
                {
                    "model": "code_stub",
                    "messages": [{"role": "user", "content": "best of 3 check"}],
                    "max_tokens": 8,
                    "best_of_n": 3,
                    "audit_mode": amode,
                },
            )
            assert st_bon == 200
            tel_bon = chat_bon["asgard_telemetry"]
            assert tel_bon["best_of_n"] == 3 and tel_bon["audit_mode"] == amode and tel_bon["audit_selected_index"] == 1
            assert len(tel_bon["audit_scores"]) == 3 and rt.dispatch_state.active_plasmid == "code_stub"

        # Verify stream=true, invalid max_tokens, invalid best_of_n, and invalid audit_mode return HTTP 400
        st_s, _ = _req("/v1/chat/completions", {"model": "code_stub", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        assert st_s == 400, f"Expected 400 for stream=true, got {st_s}"
        st_m, _ = _req("/v1/chat/completions", {"model": "code_stub", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0})
        assert st_m == 400, f"Expected 400 for max_tokens=0, got {st_m}"
        st_b, _ = _req("/v1/chat/completions", {"model": "code_stub", "messages": [{"role": "user", "content": "hi"}], "best_of_n": 0})
        assert st_b == 400, f"Expected 400 for best_of_n=0, got {st_b}"
        st_a, _ = _req("/v1/chat/completions", {"model": "code_stub", "messages": [{"role": "user", "content": "hi"}], "audit_mode": "invalid"})
        assert st_a == 400, f"Expected 400 for invalid audit_mode, got {st_a}"

        # Verify Gate J4 /v1/asgard/visual_step (400 when unattached, 200 selective trigger when attached)
        st_v0, _ = _req("/v1/asgard/visual_step", {"visual_features": [1.0, 0.0, 0.0, 0.0]})
        assert st_v0 == 400, f"Expected 400 when visual_monitor unattached, got {st_v0}"
        from asgard_jepa_j4 import SelectiveVisualMonitor

        rt.attach_visual_monitor(SelectiveVisualMonitor(mode="raw_visual_mean", threshold=0.25, ema_alpha=0.65))
        st_v1, vd0 = _req("/v1/asgard/visual_step", {"visual_features": [1.0, 0.0, 0.0, 0.0], "reset": True})
        st_v2, vd1 = _req("/v1/asgard/visual_step", {"visual_features": [0.99, 0.02, 0.0, 0.0]})
        st_v3, vd2 = _req("/v1/asgard/visual_step", {"visual_features": [0.0, 1.0, 0.0, 0.0]})
        assert st_v1 == 200 and vd0["should_decode"] is True and vd0["frame_index"] == 0
        assert st_v2 == 200 and vd1["should_decode"] is False
        assert st_v3 == 200 and vd2["should_decode"] is True and vd2["decodes_so_far"] == 2
        st_h3, h3 = _req("/health")
        assert st_h3 == 200 and h3["visual_monitor"]["frames_seen"] == 3
    finally:
        srv.shutdown()
        srv.server_close()

    print("[Gate 4-HTTP PASS] /health (cached + ?verify=1), /v1/models, /v1/asgard/switch, /v1/asgard/visual_step, multi-turn assistant history, best_of_n self-audit & 400 guards verified.")


def start_server(runtime: AsgardEndosymbioticRuntime, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """
    @brief Instantiate a `ThreadingHTTPServer` bound to `host:port` for the given runtime.
    @param runtime [IN] Initialized `AsgardEndosymbioticRuntime`.
    @invariant Passing `port=0` allocates an OS ephemeral port cleanly for automated tests.
    """
    handler_cls = build_http_handler(runtime)
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def main() -> int:
    """
    @brief CLI entrypoint for local one-shot generation or OpenAI-compatible HTTP serving.
    @invariant Returns exit code 0 on clean completion or graceful KeyboardInterrupt.
    """
    parser = argparse.ArgumentParser(description="Asgard-LLM V3 Endosymbiotic Local Server & CLI")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU HTTP server self-test and exit")
    parser.add_argument("--model", default="", help="Frozen base model ID or local path")
    parser.add_argument("--plasmid", action="append", default=[], help="Load plasmid as name=/path/to/lora_dir (repeatable)")
    parser.add_argument("--router", default="", help="Optional path to saved SerializableB1ZeroLagRouter JSON")
    parser.add_argument("--visual-monitor-mode", choices=["none", "raw_visual_mean", "vljepa_bridge"], default="none")
    parser.add_argument("--visual-bridge", default="", help="Optional path to Gate J4 gate_j4_vljepa_bridge.pt")
    parser.add_argument("--visual-threshold", type=float, default=None, help="Optional override for selective threshold tau")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default=None, help="Target device (default: cuda if available else cpu)")
    parser.add_argument("--prompt", default="", help="Run single CLI generation instead of HTTP server")
    parser.add_argument("--active", default=AUTO_ROUTE_ID, help="Plasmid for --prompt mode (default: asgard-auto)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return 0
    if not args.model:
        parser.error("--model is required unless --self-test is set.")

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    rt = AsgardEndosymbioticRuntime.from_pretrained(args.model, torch_dtype=dt_map[args.dtype], device=args.device)
    for pname, pdir in parse_plasmid_specs(args.plasmid):
        entry = rt.load_plasmid(pname, pdir)
        print(f"[Vault] Loaded plasmid '{entry.name}' ({entry.num_layers} layers, r={entry.min_rank}..{entry.max_rank}, sha256={entry.sha256[:12]}...)", flush=True)

    if args.router:
        rt.router = SerializableB1ZeroLagRouter.load(args.router)
        print(f"[Router] Loaded B1-ZeroLag router domains={rt.router.domain_names}", flush=True)

    if args.visual_monitor_mode != "none":
        from asgard_jepa_j4 import SelectiveVisualMonitor

        if args.visual_monitor_mode == "vljepa_bridge":
            if not args.visual_bridge:
                parser.error("--visual-bridge is required when --visual-monitor-mode=vljepa_bridge")
            mon = SelectiveVisualMonitor.from_bridge_checkpoint(
                args.visual_bridge, device=args.device, threshold=args.visual_threshold, mode="vljepa_bridge"
            )
        else:
            mon = SelectiveVisualMonitor(
                mode="raw_visual_mean",
                threshold=0.163224 if args.visual_threshold is None else float(args.visual_threshold),
            )
        mon_st = rt.attach_visual_monitor(mon)
        print(f"[VisualMonitor] Attached {mon_st}", flush=True)

    if args.prompt:
        res = rt.generate(args.prompt, plasmid=args.active, max_new_tokens=args.max_tokens)
        print(json.dumps({
            "selected_plasmid": res.selected_plasmid,
            "route_ms": res.route_ms,
            "switch_ms": res.switch_ms,
            "tok_per_sec": res.tok_per_sec,
            "text": res.text,
        }, indent=2, ensure_ascii=False))
        return 0

    srv = start_server(rt, host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    print(f"[asgard_serve] Listening on http://{args.host}:{actual_port} | base={args.model} | plasmids={sorted(rt.plasmids.keys())}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[asgard_serve] Shutting down cleanly.", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
