#!/usr/bin/env python3
"""Live OASP/1.0-draft WebSocket + OpenAI HTTP conformance & multi-turn cache hit test for mistral5-serve."""
import base64
import hashlib
import json
import os
import socket
import struct
import sys
import urllib.request

HOST = os.environ.get("M5_HOST", "127.0.0.1")
PORT = int(os.environ.get("M5_PORT", "8055"))


def http_get(path):
    with urllib.request.urlopen("http://%s:%d%s" % (HOST, PORT, path), timeout=15) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def http_post(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://%s:%d%s" % (HOST, PORT, path),
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


class SimpleWS:
    def __init__(self, host, port, path="/v1/oasp/ws"):
        self.sock = socket.create_connection((host, port), timeout=180)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            "GET %s HTTP/1.1\r\n"
            "Host: %s:%d\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ) % (path, host, port, key)
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WS handshake")
            buf += chunk
        header, rest = buf.split(b"\r\n\r\n", 1)
        assert b"101 Switching Protocols" in header, header.decode("utf-8", "replace")
        self.buf = bytearray(rest)

    def _recv_exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("WS closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def send_json(self, obj):
        payload = json.dumps(obj).encode("utf-8")
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        n = len(payload)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def recv_json(self):
        while True:
            b0, b1 = self._recv_exact(2)
            op = b0 & 0x0F
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            data = self._recv_exact(ln)
            if op == 1:
                return json.loads(data.decode("utf-8"))
            if op == 8:
                raise EOFError("WS close")
            if op == 9:
                # pong
                self.sock.sendall(b"\x8a\x80\x00\x00\x00\x00")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def main():
    print("1. Checking /health, /v1/models, /v1/oasp/state...")
    st, h = http_get("/health")
    assert st == 200 and h["status"] == "ok", h
    st, m = http_get("/v1/models")
    assert st == 200 and len(m["data"]) == 1, m
    m0 = m["data"][0]
    print("   model=%s context_window=%s max_model_len=%s" % (m0["id"], m0["context_window"], m0["max_model_len"]))
    assert m0["context_window"] == 1048576 and m0["max_model_len"] == 1048576
    st, os_state = http_get("/v1/oasp/state")
    assert st == 200 and os_state["protocol"] == "oasp/1.0-draft", os_state

    print("2. Testing OASP/1.0-draft WS handshake + oasp/hello...")
    ws = SimpleWS(HOST, PORT)
    ws.send_json({"jsonrpc": "2.0", "id": 1, "method": "oasp/hello", "params": {"protocol": "oasp/1.0-draft"}})
    hello = ws.recv_json()
    assert hello["id"] == 1 and hello["result"]["protocol"] == "oasp/1.0-draft", hello
    print("   hello OK: epoch=%s" % hello["result"]["engine_epoch_id"])

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]

    print("3. Testing OASP Turn 1 (tool call) + ctx.hint + Turn 2 (continuation cache hit)...")
    ws.send_json({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "task.submit",
        "params": {
            "instructions": "You are a concise assistant. Always call get_weather when asked about weather.",
            "delta": [{"role": "user", "content": "What is the weather in Tokyo right now?"}],
            "generation": {
                "tools": tools,
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_output_tokens": 512,
            },
        },
    })
    ack = ws.recv_json()
    assert ack["id"] == 2 and "task_id" in ack["result"], ack
    deltas = []
    done1 = None
    while True:
        msg = ws.recv_json()
        p = msg.get("params", {})
        if p.get("type") == "task.delta":
            deltas.append(p)
        elif p.get("type") == "task.completed":
            done1 = p
            break
        elif p.get("type") == "task.failed":
            raise RuntimeError("Turn 1 failed: %s" % p)
    print("   Turn 1 status=%s ctx=%s usage=%s output=%s" % (
        done1["status"], done1["output_ctx_id"], done1["usage"], done1["output"]))
    ctx1 = done1["output_ctx_id"]
    assert ctx1 is not None

    # ctx.hint
    ws.send_json({"jsonrpc": "2.0", "id": 3, "method": "ctx.hint", "params": {"ctx_id": ctx1, "state": "tool_wait", "eta_ms": 60000}})
    hint_resp = ws.recv_json()
    assert hint_resp["id"] == 3 and hint_resp["result"]["ok"] is True, hint_resp

    # Turn 2: supply tool output (or follow-up user message if no tool call)
    fcs = [it for it in done1["output"] if it.get("type") == "function_call"]
    if fcs:
        delta2 = [{"type": "function_call_output", "call_id": fcs[0]["call_id"], "output": "Sunny, 22C in Tokyo."}]
    else:
        delta2 = [{"role": "user", "content": "Now give me a 5-word summary."}]

    ws.send_json({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "task.submit",
        "params": {
            "ctx_id": ctx1,
            "delta": delta2,
            "generation": {"temperature": 0.0, "max_output_tokens": 256},
        },
    })
    ack2 = ws.recv_json()
    assert ack2["id"] == 4, ack2
    done2 = None
    while True:
        msg = ws.recv_json()
        p = msg.get("params", {})
        if p.get("type") == "task.completed":
            done2 = p
            break
        elif p.get("type") == "task.failed":
            raise RuntimeError("Turn 2 failed: %s" % p)
    u2 = done2["usage"]
    cached2 = u2.get("input_tokens_details", {}).get("cached_tokens", 0)
    hit_pct = 100.0 * cached2 / max(1, u2["input_tokens"])
    print("   Turn 2 status=%s cached=%d/%d (%.1f%%) output=%s" % (
        done2["status"], cached2, u2["input_tokens"], hit_pct, done2["output"]))
    assert cached2 > 0, "Expected Turn-2 OASP cache hit!"

    print("4. Testing max_output_tokens -> status='incomplete' + output_ctx_id=null...")
    ws.send_json({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "task.submit",
        "params": {
            "instructions": "Count from 1 to 100 slowly.",
            "delta": [{"role": "user", "content": "Start counting from 1 to 100."}],
            "generation": {"reasoning_effort": "low", "temperature": 0.0, "max_output_tokens": 4},
        },
    })
    _ = ws.recv_json()
    done3 = None
    while True:
        msg = ws.recv_json()
        p = msg.get("params", {})
        if p.get("type") == "task.completed":
            done3 = p
            break
    print("   Truncated turn status=%s output_ctx_id=%s details=%s" % (
        done3["status"], done3["output_ctx_id"], done3.get("incomplete_details")))
    assert done3["status"] == "incomplete" and done3["output_ctx_id"] is None, done3

    ws.close()

    print("5. Testing OpenAI /v1/chat/completions...")
    st, r = http_post("/v1/chat/completions", {
        "model": "mistral-5-flash",
        "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
    })
    assert st == 200, r
    msg0 = r["choices"][0]["message"]
    print("   OpenAI reply: content=%r reasoning=%r usage=%s" % (
        msg0.get("content"), (msg0.get("reasoning_content") or "")[:80], r.get("usage")))

    print("=== ALL OASP/1.0-draft + OpenAI CONFORMANCE TESTS PASSED! ===")


if __name__ == "__main__":
    main()
