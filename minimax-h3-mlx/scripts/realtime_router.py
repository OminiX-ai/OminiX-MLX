#!/usr/bin/env python3
"""
Unified Dual-Track Real-Time Video+Audio + FL2VA I2V Router powered by live DeepSeek-V4.1-Flash.

Routes requests across BOTH 4-Mac Apple Silicon real-time engines:
  - Track 1 (`cinema_realtime` / `i2v` -> h3-daemon :8021):
      MiniMax-H3 33B FL2VA (T2V + pixel-locked First/Last-Frame I2V) + pi-H3 DWD + Sol-Attn + W8A8 NAX
      + Dual-ANE CoreML SPAN-2x Neural SR -> 1792x1024 (`hd_1080p`) / 1536x896 (`realtime_hd`) with 32 kHz stereo audio.
  - Studio Director (`studio_director` -> h3_director.py):
      Closed-loop DeepSeek-V4.1-Flash Vision Director + K-seed tournament + Vision/Audio QA critic (T2V & FL2VA I2V).
  - Track 2 (`interactive_live` -> longlive-daemon :8022):
      LongLive-1.3B 4-Mac SP=4 W8A8 NAX causal KV-cached streaming.
  - OpenAPI 3.1 schema exposed at `GET /openapi.json`.
"""

import base64
import hmac
import io
import json
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from PIL import Image

from fl2va_encoder import FL2VAKeyframeEncoder, decode_image_input

DSV41_URL = os.environ.get("DSV41_URL", "http://127.0.0.1:8013/v1/chat/completions")
DSV41_MODEL = os.environ.get("DSV41_MODEL", "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
H3_DAEMON_URL = os.environ.get("H3_DAEMON_URL", "http://127.0.0.1:8021")
LONGLIVE_URL = os.environ.get("LONGLIVE_URL", "http://127.0.0.1:8022")
ROUTER_HOST = os.environ.get("ROUTER_HOST", "0.0.0.0")
ROUTER_PORT = int(os.environ.get("ROUTER_PORT", "8020"))
ROUTER_API_KEY_FILE = os.environ.get("ROUTER_API_KEY_FILE", os.path.expanduser("~/.omlx/api-key"))
OUT_ROOT = Path(os.environ.get("H3_OUT_ROOT", "/Users/Shared/h3-agy/out")).resolve()
MAX_BODY_BYTES = int(os.environ.get("ROUTER_MAX_BODY_BYTES", str(64 * 1024 * 1024)))

_FL2VA_ENCODER: Optional[FL2VAKeyframeEncoder] = None
_FL2VA_LOCK = threading.Lock()


def get_fl2va_encoder() -> FL2VAKeyframeEncoder:
    global _FL2VA_ENCODER
    if _FL2VA_ENCODER is None:
        with _FL2VA_LOCK:
            if _FL2VA_ENCODER is None:
                _FL2VA_ENCODER = FL2VAKeyframeEncoder()
    return _FL2VA_ENCODER


def _load_api_key() -> Optional[str]:
    if os.environ.get("ROUTER_API_KEY"):
        return os.environ["ROUTER_API_KEY"].strip()
    if ROUTER_API_KEY_FILE and os.path.isfile(ROUTER_API_KEY_FILE):
        with open(ROUTER_API_KEY_FILE, "r", encoding="utf-8") as f:
            tok = f.read().strip()
            if tok:
                return tok
    return None


EXPECTED_API_KEY = _load_api_key()


def http_json(url: str, payload: Any = None, timeout: int = 180) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_health(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _image_to_data_uri(img: Image.Image, max_edge: int = 1024, quality: int = 86) -> str:
    w, h = img.size
    m = max(w, h)
    if m > max_edge:
        scale = max_edge / float(m)
        img = img.resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _strip_think(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    if txt.startswith("```"):
        parts = txt.split("```")
        if len(parts) >= 2:
            txt = parts[1].strip()
    return txt.strip()


def deepseek_expand_h3_script(
    user_prompt: str,
    first_frame: Optional[Image.Image] = None,
    last_frame: Optional[Image.Image] = None,
) -> str:
    if first_frame is not None:
        sys_msg = (
            "You are an expert MiniMax-H3 FL2VA Image-to-Video cinema director. "
            "The user attached real reference keyframe photograph(s) that Frame 0"
            + (" and the Final Frame" if last_frame is not None else "")
            + " will stay pixel-locked to. Keep internal reasoning brief (under 100 words), "
            "accurately preserve the exact visible subject identity, paint/livery, tail/serial markings, "
            "weather, and lighting from the photo(s) WITHOUT inventing contradictory markings, "
            "and write ONLY the exact official 3-field MiniMax-H3 script with NO markdown fences and NO extra commentary:\n\n"
            "integrated_multimodal_description: [Shot 1] Live-action cinematic ... (vivid physics, motion, "
            "camera tracking, lighting continuity, and optional dialogue in <d>[English] ...</d>)\n\n"
            "overall_soundscape: ...\n\n"
            "non_diegetic_music: ..."
        )
        user_content: Any = [
            {
                "type": "text",
                "text": (
                    "Motion/scene instruction: "
                    + (user_prompt.strip() or "Animate this photograph naturally with cinematic camera tracking and realistic stereo audio.")
                    + "\nReference First Frame:"
                ),
            },
            {"type": "image_url", "image_url": {"url": _image_to_data_uri(first_frame), "detail": "high"}},
        ]
        if last_frame is not None:
            user_content.append({"type": "text", "text": "Reference Last Frame:"})
            user_content.append(
                {"type": "image_url", "image_url": {"url": _image_to_data_uri(last_frame), "detail": "high"}}
            )
        payload = {
            "model": DSV41_MODEL,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": 1800,
            "temperature": 0.45,
        }
        res = http_json(DSV41_URL, payload, timeout=75)
        txt = _strip_think(res["choices"][0]["message"].get("content") or "")
        if "integrated_multimodal_description:" in txt:
            return txt
        # Fallback if thinking consumed budget: quick text-only expansion
    sys_msg = (
        "You are an expert MiniMax-H3 cinema director. Rewrite the user's idea into the exact "
        "official 3-field MiniMax-H3 format with NO markdown fences and NO extra commentary:\n\n"
        "integrated_multimodal_description: [Shot 1] Live-action cinematic ... (vivid lighting, camera motion, "
        "physics, and optional dialogue in <d>[English] ...</d>)\n\n"
        "overall_soundscape: ...\n\n"
        "non_diegetic_music: ..."
    )
    payload = {
        "model": DSV41_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt or "Cinematic continuous motion shot matching the reference frame."},
        ],
        "max_tokens": 420,
        "temperature": 0.6,
        "thinking": {"type": "disabled"},
    }
    res = http_json(DSV41_URL, payload, timeout=45)
    return _strip_think(res["choices"][0]["message"].get("content") or user_prompt)


def deepseek_plan_longlive_beats(user_prompt: str, num_beats: int = 3):
    sys_msg = (
        "You are an Agentic LongLive real-time video director. Given a user concept, output ONLY a JSON "
        "object {\"prompts\": [p1, p2, ...]} with exactly "
        + str(num_beats)
        + " sequential visual prompts that keep the main subject's appearance/identity strictly consistent "
        "while evolving the scene, lighting, and camera dynamically. No markdown fences."
    )
    payload = {
        "model": DSV41_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 400,
        "temperature": 0.6,
        "thinking": {"type": "disabled"},
    }
    res = http_json(DSV41_URL, payload, timeout=30)
    txt = _strip_think(res["choices"][0]["message"].get("content") or "")
    parsed = json.loads(txt)
    prompts = parsed.get("prompts", [user_prompt])
    return prompts if isinstance(prompts, list) and prompts else [user_prompt]


def _extract_keyframes(body: Dict[str, Any]) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    first_raw = (
        body.get("first_frame_base64")
        or body.get("image_base64")
        or body.get("image")
        or body.get("first_frame")
        or body.get("first_frame_url")
    )
    last_raw = (
        body.get("last_frame_base64")
        or body.get("last_frame")
        or body.get("end_frame_base64")
        or body.get("end_frame")
        or body.get("last_frame_url")
    )
    first_img = decode_image_input(str(first_raw)) if first_raw else None
    last_img = decode_image_input(str(last_raw)) if last_raw else None
    if last_img is not None and first_img is None:
        raise ValueError("last_frame_base64 requires first_frame_base64 (or image_base64 / image)")
    return first_img, last_img


def _resolve_tier(tier: str, is_i2v: bool = False) -> Tuple[int, int, Optional[int], Optional[int], Optional[float], Optional[float], bool]:
    """Return (work_w, work_h, up_w, up_h, default_sol_keep, default_sol_keep_step0, default_sol_anchor)."""
    t = (tier or "").strip().lower()
    if t in ("uhd_2k_dense", "cinema_2k_dense"):
        return 1344, 768, 2688, 1536, None, None, False
    if t in ("uhd_2k", "cinema_2k", "airshow_2k"):
        return 1344, 768, 2688, 1536, 0.35, 0.30, True
    if t == "cinema_dense":
        return 1344, 768, None, None, None, None, False
    if t == "cinema_768p":
        return 1344, 768, None, None, (0.35 if is_i2v else 0.25), (0.30 if is_i2v else 0.20), True
    if t == "hd_1080p":
        return 896, 512, 1792, 1024, (0.35 if is_i2v else 0.25), (0.30 if is_i2v else 0.20), True
    return 768, 448, 1536, 896, (0.30 if is_i2v else 0.20), (0.25 if is_i2v else 0.15), True


def build_openapi_spec(host_header: Optional[str] = None) -> Dict[str, Any]:
    server_url = f"http://{host_header}" if host_header else f"http://100.103.17.117:{ROUTER_PORT}"
    keyframe_props = {
        "first_frame_base64": {
            "type": "string",
            "description": "Pixel-locked FL2VA Frame-0 reference image as raw base64 or data URI (`data:image/jpeg;base64,...`). Aliases accepted: `image_base64`, `image`, `first_frame`.",
        },
        "image_base64": {
            "type": "string",
            "description": "Alias for `first_frame_base64`.",
        },
        "image": {
            "type": "string",
            "description": "Alias for `first_frame_base64`.",
        },
        "first_frame": {
            "type": "string",
            "description": "Alias for `first_frame_base64`.",
        },
        "last_frame_base64": {
            "type": "string",
            "description": "Optional pixel-locked FL2VA final-frame reference image (First+Last Frame interpolation). Aliases accepted: `last_frame`, `end_frame_base64`, `end_frame`.",
        },
        "fit_mode": {
            "type": "string",
            "enum": ["cover", "stretch"],
            "default": "cover",
            "description": "How to fit non-16:9 photos (e.g. 3:2 DSLR stills) onto the H3 canvas: `cover` (aspect-preserving LANCZOS resize + center crop, no distortion) or `stretch`.",
        },
    }
    common_video_props = {
        "prompt": {
            "type": "string",
            "description": "Scene/motion prompt, or pre-formatted official 3-field MiniMax-H3 prompt (`integrated_multimodal_description: ...`).",
        },
        "tier": {
            "type": "string",
            "enum": ["uhd_2k", "uhd_2k_dense", "cinema_768p", "cinema_dense", "hd_1080p", "realtime_hd"],
            "default": "hd_1080p",
            "description": (
                "`uhd_2k` (native 1344x768 VAE -> 2688x1536 Dual-ANE SPAN-2x SR, sol_keep=0.35 — recommended for fine-detail DSLR/airshow I2V!), "
                "`uhd_2k_dense` (1344x768 -> 2688x1536 Dual-ANE SPAN-2x SR + 100% dense exact attention), "
                "`cinema_768p` (native 1344x768), `cinema_dense` (native 1344x768 + 100% dense), "
                "`hd_1080p` (896x512 -> 1792x1024 Dual-ANE SPAN-2x SR), `realtime_hd` (768x448 -> 1536x896 Dual-ANE SPAN-2x SR)."
            ),
        },
        "seconds": {"type": "number", "default": 5.0, "minimum": 5.0, "maximum": 15.0},
        "steps": {"type": "integer", "default": 2, "minimum": 1, "maximum": 8, "description": "pi-H3 rectified-flow steps (2 = fastest, 4 = extra fine texture crispness)."},
        "seed": {"type": "integer", "default": 42},
        "sr_mode": {
            "type": "string",
            "enum": ["ane", "metal"],
            "default": "ane",
            "description": "`ane` = Dual-ANE CoreML SPAN-2x Neural SR (supports 768x448->1536x896, 896x512->1792x1024, 1344x768->2688x1536 with zero GPU contention); `metal` = Metal Lanczos+CAS.",
        },
        "ane_workers": {"type": "integer", "default": 2, "minimum": 1, "maximum": 4},
        "decoder": {"type": "string", "enum": ["dwd", "tiny"], "default": "dwd"},
        "sol_keep": {"type": ["number", "null"], "default": 0.35, "description": "Sol-Attn block keep ratio (0.35 default on I2V/uhd_2k; pass `null` for 100% dense exact attention)."},
        "sol_keep_step0": {"type": ["number", "null"], "default": 0.30},
        "sol_anchor": {"type": "boolean", "default": True},
        "use_deepseek_director": {
            "type": "boolean",
            "default": True,
            "description": "If true and prompt is not already 3-field H3 format, DeepSeek-V4.1-Flash Vision inspects any uploaded keyframe(s) and writes a physics/livery-consistent 3-field H3 script.",
        },
        "mux_mp4": {"type": "boolean", "default": True},
        "mux_async": {"type": "boolean", "default": False},
    }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "OminiX MiniMax-H3 FL2VA Video+Audio Router",
            "version": "2.1.0",
            "description": (
                "4-Mac Apple Silicon M5 Ultra cluster serving MiniMax-H3 33B FL2VA (T2V + pixel-locked First/Last-Frame I2V "
                "with 32 kHz stereo audio) + Dual-ANE CoreML SPAN-2x 1080p Super-Resolution + DeepSeek-V4.1-Flash Vision Director & QA."
            ),
        },
        "servers": [{"url": server_url}],
        "components": {
            "securitySchemes": {
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "API key stored on ms001 at ~/.omlx/api-key.",
                }
            },
            "schemas": {
                "VideoI2VRequest": {
                    "type": "object",
                    "required": ["first_frame_base64"],
                    "properties": {**keyframe_props, **common_video_props},
                },
                "VideoGenerateRequest": {
                    "type": "object",
                    "required": ["prompt"],
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["auto", "cinema_realtime", "studio_director", "interactive_live"],
                            "default": "auto",
                        },
                        **common_video_props,
                        **keyframe_props,
                    },
                },
                "VideoDirectorRequest": {
                    "type": "object",
                    "required": ["prompt"],
                    "properties": {
                        **common_video_props,
                        **keyframe_props,
                        "tournament": {"type": "integer", "default": 4, "minimum": 1, "maximum": 8, "description": "K-seed Vision tournament size."},
                        "preview_steps": {"type": "integer", "default": 1},
                        "max_retries": {"type": "integer", "default": 1, "minimum": 0, "maximum": 3},
                        "critic_threshold": {"type": "number", "default": 7.5},
                        "raw_h3_prompt": {"type": "boolean", "default": False},
                    },
                },
                "VideoResponse": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "i2v": {"type": "boolean"},
                        "keyframe_anchors": {"type": "array", "items": {"type": "string"}},
                        "fl2va_encode_s": {"type": "number"},
                        "out_res": {"type": "string", "example": "1792x1024"},
                        "work_res": {"type": "string", "example": "896x512"},
                        "sr_backend": {"type": "string", "example": "ane_span2x"},
                        "frames": {"type": "integer"},
                        "clip_s": {"type": "number"},
                        "total_s": {"type": "number"},
                        "download_url": {"type": "string", "example": "/v1/video/file?path=api_i2v_.../output.mp4"},
                        "input_first_frame_url": {"type": "string"},
                        "directed_prompt": {"type": "string"},
                    },
                },
            },
        },
        "paths": {
            "/health": {
                "get": {
                    "summary": "Service & engine health check (no auth required)",
                    "responses": {"200": {"description": "Healthy status JSON"}},
                }
            },
            "/openapi.json": {
                "get": {
                    "summary": "OpenAPI 3.1 specification (no auth required)",
                    "responses": {"200": {"description": "OpenAPI JSON schema"}},
                }
            },
            "/v1/video/i2v": {
                "post": {
                    "summary": "Pixel-locked FL2VA Image-to-Video (First Frame or First+Last Frame) + Dual-ANE SPAN-2x SR",
                    "security": [{"BearerAuth": []}],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/VideoI2VRequest"}}},
                    },
                    "responses": {
                        "200": {
                            "description": "Rendered MP4 metadata + download_url",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/VideoResponse"}}},
                        },
                        "400": {"description": "Missing or invalid image input"},
                        "401": {"description": "Missing or invalid Bearer API key"},
                    },
                }
            },
            "/v1/video/generate": {
                "post": {
                    "summary": "Unified T2V + FL2VA I2V generation (auto-enables I2V when first_frame_base64/image_base64/image is passed)",
                    "security": [{"BearerAuth": []}],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/VideoGenerateRequest"}}},
                    },
                    "responses": {
                        "200": {
                            "description": "Rendered MP4 metadata + download_url",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/VideoResponse"}}},
                        },
                        "401": {"description": "Missing or invalid Bearer API key"},
                    },
                }
            },
            "/v1/video/director": {
                "post": {
                    "summary": "Closed-loop DeepSeek-V4.1-Flash Vision Director + K-seed tournament + Vision/Audio QA Critic (T2V & FL2VA I2V)",
                    "security": [{"BearerAuth": []}],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/VideoDirectorRequest"}}},
                    },
                    "responses": {
                        "200": {"description": "Director report with best_score, download_url, storyboard_url, tournament_overview_url"},
                        "401": {"description": "Missing or invalid Bearer API key"},
                    },
                }
            },
            "/v1/video/file": {
                "get": {
                    "summary": "Download rendered MP4 / storyboard JPEG returned in download_url",
                    "security": [{"BearerAuth": []}],
                    "parameters": [
                        {
                            "name": "path",
                            "in": "query",
                            "required": True,
                            "schema": {"type": "string"},
                            "description": "Relative path returned inside `download_url`.",
                        }
                    ],
                    "responses": {
                        "200": {"description": "Binary media stream (video/mp4, image/jpeg, etc.)"},
                        "401": {"description": "Missing or invalid Bearer API key"},
                        "404": {"description": "File not found"},
                    },
                }
            },
        },
    }


class RouterHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: Any) -> None:
        body = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        if n > MAX_BODY_BYTES:
            raise ValueError(f"request body too large ({n} bytes > {MAX_BODY_BYTES})")
        chunks = []
        rem = n
        while rem > 0:
            chunk = self.rfile.read(min(rem, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            rem -= len(chunk)
        return json.loads(b"".join(chunks).decode("utf-8"))

    def _check_auth(self) -> bool:
        if not EXPECTED_API_KEY:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            token = auth[7:].strip()
            if hmac.compare_digest(token, EXPECTED_API_KEY):
                return True
        body = (json.dumps({"error": {"message": "missing or invalid API key", "type": "authentication_error"}}) + "\n").encode("utf-8")
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def _safe_out_dir(self, requested: Optional[str], prefix: str = "api") -> str:
        if requested:
            p = Path(requested).resolve()
            if p == OUT_ROOT or OUT_ROOT in p.parents:
                return str(p)
        sub = f"{prefix}_{int(time.time())}_{secrets.token_hex(3)}"
        return str((OUT_ROOT / sub).resolve())

    def _attach_file_url(self, res: Dict[str, Any], path_key: str, url_key: str) -> None:
        p = res.get(path_key)
        if p:
            try:
                rel = Path(p).resolve().relative_to(OUT_ROOT)
                res[url_key] = f"/v1/video/file?path={urllib.parse.quote(str(rel))}"
            except Exception:
                pass

    def _attach_download_url(self, res: Dict[str, Any]) -> Dict[str, Any]:
        mp4 = res.get("mp4_path") or res.get("final_mp4_path") or res.get("final_mp4")
        if mp4:
            try:
                rel = Path(mp4).resolve().relative_to(OUT_ROOT)
                res["download_url"] = f"/v1/video/file?path={urllib.parse.quote(str(rel))}"
            except Exception:
                pass
        for k, url_k in (
            ("final_storyboard_path", "storyboard_url"),
            ("final_tournament_overview_path", "tournament_overview_url"),
            ("input_first_frame_path", "input_first_frame_url"),
        ):
            self._attach_file_url(res, k, url_k)
        return res

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/health":
            self._send(200, {
                "service": "ominix-realtime-video-router",
                "version": "2.1.0",
                "auth_required": bool(EXPECTED_API_KEY),
                "default_sr_mode": "ane",
                "ane_sr_resolutions": ["768x448->1536x896", "896x512->1792x1024", "1344x768->2688x1536"],
                "tiers": ["uhd_2k", "uhd_2k_dense", "cinema_768p", "cinema_dense", "hd_1080p", "realtime_hd"],
                "fl2va_i2v_ready": _FL2VA_ENCODER is not None,
                "openapi_url": "/openapi.json",
                "endpoints": [
                    "/health",
                    "/openapi.json",
                    "/v1/video/i2v",
                    "/v1/video/generate",
                    "/v1/video/director",
                    "/v1/video/file",
                ],
                "dsv41_model": DSV41_MODEL,
                "dsv41_live": check_health(DSV41_URL.replace("/v1/chat/completions", "/health")),
                "track1_h3_daemon": check_health(f"{H3_DAEMON_URL}/health"),
                "track2_longlive_daemon": check_health(f"{LONGLIVE_URL}/health"),
            })
        elif parsed.path in ("/openapi.json", "/v1/openapi.json"):
            self._send(200, build_openapi_spec(self.headers.get("Host")))
        elif parsed.path == "/v1/video/file":
            if not self._check_auth():
                return
            qs = urllib.parse.parse_qs(parsed.query)
            rel = (qs.get("path") or [""])[0]
            if not rel:
                self._send(400, {"error": "missing ?path= parameter"})
                return
            target = (OUT_ROOT / rel).resolve()
            if OUT_ROOT not in target.parents or not target.is_file():
                self._send(404, {"error": "file not found"})
                return
            data = target.read_bytes()
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Disposition", f'inline; filename="{target.name}"')
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        if path not in (
            "/v1/video/generate",
            "/generate",
            "/v1/video/i2v",
            "/i2v",
            "/v1/video/director",
            "/director",
        ):
            self._send(404, {"error": "not found"})
            return
        if not self._check_auth():
            return

        try:
            body = self._read_json_body()
        except Exception as e:
            self._send(400, {"ok": False, "error": f"invalid request body: {e}"})
            return

        is_i2v_route = path in ("/v1/video/i2v", "/i2v")
        try:
            first_img, last_img = _extract_keyframes(body)
        except Exception as e:
            self._send(400, {"ok": False, "error": f"invalid keyframe image: {e}"})
            return

        if is_i2v_route and first_img is None:
            self._send(
                400,
                {
                    "ok": False,
                    "error": "missing reference image: pass `first_frame_base64` (or alias `image_base64`, `image`, `first_frame`) as base64 or data URI",
                },
            )
            return

        default_mode = "studio_director" if path.endswith("/director") else ("cinema_realtime" if is_i2v_route else "auto")
        mode = body.get("mode", default_mode)
        if mode == "auto":
            if first_img is not None:
                mode = "studio_director" if (body.get("tournament", 0) > 1 or body.get("critic", False)) else "cinema_realtime"
            elif body.get("interactive") or body.get("prompts") or body.get("ttff_budget_ms", 5000) < 1500:
                mode = "interactive_live"
            elif body.get("tournament", 0) > 1 or body.get("critic", False):
                mode = "studio_director"
            else:
                mode = "cinema_realtime"

        use_ds = body.get("use_deepseek_director", True)
        fit_mode = str(body.get("fit_mode", "cover")).lower()
        if fit_mode not in ("cover", "stretch"):
            fit_mode = "cover"
        t_ds0 = time.perf_counter()
        ds_s = 0.0

        try:
            if mode == "cinema_realtime":
                raw_prompt = str(body.get("prompt", ""))
                if use_ds and "integrated_multimodal_description:" not in raw_prompt:
                    final_prompt = deepseek_expand_h3_script(raw_prompt, first_frame=first_img, last_frame=last_img)
                    ds_s = time.perf_counter() - t_ds0
                else:
                    final_prompt = raw_prompt

                default_tier = "hd_1080p" if first_img is not None else "realtime_hd"
                tier = body.get("tier", default_tier)
                w, h, uw, uh, def_sol, def_sol0, def_anchor = _resolve_tier(tier, is_i2v=(first_img is not None))
                work_w = int(body.get("width", w))
                work_h = int(body.get("height", h))
                up_w = body["upscale_w"] if "upscale_w" in body else uw
                up_h = body["upscale_h"] if "upscale_h" in body else uh
                sol_keep = body["sol_keep"] if "sol_keep" in body else def_sol
                sol_keep_step0 = body["sol_keep_step0"] if "sol_keep_step0" in body else def_sol0
                sol_anchor = body["sol_anchor"] if "sol_anchor" in body else def_anchor

                out_dir = self._safe_out_dir(body.get("out_dir"), "api_i2v" if first_img is not None else "api_h3")
                os.makedirs(out_dir, exist_ok=True)

                cond_path = None
                anchors = []
                fl2va_enc_s = 0.0
                input_first_path = None
                if first_img is not None:
                    enc = get_fl2va_encoder()
                    cond_path, anchors, fl2va_enc_s, prepared_first = enc.encode_to_safetensors(
                        prompt=final_prompt,
                        first_frame=first_img,
                        work_width=work_w,
                        work_height=work_h,
                        out_path=os.path.join(out_dir, "cond.safetensors"),
                        last_frame=last_img,
                        fit_mode=fit_mode,
                    )
                    input_first_path = os.path.join(out_dir, "input_first_frame.jpg")
                    prepared_first.save(input_first_path, format="JPEG", quality=92)

                req_h3: Dict[str, Any] = {
                    "prompt": final_prompt,
                    "seconds": float(body.get("seconds", 5.0)),
                    "width": work_w,
                    "height": work_h,
                    "upscale_w": up_w,
                    "upscale_h": up_h,
                    "steps": int(body.get("steps", 2)),
                    "seed": int(body.get("seed", 42)),
                    "sol_keep": sol_keep,
                    "sol_keep_step0": sol_keep_step0,
                    "sol_anchor": sol_anchor,
                    "decoder": body.get("decoder", "dwd"),
                    "sr_mode": body.get("sr_mode", "ane"),
                    "ane_workers": int(body.get("ane_workers", 2)),
                    "mux_async": bool(body.get("mux_async", False)),
                    "out_dir": out_dir,
                    "mux_mp4": bool(body.get("mux_mp4", True)),
                }
                if cond_path is not None:
                    req_h3["cond_path"] = cond_path
                    req_h3["keyframe_anchors"] = anchors

                res = http_json(f"{H3_DAEMON_URL}/generate", req_h3, timeout=240)
                res["track"] = "track1_minimax_h3_fl2va_i2v" if first_img is not None else "track1_minimax_h3"
                res["i2v"] = bool(first_img is not None)
                if first_img is not None:
                    res["keyframe_anchors"] = anchors
                    res["fl2va_encode_s"] = round(fl2va_enc_s, 3)
                    res["fit_mode"] = fit_mode
                    res["input_first_frame_path"] = input_first_path
                res["deepseek_director_s"] = round(ds_s, 3)
                res["directed_prompt"] = final_prompt
                self._attach_download_url(res)
                self._send(200, res)

            elif mode == "studio_director":
                import h3_director
                res = h3_director.run_director(
                    user_prompt=body.get("prompt", ""),
                    tier_name=body.get("tier", "hd_1080p"),
                    seconds=float(body.get("seconds", 5.0)),
                    tournament_k=int(body.get("tournament", 4)),
                    preview_steps=int(body.get("preview_steps", 1)),
                    seed_base=int(body.get("seed", 101)),
                    max_retries=int(body.get("max_retries", 1)),
                    critic_threshold=float(body.get("critic_threshold", 7.5)),
                    out_dir=self._safe_out_dir(body.get("out_dir"), "api_director_i2v" if first_img is not None else "api_director"),
                    dsv41_model=DSV41_MODEL,
                    h3_daemon_url=H3_DAEMON_URL,
                    asr_key=EXPECTED_API_KEY,
                    skip_idle_check=bool(body.get("skip_idle_check", True)),
                    raw_h3_prompt=bool(body.get("raw_h3_prompt", False)),
                    sr_mode=body.get("sr_mode", "ane"),
                    ane_workers=int(body.get("ane_workers", 2)),
                    first_frame_image=first_img,
                    last_frame_image=last_img,
                    fl2va_encoder=get_fl2va_encoder() if first_img is not None else None,
                    fit_mode=fit_mode,
                    steps_override=int(body["steps"]) if "steps" in body and body["steps"] is not None else None,
                )
                res["track"] = "track1_studio_director_i2v" if first_img is not None else "track1_studio_director"
                self._attach_download_url(res)
                self._send(200, res)

            elif mode == "interactive_live":
                prompts = body.get("prompts")
                num_chunks = int(body.get("num_chunks", 10))
                if not prompts:
                    raw_prompt = body.get("prompt", "")
                    num_beats = int(body.get("num_beats", 3 if num_chunks >= 9 else 1))
                    if use_ds and num_beats > 1:
                        prompts = deepseek_plan_longlive_beats(raw_prompt, num_beats=num_beats)
                        ds_s = time.perf_counter() - t_ds0
                    else:
                        prompts = [raw_prompt]

                switch_chunks = body.get("switch_chunks")
                if switch_chunks is None and len(prompts) > 1:
                    step = max(1, num_chunks // len(prompts))
                    switch_chunks = [step * (i + 1) for i in range(len(prompts) - 1)]

                req_ll = {
                    "prompts": prompts,
                    "switch_chunks": switch_chunks or [],
                    "num_chunks": num_chunks,
                    "width": body.get("width", 832),
                    "height": body.get("height", 480),
                    "upscale_w": body.get("upscale_w", 1664),
                    "upscale_h": body.get("upscale_h", 960),
                    "seed": body.get("seed", 42),
                    "fps": body.get("fps", 24),
                    "out_dir": body.get("out_dir", "/Users/Shared/h3-agy/out/router_track2"),
                    "mux_mp4": body.get("mux_mp4", True),
                }
                res = http_json(f"{LONGLIVE_URL}/stream", req_ll, timeout=180)
                res["track"] = "track2_longlive_1.3b"
                res["deepseek_director_s"] = round(ds_s, 3)
                res["directed_prompts"] = prompts
                self._send(200, res)
            else:
                self._send(400, {"error": f"unknown mode: {mode}"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"ok": False, "error": str(e)})


if __name__ == "__main__":
    # Eagerly preload resident ~1.5 GB FL2VA keyframe encoder (takes ~0.22s) so first I2V request is instant
    get_fl2va_encoder()
    srv = ThreadingHTTPServer((ROUTER_HOST, ROUTER_PORT), RouterHandler)
    print(
        f"[realtime-router] Listening on http://{ROUTER_HOST}:{ROUTER_PORT} "
        f"(auth={'on' if EXPECTED_API_KEY else 'off'}, default_sr=ane, fl2va_i2v=ready, "
        f"openapi=/openapi.json, Track1={H3_DAEMON_URL}, Brain={DSV41_MODEL})",
        flush=True,
    )
    srv.serve_forever()
