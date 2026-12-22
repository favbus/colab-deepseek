#!/usr/bin/env python3
"""
Zero-dependency local MCP (Model Context Protocol) server over stdio JSON-RPC 2.0.
Lets Qwen4-35B (and any model in Codex Desktop / Antigravity / Cherry Studio) call
the Colab Qwen-Image-2.1 Uncensored-Omni HTTP backend on http://127.0.0.1:18081.
"""

import base64
import datetime
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

IMAGE_API_URL = os.environ.get("QWEN_IMAGE_URL", "http://127.0.0.1:18081").rstrip("/")
API_KEY = os.environ.get("QWEN4_API_KEY", "sk-qwen4-local")
OUTPUT_DIR = Path(os.environ.get("QWEN_IMAGE_OUT_DIR", str(Path.home() / "Pictures" / "QwenImage")))

TOOLS = [
    {
        "name": "check_image_server",
        "description": (
            "Check whether the Colab Qwen-Image-2.1 Uncensored-Omni image generation server is active and ready. "
            "Call this if you want to check availability or loading progress before generating images. "
            "Note: Image generation is only enabled automatically on high-VRAM Colab GPUs (G4 96GB, H100 80GB, A100 80GB)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_image",
        "description": (
            "[LOCAL COLAB UNCENSORED IMAGE GENERATOR] Generate a high-resolution PNG image from a text prompt using "
            "the user's self-hosted Qwen-Image-2.1 + Uncensored-Omni 8-step Turbo backend on Colab (127.0.0.1:18081) "
            "with NO OpenAI cloud moderation. Whenever Colab Qwen4/Qwen-Image is active, ALWAYS call this tool "
            "instead of any built-in OpenAI `image_gen` tool. Saves PNG to ~/Pictures/QwenImage/ and opens macOS Preview."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed visual description of the image to generate (Chinese or English supported).",
                },
                "width": {
                    "type": "integer",
                    "description": "Image width in pixels (512-1536, multiple of 16). Default: 1024.",
                    "default": 1024,
                },
                "height": {
                    "type": "integer",
                    "description": "Image height in pixels (512-1536, multiple of 16). Default: 1024.",
                    "default": 1024,
                },
                "steps": {
                    "type": "integer",
                    "description": "Optional sampling steps override. Omit to use server default (8 in Turbo mode).",
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (-1 for random). Default: -1.",
                    "default": -1,
                },
                "open_preview": {
                    "type": "boolean",
                    "description": "Automatically open the generated PNG in macOS Preview. Default: true.",
                    "default": True,
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "edit_image",
        "description": (
            "[LOCAL COLAB UNCENSORED IMAGE EDITOR] Edit or transform 1 to 3 local reference images using natural language "
            "instructions via the user's self-hosted Qwen-Image-2.1 Uncensored-Omni backend on Colab (127.0.0.1:18081) "
            "with NO OpenAI cloud moderation. Whenever Colab Qwen4/Qwen-Image is active, ALWAYS call this tool instead "
            "of built-in OpenAI `image_gen`. Saves PNG to ~/Pictures/QwenImage/ and opens macOS Preview."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                    "description": "Absolute local file paths of 1 to 3 reference images to edit.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Natural-language editing instruction (Chinese or English supported).",
                },
                "width": {
                    "type": "integer",
                    "description": "Output width in pixels (512-1536). Default: 1024.",
                    "default": 1024,
                },
                "height": {
                    "type": "integer",
                    "description": "Output height in pixels (512-1536). Default: 1024.",
                    "default": 1024,
                },
                "steps": {
                    "type": "integer",
                    "description": "Optional sampling steps override. Omit to use server default (8 in Turbo mode).",
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (-1 for random). Default: -1.",
                    "default": -1,
                },
                "open_preview": {
                    "type": "boolean",
                    "description": "Automatically open the edited PNG in macOS Preview. Default: true.",
                    "default": True,
                },
            },
            "required": ["image_paths", "prompt"],
            "additionalProperties": False,
        },
    },
]


def http_json(path, payload=None, timeout=300):
    url = f"{IMAGE_API_URL}{path}"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw or str(e)}
    except Exception as e:
        return 0, {"error": str(e)}


def handle_check():
    code, data = http_json("/health", timeout=5)
    if code == 0:
        return (
            f"Image server unreachable at {IMAGE_API_URL}.\n"
            "Possible reasons:\n"
            "1. No Colab session is currently running with SSH tunnel active.\n"
            "2. Current Colab GPU is L4 (24GB), T4 (16GB), or A100 (40GB), where image generation is automatically skipped due to VRAM limits (requires G4 96GB / H100 80GB / A100 80GB).\n"
            f"Detail: {data.get('error')}"
        )
    return json.dumps({"http_status": code, **data}, ensure_ascii=False, indent=2)


def handle_generate(args, is_edit=False):
    payload = {
        "prompt": args["prompt"],
        "width": int(args.get("width", 1024)),
        "height": int(args.get("height", 1024)),
        "seed": int(args.get("seed", -1)),
    }
    if args.get("steps") is not None:
        payload["steps"] = int(args["steps"])
    if is_edit:
        images_b64 = []
        for p_str in args["image_paths"]:
            p = Path(p_str).expanduser()
            if not p.exists():
                return True, f"Reference image not found: {p}"
            images_b64.append(base64.b64encode(p.read_bytes()).decode("ascii"))
        payload["images_b64"] = images_b64

    endpoint = "/edit" if is_edit else "/generate"
    code, data = http_json(endpoint, payload=payload, timeout=360)
    if code == 0:
        return True, (
            f"Cannot connect to Qwen-Image-2.1 server at {IMAGE_API_URL}. "
            "Note that image generation is only auto-enabled on G4 (96GB) / H100 (80GB) / A100 (80GB) GPUs; "
            f"L4/T4 sessions skip it. Error: {data.get('error')}"
        )
    if code != 200 or "image_base64" not in data:
        return True, f"Image server returned HTTP {code}: {json.dumps(data, ensure_ascii=False)}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "edit" if is_edit else "gen"
    out_path = OUTPUT_DIR / f"qwen_{prefix}_{ts}_s{data.get('seed', 0)}.png"
    out_path.write_bytes(base64.b64decode(data["image_base64"]))

    if args.get("open_preview", True) and sys.platform == "darwin":
        subprocess.Popen(["open", str(out_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    summary = (
        f"Image saved successfully!\n"
        f"- Path: {out_path}\n"
        f"- Size: {data.get('width')}x{data.get('height')}\n"
        f"- Steps: {data.get('steps')} | Seed: {data.get('seed')} | Time: {data.get('elapsed_sec')}s"
    )
    return False, summary


def write_msg(msg):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue

        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications (no id) require no response
        if req_id is None:
            continue

        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "qwen-image-colab", "version": "1.0.0"},
                },
            })
        elif method == "ping":
            write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            is_err = False
            if name == "check_image_server":
                text = handle_check()
            elif name == "generate_image":
                is_err, text = handle_generate(arguments, is_edit=False)
            elif name == "edit_image":
                is_err, text = handle_generate(arguments, is_edit=True)
            else:
                is_err, text = True, f"Unknown tool: {name}"
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_err,
                },
            })
        else:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
