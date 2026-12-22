#!/usr/bin/env python3
"""
Lightweight HTTP API server for Qwen/Qwen-Image-2.1 + ChatR Labs Uncensored-Omni LoRA (+ 8-step Turbo).
Runs on Colab 127.0.0.1:18081 alongside llama-server on high-VRAM GPUs (>= 70 GiB: G4 / H100 / A100-80GB).
Loads dependencies and model asynchronously in a background thread so Qwen4-35B chat is immediately usable.
"""

import base64
import io
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_MODEL = os.environ.get("IMAGE_BASE_MODEL", "Qwen/Qwen-Image-2.1")
LORA_REPO = os.environ.get("IMAGE_LORA_REPO", "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1")
OMNI_LORA = "chatrlabs-omni-lora-v0.1-bf16.safetensors"
TURBO_STEPS = int(os.environ.get("IMAGE_TURBO_STEPS", "8"))  # 8 (recommended), 4, or 0 (35-step full)
DEVICE_MODE = os.environ.get("IMAGE_DEVICE", "offload")  # "cuda" on 96GB G4, "offload" on 80GB H100/A100
PORT = int(os.environ.get("IMAGE_PORT", "18081"))
API_KEY = os.environ.get("QWEN4_API_KEY", "sk-qwen4-local")

STATE = {
    "status": "initializing",  # initializing | installing | loading | ready | error
    "detail": "Starting background setup...",
    "device_mode": DEVICE_MODE,
    "turbo_steps": TURBO_STEPS,
    "base_model": BASE_MODEL,
    "lora_repo": LORA_REPO,
    "error": None,
}
PIPE = None
PIPE_LOCK = threading.Lock()


def ensure_deps_and_load():
    global PIPE
    try:
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        STATE["status"] = "installing"
        STATE["detail"] = "Installing diffusers (QwenImage21Pipeline), transformers, peft, accelerate..."
        print("[img] Installing Qwen-Image-2.1 dependencies...", flush=True)

        # Remove incompatible preinstalled Colab torchao (e.g. 0.10.0 missing FqnToConfig required by newer diffusers)
        if shutil.which("uv"):
            subprocess.run(["uv", "pip", "uninstall", "--system", "-q", "torchao"], check=False)
        else:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

        # Install exact compatible diffusers commit + core libs via uv (fast)
        deps = [
            "diffusers @ git+https://github.com/huggingface/diffusers.git@80c7ed262aeffbeb43ef13ae04baeb9b84515a69",
            "transformers>=5.12.0",
            "accelerate>=1.14.0",
            "peft>=0.20.0",
            "safetensors>=0.8.0",
            "Pillow>=10",
        ]
        pip_cmd = (
            ["uv", "pip", "install", "--system", "-q", *deps]
            if shutil.which("uv")
            else [sys.executable, "-m", "pip", "install", "-q", *deps]
        )
        subprocess.run(pip_cmd, check=True)

        STATE["status"] = "loading"
        STATE["detail"] = f"Downloading & loading {BASE_MODEL} + {LORA_REPO} (mode={DEVICE_MODE}, turbo={TURBO_STEPS})..."
        print(f"[img] {STATE['detail']}", flush=True)

        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

        t0 = time.time()
        pipe = QwenImage21Pipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
        pipe.load_lora_weights(LORA_REPO, weight_name=OMNI_LORA, adapter_name="omni")
        pipe.set_adapters("omni", adapter_weights=1.0)

        if TURBO_STEPS in (4, 8):
            pipe.fuse_lora(lora_scale=1.0)
            pipe.unload_lora_weights()
            pipe.load_lora_weights(
                LORA_REPO,
                weight_name=f"chatrlabs-omni-turbo-{TURBO_STEPS}step-fp32.safetensors",
                adapter_name="turbo",
            )
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                pipe.scheduler.config, shift_terminal=None
            )

        if DEVICE_MODE == "cuda":
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()

        with PIPE_LOCK:
            PIPE = pipe
        elapsed = time.time() - t0
        STATE["status"] = "ready"
        STATE["detail"] = f"Ready in {elapsed:.1f}s (mode={DEVICE_MODE}, turbo={TURBO_STEPS}-step)"
        print(f"[img] Qwen-Image-2.1 READY in {elapsed:.1f}s!", flush=True)
    except Exception as e:
        STATE["status"] = "error"
        STATE["error"] = str(e)
        STATE["detail"] = f"Failed: {e}"
        traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[img-http] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self):
        if not API_KEY:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {API_KEY}":
            return True
        self._send_json(401, {"error": "Unauthorized"})
        return False

    def do_GET(self):
        if self.path == "/health":
            code = 200 if STATE["status"] == "ready" else 503 if STATE["status"] == "error" else 202
            self._send_json(code, STATE)
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._check_auth():
            return
        if self.path not in ("/generate", "/edit"):
            self._send_json(404, {"error": "Not found"})
            return

        if STATE["status"] != "ready" or PIPE is None:
            self._send_json(
                503,
                {
                    "error": f"Image model is not ready yet (status={STATE['status']}): {STATE['detail']}",
                    "state": STATE,
                },
            )
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))

            prompt = (body.get("prompt") or "").strip()
            if not prompt:
                self._send_json(400, {"error": "Missing 'prompt'"})
                return

            width = int(body.get("width", 1024))
            height = int(body.get("height", 1024))
            # Clamp to sane multiples of 16
            width = max(512, min(1536, (width // 16) * 16))
            height = max(512, min(1536, (height // 16) * 16))

            default_steps = TURBO_STEPS if TURBO_STEPS in (4, 8) else 35
            default_cfg = 1.0 if TURBO_STEPS in (4, 8) else 5.0
            steps = int(body.get("steps") or default_steps)
            cfg = float(body.get("cfg") if body.get("cfg") is not None else default_cfg)
            negative = body.get("negative_prompt") or " "
            seed = int(body.get("seed", -1))
            if seed < 0:
                seed = random.randint(0, 2**31 - 1)

            import torch
            from PIL import Image, ImageOps

            references = []
            for b64_img in body.get("images_b64") or []:
                img_bytes = base64.b64decode(b64_img)
                with Image.open(io.BytesIO(img_bytes)) as im:
                    references.append(ImageOps.exif_transpose(im).convert("RGBA"))

            kwargs = dict(
                prompt=prompt,
                width=width,
                height=height,
                output_resolution=max(width, height),
                num_inference_steps=steps,
                true_cfg_scale=cfg,
                use_kv_cache=True,
                generator=torch.Generator("cuda").manual_seed(seed),
            )
            if cfg > 1.0:
                kwargs["negative_prompt"] = negative if negative.strip() else " "
            if references:
                kwargs["image"] = references

            t0 = time.time()
            with PIPE_LOCK:
                with torch.inference_mode():
                    out_img = PIPE(**kwargs).images[0]
            elapsed = time.time() - t0

            buf = io.BytesIO()
            out_img.save(buf, format="PNG")
            out_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            self._send_json(
                200,
                {
                    "image_base64": out_b64,
                    "width": out_img.width,
                    "height": out_img.height,
                    "seed": seed,
                    "steps": steps,
                    "elapsed_sec": round(elapsed, 2),
                },
            )
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"error": str(e)})


def main():
    t = threading.Thread(target=ensure_deps_and_load, daemon=True)
    t.start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[img] Listening on http://127.0.0.1:{PORT} (async model loading started)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
