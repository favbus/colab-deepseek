#!/usr/bin/env python3
"""
Adaptive Qwen4-35B-A3B-Uncensored (AtomicChat v6 + Repair-LoRA + Vision) deployer for Google Colab.
Automatically selects the optimal GGUF quantization, PLE offloading, Flash Attention,
KV cache quantization, and mmproj precision based on detected NVIDIA GPU VRAM & compute capability.
"""

import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# ===== Default Configuration (overridable via environment variables) =====
REPO_ID = os.environ.get("QWEN4_REPO", "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF")
REVISION = os.environ.get("QWEN4_REVISION", "v6")
QUANT_OVERRIDE = os.environ.get("QUANT_OVERRIDE", "auto").strip()
ENABLE_VISION = os.environ.get("ENABLE_VISION", "1").lower() in ("1", "true", "yes", "on")
ENABLE_REPAIR_LORA = os.environ.get("ENABLE_REPAIR_LORA", "1").lower() in ("1", "true", "yes", "on")
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "high").strip()
CTX_OVERRIDE = int(os.environ.get("CTX_OVERRIDE", "0") or "0")
PORT = int(os.environ.get("QWEN4_PORT", "18080"))
IMAGE_PORT = int(os.environ.get("IMAGE_PORT", "18081"))
ENABLE_IMAGE_GEN = os.environ.get("ENABLE_IMAGE_GEN", "auto").strip().lower()  # auto | on | off
IMAGE_TURBO_STEPS = int(os.environ.get("IMAGE_TURBO_STEPS", "8") or "8")
API_KEY = os.environ.get("QWEN4_API_KEY", "").strip() or f"sk-qwen4-{secrets.token_urlsafe(12)}"
TUNNEL_MODE = os.environ.get("TUNNEL_MODE", "cloudflared").strip().lower()  # cloudflared | ngrok | cf_named | none
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

LLAMA_DIR = Path("/content/llama")
MODEL_DIR = Path("/content/models")
LOG_FILE = Path("/content/llama_server.log")
IMAGE_LOG_FILE = Path("/content/image_server.log")
TUNNEL_LOG = Path("/content/tunnel.log")


def detect_gpu():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    first_line = out.splitlines()[0]
    name, mem_mib_s, cc_s, drv = [x.strip() for x in first_line.split(",")]
    mem_gib = float(mem_mib_s) / 1024.0
    cc = float(cc_s)
    ram_gib = 0.0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                ram_gib = int(line.split()[1]) / (1024 * 1024)
                break
    return {
        "name": name,
        "vram_gib": mem_gib,
        "cc": cc,
        "driver": drv,
        "ram_gib": ram_gib,
    }


def select_profile(gpu):
    vram = gpu["vram_gib"]
    cc = gpu["cc"]
    is_turing_or_older = cc < 8.0  # T4 is SM 7.5 (no native BF16; FA/CUDA-graphs hang on b13171)

    if vram >= 88.0:
        # G4 (RTX Pro 6000 96GB)
        want_img = ENABLE_IMAGE_GEN in ("auto", "on", "1", "true", "yes")
        profile = {
            "tier": "G4 / 96GB 旗舰全能档" + (" (+Qwen-Image-2.1全驻显存)" if want_img else ""),
            "quant": "Q8_0",
            # When co-hosting Qwen-Image-2.1 (~33 GiB), offload Qwen4 PLE (20.3 GiB) to 160GB host RAM -> ~75/96 GiB total
            "ple_offload": want_img,
            "ctx": 262144,
            "parallel": 2,
            "fa": "on",
            "kv_type": "q8_0",
            "disable_graphs": False,
            "image_gen": want_img,
            "image_device": "cuda",
        }
    elif vram >= 70.0:
        # H100 80GB / A100 80GB
        want_img = ENABLE_IMAGE_GEN in ("auto", "on", "1", "true", "yes")
        profile = {
            "tier": "H100 / A100 80GB 满血高精档" + (" (+Qwen-Image-2.1 Offload)" if want_img else ""),
            "quant": "Q8_0",
            # With PLE on 160GB RAM, Qwen4 uses ~42 GiB, leaving ~38 GiB for Qwen-Image offload peak (~17 GiB)
            "ple_offload": want_img,
            "ctx": 262144,
            "parallel": 2,
            "fa": "on",
            "kv_type": "q8_0",
            "disable_graphs": False,
            "image_gen": want_img,
            "image_device": "offload",
        }
    elif vram >= 36.0:
        # A100 40GB (skip image gen on auto to preserve Q6_K + 128K quality)
        profile = {
            "tier": "A100 40GB 高精均衡档",
            "quant": "AD-Q6_K",
            "ple_offload": True,
            "ctx": 131072,
            "parallel": 1,
            "fa": "on",
            "kv_type": "q8_0",
            "disable_graphs": False,
            "image_gen": False,
            "image_device": "offload",
        }
    elif vram >= 20.0:
        # L4 24GB (skip image gen: VRAM insufficient to co-host both)
        profile = {
            "tier": "L4 24GB 性价比主力档",
            "quant": "AD-IQ3_S",
            "ple_offload": True,
            "ctx": 131072,  # Real-tested on L4 22.5 GiB: 20.1 / 22.5 GiB used (~1.9 GiB headroom)
            "parallel": 1,
            "fa": "on",
            "kv_type": "q8_0",
            "disable_graphs": False,
            "image_gen": False,
            "image_device": "offload",
        }
    else:
        # T4 15-16GB fallback
        profile = {
            "tier": "T4 16GB 轻量兜底档",
            "quant": "AD-IQ2_XXS",
            "ple_offload": True,
            "ctx": 16384,
            "parallel": 1,
            "fa": "off",
            "kv_type": "f16",
            "disable_graphs": True,
            "image_gen": False,
            "image_device": "offload",
        }

    # Safety override for Turing / older GPUs (SM < 8.0) regardless of VRAM
    if is_turing_or_older:
        profile["fa"] = "off"
        profile["kv_type"] = "f16"
        profile["disable_graphs"] = True
        profile["mmproj_file"] = "mmproj-Qwen4-35B-A3B-F16.gguf"
    else:
        profile["mmproj_file"] = "mmproj-Qwen4-35B-A3B-BF16.gguf"

    if QUANT_OVERRIDE and QUANT_OVERRIDE.lower() != "auto":
        profile["quant"] = QUANT_OVERRIDE
        # Re-check whether PLE needs CPU offload when user manually forces a larger quant
        approx_total_gib = {
            "Q8_0": 57.0,
            "AD-Q6_K": 51.5,
            "AD-Q5_K_M": 41.5,
            "AD-Q4_K_M": 37.0,
            "AD-IQ4_XS": 34.0,
            "AD-IQ3_S": 30.0,
            "AD-IQ2_XS": 23.5,
            "AD-IQ2_XXS": 22.5,
        }.get(profile["quant"], 60.0)
        extra_margin = 42.0 if profile["image_gen"] else 8.0
        profile["ple_offload"] = (approx_total_gib + extra_margin) > vram

    if CTX_OVERRIDE > 0:
        profile["ctx"] = CTX_OVERRIDE

    return profile


def install_llama_cpp():
    server_bin = LLAMA_DIR / "llama-server"
    if server_bin.exists():
        print(f"[1/4] llama.cpp already installed at {LLAMA_DIR}")
        return

    print("[1/4] Fetching latest llama.cpp Ubuntu CUDA 12.8 prebuilt release...")
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"User-Agent": "colab-qwen4-auto"},
    )
    releases = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    tag = bin_url = rt_url = None
    for r in releases:
        assets = {a["name"]: a["browser_download_url"] for a in r.get("assets", [])}
        t = r["tag_name"]
        b = f"llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        c = f"cudart-llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        if b in assets and c in assets:
            tag, bin_url, rt_url = t, assets[b], assets[c]
            break
    if not bin_url:
        raise RuntimeError("Could not find Ubuntu CUDA 12.8 release in ggml-org/llama.cpp")

    print(f"      Downloading llama.cpp {tag} + CUDA 12.8 runtime...")
    subprocess.run(
        f'curl -sL "{bin_url}" | tar -xz --strip-components=1 -C "{LLAMA_DIR}"',
        shell=True,
        check=True,
    )
    subprocess.run(
        f'curl -sL "{rt_url}" | tar -xz --strip-components=1 -C "{LLAMA_DIR}"',
        shell=True,
        check=True,
    )
    # Verify CUDA device detection
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:/usr/lib64-nvidia:" + env.get("LD_LIBRARY_PATH", "")
    devs = subprocess.check_output([str(server_bin), "--list-devices"], env=env, text=True)
    print(devs.strip())
    if "CUDA0" not in devs:
        raise RuntimeError("llama-server did not detect CUDA0! Check driver / cudart libs.")


def download_models(profile):
    print(f"[2/4] Downloading {REPO_ID} ({REVISION}) quant={profile['quant']} ...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN

    # Ensure huggingface_hub is available
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        subprocess.run(["uv", "pip", "install", "--system", "-q", "huggingface_hub"], check=True)
        from huggingface_hub import hf_hub_download

    q = profile["quant"]
    files = [
        f"Qwen4-35B-A3B-Uncensored-{q}-00001-of-00002.gguf",
        f"Qwen4-35B-A3B-Uncensored-{q}-00002-of-00002.gguf",
    ]
    if ENABLE_REPAIR_LORA:
        files.append("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf")
    if ENABLE_VISION:
        files.append(profile["mmproj_file"])

    t0 = time.time()
    paths = {}
    for fname in files:
        print(f"      -> {fname}")
        p = hf_hub_download(
            repo_id=REPO_ID,
            filename=fname,
            revision=REVISION,
            local_dir=str(MODEL_DIR),
        )
        paths[fname] = p
    print(f"      All model files ready in {time.time() - t0:.1f}s.")
    return {
        "shard1": paths[files[0]],
        "lora": paths.get("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"),
        "mmproj": paths.get(profile["mmproj_file"]),
    }


def start_server(profile, paths):
    print(f"[3/4] Starting llama-server on 127.0.0.1:{PORT} ...")
    subprocess.run(["tmux", "kill-session", "-t", "qwen4"], stderr=subprocess.DEVNULL)
    time.sleep(1)

    n_threads = max(2, min(8, os.cpu_count() or 2))
    cmd = [
        str(LLAMA_DIR / "llama-server"),
        "-m", paths["shard1"],
        "-ngl", "99",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-fa", profile["fa"],
        "--jinja",
        "-c", str(profile["ctx"]),
        "-np", str(profile["parallel"]),
        "-t", str(n_threads),
        "--no-warmup",
        "--alias", "qwen4-35b-uncensored",
        "--temp", "0.35",
        "--top-k", "20",
        "--top-p", "0.9",
        "--min-p", "0",
        "--repeat-penalty", "1",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--api-key", API_KEY,
    ]
    if profile["ple_offload"]:
        cmd += ["-ot", "per_layer_token_embd=CPU"]
    if profile["fa"] == "on" and profile["kv_type"] != "f16":
        cmd += ["-ctk", profile["kv_type"], "-ctv", profile["kv_type"]]
    if paths.get("lora"):
        cmd += ["--lora", paths["lora"]]
    if paths.get("mmproj"):
        cmd += ["--mmproj", paths["mmproj"]]
    if REASONING_EFFORT and REASONING_EFFORT != "default":
        cmd += ["--reasoning-effort", REASONING_EFFORT]

    env_prefix = f"LD_LIBRARY_PATH={LLAMA_DIR}:/usr/lib64-nvidia:$LD_LIBRARY_PATH"
    if profile["disable_graphs"]:
        env_prefix = f"GGML_CUDA_DISABLE_GRAPHS=1 {env_prefix}"

    shell_cmd = f"{env_prefix} " + " ".join(shlex.quote(x) for x in cmd) + f" 2>&1 | tee {LOG_FILE}"
    subprocess.run(["tmux", "new-session", "-d", "-s", "qwen4", shell_cmd], check=True)

    print("      Waiting for model load & server readiness (typically 60-150s)...")
    t0 = time.time()
    for _ in range(180):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as resp:
                if b"ok" in resp.read():
                    print(f"      llama-server READY in {time.time() - t0:.1f}s!")
                    # 自动发送 1 条 4-token 预热请求，消除首条对话的冷启动/page-in 延迟
                    print("      Running 4-token warmup pass...")
                    wt0 = time.time()
                    try:
                        wreq = urllib.request.Request(
                            f"http://127.0.0.1:{PORT}/v1/chat/completions",
                            data=json.dumps({
                                "model": "qwen4-35b-uncensored",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 4,
                            }).encode(),
                            headers={
                                "Authorization": f"Bearer {API_KEY}",
                                "Content-Type": "application/json",
                            },
                        )
                        urllib.request.urlopen(wreq, timeout=180).read()
                        print(f"      Warmup finished in {time.time() - wt0:.1f}s!")
                    except Exception as we:
                        print(f"      Warmup note (non-fatal): {we}")
                    return
        except Exception:
            pass
        chk = subprocess.run(["tmux", "has-session", "-t", "qwen4"], stderr=subprocess.DEVNULL)
        if chk.returncode != 0:
            print("ERROR: llama-server exited early! Last 40 lines:")
            if LOG_FILE.exists():
                print("\n".join(LOG_FILE.read_text(errors="replace").splitlines()[-40:]))
            sys.exit(1)
        time.sleep(2)
    raise TimeoutError("llama-server did not become ready within 360s")


def start_tunnel():
    if TUNNEL_MODE == "none":
        return None
    print(f"[4/4] Starting tunnel (mode={TUNNEL_MODE}) ...")
    subprocess.run(["tmux", "kill-session", "-t", "tunnel"], stderr=subprocess.DEVNULL)

    if TUNNEL_MODE in ("cloudflared", "cf_named"):
        cf_bin = Path("/usr/local/bin/cloudflared")
        if not cf_bin.exists():
            subprocess.run(
                f'curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o "{cf_bin}" && chmod +x "{cf_bin}"',
                shell=True,
                check=True,
            )
        if TUNNEL_MODE == "cf_named":
            token = os.environ.get("CF_TUNNEL_TOKEN", "").strip()
            if not token:
                raise RuntimeError("TUNNEL_MODE=cf_named requires CF_TUNNEL_TOKEN")
            tcmd = f'{cf_bin} tunnel --no-autoupdate run --token "{token}" 2>&1 | tee {TUNNEL_LOG}'
            subprocess.run(["tmux", "new-session", "-d", "-s", "tunnel", tcmd], check=True)
            return "(Your configured Cloudflare Named Tunnel domain)"
        else:
            for attempt in range(1, 4):
                subprocess.run(["tmux", "kill-session", "-t", "tunnel"], stderr=subprocess.DEVNULL)
                if TUNNEL_LOG.exists():
                    TUNNEL_LOG.unlink()
                tcmd = f'{cf_bin} tunnel --url http://127.0.0.1:{PORT} --no-autoupdate 2>&1 | tee {TUNNEL_LOG}'
                subprocess.run(["tmux", "new-session", "-d", "-s", "tunnel", tcmd], check=True)
                for _ in range(25):
                    if TUNNEL_LOG.exists():
                        txt = TUNNEL_LOG.read_text(errors="replace")
                        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
                        if m:
                            return m.group(0)
                        if "status 429" in txt or "provisioning failed" in txt:
                            print(f"      trycloudflare rate-limited (attempt {attempt}/3), retrying in 5s...")
                            break
                    time.sleep(1)
                time.sleep(5)
            print("      WARN: trycloudflare hit 429 rate limit on this shared Colab IP.")
            print("            Recommended: set TUNNEL_MODE=ngrok (free static domain) or use local SSH port-forwarding via colab_qwen4.sh!")
            return None

    elif TUNNEL_MODE == "ngrok":
        token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
        domain = os.environ.get("NGROK_DOMAIN", "").strip()
        if not token:
            raise RuntimeError("TUNNEL_MODE=ngrok requires NGROK_AUTHTOKEN")
        if not shutil.which("ngrok"):
            subprocess.run(["uv", "pip", "install", "--system", "-q", "pyngrok"], check=True)
            from pyngrok import ngrok
            ngrok.set_auth_token(token)
            kwargs = {"addr": PORT, "proto": "http"}
            if domain:
                kwargs["domain"] = domain
            tun = ngrok.connect(**kwargs)
            return tun.public_url
        else:
            subprocess.run(["ngrok", "config", "add-authtoken", token], check=True)
            d_arg = f"--domain={domain}" if domain else ""
            subprocess.run(
                ["tmux", "new-session", "-d", "-s", "tunnel", f"ngrok http {d_arg} {PORT} --log=stdout 2>&1 | tee {TUNNEL_LOG}"],
                check=True,
            )
            time.sleep(4)
            return f"https://{domain}" if domain else "(check /content/tunnel.log)"
    return None


def start_image_server(profile):
    if not profile.get("image_gen"):
        print(f"[img] Skipped Qwen-Image-2.1 (VRAM insufficient or disabled for this GPU tier).")
        return False
    img_script = Path("/content/image_server.py")
    if not img_script.exists():
        print("[img] WARN: /content/image_server.py not found; skipping image server.")
        return False
    print(
        f"[img] Launching Qwen-Image-2.1 Uncensored-Omni async in tmux 'qwen_img' "
        f"(port={IMAGE_PORT}, mode={profile['image_device']}, turbo={IMAGE_TURBO_STEPS}-step)..."
    )
    subprocess.run(["tmux", "kill-session", "-t", "qwen_img"], stderr=subprocess.DEVNULL)
    env_parts = [
        "PYTHONUNBUFFERED=1",
        "HF_XET_HIGH_PERFORMANCE=1",
        f"IMAGE_PORT={IMAGE_PORT}",
        f"IMAGE_DEVICE={shlex.quote(profile['image_device'])}",
        f"IMAGE_TURBO_STEPS={IMAGE_TURBO_STEPS}",
        f"QWEN4_API_KEY={shlex.quote(API_KEY)}",
    ]
    if HF_TOKEN:
        env_parts.append(f"HF_TOKEN={shlex.quote(HF_TOKEN)}")
    cmd = " ".join(env_parts) + f" python3 -u /content/image_server.py 2>&1 | tee {IMAGE_LOG_FILE}"
    subprocess.run(["tmux", "new-session", "-d", "-s", "qwen_img", cmd], check=True)
    # Wait briefly until HTTP listener binds (model downloads/loads asynchronously in background)
    for _ in range(15):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{IMAGE_PORT}/health", timeout=2)
            break
        except Exception as e:
            if getattr(e, "code", None) in (202, 503):
                break
        time.sleep(1)
    print(f"      Image server listening on http://127.0.0.1:{IMAGE_PORT} (model downloading/loading in background; Qwen4 chat is already usable!)")
    return True


def main():
    gpu = detect_gpu()
    profile = select_profile(gpu)
    print("=" * 68)
    print(f"GPU Detected : {gpu['name']} | VRAM: {gpu['vram_gib']:.1f} GiB | SM {gpu['cc']} | RAM: {gpu['ram_gib']:.1f} GiB")
    print(f"Auto Profile : {profile['tier']}")
    print(
        f"Quant={profile['quant']} | PLE_CPU_Offload={profile['ple_offload']} | "
        f"CTX={profile['ctx']} | FA={profile['fa']} | KV={profile['kv_type']} | "
        f"Vision={ENABLE_VISION} ({profile['mmproj_file'] if ENABLE_VISION else 'off'}) | "
        f"RepairLoRA={ENABLE_REPAIR_LORA} | "
        f"ImageGen={profile['image_gen']} ({profile['image_device'] if profile['image_gen'] else 'skipped'})"
    )
    print("=" * 68)

    install_llama_cpp()
    paths = download_models(profile)
    start_server(profile, paths)
    img_started = start_image_server(profile)
    public_url = start_tunnel()

    info = {
        "gpu": gpu,
        "profile": profile,
        "local_url": f"http://127.0.0.1:{PORT}",
        "image_local_url": f"http://127.0.0.1:{IMAGE_PORT}" if img_started else None,
        "public_url": public_url,
        "api_base_local": f"http://127.0.0.1:{PORT}/v1",
        "api_base_public": f"{public_url}/v1" if public_url and public_url.startswith("http") else None,
        "api_key": API_KEY,
        "model_alias": "qwen4-35b-uncensored",
    }
    Path("/content/qwen4_connection.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    print("\n" + "=" * 68)
    print("  Qwen4-35B-A3B-Uncensored IS READY!")
    print(f"  Model Alias : {info['model_alias']}")
    print(f"  API Key     : {API_KEY}")
    print(f"  Local URL   : http://127.0.0.1:{PORT}/v1")
    if img_started:
        step_label = f"{IMAGE_TURBO_STEPS}-step Turbo" if IMAGE_TURBO_STEPS in (4, 8) else "35-step Full"
        print(f"  Image API   : http://127.0.0.1:{IMAGE_PORT} (Qwen-Image-2.1 Uncensored-Omni {step_label}, loading in background)")
    else:
        print("  Image API   : Skipped (auto-enabled only on >= 70 GiB GPUs: G4 / H100 / A100-80GB)")
    if public_url:
        print(f"  Public WebUI: {public_url}")
        print(f"  Public API  : {public_url}/v1")
    print("=" * 68)


if __name__ == "__main__":
    main()
