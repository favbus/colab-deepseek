#!/usr/bin/env python3
import html
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path
from tqdm.auto import tqdm

VARIANTS = {
    "uncensored": {
        "id": "qwen4-35b-uncensored",
        "title": "Qwen4-35B-A3B Uncensored",
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "rev": "v6",
        "shards": [
            ("Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf", 38_232_744_224),
            ("Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf", 21_760_487_616),
        ],
        "lora": ("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 4_006_208),
        "mmproj": ("mmproj-Qwen4-35B-A3B-BF16.gguf", 902_822_048),
    },
    "official": {
        "id": "qwen4-35b",
        "title": "Qwen4-35B-A3B Official",
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "main",
        "shards": [
            ("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 38_232_743_776),
            ("Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", 21_760_487_616),
        ],
        "lora": None,
        "mmproj": ("mmproj-BF16.gguf", 902_822_144),
    },
}

VARIANT = os.environ.get("VARIANT", "uncensored").strip().lower()
SPEC = VARIANTS[VARIANT]
MODEL_ID = SPEC["id"]
MODEL_TITLE = SPEC["title"]

GIB = 1024 ** 3
LLAMA_DIR = Path("/content/llama")
KEY_FILE = Path("/content/.qwen4_api_key")
LOG_FILE = Path("/content/qwen4_server.log")
TUNNEL_LOG = Path("/content/qwen4_tunnel.log")

PORT = int(os.environ.get("QWEN4_PORT", "18080"))
_ctx_raw = os.environ.get("MAX_CONTEXT", "262144").strip().lower()
MAX_CONTEXT = int(float(_ctx_raw[:-1]) * (1048576 if _ctx_raw.endswith("m") else 1024)) if _ctx_raw[-1:] in ("k", "m") else int(_ctx_raw)
VISION = os.environ.get("ENABLE_VISION", "1") != "0"
RELOAD = os.environ.get("RELOAD", "0") == "1"


def disp_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def pad(s: str, width: int) -> str:
    return s + " " * max(0, width - disp_width(s))


def file_ready(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def tmux_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name], stderr=subprocess.DEVNULL).returncode == 0


def tmux_start(name: str, cmd: str):
    subprocess.run(["tmux", "kill-session", "-t", name], stderr=subprocess.DEVNULL)
    subprocess.run(["tmux", "new-session", "-d", "-s", name, cmd], check=True)


def make_status():
    if "ipykernel" in sys.modules:
        from IPython.display import Pretty, display
        handle = None

        def update(text: str, final: bool = False):
            nonlocal handle
            if handle is None:
                handle = display(Pretty(text), display_id=True)
            else:
                handle.update(Pretty(text))

        return update

    def update(text: str, final: bool = False):
        print(f"\r{text:<56s}", end="\n" if final else "", flush=True)

    return update


def get_api_key() -> str:
    key = os.environ.get("QWEN4_API_KEY", "").strip() or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    if not key:
        key = f"sk-qwen4-{secrets.token_urlsafe(12)}"
    KEY_FILE.write_text(key)
    return key


def pick_storage() -> Path:
    scratch = Path("/mnt/local-scratch")
    return scratch if scratch.is_dir() and os.access(scratch, os.W_OK) else Path("/content")


def gpu_summary() -> str:
    name, vram = [
        x.strip()
        for x in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0].split(",")
    ]
    ram = next(int(l.split()[1]) / 1048576 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:"))
    return f"{name} ({float(vram) / 1024:.0f} GiB) · RAM {ram:.0f} GiB"


def vram_used_bytes() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        return int(float(out) * 1024 * 1024)
    except Exception:
        return 0


def wait_dns(host: str, timeout: int = 30) -> bool:
    req = urllib.request.Request(
        f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
        headers={"Accept": "application/dns-json", "User-Agent": "colab-llm"},
    )
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                d = json.loads(r.read().decode())
                if d.get("Status") == 0 and d.get("Answer"):
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def probe_server(base_url: str, api_key: str, timeout: float = 5.0):
    try:
        headers = {"Authorization": f"Bearer {api_key}"}
        base = base_url.rstrip("/")
        with urllib.request.urlopen(urllib.request.Request(f"{base}/health", headers=headers), timeout=timeout) as r:
            if r.status != 200 or b"ok" not in r.read():
                return None
        with urllib.request.urlopen(urllib.request.Request(f"{base}/props", headers=headers), timeout=timeout) as r:
            props = json.loads(r.read().decode())
        alias = props.get("model_alias") or ""
        if alias != MODEL_ID:
            with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/models", headers=headers), timeout=timeout) as r:
                ids = [m.get("id") for m in json.loads(r.read().decode()).get("data", [])]
                if MODEL_ID not in ids:
                    return None
        return props
    except Exception:
        return None


def install_llama() -> Path:
    bin_path = LLAMA_DIR / "llama-server"
    if bin_path.exists():
        print("✓ 引擎 llama.cpp 已就绪", flush=True)
        return bin_path

    releases = json.loads(
        urllib.request.urlopen(
            urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15", headers={"User-Agent": "colab-qwen4"}),
            timeout=30,
        ).read().decode()
    )
    pair = None
    for r in releases:
        t = r["tag_name"]
        by_name = {a["name"]: a for a in r.get("assets", [])}
        b, c = f"llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        if b in by_name and c in by_name:
            pair = (by_name[b], by_name[c])
            break

    shutil.rmtree(LLAMA_DIR, ignore_errors=True)
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    if not shutil.which("tmux"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "tmux"], check=True)

    with tqdm(total=sum(a["size"] for a in pair), unit="B", unit_scale=True, unit_divisor=1024, desc=pad("⬇ 引擎 llama", 15)) as bar:
        for i, a in enumerate(pair):
            tgz = Path(f"/content/.qwen4_llama_{i}.tar.gz")
            req = urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "colab-qwen4"})
            with urllib.request.urlopen(req, timeout=120) as resp, tgz.open("wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
                    bar.update(len(chunk))
            subprocess.run(["tar", "-xz", "--strip-components=1", "-f", str(tgz), "-C", str(LLAMA_DIR)], check=True)
            tgz.unlink(missing_ok=True)
    return bin_path


def active_bytes(target_dir: Path, final_path: Path, start_ts: float) -> int:
    if final_path.is_file():
        return final_path.stat().st_size
    dl_dir = target_dir / ".cache" / "huggingface" / "download"
    if not dl_dir.is_dir():
        return 0
    sizes = []
    for f in dl_dir.rglob("*.incomplete"):
        try:
            st = f.stat()
            if st.st_mtime >= start_ts:
                sizes.append(st.st_size)
        except OSError:
            pass
    return max(sizes, default=0)


def download_file(repo: str, rev: str, filename: str, target_dir: Path, size: int, desc: str) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / filename
    if file_ready(final_path, size):
        sz = f"{size / GIB:.2f} GiB" if size >= GIB else f"{size / (1024 ** 2):.1f} MiB"
        print(f"✓ 复用 {desc} ({sz})", flush=True)
        return final_path

    if final_path.exists():
        final_path.unlink()
    root = target_dir.parent
    if shutil.disk_usage(target_dir).free < size + 4 * GIB:
        for d in ("ds_model", "ds_engram"):
            shutil.rmtree(root / d, ignore_errors=True)
    if shutil.disk_usage(target_dir).free < size + 4 * GIB:
        subprocess.run(["tmux", "kill-session", "-t", "qwen4"], stderr=subprocess.DEVNULL)
        time.sleep(1)
        for old_dir in root.glob("qwen4_*"):
            if old_dir != target_dir:
                shutil.rmtree(old_dir, ignore_errors=True)

    hf_cache, tmp_dir, dl_log = root / ".q4_hf_cache", root / ".q4_tmp", root / f".q4_{Path(filename).name}.log"
    hf_cache.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "HF_HOME": str(hf_cache),
        "HUGGINGFACE_HUB_CACHE": str(hf_cache / "hub"),
        "TMPDIR": str(tmp_dir),
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }
    code = f"from huggingface_hub import hf_hub_download; hf_hub_download({repo!r}, {filename!r}, revision={rev!r}, local_dir={str(target_dir)!r})"

    start_ts = time.time() - 0.5
    proc = None
    try:
        with dl_log.open("wb") as log_f:
            proc = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=log_f, stderr=subprocess.STDOUT)
            with tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=pad(f"⬇ {desc}", 15)) as bar:
                while proc.poll() is None:
                    time.sleep(0.8)
                    cur = min(active_bytes(target_dir, final_path, start_ts), size)
                    if cur > bar.n:
                        bar.update(cur - bar.n)
                if proc.returncode == 0 and file_ready(final_path, size) and size > bar.n:
                    bar.update(size - bar.n)
    except BaseException:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        raise
    finally:
        shutil.rmtree(hf_cache, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if proc.returncode != 0 or not file_ready(final_path, size):
        raise RuntimeError(dl_log.read_text(errors="replace")[-1500:])
    dl_log.unlink(missing_ok=True)
    return final_path


def start_server(bin_path: Path, shard1: Path, lora, mmproj, api_key: str):
    if not RELOAD and (props := probe_server(f"http://127.0.0.1:{PORT}", api_key, timeout=3.0)):
        cur_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
        cur_vis = bool((props.get("modalities") or {}).get("vision"))
        if cur_ctx == MAX_CONTEXT and cur_vis == VISION:
            print(f"✓ 复用运行中的 {MODEL_TITLE} ({MAX_CONTEXT // 1024}K)", flush=True)
            return

    LOG_FILE.unlink(missing_ok=True)
    n_threads = max(2, min(8, os.cpu_count() or 4))
    cmd = [
        str(bin_path),
        "-m", str(shard1),
        "-ngl", "99",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--jinja",
        "-c", str(MAX_CONTEXT),
        "-np", "1",
        "-t", str(n_threads),
        "--no-warmup",
        "--alias", MODEL_ID,
        "--temp", "0.35",
        "--top-k", "20",
        "--top-p", "0.9",
        "--min-p", "0",
        "--repeat-penalty", "1",
        "--reasoning-effort", "high",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--api-key", api_key,
        *(["--lora", str(lora)] if lora else []),
        *(["--mmproj", str(mmproj)] if mmproj else []),
    ]
    if tmux_alive("qwen4"):
        subprocess.run(["tmux", "kill-session", "-t", "qwen4"], stderr=subprocess.DEVNULL)
        for _ in range(10):
            if vram_used_bytes() < 4 * GIB:
                break
            time.sleep(1.0)
    vram_base = vram_used_bytes()
    vram_total = sum(s for _, s in SPEC["shards"]) + (SPEC["mmproj"][1] if VISION else 0) + MAX_CONTEXT * 10_880 + 2 * GIB
    env_str = f"LD_LIBRARY_PATH={shlex.quote(str(LLAMA_DIR))}:/usr/lib64-nvidia:${{LD_LIBRARY_PATH:-}}"
    tmux_start("qwen4", f"{env_str} {shlex.join(cmd)} > {shlex.quote(str(LOG_FILE))} 2>&1")

    t0 = time.time()
    ready = False
    with tqdm(total=vram_total, unit="B", unit_scale=True, unit_divisor=1024, desc=pad(f"⚙ 加载显存 {MAX_CONTEXT // 1024}K", 15)) as bar:
        while time.time() - t0 < 360:
            if probe_server(f"http://127.0.0.1:{PORT}", api_key, timeout=2.0):
                bar.update(max(0, vram_total - bar.n))
                ready = True
                break
            if not tmux_alive("qwen4"):
                raise RuntimeError("\n".join(LOG_FILE.read_text(errors="replace").splitlines()[-35:]))
            cur = min(vram_total - 1, max(0, vram_used_bytes() - vram_base))
            if cur > bar.n:
                bar.update(cur - bar.n)
            time.sleep(1.0)
    if not ready:
        raise TimeoutError("加载超时")

    set_status = make_status()
    set_status(f"⚡ 预热推理缓存 · {time.time() - t0:.0f}s")
    try:
        wreq = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps({"model": MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        urllib.request.urlopen(wreq, timeout=180).read()
    except Exception:
        pass
    set_status(f"✓ 推理引擎就绪 ({time.time() - t0:.0f}s)", final=True)


def ensure_tunnel(api_key: str) -> str:
    if tmux_alive("qwen4_tunnel") and TUNNEL_LOG.exists():
        if m := re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", TUNNEL_LOG.read_text(errors="replace")):
            for _ in range(3):
                if probe_server(m.group(0), api_key, timeout=6.0):
                    print(f"✓ 复用公网隧道 {m.group(0)}", flush=True)
                    return m.group(0)
                time.sleep(2)

    cf = Path("/usr/local/bin/cloudflared")
    if not cf.exists():
        subprocess.run(
            f'curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o "{cf}" && chmod +x "{cf}"',
            shell=True,
            check=True,
        )

    set_status = make_status()
    for attempt in range(1, 4):
        TUNNEL_LOG.unlink(missing_ok=True)
        tmux_start("qwen4_tunnel", f"{cf} tunnel --url http://127.0.0.1:{PORT} --protocol http2 --no-autoupdate > {TUNNEL_LOG} 2>&1")
        set_status(f"⚡ 建立公网隧道（{attempt}/3）...")
        url = None
        registered = False
        rate_limited = False
        for _ in range(30):
            if TUNNEL_LOG.exists():
                txt = TUNNEL_LOG.read_text(errors="replace")
                if not url and (m := re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)):
                    url = m.group(0)
                if "Registered tunnel connection" in txt:
                    registered = True
                if url and registered:
                    break
                if "status 429" in txt or "provisioning failed" in txt:
                    rate_limited = True
                    break
            time.sleep(1)

        if url and not rate_limited:
            wait_dns(url.split("://", 1)[1], timeout=30)
            time.sleep(2)
            for _ in range(15):
                if probe_server(url, api_key, timeout=6.0):
                    set_status(f"✓ 公网隧道就绪 {url}", final=True)
                    return url
                time.sleep(3)
        time.sleep(12 if rate_limited else 4)
    set_status("⚠ 隧道暂限流，重跑即可秒复用已加载服务重试", final=True)
    return ""


def print_card(url: str, api_key: str):
    ctx_k = f"{MAX_CONTEXT // 1024}K"
    vis = "ON" if VISION else "OFF"
    if "ipykernel" in sys.modules:
        from IPython.display import HTML, display
        e = html.escape
        rows = [
            ("Model", f"<code>{e(MODEL_ID)}</code>"),
            ("API Key", f"<code>{e(api_key)}</code>"),
            *(
                [
                    ("WebUI", f'<a href="{e(url)}" target="_blank">{e(url)}</a>'),
                    ("API Base", f"<code>{e(url)}/v1</code>"),
                    ("本地接入", f"<code>./qwen4-35b/connect.sh {e(url)}/v1 {e(api_key)}</code>"),
                ]
                if url
                else [("Local", f"<code>http://127.0.0.1:{PORT}/v1</code>")]
            ),
        ]
        tr = "".join(
            f'<tr><td style="padding:5px 14px 5px 0;opacity:.68;white-space:nowrap;font-weight:500">{k}</td>'
            f'<td style="padding:5px 0;word-break:break-all">{v}</td></tr>'
            for k, v in rows
        )
        display(HTML(
            '<div style="margin-top:10px;padding:14px 18px;border:1px solid rgba(128,128,128,.35);'
            'border-radius:10px;font-family:ui-sans-serif,-apple-system,sans-serif;max-width:880px;line-height:1.5">'
            '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding-bottom:10px;'
            'margin-bottom:8px;border-bottom:1px solid rgba(128,128,128,.22)">'
            f'<strong style="font-size:15px">{e(MODEL_TITLE)}</strong>'
            '<span style="font-size:12px;padding:2px 8px;border-radius:999px;background:rgba(128,128,128,.16)">Q8_0</span>'
            f'<span style="font-size:12px;padding:2px 8px;border-radius:999px;background:rgba(128,128,128,.16)">{ctx_k}</span>'
            f'<span style="font-size:12px;padding:2px 8px;border-radius:999px;background:rgba(128,128,128,.16)">Vision {vis}</span>'
            f'</div><table style="border-collapse:collapse;font-size:13px">{tr}</table></div>'
        ))
        return

    lines = [
        f"{MODEL_TITLE} · Q8_0 · {ctx_k} · Vision={vis}",
        f"Model    : {MODEL_ID}",
        f"API Key  : {api_key}",
        *(
            [
                f"WebUI    : {url}",
                f"API Base : {url}/v1",
                f"本地接入 : ./qwen4-35b/connect.sh {url}/v1 {api_key}",
            ]
            if url
            else [f"Local    : http://127.0.0.1:{PORT}/v1"]
        ),
    ]
    inner = max(disp_width(x) for x in lines)
    print(f"\n╭{'─' * (inner + 4)}╮")
    print(f"│  {pad(lines[0], inner)}  │")
    print(f"├{'─' * (inner + 4)}┤")
    for ln in lines[1:]:
        print(f"│  {pad(ln, inner)}  │")
    print(f"╰{'─' * (inner + 4)}╯", flush=True)


def main():
    api_key = get_api_key()
    storage = pick_storage()
    free_gib = shutil.disk_usage(storage).free / GIB
    print(f"● {gpu_summary()} · {storage} ({free_gib:.0f} GiB free)\n", flush=True)

    bin_path = install_llama()
    model_dir = storage / f"qwen4_{VARIANT}"
    tag = "官方" if VARIANT == "official" else "无审"
    shard1 = download_file(SPEC["repo"], SPEC["rev"], SPEC["shards"][0][0], model_dir, SPEC["shards"][0][1], f"{tag}分片 1/2")
    download_file(SPEC["repo"], SPEC["rev"], SPEC["shards"][1][0], model_dir, SPEC["shards"][1][1], f"{tag}分片 2/2")
    lora = download_file(SPEC["repo"], SPEC["rev"], SPEC["lora"][0], model_dir, SPEC["lora"][1], "Repair-LoRA") if SPEC["lora"] else None
    mmproj = download_file(SPEC["repo"], SPEC["rev"], SPEC["mmproj"][0], model_dir, SPEC["mmproj"][1], "视觉 mmproj") if VISION else None

    start_server(bin_path, shard1, lora, mmproj, api_key)
    url = ensure_tunnel(api_key)
    print_card(url, api_key)


if __name__ == "__main__":
    main()
