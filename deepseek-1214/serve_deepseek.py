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
    "uncensored": (
        "deepseek-v4.1-flash-1214-uncensored",
        "DeepSeek-V4.1-Flash-1214 Uncensored",
        "WaveCut/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-NInfer-all",
        "DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-ninfer-v3.ninfer",
        148_100_252_928,
    ),
    "official": (
        "deepseek-v4.1-flash-1214",
        "DeepSeek-V4.1-Flash-1214 Official",
        "WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all",
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-ninfer-v3.ninfer",
        147_464_226_048,
    ),
}

VARIANT = os.environ.get("VARIANT", "uncensored").strip().lower()
MODEL_ID, MODEL_TITLE, MODEL_REPO, MODEL_FILE, MODEL_BYTES = VARIANTS[VARIANT]

ENGRAM_REPO = "WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all"
ENGRAM_FILE = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer"
ENGRAM_BYTES = 110_940_717_600

GIB = 1024 ** 3
NINFER_DIR = Path("/content/ninfer")
KEY_FILE = Path("/content/.ds_api_key")
LOG_FILE = Path("/content/deepseek_server.log")
TUNNEL_LOG = Path("/content/ds_tunnel.log")
WEIGHT_RE = re.compile(r"loading weights\s+([\d.]+)%")

PORT = int(os.environ.get("DS_PORT", "18082"))
_ctx_raw = os.environ.get("MAX_CONTEXT", "524288").strip().lower()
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
    key = os.environ.get("DS_API_KEY", "").strip() or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    if not key:
        key = f"sk-ds-{secrets.token_urlsafe(12)}"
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


def probe_models(base_url: str, api_key: str, timeout: float = 5.0):
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return next((m for m in json.loads(r.read().decode()).get("data", []) if m.get("id") == MODEL_ID), None)
    except Exception:
        return None


def install_ninfer() -> Path:
    bin_path = NINFER_DIR / "ninfer-serve"
    if bin_path.exists():
        print("✓ 引擎 NInfer-all 已就绪", flush=True)
        return bin_path

    rel = json.loads(
        urllib.request.urlopen(
            urllib.request.Request("https://api.github.com/repos/iamwavecut/ninfer-all/releases/latest", headers={"User-Agent": "colab-deepseek"}),
            timeout=30,
        ).read().decode()
    )
    assets = rel.get("assets", [])
    parts = next(
        (sorted([a for a in assets if a["name"].startswith(p) and ".tar.zst" in a["name"]], key=lambda a: a["name"])
         for p in ("ninfer-linux-x64-cuda12.9-sm", "ninfer-linux-x64-cuda12.9-13.4-")
         if any(a["name"].startswith(p) and ".tar.zst" in a["name"] for a in assets)),
        [],
    )

    shutil.rmtree(NINFER_DIR, ignore_errors=True)
    NINFER_DIR.mkdir(parents=True, exist_ok=True)
    zst = Path("/content/.ds_ninfer.tar.zst")

    with tqdm(total=sum(a["size"] for a in parts), unit="B", unit_scale=True, unit_divisor=1024, desc=pad("⬇ 引擎 NInfer", 15)) as bar:
        with zst.open("wb") as out:
            for a in parts:
                req = urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "colab-deepseek"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    while chunk := resp.read(1024 * 1024):
                        out.write(chunk)
                        bar.update(len(chunk))

    missing = [t for t in ("zstd", "tmux") if not shutil.which(t)]
    if missing:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", *missing], check=True)

    subprocess.run(["tar", "--zstd", "-xf", str(zst), "-C", str(NINFER_DIR)], check=True)
    zst.unlink(missing_ok=True)
    if not bin_path.exists():
        for item in list(next(NINFER_DIR.rglob("ninfer-serve")).parent.iterdir()):
            shutil.move(str(item), str(NINFER_DIR / item.name))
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


def download_file(repo: str, filename: str, target_dir: Path, size: int, desc: str) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / filename
    if file_ready(final_path, size):
        print(f"✓ 复用 {desc} ({size / GIB:.1f} GiB)", flush=True)
        return final_path

    if final_path.exists():
        final_path.unlink()
    root = target_dir.parent
    if shutil.disk_usage(target_dir).free < size + 4 * GIB:
        for old_dir in root.glob("qwen4_*"):
            shutil.rmtree(old_dir, ignore_errors=True)
    if shutil.disk_usage(target_dir).free < size + 4 * GIB:
        subprocess.run(["tmux", "kill-session", "-t", "deepseek"], stderr=subprocess.DEVNULL)
        time.sleep(1)
        for old in target_dir.glob("*.ninfer"):
            old.unlink(missing_ok=True)

    hf_cache, tmp_dir, dl_log = root / ".ds_hf_cache", root / ".ds_tmp", root / f".ds_{target_dir.name}.log"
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
    code = f"from huggingface_hub import hf_hub_download; hf_hub_download({repo!r}, {filename!r}, local_dir={str(target_dir)!r})"

    start_ts = time.time() - 0.5
    proc = None
    try:
        with dl_log.open("wb") as log_f:
            proc = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=log_f, stderr=subprocess.STDOUT)
            with tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=pad(f"⬇ {desc}", 15)) as bar:
                while proc.poll() is None:
                    time.sleep(1.0)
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


def start_server(bin_path: Path, model_path: Path, engram_path: Path, api_key: str):
    if not RELOAD and (m := probe_models(f"http://127.0.0.1:{PORT}", api_key, timeout=3.0)):
        if int(m.get("context_window") or 0) == MAX_CONTEXT and bool((m.get("modalities") or {}).get("vision")) == VISION:
            print(f"✓ 复用运行中的 {MODEL_TITLE} ({MAX_CONTEXT // 1024}K)", flush=True)
            return

    LOG_FILE.unlink(missing_ok=True)
    cmd = [
        str(bin_path), str(model_path),
        "--ngram-table", str(engram_path),
        "--model-id", MODEL_ID,
        "--expert-residency", "host",
        "--ngram-residency", "ram-hot",
        "--ngram-ram-mib", "16384",
        "--ngram-io", "buffered",
        "--max-context", str(MAX_CONTEXT),
        "--max-concurrency", "1",
        "--spec", "dspark",
        "--cors",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--api-key", api_key,
        *(["--vision"] if VISION else []),
    ]
    if tmux_alive("deepseek"):
        subprocess.run(["tmux", "kill-session", "-t", "deepseek"], stderr=subprocess.DEVNULL)
        for _ in range(10):
            if vram_used_bytes() < 4 * GIB:
                break
            time.sleep(1.0)
    tmux_start("deepseek", f"cd {shlex.quote(str(NINFER_DIR))} && {shlex.join(cmd)} > {shlex.quote(str(LOG_FILE))} 2>&1")

    t0 = time.time()
    with tqdm(total=MODEL_BYTES, unit="B", unit_scale=True, unit_divisor=1024, desc=pad(f"⚙ 加载权重 {MAX_CONTEXT // 1024}K", 15)) as bar:
        while time.time() - t0 < 720:
            if probe_models(f"http://127.0.0.1:{PORT}", api_key, timeout=2.0):
                bar.update(max(0, MODEL_BYTES - bar.n))
                print(f"✓ 推理引擎就绪 ({time.time() - t0:.0f}s)", flush=True)
                return
            if not tmux_alive("deepseek"):
                raise RuntimeError("\n".join(LOG_FILE.read_text(errors="replace").splitlines()[-30:]))
            if LOG_FILE.exists():
                txt = LOG_FILE.read_text(errors="replace")
                if matches := WEIGHT_RE.findall(txt):
                    cur = min(MODEL_BYTES, int(MODEL_BYTES * float(matches[-1]) / 100.0))
                    if cur > bar.n:
                        bar.update(cur - bar.n)
                if "weights ready" in txt:
                    bar.update(max(0, MODEL_BYTES - bar.n))
                    break
            time.sleep(2.0)

    t_init = time.time()
    set_status = make_status()
    while time.time() - t0 < 720:
        if probe_models(f"http://127.0.0.1:{PORT}", api_key, timeout=2.0):
            set_status(f"✓ 推理引擎就绪 ({time.time() - t0:.0f}s)", final=True)
            return
        if not tmux_alive("deepseek"):
            raise RuntimeError("\n".join(LOG_FILE.read_text(errors="replace").splitlines()[-30:]))
        set_status(f"⚡ 初始化引擎与热表 · {time.time() - t_init:.0f}s")
        time.sleep(2.0)
    raise TimeoutError("加载超时")


def ensure_tunnel(api_key: str) -> str:
    if tmux_alive("ds_tunnel") and TUNNEL_LOG.exists():
        if m := re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", TUNNEL_LOG.read_text(errors="replace")):
            for _ in range(3):
                if probe_models(m.group(0), api_key, timeout=6.0):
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
        tmux_start("ds_tunnel", f"{cf} tunnel --url http://127.0.0.1:{PORT} --protocol http2 --no-autoupdate > {TUNNEL_LOG} 2>&1")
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
                if probe_models(url, api_key, timeout=6.0):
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
                    ("本地接入", f"<code>./deepseek-1214/connect.sh {e(url)}/v1 {e(api_key)}</code>"),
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
            f'<span style="font-size:12px;padding:2px 8px;border-radius:999px;background:rgba(128,128,128,.16)">{ctx_k}</span>'
            '<span style="font-size:12px;padding:2px 8px;border-radius:999px;background:rgba(128,128,128,.16)">DSpark</span>'
            f'<span style="font-size:12px;padding:2px 8px;border-radius:999px;background:rgba(128,128,128,.16)">Vision {vis}</span>'
            f'</div><table style="border-collapse:collapse;font-size:13px">{tr}</table></div>'
        ))
        return

    lines = [
        f"{MODEL_TITLE} · {ctx_k} · DSpark · Vision={vis}",
        f"Model    : {MODEL_ID}",
        f"API Key  : {api_key}",
        *(
            [
                f"WebUI    : {url}",
                f"API Base : {url}/v1",
                f"本地接入 : ./deepseek-1214/connect.sh {url}/v1 {api_key}",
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

    bin_path = install_ninfer()
    engram_path = download_file(ENGRAM_REPO, ENGRAM_FILE, storage / "ds_engram", ENGRAM_BYTES, "Engram 查表")
    model_path = download_file(MODEL_REPO, MODEL_FILE, storage / "ds_model", MODEL_BYTES, "DeepSeek 官方" if VARIANT == "official" else "DeepSeek 无审")
    start_server(bin_path, model_path, engram_path, api_key)
    url = ensure_tunnel(api_key)
    print_card(url, api_key)


if __name__ == "__main__":
    main()
