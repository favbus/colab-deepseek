#!/usr/bin/env bash
set -euo pipefail

MAGPIE="/Applications/magpie.app/Contents/MacOS/magpie"
COLAB_BIN="${HOME}/.local/bin/colab"
PROVIDER_ID="colab-qwen4"
CODEX_MODELS_JSON="${HOME}/.codex/magpie-desktop-models.json"

detect_proxy() {
    for port in 7897 7890 10808 1087; do
        nc -z 127.0.0.1 "$port" 2>/dev/null && { echo "http://127.0.0.1:${port}"; return; }
    done
    echo ""
}

if [[ "${1:-}" == "stop" ]]; then
    PROXY="$(detect_proxy)"
    if [[ -n "${2:-}" ]]; then
        HTTPS_PROXY="$PROXY" "$COLAB_BIN" stop -s "$2"
        HTTPS_PROXY="$PROXY" "$COLAB_BIN" sessions
        exit 0
    fi
    OUT="$(HTTPS_PROXY="$PROXY" "$COLAB_BIN" sessions 2>&1)"
    echo "$OUT"
    SIDS=()
    while IFS= read -r sid; do
        [[ -n "$sid" ]] && SIDS+=("$sid")
    done < <(printf '%s\n' "$OUT" | grep -Eo '(gpu|tpu|cpu|m-s)-[a-zA-Z0-9_-]+' | sort -u || true)
    (( ${#SIDS[@]} == 0 )) && exit 0
    if (( ${#SIDS[@]} > 1 )); then
        printf '多个会话，请指定: ./connect.sh stop %s\n' "${SIDS[@]}"
        exit 1
    fi
    HTTPS_PROXY="$PROXY" "$COLAB_BIN" stop -s "${SIDS[0]}"
    HTTPS_PROXY="$PROXY" "$COLAB_BIN" sessions
    exit 0
fi

(( $# >= 2 )) || { echo "用法: $0 <URL> <API_KEY> [CTX] | $0 stop [ENDPOINT]"; exit 1; }

ROOT_URL="${1%/}"
ROOT_URL="${ROOT_URL%/v1}"
API_BASE="${ROOT_URL}/v1"
API_KEY="$2"
PROXY="$(detect_proxy)"

META="$(HTTPS_PROXY="$PROXY" curl -fsS --max-time 15 -H "Authorization: Bearer ${API_KEY}" "${ROOT_URL}/props" | python3 -c '
import json, sys
p = json.load(sys.stdin)
mid = p.get("model_alias") or "qwen4-35b-uncensored"
ctx = int((p.get("default_generation_settings") or {}).get("n_ctx") or 262144)
vis = "on" if (p.get("modalities") or {}).get("vision") else "off"
print(mid, ctx, vis)
')"
read -r MODEL_ID REMOTE_CTX VISION <<< "$META"
FULL_MODEL="${PROVIDER_ID}/${MODEL_ID}"
CTX="${3:-$REMOTE_CTX}"

OPTS=("url=${API_BASE}" "responses=" "key=${API_KEY}" "models=${MODEL_ID}" "context=${CTX}" "list=off" "fallback-for-others=no" "free=yes")
if "$MAGPIE" provider show "$PROVIDER_ID" >/dev/null 2>&1; then
    "$MAGPIE" provider set "$PROVIDER_ID" "${OPTS[@]}"
else
    "$MAGPIE" provider add "Colab Qwen4" "id=${PROVIDER_ID}" "${OPTS[@]}"
fi

"$MAGPIE" model spec "$FULL_MODEL" --context "$CTX" --vision "$VISION" --reasoning-override low,high,xhigh

WINDOWS="$("$MAGPIE" model window codex)"
PAIRS=()
while read -r k v; do
    [[ -z "$k" || -z "$v" || "$k" == "$MODEL_ID" ]] && continue
    PAIRS+=("${k}=${v}")
done <<< "$WINDOWS"
PAIRS+=("${MODEL_ID}=${CTX}")
"$MAGPIE" model window codex "${PAIRS[@]}"

clean_codex_catalog() {
    python3 - "$CODEX_MODELS_JSON" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rules = {"colab-deepseek/": ("none", "low", "high", "max"), "colab-qwen4/": ("low", "high", "xhigh")}
if p.exists():
    d = json.loads(p.read_text())
    for m in d.get("models", []):
        slug = m.get("slug", "")
        for pref, allowed in rules.items():
            if slug.startswith(pref):
                m["default_reasoning_level"] = "high"
                m["supported_reasoning_levels"] = [x for x in m.get("supported_reasoning_levels", []) if x.get("effort") in allowed]
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(p)
PY
}

clean_codex_catalog
"$MAGPIE" sync
clean_codex_catalog

"$MAGPIE" provider test "$PROVIDER_ID" --as codex "$MODEL_ID"
