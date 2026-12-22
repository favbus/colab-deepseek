#!/usr/bin/env bash
# 本机一键管理 Colab Qwen4-35B-A3B-Uncensored 服务（支持自适应显卡精度 + 原生 SSH 本地加密端口转发）
# 用法:
#   ./colab_qwen4.sh start [auto|G4|H100|A100|L4|T4] [QUANT_OVERRIDE]
#   ./colab_qwen4.sh tunnel         # 仅重连本地 18080 端口转发
#   ./colab_qwen4.sh status         # 查看会话状态、连接信息与剩余计算单元
#   ./colab_qwen4.sh stop           # 彻底断开并销毁所有 Colab 显卡实例（停止扣费）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION_NAME="${QWEN4_SESSION:-qwen4}"
LOCAL_PORT="${QWEN4_PORT:-18080}"
IMAGE_PORT="${IMAGE_PORT:-18081}"
API_KEY="${QWEN4_API_KEY:-sk-qwen4-local}"
ENABLE_VISION="${ENABLE_VISION:-1}"
ENABLE_REPAIR_LORA="${ENABLE_REPAIR_LORA:-1}"
ENABLE_IMAGE_GEN="${ENABLE_IMAGE_GEN:-auto}"
IMAGE_TURBO_STEPS="${IMAGE_TURBO_STEPS:-8}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
CTX_OVERRIDE="${CTX_OVERRIDE:-0}"

# 自动检测 macOS 系统代理（解决 colab exec/ssh 连接 *.colab.dev 需显式代理环境变量问题）
setup_proxy() {
  if [[ -z "${HTTPS_PROXY:-}" && "$(uname -s)" == "Darwin" ]]; then
    local enabled host port
    enabled="$(scutil --proxy 2>/dev/null | awk '/HTTPSEnable/ {print $3; exit}')"
    if [[ "$enabled" == "1" ]]; then
      host="$(scutil --proxy 2>/dev/null | awk '/HTTPSProxy/ {print $3; exit}')"
      port="$(scutil --proxy 2>/dev/null | awk '/HTTPSPort/ {print $3; exit}')"
      if [[ -n "$host" && -n "$port" ]]; then
        export HTTPS_PROXY="http://${host}:${port}"
        export HTTP_PROXY="http://${host}:${port}"
        echo "[local] Auto-detected macOS proxy: ${HTTPS_PROXY}"
      fi
    fi
  fi
}

COLAB_BIN="$(command -v colab || echo "$HOME/.local/bin/colab")"
if [[ ! -x "$COLAB_BIN" ]]; then
  echo "ERROR: colab CLI not found. Run: uv tool install google-colab-cli"
  exit 1
fi

setup_proxy

cmd_start() {
  local target_gpu="${1:-auto}"
  local quant_override="${2:-auto}"

  # 检查是否已有同名会话
  if "$COLAB_BIN" status -s "$SESSION_NAME" >/dev/null 2>&1; then
    echo "[local] Session '$SESSION_NAME' already exists, reusing it."
  else
    local gpus=()
    if [[ "$target_gpu" == "auto" ]]; then
      gpus=(G4 A100 H100 L4 T4)
    else
      gpus=("$target_gpu")
    fi

    local allocated=""
    local retries_env=()
    if [[ "$target_gpu" == "auto" ]]; then
      retries_env=(env COLAB_CLI_ASSIGN_RETRIES=0)
    fi
    for g in "${gpus[@]}"; do
      echo "[local] Trying to allocate GPU: $g ..."
      if "${retries_env[@]}" "$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$g"; then
        echo "[local] Allocated $g! Waiting up to 45s for SSH readiness..."
        local ssh_ok=""
        for w in $(seq 1 9); do
          sleep 5
          if "$COLAB_BIN" ssh --force -s "$SESSION_NAME" -- echo SSH_OK >/dev/null 2>&1; then
            ssh_ok="1"
            break
          fi
        done
        if [[ -n "$ssh_ok" ]]; then
          allocated="$g"
          break
        else
          echo "[local] GPU $g SSH endpoint unreachable after 45s, releasing and trying next..."
          "$COLAB_BIN" stop -s "$SESSION_NAME" 2>/dev/null || true
          local ep
          ep="$("$COLAB_BIN" sessions 2>/dev/null | awk '/^\[\?\]/ {print $2}' | head -n 1 || true)"
          [[ -n "$ep" ]] && "$COLAB_BIN" stop -s "$ep" 2>/dev/null || true
        fi
      else
        echo "[local] GPU $g unavailable right now, trying next..."
      fi
    done

    if [[ -z "$allocated" ]]; then
      echo "ERROR: Could not allocate any GPU via CLI. Try opening qwen4_colab_auto.ipynb in Colab Web UI."
      exit 1
    fi
    echo "[local] Allocated GPU: $allocated"
  fi

  echo "[local] Uploading deploy_remote.py & image_server.py to '$SESSION_NAME' ..."
  "$COLAB_BIN" ssh --force -s "$SESSION_NAME" -- bash -c "cat > /content/deploy_remote.py" < "$SCRIPT_DIR/deploy_remote.py"
  "$COLAB_BIN" ssh --force -s "$SESSION_NAME" -- bash -c "cat > /content/image_server.py" < "$SCRIPT_DIR/image_server.py"

  "$COLAB_BIN" ssh --force -s "$SESSION_NAME" -- env \
    PYTHONUNBUFFERED=1 \
    QUANT_OVERRIDE="$quant_override" \
    ENABLE_VISION="$ENABLE_VISION" \
    ENABLE_REPAIR_LORA="$ENABLE_REPAIR_LORA" \
    ENABLE_IMAGE_GEN="$ENABLE_IMAGE_GEN" \
    IMAGE_TURBO_STEPS="$IMAGE_TURBO_STEPS" \
    REASONING_EFFORT="$REASONING_EFFORT" \
    CTX_OVERRIDE="$CTX_OVERRIDE" \
    QWEN4_PORT="$LOCAL_PORT" \
    IMAGE_PORT="$IMAGE_PORT" \
    QWEN4_API_KEY="$API_KEY" \
    TUNNEL_MODE="none" \
    HF_TOKEN="${HF_TOKEN:-}" \
    python3 -u /content/deploy_remote.py

  local summary ctx_val
  summary="$("$COLAB_BIN" ssh --force -s "$SESSION_NAME" -- python3 -c "import json; d=json.load(open('/content/qwen4_connection.json')); g=d['gpu']; p=d['profile']; img=('启用(' + p['image_device'] + ')' if p.get('image_gen') else '已跳过'); print('%s (%.1f GiB) | %s | 精度: %s | 上下文: %s | PLE_CPU: %s | 生图: %s' % (g['name'], g['vram_gib'], p['tier'], p['quant'], p['ctx'], p['ple_offload'], img))" 2>/dev/null || true)"
  ctx_val="$("$COLAB_BIN" ssh --force -s "$SESSION_NAME" -- python3 -c "import json; print(json.load(open('/content/qwen4_connection.json'))['profile']['ctx'])" 2>/dev/null || true)"
  if [[ -n "$ctx_val" && -x "/Applications/magpie.app/Contents/MacOS/magpie" ]]; then
    local ctx_k="$(( ctx_val / 1024 ))k"
    echo "[local] Syncing Magpie context window for colab-qwen4 -> ${ctx_k} (actual ${ctx_val} tokens)..."
    /Applications/magpie.app/Contents/MacOS/magpie provider set colab-qwen4 context="${ctx_k}" >/dev/null 2>&1 || true
  fi

  echo ""
  echo "[local] Deployment ready! Opening encrypted SSH port-forward to http://127.0.0.1:${LOCAL_PORT} ..."
  cmd_tunnel "$summary"
}

cmd_tunnel() {
  local summary="${1:-}"
  echo "======================================================================"
  echo "  本地加密双端口转发已启动 (按 Ctrl+C 断开转发；停止计费请运行 ./colab_qwen4.sh stop)"
  [[ -n "$summary" ]] && echo "  当前配置     : ${summary}"
  echo "  Web 聊天界面 : http://127.0.0.1:${LOCAL_PORT}"
  echo "  OpenAI API   : http://127.0.0.1:${LOCAL_PORT}/v1"
  echo "  生图 API     : http://127.0.0.1:${IMAGE_PORT} (仅 G4/H100/A100-80G 自动启用)"
  echo "  API Key      : ${API_KEY}"
  echo "  Codex 模型名 : colab-qwen4/qwen4-35b-uncensored (生图 MCP: qwen-image)"
  echo "======================================================================"
  local ssh_key="${HOME}/.ssh/id_ed25519"
  local proxy_cmd="env HTTPS_PROXY=${HTTPS_PROXY:-} HTTP_PROXY=${HTTP_PROXY:-} ${COLAB_BIN} ssh --proxy-mode --force -s ${SESSION_NAME}"
  exec ssh \
    -i "$ssh_key" \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 \
    -o "ProxyCommand=${proxy_cmd}" \
    -N \
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${LOCAL_PORT}" \
    -L "127.0.0.1:${IMAGE_PORT}:127.0.0.1:${IMAGE_PORT}" \
    root@colab
}

cmd_status() {
  echo "=== Colab Sessions ==="
  "$COLAB_BIN" sessions
  echo "=== Compute Units ==="
  "$COLAB_BIN" usage
}

cmd_stop() {
  echo "[local] Stopping all active Colab sessions..."
  "$COLAB_BIN" stop --all 2>/dev/null || true
  # 顺手清理任何网页端遗留的 orphan 会话
  local endpoints
  endpoints="$("$COLAB_BIN" sessions 2>/dev/null | awk '/^\[\?\]/ {print $2}' || true)"
  if [[ -n "$endpoints" ]]; then
    while IFS= read -r ep; do
      [[ -n "$ep" ]] && "$COLAB_BIN" stop -s "$ep" || true
    done <<< "$endpoints"
  fi
  echo "=== Verified Clean State ==="
  "$COLAB_BIN" sessions
  "$COLAB_BIN" usage
}

cmd_link() {
  local magpie="/Applications/magpie.app/Contents/MacOS/magpie"
  if [[ ! -x "$magpie" ]]; then
    echo "ERROR: Magpie not found at $magpie"
    exit 1
  fi
  local target="${1:-}"
  local key="${2:-}"
  if [[ -z "$target" ]]; then
    echo "用法:"
    echo "  ./colab_qwen4.sh link local                        # 切回本机 CLI 转发 (127.0.0.1:${LOCAL_PORT})"
    echo "  ./colab_qwen4.sh link https://xxx.trycloudflare.com/v1 sk-qwen4-xxx  # 指向网页端 Colab 公网地址"
    exit 1
  fi
  if [[ "$target" == "local" ]]; then
    "$magpie" provider set colab-qwen4 \
      url="http://127.0.0.1:${LOCAL_PORT}/v1" \
      responses="" \
      key="${key:-$API_KEY}"
  else
    # 自动补齐末尾 /v1
    [[ "$target" == */v1 ]] || target="${target%/}/v1"
    if [[ -n "$key" ]]; then
      "$magpie" provider set colab-qwen4 url="$target" responses="" key="$key"
    else
      "$magpie" provider set colab-qwen4 url="$target" responses=""
    fi
  fi
  echo "=== 已更新 Magpie 的 Colab Qwen4 指向 ==="
  "$magpie" provider colab-qwen4
}

case "${1:-help}" in
  start)  shift; cmd_start "$@" ;;
  tunnel) shift; cmd_tunnel "$@" ;;
  link)   shift; cmd_link "$@" ;;
  status) shift; cmd_status "$@" ;;
  stop)   shift; cmd_stop "$@" ;;
  *)
    cat <<EOF
用法:
  ./colab_qwen4.sh start [auto|G4|H100|A100|L4|T4] [QUANT_OVERRIDE]
      拉起显卡、按显存自动选精度部署 Qwen4-35B（高显存卡同步部署生图）并建立本地 18080/18081 加密转发
  ./colab_qwen4.sh tunnel
      重新连接本地 18080 / 18081 双端口转发 (WebUI: http://127.0.0.1:18080, API: .../v1, 生图: :18081)
  ./colab_qwen4.sh link <local | https://xxx/v1> [API_KEY]
      一键更新 Magpie 中 Colab Qwen4 的 API 地址和密钥（配合网页端 Notebook 极方便）
  ./colab_qwen4.sh status
      查看活跃会话与剩余计算单元
  ./colab_qwen4.sh stop
      彻底关闭并销毁所有 Colab 运行时（立刻停表）

可选环境变量:
  QWEN4_API_KEY=sk-xxx     自定义 API Key（默认 sk-qwen4-local）
  ENABLE_VISION=0          关闭视觉 mmproj（省 ~0.9GB 显存）
  ENABLE_IMAGE_GEN=off     关闭高显存卡自动附带的 Qwen-Image-2.1 生图服务（默认 auto）
  IMAGE_TURBO_STEPS=4      切换生图加速步数（8=默认8步极速 / 4=4步超快 / 0=35步满精）
  REASONING_EFFORT=low     切换思考强度 (high/medium/low/none)
  CTX_OVERRIDE=131072      手动指定上下文长度
EOF
    ;;
esac
