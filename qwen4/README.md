# Colab 自适应一键部署：Qwen4-35B-A3B-Uncensored + 高显存自适应无审查生图

本目录提供一套**已经过 Colab 真实 GPU 端到端实测验证**的一键部署工具，并已打通 **Magpie + Codex 桌面端**（对话 + 视觉识图 + 高显存卡自动协同生图/修图 MCP）：

- **全系显卡自动选最佳精度与参数**（无需改代码，连到哪张卡就自动配哪张卡的最优方案）；
- 自动拉取最新 **`llama.cpp` Ubuntu CUDA 12.8 预编译版 + 完整 `cudart` 运行库**（支持 T4 / L4 / A100 / H100 / G4 Blackwell 全架构）；
- 自动开启 **`HF_XET_HIGH_PERFORMANCE=1`** 满速下载 `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`（v6）+ **`Repair-LoRA.gguf`** + 视觉 **`mmproj`**，启动后自动执行 4-token 预热消除冷启动延迟；
- **高显存卡自动附带无审查生图/修图服务**：分到 **G4 (96GB) / H100 (80GB) / A100 (80GB)** 时，在后台异步拉起 **`Qwen/Qwen-Image-2.1` + `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1`（8 步 Turbo）**（端口 `18081`），并通过本地 MCP `qwen-image` 直接给 Codex 桌面端中的 Qwen4-35B 调用；**L4 (24GB) / T4 (16GB) / A100 (40GB)** 显存不足则自动跳过，完全不影响聊天与识图；
- **内置空闲自动关机守护**（Notebook 版默认 30 分钟无聊天/生图请求自动调用 `runtime.unassign()` 释放显卡）。

---

## 一、各显卡自动配置的精度与生图协同表

| 检测到的显卡 / 显存 | Qwen4 量化 | PLE 查表策略 | 默认上下文 | 视觉 `mmproj` | 无审查生图 `Qwen-Image-2.1` (端口 `18081`) | Flash Attn & KV |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G4 (96 GB)** | **`Q8_0`** *(近无损)* | 协同生图时 CPU 查表 *(仅聊天时全驻)* | **256K** | `BF16` | **自动开启 · 全驻显存 (`cuda`)** *(总显存 ~75/96G)* | `FA on` + `Q8_0 KV` |
| **H100 / A100 (80 GB)** | **`Q8_0`** *(近无损)* | 协同生图时 CPU 查表 *(仅聊天时全驻)* | **256K** | `BF16` | **自动开启 · `offload` 卸载** *(峰值 ~59/80G)* | `FA on` + `Q8_0 KV` |
| **A100 (40 GB)** | **`AD-Q6_K`** | CPU/SSD 懒加载 | **128K** | `BF16` | **自动跳过** *(保全高精聊天与长上下文)* | `FA on` + `Q8_0 KV` |
| **L4 (24 GB)** | **`AD-IQ3_S`** *(实测 47.8 t/s)* | CPU/SSD 懒加载 | **64K** | `BF16` | **自动跳过** *(显存不足以双持)* | `FA on` + `Q8_0 KV` |
| **T4 (16 GB 兜底)** | **`AD-IQ2_XXS`** *(实测 36.3 t/s)* | CPU/SSD 懒加载 | **16K** | **`F16`** | **自动跳过** *(显存不足以双持)* | `FA off` + 禁用 CUDA Graphs |

> - 如在 G4 / H100 / A100-80GB 上不想拉起生图（想把 Qwen4 PLE 全驻显存），传 `ENABLE_IMAGE_GEN=off` 即可；
> - 如需切换生图加速步数，传 `IMAGE_TURBO_STEPS=8`（默认 8 步极速）/ `4`（4 步超快）/ `0`（35 步满精）。

---

## 二、Codex 桌面端 + 生图 MCP（`qwen-image`）用法

本机已通过 Magpie 与 Codex MCP 完成接入：
1. **模型切换**：在 Codex 桌面端模型下拉菜单选择 **`qwen4-35b-uncensored · Colab Qwen4`**（默认仍保留 `gpt-6.3-astra`）。
2. **生图 / 修图工具（MCP `qwen-image`）**：注册于 Codex 的本地 stdio MCP 服务 `qwen_image_mcp.py` 暴露了 3 个工具：
   - `check_image_server`：查看 Colab 生图服务是否就绪或仍在后台下载/加载；
   - `generate_image`：文生图（中英文提示词、支持 512–1536 分辨率、默认 8 步 Turbo）；
   - `edit_image`：传入 1–3 张本地参考图路径进行自然语言修图/换装/重绘。
3. **成图位置**：自动保存为 PNG 至 **`~/Pictures/QwenImage/`**，并自动调用 macOS **预览 (Preview)** 弹出查看。

> **注意**：`Qwen4-35B` 就绪后即可立刻开始对话；在高显存卡上，`Qwen-Image-2.1`（~33 GB + LoRA）在后台 `tmux` 会话 `qwen_img` 异步下载并加载，大约晚 2–3 分钟就绪，期间不会阻塞聊天。

---

## 三、方式 A：本机终端 CLI 一键开 / 双端口转发 / 关（配合 Codex 桌面端最顺手）

```bash
cd qwen4

# 1. 自动按 G4 -> A100 -> H100 -> L4 -> T4 顺位开卡、部署，并加密转发 18080 + 18081 到本机
./colab_qwen4.sh start auto

# 或指定具体卡型（如 G4 / H100 / A100 / L4）和精度（如 AD-IQ4_XS）
./colab_qwen4.sh start G4
./colab_qwen4.sh start L4

# 2. 查看当前会话与剩余计算单元
./colab_qwen4.sh status

# 3. 用完一键彻底断开并销毁所有显卡
./colab_qwen4.sh stop
```

启动后本地端口：
- 对话 WebUI：`http://127.0.0.1:18080`
- OpenAI API：`http://127.0.0.1:18080/v1`（默认 API Key：`sk-qwen4-local`）
- 生图 API（高显存卡自动启用）：`http://127.0.0.1:18081`

---

## 四、方式 B：网页端一键运行（绕开 CLI 503 缺货）

1. 打开 https://colab.research.google.com/ → **`文件 (File) → 上传笔记本 (Upload notebook)`** → 选择 **`qwen4_colab_auto.ipynb`**。
2. 右上角选择当时有货的 GPU（优先 **`G4`** → **`H100`** → **`A100`** → **`L4`**），按 **`Cmd + F9`**（全部运行）。
3. 复制打印出的公网 API 地址与 Key，运行 `./colab_qwen4.sh link <公网地址/v1> <API_KEY>` 即可一键切换 Magpie 指向。

---

## 五、真机实测排掉的关键暗雷（已全部内建修复）

1. **Colab 端口冲突**：Colab 容器自身占用 `8080` 端口 → 已统一改用 **`18080`**（对话）与 **`18081`**（生图）。
2. **`llama.cpp` Release 与 `cudart` 子目录坑**：自动筛选最新 `b*` CUDA 12.8 预编译包并用 `--strip-components=1` 解压 + 挂载 `/usr/lib64-nvidia` + 强制校验 `CUDA0`。
3. **T4（SM 75）推理死锁坑**：自动识别 `compute_cap < 8.0` 时切换 `-fa off`、`GGML_CUDA_DISABLE_GRAPHS=1` 与 `F16 mmproj`（T4 实测 **36.3 t/s**）。
4. **冷启动超时与 `draft-mtp` 死锁**：移除不兼容的 `--spec-type draft-mtp`，并在服务就绪后自动跑一次 4-token 预热消除首问冷启动超时。
5. **本机 CLI 代理与多端口转发**：自动读取 macOS 系统代理并注入 `HTTPS_PROXY`，同时通过单条 SSH 隧道加密转发 `18080` 与 `18081`。
