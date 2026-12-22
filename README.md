# colab-llm

Google Colab **A100-80GB 高 RAM** 开源大模型一键部署与本地 Magpie / Codex / DSH 接入合集（统一单启动器，支持模型与无审查/官方版本下拉切换）。

- **统一启动器**：https://colab.research.google.com/github/favbus/colab-llm/blob/main/colab-llm.ipynb
- **[macos-app/](macos-app/)** — macOS 顶部菜单栏原生小工具（自动识别剪贴板一键接入、实时会话监控、一键停机计费）
- **[deepseek-1214/](deepseek-1214/)** — **DeepSeek-V4.1-Flash-1214**（763B，`GSQ-RCO-IQ2_XXS` + `IQ4_NL` Engram + `512K` + `DSpark` + `Vision`，实测 47 tok/s）
- **[qwen4-35b/](qwen4-35b/)** — **Qwen4-35B-A3B**（`Q8_0` 满血全显存 + `256K` + `Vision`，实测 105 tok/s）
