# deepseek-1214

Google Colab A100-80GB 高 RAM 全本地部署 DeepSeek-V4.1-Flash-1214（支持无审查版 / 官方原版，763B，`IQ2_XXS` + `IQ4_NL` Engram + `DSpark` + `Vision` + `512K`），一键接入 Magpie / Codex。

- 磁盘：`137.9 GiB` 主模型 + `103.3 GiB` Engram = `241.3 GiB`（全放 `/mnt/local-scratch`，不碰 Google Drive）
- 思考档位：对齐官方 4 档 `none / low / high（默认） / max`

## 用法

直接点开统一云端 Notebook（连上 A100 高 RAM 后选 `MODEL = deepseek-1214` 与版本，点 ▶️ 即可）：
https://colab.research.google.com/github/favbus/colab-llm/blob/main/colab-llm.ipynb

或任意 Colab 单元格直接运行：
```python
!curl -fsSL https://raw.githubusercontent.com/favbus/colab-llm/main/deepseek-1214/serve_deepseek.py -o /content/serve_deepseek.py
%run /content/serve_deepseek.py
```

本地同步到 Magpie / Codex：
```bash
./connect.sh https://<xxx>.trycloudflare.com/v1 sk-ds-<xxx>
```

停止计费：
```bash
./connect.sh stop
```
