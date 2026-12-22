# qwen4-35b

Google Colab A100-80GB 高 RAM 满血全显存部署 **Qwen4-35B-A3B**（支持无审查版 `uncensored` / 官方原版 `official`，`Q8_0` 55.9 GiB 全进显存 + `256K` 上下文 + `Vision`，实测 ~105 tok/s），一键接入 Magpie / Codex。

- 磁盘：单版 `56.7 GiB`（全放 `/mnt/local-scratch`，两版可同盘共存）
- 显存：`Q8_0` 55.9 GiB + `256K` Q8_0 KV 2.7 GiB + 视觉 0.8 GiB ≈ `62 / 80 GiB`
- 思考档位：对齐 Qwen4 原生 3 档 `low / high（默认） / xhigh`

## 用法

直接点开统一云端 Notebook（连上 A100 高 RAM 后选 `MODEL = qwen4-35b` 与版本，点 ▶️ 即可）：
https://colab.research.google.com/github/favbus/colab-llm/blob/main/colab-llm.ipynb

或任意 Colab 单元格运行：
```python
!curl -fsSL https://raw.githubusercontent.com/favbus/colab-llm/main/qwen4-35b/serve_qwen4.py -o /content/serve_qwen4.py
%run /content/serve_qwen4.py
```

本地同步到 Magpie / Codex：
```bash
./connect.sh https://<xxx>.trycloudflare.com/v1 sk-qwen4-<xxx>
```

停止计费：
```bash
./connect.sh stop
```
