# colab-deepseek

Google Colab A100-80GB 高 RAM 全本地部署 DeepSeek-V4.1-Flash-1214（支持无审查版 / 官方原版，763B，`IQ2_XXS` + `IQ4_NL` Engram + `DSpark` + `Vision` + `512K`），一键接入 Magpie / Codex。

- 磁盘：`137.9 GiB` 主模型 + `103.3 GiB` Engram = `241.3 GiB`（全放 `/mnt/local-scratch`，不碰 Google Drive）
- 思考档位：对齐官方 4 档 `none / low / high（默认） / max`

## 用法

Colab 连上 A100 高 RAM 后直接运行（默认无审查版，自动拉最新版并显示蓝色图形进度条）：
```python
!curl -fsSL https://raw.githubusercontent.com/favbus/colab-deepseek/main/serve_deepseek.py -o /content/serve_deepseek.py
%run /content/serve_deepseek.py
```
切官方原版或改上下文（共用同一个 Engram 查表）：
```python
%env VARIANT=official
%env MAX_CONTEXT=524288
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
