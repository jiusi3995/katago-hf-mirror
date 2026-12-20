# KataGo -> HuggingFace Auto-Sync (`jiusi3995/katago-hf-mirror`)

本仓库通过 GitHub Actions 定时检查并镜像 [KataGo Training](https://katagotraining.org/) 官方最新最强权重（及可选 HumanSL 与 Linux x64 推理组件）到公开 HuggingFace 仓库，方便国内云算力节点（如 AutoDL）通过 `hf-mirror.com` 免代理高速拉取。

- **目标 HuggingFace 仓库**：`https://huggingface.co/jiusi3995/katago-mirror`
- **定时计划 (UTC Cron)**：`30 4 * * *`（亦支持在 Actions 页面点击 `Run workflow` 手动触发）

## 国内满速直链（`hf-mirror.com`）

- 最新最强主权重：`https://hf-mirror.com/jiusi3995/katago-mirror/resolve/main/weights/latest.bin.gz`
- 元数据与 SHA-256 清单：`https://hf-mirror.com/jiusi3995/katago-mirror/resolve/main/manifest.json`
- HumanSL 人类棋风权重：`https://hf-mirror.com/jiusi3995/katago-mirror/resolve/main/weights/humansl.bin.gz`

> 提示：GitHub 规定若仓库连续 60 天无新提交，定时任务会自动暂停；届时在 Actions 页面点一次 Enable workflow 即可恢复。
