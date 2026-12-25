# Deploying Finance Lab · 部署指南

**Live demo / 在线演示:**
[keitour-finance-lab.streamlit.app](https://keitour-finance-lab.streamlit.app/)

Two free, zero-server options are supported out of the box. **Streamlit
Community Cloud** is recommended for fast GitHub-native deployment.
两种免费零服务器方案均可直接使用，推荐 Streamlit Community Cloud。

## Option A — Streamlit Community Cloud (recommended)

### 1. Push repository to GitHub

```bash
git remote add origin https://github.com/Keitourkiki/finance-lab.git
git branch -M main
git push -u origin main
```

Before deploying, verify locally: `python verify.py`, `pytest -q`, and
`ruff check .` all pass, and every lab's verification panel passes at
defaults in English and 中文.

### 2. Deploy on Streamlit Community Cloud

1. Sign in with GitHub at [share.streamlit.io](https://share.streamlit.io).
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select:
   - **Repository:** `Keitourkiki/finance-lab`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Choose a subdomain (the production demo uses `keitour-finance-lab`).
5. Click **Deploy**. Streamlit installs `requirements.txt` automatically
   and redeploys on every commit to `main`.

### 3. Optional: enable the LLM Tutor (Lab #01)

In the Streamlit Cloud dashboard go to **Settings → Secrets** and add:

```toml
OPENAI_API_KEY = "..."
# Optional overrides:
# OPENAI_BASE_URL = "https://api.openai.com/v1"
# OPENAI_MODEL = "gpt-4o-mini"
```

Without any secret configured, the app runs at 100% functionality using
the built-in offline rule-based tutor. 未配置密钥时，应用使用内置离线
规则讲解，功能完整。

### Operational notes · 运行说明

- **Cold wake-up / 冷启动:** free-tier apps sleep after inactivity and
  wake in a few seconds on first visit. Open the URL once before a class
  demo.
- **Ephemeral disk / 临时磁盘:** cloud containers reset local files on
  restart, and Streamlit session state is per-visitor.

## Option B — Hugging Face Spaces

1. Create a new Space at
   [huggingface.co/new-space](https://huggingface.co/new-space) with SDK
   **Streamlit** and visibility **Public**.
2. Push this repository to the Space remote or sync from GitHub.
3. `requirements.txt` and `app.py` are detected automatically.
4. Optional LLM Tutor: add `OPENAI_API_KEY` under
   **Settings → Variables and secrets**.

## Option C — Fetch.ai Agentverse agent (optional)

`mc_lab/agent/hosted.py` is a single-file, pure-standard-library
bilingual option-pricing agent for Agentverse / ASI:One. Paste it into
the Agentverse Build editor, or run it locally with the optional
`uagents` package installed:

```bash
pip install uagents
python -m mc_lab.agent.hosted
```

The pricing core (`mc_lab/agent/core.py`) needs no third-party packages
and is covered by `tests/test_agent_core.py`.

## Pre-submission checklist · 发布前检查

- [ ] `python verify.py`, `pytest -q`, `ruff check .` pass
- [ ] Public URL loads; home catalog shows "Showing 40 of 40 labs"
- [ ] Lab #01 default view displays Call MC `10.4205` vs Black-Scholes
      `10.4506`, verification panel green in English and 中文
- [ ] Language switch updates UI and Tutor cleanly
- [ ] Spot-check several labs' verification panels at defaults
