# Security Policy · 安全政策

## Supported versions · 支持的版本

The `main` branch and latest tagged release of Finance Lab receive
security fixes. `main` 分支与最新发布版本会获得安全修复。

## Security design principles · 安全设计原则

- **No hardcoded secrets / 无硬编码密钥:** API keys (`OPENAI_API_KEY`)
  are read strictly from server-side environment variables (or Streamlit
  Secrets). Users are never asked to paste credentials into the browser UI.
- **Outbound endpoint guard / 出站端点限制:** `OPENAI_BASE_URL` is
  restricted to `https://` (or `http://localhost` / `http://127.0.0.1`
  for local development) and uses bounded request timeouts.
- **CSV export safety / CSV 导出安全:** visitor feedback exported to CSV
  sanitizes leading formula characters (`=`, `+`, `-`, `@`) to prevent
  spreadsheet formula injection.
- **Minimal attack surface / 最小攻击面:** no database, no user
  authentication, no third-party analytics trackers, and a short pinned
  runtime dependency list in `requirements.txt`. The pricing agent in
  `mc_lab/agent/` is pure standard library; the optional Fetch.ai
  `uagents` runtime is only needed when hosting that agent.
- **No personal data / 不收集个人数据:** simulations run with fixed
  seeds and visitor inputs stay in the visitor's own session.

## Reporting a vulnerability · 报告漏洞

If you discover a security issue, please do **not** open a public issue
with exploit details. Instead:

1. Use GitHub's **Security → Advisories → Report a vulnerability**
   feature on this repository, or
2. Contact the maintainer via GitHub
   ([@Keitourkiki](https://github.com/Keitourkiki)).

We aim to acknowledge reports within 72 hours and ship a fix promptly.
如发现安全问题，请勿在公开 issue 中披露利用细节；请通过 GitHub
Security Advisories 私下报告，或联系维护者。我们力争 72 小时内确认并尽快修复。
