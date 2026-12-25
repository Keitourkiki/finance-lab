# Contributing to Finance Lab · 参与贡献

Thanks for helping make financial engineering intuition more accessible!
Finance Lab is maintained by [@Keitourkiki](https://github.com/Keitourkiki)
as an open-source teaching tool: 40 bilingual Streamlit labs plus a
headless `mc_lab` package and CLI. Lab #01 (Monte Carlo Pricing) and its
bilingual pricing agent were merged in from the former Monte Carlo Lab
project.

感谢你帮助更多人直观理解金融工程！Finance Lab 由
[@Keitourkiki](https://github.com/Keitourkiki) 维护，是一个开源教学项目：
40 个中英双语 Streamlit 实验，加上无界面的 `mc_lab` 包与命令行工具。
其中 #01 蒙特卡洛定价实验及其双语定价 agent 由原 Monte Carlo Lab 项目合并而来。

## Ways to help · 参与方式

- **Report a pricing or math bug / 报告定价或数学错误:** open an issue with
  the lab number, exact parameters, seed, and the numbers you saw.
  提交 issue 时请附实验编号、确切参数、随机种子与你看到的数值。
- **Improve student explanations / 改进教学讲解:** bilingual copy lives in
  `mc_lab/i18n.py`, `mc_lab/tutor.py`, `mc_lab/lab_chrome.py`, and each
  page. Clearer wording in English or Chinese is always appreciated.
- **Expand tests & cross-checks / 扩充测试与交叉验证:** add unit tests in
  `tests/` or numerical cross-checks in `verify.py` (Lab #01 benchmarks).
- **Verification panels / 验证面板:** every lab shows a summary panel wired
  to real computed checks. New checks must be computed, never hard-coded,
  and tolerances must not be relaxed to force a pass.

## Local development setup · 本地开发

```bash
git clone https://github.com/Keitourkiki/finance-lab.git
cd finance-lab
python -m pip install -e ".[ui,dev]"
python verify.py
python -m pytest -m "not apptest and not revisit" tests/
python -m pytest -m "apptest and not revisit" tests/
python -m pytest -m "revisit" tests/
ruff check .
streamlit run app.py
```

## Ground rules · 基本规则

1. **Never break numerical benchmarks / 不得破坏数值基准:**
   `python verify.py`, all three pytest groups above, and `ruff check .` must pass.
   Lab #01 seed-42 numbers (`10.4205` endpoint / `10.4829` 252-step vs
   Black-Scholes `10.4506`, and `18.0072` vs `18.0230` at `σ = 40%`)
   must remain reproducible, and every lab's verification panel must pass
   at defaults in both languages.
2. **Keep core logic UI-free / 核心逻辑与界面分离:** pricing math in
   `mc_lab/`, page presentation in `pages/`, so everything stays
   unit-testable without running Streamlit.
3. **Stay dependency-light / 保持依赖精简:** avoid heavy packages in
   `requirements.txt` (keep Streamlit Community Cloud cold starts fast).
   The Fetch.ai agent in `mc_lab/agent/` is pure standard library;
   `uagents` stays optional and hosted-only.
4. **Strict secret hygiene / 严格的密钥卫生:** read API keys strictly from
   environment variables; never commit secrets and never add UI inputs
   asking visitors to paste API keys.
5. **Bilingual parity / 双语对等:** any new user-facing copy needs both
   English (`en`) and Simplified Chinese (`zh`) strings.

## License · 许可证

By contributing, you agree that your contributions are licensed under the
MIT License (see [LICENSE](LICENSE)).
