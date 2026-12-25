import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mc_lab.lab_chrome import VerificationCheck, render_verification_panel  # noqa: E402
from mc_lab.state_store import NO_DEFAULT, run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'flab::w::lab38::lang': "en",
    'flab::w::lab38::n_days': 2500,
    'flab::w::lab38::tau_ns': 2.5,
    'flab::w::lab38::sigma1': 20.0,
    'flab::w::lab38::sigma2': 8.0,
    'flab::w::lab38::sigma3': 4.0,
    'flab::w::lab38::sigma_id': 0.6,
    'flab::w::lab38::selected_port': NO_DEFAULT,
    'flab::w::lab38::port_scale': 1.0,
    'flab::w::lab38::h1_idx': NO_DEFAULT,
    'flab::w::lab38::h2_idx': NO_DEFAULT,
    'flab::w::lab38::h3_idx': NO_DEFAULT,
}

SEED = 42

# Configure Matplotlib fonts with graceful CJK fallback
plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

# Standard yield-curve tenor grid (years)
TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0], dtype=float)
TENOR_LABELS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]

# ==============================================================================
# Bilingual Translations (Every key is defined in BOTH "en" and "zh")
# ==============================================================================
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "#38 · PCA Yield Curve",
        "app_title": "#38 · PCA Yield Curve",
        "app_subtitle": (
            "Interactive Principal Component Analysis workbench for yield-curve dynamics: "
            "simulate daily curve shifts from a known 3-factor Level/Slope/Curvature model "
            "(seed 42), recover factor loadings via pure NumPy eigendecomposition, hedge a "
            "multi-bond portfolio across PC1–PC3, and verify residual idiosyncratic risk."
        ),
        "sidebar_controls": "Simulation & Portfolio Controls",
        "sec_sim": "1. Three-Factor Yield Model",
        "n_days_label": "Simulated trading days T",
        "tau_ns_label": "Curve decay scale τ (years)",
        "sigma1_label": "Level factor std σ₁ (bps)",
        "sigma2_label": "Slope factor std σ₂ (bps)",
        "sigma3_label": "Curvature factor std σ₃ (bps)",
        "sigma_id_label": "Idiosyncratic noise std σ_id (bps/tenor)",
        "seed_note": "All random draws use deterministic NumPy Generator with seed = 42.",
        "sec_port": "2. Target Bond Portfolio",
        "port_preset_label": "Portfolio Preset",
        "port_ladder": "Belly-Weighted Ladder ($85M)",
        "port_bullet": "7Y Bullet ($100M)",
        "port_barbell": "3Y / 15Y Barbell ($100M)",
        "port_steepener": "5Y / 20Y Steepener (+$80M / -$30M)",
        "port_scale_label": "Portfolio size multiplier",
        "sec_hedge": "3. Three Benchmark Hedge Bonds",
        "hedge1_label": "Hedge Instrument 1 (Short)",
        "hedge2_label": "Hedge Instrument 2 (Belly)",
        "hedge3_label": "Hedge Instrument 3 (Long)",
        "sidebar_verif_header": "Verification Status",
        "verif_all_pass": "All {passed}/{total} verification checks PASSED",
        "verif_some_fail": "{passed}/{total} verification checks passed",
        "err_sigma_order": (
            "Please set strictly ordered factor volatilities σ₁ > σ₂ > σ₃ > 0 so that "
            "PC1, PC2, and PC3 correspond unambiguously to Level, Slope, and Curvature."
        ),
        "err_sigma_id": "Idiosyncratic noise standard deviation σ_id must be non-negative.",
        "err_distinct_hedges": "Please select three distinct tenors for the benchmark hedge bonds.",
        "err_singular_hedge": (
            "Selected hedge bonds do not cleanly span PC1–PC3 (singular hedging matrix). "
            "Spread the three hedge maturities across short, belly, and long tenors."
        ),
        "err_zero_port": "Portfolio exposure must be non-zero.",
        "tab_sim": "1. Factor Model & Simulation",
        "tab_pca": "2. PCA & Loading Recovery",
        "tab_hedge": "3. PC Hedging & Residual Risk",
        "tab_diag": "4. Noise & Sample Diagnostics",
        "tab_verify": "5. Verification Panel",
        "sim_intro": (
            "Plain-language view: Most day-to-day movement in a government yield curve is "
            "driven by just three common motions — parallel shifts (Level), tilts between "
            "short and long rates (Slope), and bending of the middle relative to the ends "
            "(Curvature) — plus tiny bond-specific noise at each maturity. Here we simulate "
            "daily yield changes from known orthonormal factor shapes (seed 42) so we can "
            "test whether PCA recovers the exact ground truth."
        ),
        "sim_math_title": "Data-Generating Model & Population Covariance",
        "kpi_days": "Simulated Days T",
        "kpi_tenors": "Yield Curve Tenors K",
        "kpi_total_var": "Total Sample Variance tr(S)",
        "kpi_signal_share": "True 3-Factor Signal Share",
        "chart_true_loadings_title": "True Orthonormal Factor Loadings L_true",
        "chart_cum_changes_title": "Simulated Cumulative Yield Changes (Seed 42)",
        "axis_tenor": "Maturity Tenor (years)",
        "axis_loading": "Unit-Norm Loading Weight",
        "axis_day": "Trading Day",
        "axis_cum_bps": "Cumulative Yield Change (bps)",
        "lbl_level": "Level (Factor 1)",
        "lbl_slope": "Slope (Factor 2)",
        "lbl_curv": "Curvature (Factor 3)",
        "tenor_table_title": "Tenor-Level Curve Summary & True Loadings",
        "col_tenor": "Tenor",
        "col_y0": "Base Yield y₀",
        "col_emp_std": "Sample Std (bps)",
        "col_theo_std": "Exact Pop. Std (bps)",
        "col_l1": "True l₁ (Level)",
        "col_l2": "True l₂ (Slope)",
        "col_l3": "True l₃ (Curv.)",
        "pca_intro": (
            "Plain-language view: Principal Component Analysis (PCA) looks only at the "
            "simulated daily yield changes — never seeing the true factor shapes — and "
            "computes the eigenvectors and eigenvalues of the sample covariance matrix via "
            "pure NumPy symmetric eigendecomposition. Each eigenvector reveals an independent "
            "curve motion, and its eigenvalue equals the variance explained by that motion."
        ),
        "pca_math_title": "Pure NumPy PCA & Sign Alignment",
        "kpi_pc1": "PC1 Variance Share",
        "kpi_pc2": "PC2 Variance Share",
        "kpi_pc3": "PC3 Variance Share",
        "kpi_pc123": "Cumulative PC1–PC3 Share",
        "delta_true_share": "Pop. ref: {val:.2f}%",
        "chart_recovery_title": "PCA Recovered Loadings vs True Factor Shapes",
        "chart_scree_title": "Scree Plot: Eigenvalues & Cumulative Variance",
        "chart_corr_title": "Sample Correlation Matrix of Daily Yield Changes",
        "axis_pc_idx": "Principal Component Index",
        "axis_eigval": "Eigenvalue λₖ (bps²)",
        "axis_cum_var_pct": "Cumulative Variance Explained (%)",
        "lbl_true_prefix": "True",
        "lbl_pca_prefix": "PCA",
        "lbl_eig_bar": "Sample eigenvalue λₖ",
        "lbl_cum_line": "Cumulative variance (%)",
        "lbl_noise_floor": "Idiosyncratic floor σ_id²",
        "eig_table_title": "Full Eigenvalue Spectrum (Sample vs Population)",
        "col_pc": "Component",
        "col_emp_eig": "Sample λₖ (bps²)",
        "col_pop_eig": "Pop. λₖ (bps²)",
        "col_var_share": "Sample Share",
        "col_pop_share": "Pop. Share",
        "col_cum_share": "Cumulative Share",
        "hedge_intro": (
            "Plain-language view: Hedging a bond portfolio with only one benchmark bond "
            "(duration / PC1 hedging) protects against parallel rate shifts, but leaves the "
            "portfolio exposed to curve twists (PC2) and butterfly bends (PC3). Using three "
            "benchmark bonds to neutralize PC1, PC2, and PC3 removes systematic curve risk — "
            "leaving only irreducible idiosyncratic basis risk equal to σ_id² · ||d_hedged||²."
        ),
        "hedge_math_title": "Multi-Factor PC Neutralization & Residual Risk Formula",
        "kpi_unhedged_std": "Unhedged Daily P&L Std",
        "kpi_hedged_std": "3-PC Hedged Daily P&L Std",
        "kpi_var_red": "Variance Reduction (3-PC)",
        "kpi_implied_id": "Implied Residual σ_res",
        "kpi_hedge_mv": "Gross Hedge Notional",
        "delta_vs_input_id": "Input σ_id: {val:.2f} bps",
        "trade_table_title": "3-PC Hedge Trade Ticket (Benchmark Bonds)",
        "col_instr": "Benchmark Hedge Bond",
        "col_hedge_dv01": "Hedge DV01 ($/bp)",
        "col_hedge_mv": "Hedge Market Value ($)",
        "stage_table_title": "Progressive Hedging Comparison (Unhedged → PC1 → PC1+2 → PC1+2+3)",
        "col_stage": "Hedging Stage",
        "col_pc1_exp": "PC1 Exp. ($/bp)",
        "col_pc2_exp": "PC2 Exp. ($/bp)",
        "col_pc3_exp": "PC3 Exp. ($/bp)",
        "col_pnl_std": "Daily P&L Std ($)",
        "col_pnl_var": "Daily P&L Var ($²)",
        "col_var99": "1-Day 99% VaR ($)",
        "col_var_red_pct": "Var. Reduction",
        "stage_unhedged": "0. Unhedged Portfolio",
        "stage_pc1": "1. PC1-Hedged (Level / Duration)",
        "stage_pc12": "2. PC1 + PC2 Hedged (Level + Slope)",
        "stage_pc123": "3. PC1 + PC2 + PC3 Hedged (Full 3-PC)",
        "chart_dv01_title": "Key-Rate DV01 Profile: Unhedged vs 3-PC Hedged",
        "chart_stage_vol_title": "Daily P&L Volatility by Hedging Stage",
        "chart_pnl_hist_title": "Daily P&L Distribution: Unhedged vs Hedged",
        "chart_res_hist_title": "3-PC Hedged Residual P&L vs Exact Idiosyncratic PDF",
        "axis_dv01": "Key-Rate DV01 ($ per bp)",
        "axis_pnl_std": "Daily P&L Std Dev ($)",
        "axis_daily_pnl": "Daily P&L ($)",
        "axis_density": "Probability Density",
        "lbl_unhedged": "Unhedged",
        "lbl_hedged_3pc": "3-PC Hedged",
        "lbl_hedged_1pc": "1-PC Hedged",
        "lbl_theo_id_floor": "Theoretical idio floor σ_id·||d_hedged||",
        "lbl_theo_res_pdf": "Exact N(0, σ_id²||d_hedged||²)",
        "lbl_res_hist": "Simulated 3-PC residual P&L",
        "res_summary_note": (
            "Residual risk match: Simulated 3-PC hedged variance = {emp_var:,.1f} $² vs "
            "theoretical idiosyncratic variance σ_id²·||d_hedged||² = {theo_var:,.1f} $² "
            "(implied σ_res = {emp_sig:.4f} bps vs input σ_id = {true_sig:.4f} bps; "
            "relative std diff = {rel_err:.2f}%)."
        ),
        "exact_rep_note": (
            "Exact replication: All target portfolio tenors coincide with the selected "
            "hedge benchmark tenors, so net key-rate DV01 and residual risk are identically zero."
        ),
        "diag_intro": (
            "Plain-language view: Two sensitivity experiments illustrate the boundaries of "
            "PCA yield-curve hedging. First, increasing idiosyncratic noise σ_id lifts the "
            "residual risk floor linearly while barely changing total unhedged risk. Second, "
            "growing the sample size T sharpens eigenvector recovery toward perfection."
        ),
        "chart_noise_sweep_title": "Residual Hedged Risk vs Idiosyncratic Noise σ_id",
        "chart_sample_sweep_title": "PCA Loading Recovery vs Sample Size T (Seed 42)",
        "axis_sigma_id_bps": "Idiosyncratic Noise σ_id (bps)",
        "axis_res_std_usd": "3-PC Hedged Daily P&L Std ($)",
        "axis_sample_T": "Number of Trading Days T (log scale)",
        "axis_corr_phi": "Cosine Similarity φ(vⱼ, lⱼ)",
        "lbl_emp_res_std": "Simulated 3-PC hedged P&L std",
        "lbl_theo_res_std": "Exact theoretical σ_id·||d_hedged||",
        "lbl_unhedged_std_ref": "Unhedged P&L std (scaled ×0.05)",
        "lbl_thresh_99": "0.99 verification threshold",
        "diag_takeaways": (
            "The 3-PC hedged volatility tracks the straight line σ_id·||d_hedged|| across "
            "the full noise range, proving that systematic factor risk has been eliminated "
            "and only idiosyncratic basis risk remains. Meanwhile, finite-sample eigenvector "
            "error shrinks as O(1/√T), keeping all three correlations well above 0.99."
        ),
        "verify_intro": (
            "Automated mathematical verification suite evaluated live on your current "
            "parameters (deterministic seed = 42). Every assertion reports computed value, "
            "reference value, error metric, tolerance, and pass/fail status."
        ),
        "verify_status_pass": "ALL VERIFICATION CHECKS PASSED",
        "verify_status_fail": "ONE OR MORE VERIFICATION CHECKS NEED ATTENTION",
        "col_check": "Verification Check",
        "col_computed": "Computed Value",
        "col_reference": "Reference Value",
        "col_error": "Error / Metric",
        "col_tol": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk_load_pc1": "1a. PC1 (Level) loading recovery φ(v₁, l₁)",
        "chk_load_pc2": "1b. PC2 (Slope) loading recovery φ(v₂, l₂)",
        "chk_load_pc3": "1c. PC3 (Curvature) loading recovery φ(v₃, l₃)",
        "chk_var_indiv": "2a. Individual PC1–PC3 shares vs population shares",
        "chk_var_cum3": "2b. Cumulative 3-PC variance share vs true share",
        "chk_eig_sum": "3. Eigenvalue sum Σλₖ vs total sample variance tr(S)",
        "chk_hedge_reduces": "4a. 3-PC hedged portfolio variance < unhedged variance",
        "chk_res_matches_id": "4b. Hedged residual risk vs idiosyncratic σ_id input",
        "chk_minor_eigs_id": "4c. Mean minor eigenvalues λ₄..λₖ vs input σ_id²",
        "verify_notes_header": "How Each Verification Check Works",
        "verify_notes_body": (
            "- **Checks 1a–1c (Loading Recovery)**: After sign alignment, measures cosine "
            "similarity (Tucker's congruence coefficient) φ(vⱼ, lⱼ) = vⱼᵀ lⱼ between each "
            "sample PC eigenvector and the true orthonormal factor loading. Cosine similarity "
            "equals Pearson correlation for zero-mean Slope/Curvature loadings while remaining "
            "well-defined for the flat Level loading.\n"
            "- **Checks 2a–2b (Variance Shares)**: Compares sample variance shares λⱼ / Σλ "
            "and cumulative top-3 share against exact population shares from "
            "Σ_pop = L diag(σ₁², σ₂², σ₃²) Lᵀ + σ_id² I.\n"
            "- **Check 3 (Spectral Identity)**: Verifies that the sum of all K eigenvalues "
            "from NumPy's `eigh` matches the trace of the sample covariance matrix to machine "
            "precision (< 1e-10).\n"
            "- **Checks 4a–4c (Hedging & Residual Risk)**: Confirms 3-PC hedging strictly "
            "reduces portfolio variance and that the residual hedged variance matches the "
            "theoretical idiosyncratic variance σ_id² ||d_hedged||² (and minor eigenvalues "
            "λ₄..λₖ average to σ_id²) within finite-sample chi-squared tolerance."
        ),
    },
    "zh": {
        "page_title": "#38 · 收益率曲线主成分分析",
        "app_title": "#38 · 收益率曲线主成分分析",
        "app_subtitle": (
            "面向收益率曲线动态的交互式 PCA 实验平台：基于已知三因子（水平/斜率/曲率）模型模拟"
            "每日利率变动（种子 42），使用纯 NumPy 特征分解恢复因子载荷，利用前三个主成分对多只"
            "债券组合进行对冲，并定量检验残余特质风险。"
        ),
        "sidebar_controls": "模拟与组合参数设置",
        "sec_sim": "1. 三因子收益率曲线模型",
        "n_days_label": "模拟交易日数 T",
        "tau_ns_label": "曲线衰减尺度 τ（年）",
        "sigma1_label": "水平因子标准差 σ₁（基点 bps）",
        "sigma2_label": "斜率因子标准差 σ₂（基点 bps）",
        "sigma3_label": "曲率因子标准差 σ₃（基点 bps）",
        "sigma_id_label": "特质噪声标准差 σ_id（基点/期限）",
        "seed_note": "所有随机抽样均固定使用 NumPy 随机数生成器（seed = 42）。",
        "sec_port": "2. 目标债券组合",
        "port_preset_label": "组合预设方案",
        "port_ladder": "中部加权阶梯组合（$85M）",
        "port_bullet": "7年期子弹型组合（$100M）",
        "port_barbell": "3年 / 15年杠铃组合（$100M）",
        "port_steepener": "5年 / 20年陡峭化组合（+$80M / -$30M）",
        "port_scale_label": "组合规模倍数",
        "sec_hedge": "3. 三只基准对冲债券",
        "hedge1_label": "对冲工具 1（短端）",
        "hedge2_label": "对冲工具 2（中端）",
        "hedge3_label": "对冲工具 3（长端）",
        "sidebar_verif_header": "验证状态概览",
        "verif_all_pass": "全部 {passed}/{total} 项数学验证已通过",
        "verif_some_fail": "已通过 {passed}/{total} 项数学验证",
        "err_sigma_order": (
            "请确保因子波动率严格满足 σ₁ > σ₂ > σ₃ > 0，以保证 PC1、PC2、PC3 与水平、"
            "斜率、曲率因子一一对应。"
        ),
        "err_sigma_id": "特质噪声标准差 σ_id 必须为非负数。",
        "err_distinct_hedges": "请为三只基准对冲债券选择三个互不相同的期限。",
        "err_singular_hedge": (
            "所选对冲债券无法良好张成 PC1–PC3 空间（对冲矩阵奇异）。"
            "请将三只对冲债券分散配置在短、中、长期限。"
        ),
        "err_zero_port": "目标债券组合敞口不能为零。",
        "tab_sim": "1. 三因子模型与模拟",
        "tab_pca": "2. PCA 分解与载荷恢复",
        "tab_hedge": "3. 主成分对冲与残余风险",
        "tab_diag": "4. 噪声与样本量诊断",
        "tab_verify": "5. 数学验证面板",
        "sim_intro": (
            "直观理解：国债收益率曲线每天的绝大部分波动，都可以由三种共同形态解释——整体上下平移"
            "（水平 Level）、短端与长端反向翘动（斜率 Slope）以及中端相对两翼弯曲（曲率 Curvature），"
            "再叠加每个期限微小的特质噪声。这里我们先用已知的正交因子载荷生成每日利率变动"
            "（种子 42），再用 PCA 检验能否准确还原真实结构。"
        ),
        "sim_math_title": "数据生成过程与总体协方差结构",
        "kpi_days": "模拟交易日数 T",
        "kpi_tenors": "曲线期限个数 K",
        "kpi_total_var": "样本总方差 tr(S)",
        "kpi_signal_share": "真实三因子信号占比",
        "chart_true_loadings_title": "真实标准正交因子载荷 L_true",
        "chart_cum_changes_title": "模拟累计收益率变动轨迹（种子 42）",
        "axis_tenor": "期限（年）",
        "axis_loading": "单位范数载荷权重",
        "axis_day": "交易日",
        "axis_cum_bps": "累计收益率变动（bps）",
        "lbl_level": "水平（因子 1）",
        "lbl_slope": "斜率（因子 2）",
        "lbl_curv": "曲率（因子 3）",
        "tenor_table_title": "各期限基准曲线与真实因子载荷汇总",
        "col_tenor": "期限",
        "col_y0": "基准收益率 y₀",
        "col_emp_std": "样本标准差（bps）",
        "col_theo_std": "理论总体标准差（bps）",
        "col_l1": "真实 l₁（水平）",
        "col_l2": "真实 l₂（斜率）",
        "col_l3": "真实 l₃（曲率）",
        "pca_intro": (
            "直观理解：主成分分析（PCA）完全不知道背后的真实因子形状，只读取模拟出来的每日"
            "利率变动数据，通过纯 NumPy 对样本协方差矩阵做对称特征分解。每个特征向量代表一种"
            "彼此正交的曲线运动形态，对应的特征值则精确等于该形态解释的方差大小。"
        ),
        "pca_math_title": "纯 NumPy 特征分解与符号对齐",
        "kpi_pc1": "PC1 方差解释占比",
        "kpi_pc2": "PC2 方差解释占比",
        "kpi_pc3": "PC3 方差解释占比",
        "kpi_pc123": "前 3 主成分累计占比",
        "delta_true_share": "总体参考：{val:.2f}%",
        "chart_recovery_title": "PCA 恢复载荷与真实因子形态对比",
        "chart_scree_title": "碎石图：特征值与累计方差解释率",
        "chart_corr_title": "各期限每日利率变动样本相关系数矩阵",
        "axis_pc_idx": "主成分序号",
        "axis_eigval": "特征值 λₖ（bps²）",
        "axis_cum_var_pct": "累计方差解释率（%）",
        "lbl_true_prefix": "真实",
        "lbl_pca_prefix": "PCA",
        "lbl_eig_bar": "样本特征值 λₖ",
        "lbl_cum_line": "累计解释占比（%）",
        "lbl_noise_floor": "特质噪声下界 σ_id²",
        "eig_table_title": "完整特征值谱（样本值与总体理论值对比）",
        "col_pc": "主成分",
        "col_emp_eig": "样本 λₖ（bps²）",
        "col_pop_eig": "总体 λₖ（bps²）",
        "col_var_share": "样本占比",
        "col_pop_share": "总体占比",
        "col_cum_share": "累计占比",
        "hedge_intro": (
            "直观理解：只用一只基准债券对冲久期（仅对冲 PC1），只能抵御收益率曲线平行移动，"
            "组合仍会暴露在斜率扭转（PC2）和蝶式弯曲（PC3）风险之下。使用三只基准债券同时中和"
            "PC1、PC2、PC3 敞口后，系统性曲线风险被大幅消除，仅剩下不可分散的特质基差风险，"
            "其理论方差严格等于 σ_id² · ||d_hedged||²。"
        ),
        "hedge_math_title": "多因子主成分中性化与残余方差公式",
        "kpi_unhedged_std": "未对冲日损益标准差",
        "kpi_hedged_std": "3-PC 对冲后日损益标准差",
        "kpi_var_red": "3-PC 对冲方差降幅",
        "kpi_implied_id": "隐含残余噪声 σ_res",
        "kpi_hedge_mv": "对冲总名义市值",
        "delta_vs_input_id": "输入 σ_id：{val:.2f} bps",
        "trade_table_title": "3-PC 对冲交易指令单（基准债券头寸）",
        "col_instr": "基准对冲债券",
        "col_hedge_dv01": "对冲 DV01（$/bp）",
        "col_hedge_mv": "对冲市值（$）",
        "stage_table_title": "分层对冲效果对比（未对冲 → PC1 → PC1+2 → PC1+2+3）",
        "col_stage": "对冲阶段",
        "col_pc1_exp": "PC1 敞口（$/bp）",
        "col_pc2_exp": "PC2 敞口（$/bp）",
        "col_pc3_exp": "PC3 敞口（$/bp）",
        "col_pnl_std": "日损益标准差（$）",
        "col_pnl_var": "日损益方差（$²）",
        "col_var99": "1日 99% VaR（$）",
        "col_var_red_pct": "方差降幅",
        "stage_unhedged": "0. 未对冲原始组合",
        "stage_pc1": "1. 仅对冲 PC1（水平/久期）",
        "stage_pc12": "2. 对冲 PC1 + PC2（水平+斜率）",
        "stage_pc123": "3. 对冲 PC1 + PC2 + PC3（全三因子）",
        "chart_dv01_title": "关键期限 DV01 分布：未对冲 vs 3-PC 对冲后",
        "chart_stage_vol_title": "各对冲阶段日损益波动率对比",
        "chart_pnl_hist_title": "日损益分布直方图：未对冲 vs 对冲后",
        "chart_res_hist_title": "3-PC 对冲残余损益 vs 理论特质正态分布",
        "axis_dv01": "关键期限 DV01（美元/基点）",
        "axis_pnl_std": "日损益标准差（美元）",
        "axis_daily_pnl": "每日损益（美元）",
        "axis_density": "概率密度",
        "lbl_unhedged": "未对冲",
        "lbl_hedged_3pc": "3-PC 对冲",
        "lbl_hedged_1pc": "1-PC 对冲",
        "lbl_theo_id_floor": "理论特质下界 σ_id·||d_hedged||",
        "lbl_theo_res_pdf": "精确理论密度 N(0, σ_id²||d_hedged||²)",
        "lbl_res_hist": "模拟 3-PC 残余日损益",
        "res_summary_note": (
            "残余风险核验：模拟 3-PC 对冲后方差 = {emp_var:,.1f} $²，理论特质方差 "
            "σ_id²·||d_hedged||² = {theo_var:,.1f} $²（隐含 σ_res = {emp_sig:.4f} bps，"
            "输入 σ_id = {true_sig:.4f} bps，标准差相对偏差 = {rel_err:.2f}%）。"
        ),
        "exact_rep_note": (
            "完全复制情形：目标组合的全部期限均与所选基准对冲债券重合，因此对冲后净 DV01 与"
            "残余风险严格为零。"
        ),
        "diag_intro": (
            "直观理解：以下两组灵敏度实验揭示了 PCA 收益率曲线对冲的边界特征。"
            "（1）增大特质噪声 σ_id 时，3-PC 对冲后的残余风险沿理论直线线性上升，而未对冲总风险"
            "几乎不变；（2）增大样本天数 T 时，三个主成分的载荷恢复精度向 1.0 快速收敛。"
        ),
        "chart_noise_sweep_title": "3-PC 对冲残余风险随特质噪声 σ_id 变化",
        "chart_sample_sweep_title": "PCA 载荷恢复相关度随样本量 T 收敛（种子 42）",
        "axis_sigma_id_bps": "特质噪声 σ_id（bps）",
        "axis_res_std_usd": "3-PC 对冲后日损益标准差（美元）",
        "axis_sample_T": "模拟交易日数 T（对数刻度）",
        "axis_corr_phi": "余弦相似度 φ(vⱼ, lⱼ)",
        "lbl_emp_res_std": "模拟 3-PC 对冲损益标准差",
        "lbl_theo_res_std": "理论精确线 σ_id·||d_hedged||",
        "lbl_unhedged_std_ref": "未对冲标准差参考（×0.05 缩放）",
        "lbl_thresh_99": "0.99 验证门槛线",
        "diag_takeaways": (
            "3-PC 对冲波动率在整个噪声区间上紧贴理论直线 σ_id·||d_hedged||，证明三因子系统性风险"
            "已被剥离，剩余波动完全由特质噪声主导；同时有限样本特征向量误差按 O(1/√T) 衰减，"
            "使全部三个因子的恢复相关度稳定保持在 0.99 以上。"
        ),
        "verify_intro": (
            "以下自动化数学验证基于当前参数实时运行（固定随机种子 seed = 42），逐项展示计算值、"
            "理论参考值、误差指标、通过标准及检验状态。"
        ),
        "verify_status_pass": "全部数学验证项通过",
        "verify_status_fail": "存在未通过的验证项，请检查参数",
        "col_check": "验证项目",
        "col_computed": "模型计算值",
        "col_reference": "理论参考值",
        "col_error": "误差 / 统计量",
        "col_tol": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk_load_pc1": "1a. PC1（水平）载荷恢复相似度 φ(v₁, l₁)",
        "chk_load_pc2": "1b. PC2（斜率）载荷恢复相似度 φ(v₂, l₂)",
        "chk_load_pc3": "1c. PC3（曲率）载荷恢复相似度 φ(v₃, l₃)",
        "chk_var_indiv": "2a. PC1–PC3 各自方差占比对比总体理论占比",
        "chk_var_cum3": "2b. 前 3 主成分累计方差占比对比理论值",
        "chk_eig_sum": "3. 特征值之和 Σλₖ 严格等于样本总方差 tr(S)",
        "chk_hedge_reduces": "4a. 3-PC 对冲组合方差严格小于未对冲方差",
        "chk_res_matches_id": "4b. 对冲残余风险匹配输入的特质噪声 σ_id",
        "chk_minor_eigs_id": "4c. 次要特征值均值 λ₄..λₖ 匹配输入 σ_id²",
        "verify_notes_header": "各项数学验证原理说明",
        "verify_notes_body": (
            "- **检查 1a–1c（载荷恢复）**：符号对齐后，计算样本特征向量与真实正交因子载荷之间的"
            "余弦相似度（Tucker 一致性系数）φ(vⱼ, lⱼ) = vⱼᵀ lⱼ。对于均值为零的斜率与曲率载荷，"
            "余弦相似度等价于皮尔逊相关系数；对于恒定平坦的水平载荷，它同样严格有定义且避免除零。\n"
            "- **检查 2a–2b（方差占比）**：将样本各主成分方差占比 λⱼ/Σλ 及前 3 主成分累计占比与"
            "总体协方差矩阵 Σ_pop = L diag(σ₁², σ₂², σ₃²) Lᵀ + σ_id² I 的精确理论值进行对比。\n"
            "- **检查 3（谱恒等式）**：验证 NumPy `eigh` 算出的全部 K 个特征值之和与样本协方差"
            "矩阵的迹 tr(S) 在机器精度内完全相等（误差 < 1e-10）。\n"
            "- **检查 4a–4c（对冲与残余风险）**：验证 3-PC 对冲后组合方差显著低于未对冲方差，"
            "且对冲残余方差与理论特质方差 σ_id² ||d_hedged||²（以及次要特征值均值与 σ_id²）"
            "在有限样本卡方抽样容差内一致。"
        ),
    },
}

# Portfolio presets: market value ($ millions) at each tenor in TENORS
# Tenors: [3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y, 20Y, 30Y]
PORTFOLIO_PRESETS: dict[str, np.ndarray] = {
    "ladder": np.array([0.0, 0.0, 5.0, 0.0, 10.0, 20.0, 25.0, 0.0, 15.0, 10.0, 0.0], dtype=float),
    "bullet": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0], dtype=float),
    "barbell": np.array([0.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0], dtype=float),
    "steepener": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0, -30.0, 0.0], dtype=float),
}


# ==============================================================================
# Core Mathematics: Three-Factor Yield Curve Model & Pure NumPy PCA
# ==============================================================================
def baseline_yield_curve(tenors: np.ndarray, tau_ns: float) -> np.ndarray:
    """Smooth realistic baseline zero-coupon yield curve y0(t) in decimal (for display)."""
    u = tenors / tau_ns
    e = np.exp(-u)
    slope_term = (1.0 - e) / u
    curv_term = slope_term - e
    return 0.046 - 0.014 * slope_term + 0.008 * curv_term


def build_true_factor_loadings(tenors: np.ndarray, tau_ns: float) -> np.ndarray:
    """
    Construct K x 3 strictly orthonormal true factor loadings L_true = [l1, l2, l3]
    for Level (flat), Slope (steepener), and Curvature (butterfly hump) via
    Gram-Schmidt orthogonalization of Nelson-Siegel basis shapes.
    """
    u = tenors / tau_ns
    e = np.exp(-u)
    ns_slope = (1.0 - e) / u
    ns_curv = ns_slope - e

    # 1. Level: strictly flat, positive across all tenors
    g1 = np.ones_like(tenors, dtype=float)
    l1 = g1 / float(np.linalg.norm(g1))

    # 2. Slope: rising from short end to long end, orthogonal to Level
    g2 = -ns_slope
    v2 = g2 - float(np.dot(g2, l1)) * l1
    l2 = v2 / float(np.linalg.norm(v2))
    if l2[-1] < 0.0:
        l2 = -l2

    # 3. Curvature: positive in belly, negative at wings, orthogonal to Level & Slope
    g3 = ns_curv
    v3 = g3 - float(np.dot(g3, l1)) * l1 - float(np.dot(g3, l2)) * l2
    l3 = v3 / float(np.linalg.norm(v3))
    belly_idx = int(np.argmin(np.abs(tenors - 5.0)))
    if l3[belly_idx] < 0.0:
        l3 = -l3

    return np.column_stack([l1, l2, l3])


def population_covariance_spectrum(
    L_true: np.ndarray,
    sigmas: np.ndarray,
    sigma_id: float,
) -> dict[str, np.ndarray]:
    """
    Exact population covariance Sigma_pop = L_true diag(sigmas^2) L_true^T + sigma_id^2 I_K.
    Because L_true is orthonormal and sigma_1 > sigma_2 > sigma_3 > 0, the exact population
    eigenvalues are [sigma_1^2 + sigma_id^2, sigma_2^2 + sigma_id^2, sigma_3^2 + sigma_id^2,
    sigma_id^2, ..., sigma_id^2].
    """
    K = L_true.shape[0]
    sig_sq = sigmas ** 2
    id_sq = sigma_id ** 2
    sigma_pop = (L_true * sig_sq[None, :]) @ L_true.T + id_sq * np.eye(K)
    pop_eigs = np.full(K, id_sq, dtype=float)
    pop_eigs[:3] += sig_sq
    total_var = float(np.sum(pop_eigs))
    pop_shares = pop_eigs / total_var if total_var > 0.0 else np.zeros(K)
    signal_share = float(np.sum(sig_sq) / total_var) if total_var > 0.0 else 0.0
    return {
        "sigma_pop": sigma_pop,
        "pop_eigs": pop_eigs,
        "pop_shares": pop_shares,
        "total_var": total_var,
        "signal_share": signal_share,
    }


def simulate_yield_changes(
    L_true: np.ndarray,
    sigmas: np.ndarray,
    sigma_id: float,
    n_days: int,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """
    Simulate T x K daily yield-curve changes (in bps) from:
        dY = F @ L_true.T + eps,
    where F ~ N(0, diag(sigmas^2)) and eps ~ N(0, sigma_id^2 I_K), using seed = 42.
    """
    K = L_true.shape[0]
    rng = np.random.default_rng(seed)
    factors = rng.normal(loc=0.0, scale=sigmas[None, :], size=(n_days, 3))
    eps = rng.normal(loc=0.0, scale=sigma_id, size=(n_days, K)) if sigma_id > 0.0 else np.zeros((n_days, K))
    dY = factors @ L_true.T + eps
    return {"dY": dY, "factors": factors, "eps": eps}


def run_pca_numpy(dY: np.ndarray, L_true: np.ndarray) -> dict[str, np.ndarray]:
    """
    Pure NumPy PCA on T x K yield-curve changes via symmetric eigendecomposition (eigh).
    Aligns signs of the first 3 PC eigenvectors to L_true so cosine similarity is positive.
    """
    n_days = dY.shape[0]
    mean_y = np.mean(dY, axis=0)
    Y_centered = dY - mean_y[None, :]
    cov_mat = (Y_centered.T @ Y_centered) / float(n_days - 1)
    # Enforce exact symmetry before eigh
    cov_mat = 0.5 * (cov_mat + cov_mat.T)

    raw_vals, raw_vecs = np.linalg.eigh(cov_mat)
    order = np.argsort(raw_vals)[::-1]
    eigvals = np.maximum(raw_vals[order], 0.0)
    eigvecs = raw_vecs[:, order].copy()

    # Sign-align first 3 eigenvectors with L_true
    for j in range(3):
        if float(np.dot(eigvecs[:, j], L_true[:, j])) < 0.0:
            eigvecs[:, j] = -eigvecs[:, j]

    # Sample correlation matrix of yield changes
    stds = np.sqrt(np.maximum(np.diag(cov_mat), 1e-18))
    corr_mat = cov_mat / np.outer(stds, stds)
    corr_mat = np.clip(corr_mat, -1.0, 1.0)

    total_var = float(np.trace(cov_mat))
    eig_sum = float(np.sum(eigvals))
    var_shares = eigvals / total_var if total_var > 0.0 else np.zeros_like(eigvals)
    cum_shares = np.cumsum(var_shares)
    scores = Y_centered @ eigvecs

    # Cosine similarity (Tucker's congruence coefficient) for first 3 PCs
    load_corrs = np.array([float(np.dot(eigvecs[:, j], L_true[:, j])) for j in range(3)], dtype=float)

    return {
        "mean_y": mean_y,
        "Y_centered": Y_centered,
        "cov_mat": cov_mat,
        "corr_mat": corr_mat,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "total_var": total_var,
        "eig_sum": eig_sum,
        "var_shares": var_shares,
        "cum_shares": cum_shares,
        "scores": scores,
        "load_corrs": load_corrs,
    }


# ==============================================================================
# Bond Portfolio & Multi-Factor PC Hedging
# ==============================================================================
def portfolio_key_rate_dv01(mv_millions: np.ndarray, tenors: np.ndarray) -> np.ndarray:
    """
    Convert market-value holdings ($ millions) in continuously compounded zero-coupon bonds
    at each tenor into key-rate DV01 ($ per +1 bp yield shift):
        d_k = -MV_k * tenor_k * 1e-4
    """
    return -(mv_millions * 1e6) * tenors * 1e-4


def compute_pc_hedging(
    d_p: np.ndarray,
    hedge_indices: list[int],
    tenors: np.ndarray,
    pca_res: dict[str, np.ndarray],
    sigma_id: float,
) -> dict[str, object]:
    """
    Compute unhedged, 1-PC, 2-PC, and 3-PC hedged portfolios using 3 benchmark zero-coupon
    bonds located at `hedge_indices`.
    """
    K = len(tenors)
    V = pca_res["eigvecs"]
    V1 = V[:, :1]
    V2 = V[:, :2]
    V3 = V[:, :3]
    Y_c = pca_res["Y_centered"]
    S = pca_res["cov_mat"]

    # Unit-DV01 hedge basis vectors (each column has 1 $/bp at its benchmark tenor)
    H = np.zeros((K, 3), dtype=float)
    for col, idx in enumerate(hedge_indices):
        H[idx, col] = 1.0

    # Check invertibility of 3x3 hedging system V3^T H
    M3 = V3.T @ H
    cond_M3 = float(np.linalg.cond(M3))
    if not np.isfinite(cond_M3) or abs(float(np.linalg.det(M3))) < 1e-10:
        return {"singular": True}

    # 1-PC hedge using middle hedge bond (hedge_indices[1])
    h_mid = H[:, 1:2]
    denom_1 = float((V1.T @ h_mid)[0, 0])
    if abs(denom_1) < 1e-10:
        return {"singular": True}
    w1_dv01 = -float((V1.T @ d_p)[0]) / denom_1
    d_1pc = d_p + w1_dv01 * H[:, 1]

    # 2-PC hedge using short & middle hedge bonds (hedge_indices[0], hedge_indices[1])
    H12 = H[:, [0, 1]]
    M2 = V2.T @ H12
    if abs(float(np.linalg.det(M2))) < 1e-10:
        # Fallback to short & long hedge bonds if short+mid nearly collinear
        H12 = H[:, [0, 2]]
        M2 = V2.T @ H12
    w12_dv01 = -np.linalg.solve(M2, V2.T @ d_p)
    d_2pc = d_p + H12 @ w12_dv01

    # 3-PC hedge using all three benchmark hedge bonds
    w3_dv01 = -np.linalg.solve(M3, V3.T @ d_p)
    d_3pc = d_p + H @ w3_dv01

    # Convert hedge DV01s ($/bp) back to benchmark bond market values ($)
    # Since DV01 = -MV * tenor * 1e-4 -> MV = -DV01 / (tenor * 1e-4)
    hedge_mvs = np.array(
        [-w3_dv01[j] / (tenors[hedge_indices[j]] * 1e-4) for j in range(3)],
        dtype=float,
    )

    def summarize_stage(d_vec: np.ndarray) -> dict[str, object]:
        pnl = Y_c @ d_vec
        var_pnl = float(d_vec.T @ S @ d_vec)
        std_pnl = math.sqrt(max(0.0, var_pnl))
        var99 = float(-np.percentile(pnl, 1.0))
        pc_exp = V3.T @ d_vec
        return {
            "d_vec": d_vec,
            "pnl": pnl,
            "var": var_pnl,
            "std": std_pnl,
            "var99": var99,
            "pc_exp": pc_exp,
            "norm_d": float(np.linalg.norm(d_vec)),
        }

    s0 = summarize_stage(d_p)
    s1 = summarize_stage(d_1pc)
    s2 = summarize_stage(d_2pc)
    s3 = summarize_stage(d_3pc)

    norm_d3 = float(s3["norm_d"])
    theo_res_var = (sigma_id ** 2) * (norm_d3 ** 2)
    theo_res_std = sigma_id * norm_d3
    implied_res_std = float(s3["std"]) / norm_d3 if norm_d3 > 1e-10 else 0.0
    var_reduction = 1.0 - (float(s3["var"]) / float(s0["var"])) if float(s0["var"]) > 0.0 else 0.0

    return {
        "singular": False,
        "cond_M3": cond_M3,
        "w3_dv01": w3_dv01,
        "hedge_mvs": hedge_mvs,
        "stages": [s0, s1, s2, s3],
        "theo_res_var": theo_res_var,
        "theo_res_std": theo_res_std,
        "implied_res_std": implied_res_std,
        "var_reduction": var_reduction,
        "norm_d3": norm_d3,
    }


# ==============================================================================
# Automated Mathematical Verification Suite
# ==============================================================================
def run_verification_suite(
    n_days: int,
    sigma_id: float,
    pop_res: dict[str, np.ndarray],
    pca_res: dict[str, np.ndarray],
    hedge_res: dict[str, object],
) -> list[dict[str, object]]:
    """Run all quantitative verification checks for Lab AH."""
    checks: list[dict[str, object]] = []
    K = len(pca_res["eigvals"])

    # 1a-1c. PC1, PC2, PC3 loading recovery (cosine similarity > 0.99 after sign alignment)
    corrs = pca_res["load_corrs"]
    for idx, key in enumerate(["chk_load_pc1", "chk_load_pc2", "chk_load_pc3"]):
        c_val = float(corrs[idx])
        checks.append(
            {
                "key": key,
                "computed": f"{c_val:.6f}",
                "reference": "1.000000",
                "error": f"1 − φ = {1.0 - c_val:.2e}",
                "tol": "> 0.99",
                "passed": c_val > 0.99,
            }
        )

    # 2a. Individual PC1-PC3 variance shares vs population shares
    emp_shares = pca_res["var_shares"]
    pop_shares = pop_res["pop_shares"]
    max_indiv_diff = float(np.max(np.abs(emp_shares[:3] - pop_shares[:3])))
    # Chi-squared-based sampling tolerance scaling gracefully with sample size T
    tol_indiv = max(0.020, 4.0 / math.sqrt(float(n_days)))
    checks.append(
        {
            "key": "chk_var_indiv",
            "computed": f"{emp_shares[0] * 100:.2f}% / {emp_shares[1] * 100:.2f}% / {emp_shares[2] * 100:.2f}%",
            "reference": f"{pop_shares[0] * 100:.2f}% / {pop_shares[1] * 100:.2f}% / {pop_shares[2] * 100:.2f}%",
            "error": f"{max_indiv_diff * 100:.2f} pp",
            "tol": f"< {tol_indiv * 100:.1f} pp",
            "passed": max_indiv_diff < tol_indiv,
        }
    )

    # 2b. Cumulative 3-PC variance share vs true 3-factor population share
    emp_cum3 = float(np.sum(emp_shares[:3]))
    pop_cum3 = float(np.sum(pop_shares[:3]))
    diff_cum3 = abs(emp_cum3 - pop_cum3)
    tol_cum3 = max(0.015, 2.5 / math.sqrt(float(n_days)))
    checks.append(
        {
            "key": "chk_var_cum3",
            "computed": f"{emp_cum3 * 100:.3f}%",
            "reference": f"{pop_cum3 * 100:.3f}%",
            "error": f"{diff_cum3 * 100:.3f} pp",
            "tol": f"< {tol_cum3 * 100:.2f} pp",
            "passed": diff_cum3 < tol_cum3,
        }
    )

    # 3. Eigenvalues sum to total sample variance tr(S) exactly
    eig_sum = float(pca_res["eig_sum"])
    total_var = float(pca_res["total_var"])
    err_trace = abs(eig_sum - total_var)
    checks.append(
        {
            "key": "chk_eig_sum",
            "computed": f"{eig_sum:.10f}",
            "reference": f"{total_var:.10f}",
            "error": f"{err_trace:.2e}",
            "tol": "< 1.0e-10",
            "passed": err_trace < 1e-10,
        }
    )

    # 4a. PC-hedged portfolio variance < unhedged variance
    stages = hedge_res["stages"]
    var_unhedged = float(stages[0]["var"])
    var_hedged = float(stages[3]["var"])
    red_pct = float(hedge_res["var_reduction"]) * 100.0
    checks.append(
        {
            "key": "chk_hedge_reduces",
            "computed": f"{var_hedged:,.1f} $²",
            "reference": f"{var_unhedged:,.1f} $² (unhedged)",
            "error": f"−{red_pct:.2f}% var",
            "tol": "Var_3PC < Var_0",
            "passed": var_hedged < var_unhedged,
        }
    )

    # 4b. Hedged residual variance matches idiosyncratic variance input sigma_id^2 * ||d_hedged||^2
    theo_res_var = float(hedge_res["theo_res_var"])
    implied_sig = float(hedge_res["implied_res_std"])
    norm_d3 = float(hedge_res["norm_d3"])
    # 4-sigma finite-sample chi-squared relative tolerance on variance
    rel_tol_var = max(0.08, 4.0 * math.sqrt(2.0 / float(max(2, n_days - 1))))

    if norm_d3 < 1e-10:
        res_pass = var_hedged < 1e-8
        err_res_str = f"{var_hedged:.2e} (exact rep.)"
        tol_res_str = "< 1.0e-8"
    elif sigma_id <= 1e-12:
        res_pass = var_hedged < 1e-8 * max(1.0, var_unhedged)
        err_res_str = f"{var_hedged:.2e} $²"
        tol_res_str = "≈ 0 (σ_id = 0)"
    else:
        rel_err_var = abs(var_hedged - theo_res_var) / theo_res_var
        res_pass = rel_err_var < rel_tol_var
        err_res_str = f"{rel_err_var * 100:.2f}% var diff"
        tol_res_str = f"< {rel_tol_var * 100:.1f}% (4σ χ²)"

    checks.append(
        {
            "key": "chk_res_matches_id",
            "computed": f"σ_res = {implied_sig:.4f} bps",
            "reference": f"σ_id = {sigma_id:.4f} bps",
            "error": err_res_str,
            "tol": tol_res_str,
            "passed": res_pass,
        }
    )

    # 4c. Mean of minor eigenvalues (lambda_4..lambda_K) matches input sigma_id^2
    minor_eigs = pca_res["eigvals"][3:]
    mean_minor = float(np.mean(minor_eigs))
    id_sq = sigma_id ** 2
    rel_tol_minor = max(0.06, 4.0 * math.sqrt(2.0 / float(max(2, (K - 3) * (n_days - 1)))))
    if sigma_id <= 1e-12:
        minor_pass = abs(mean_minor) < 1e-10
        minor_err_str = f"{abs(mean_minor):.2e}"
        minor_tol_str = "< 1.0e-10"
    else:
        rel_err_minor = abs(mean_minor - id_sq) / id_sq
        minor_pass = rel_err_minor < rel_tol_minor
        minor_err_str = f"{rel_err_minor * 100:.2f}% rel diff"
        minor_tol_str = f"< {rel_tol_minor * 100:.1f}% (4σ χ²)"

    checks.append(
        {
            "key": "chk_minor_eigs_id",
            "computed": f"{mean_minor:.5f} bps²",
            "reference": f"{id_sq:.5f} bps²",
            "error": minor_err_str,
            "tol": minor_tol_str,
            "passed": minor_pass,
        }
    )

    return checks


# ==============================================================================
# Helper: Clean Markdown Table Renderer (Zero Pandas Dependency)
# ==============================================================================
def render_markdown_table(headers: list[str], rows: list[list[str]], alignments: list[str]) -> None:
    """Render a clean Markdown table in Streamlit without pandas."""
    sep_map = {"l": ":---", "c": ":---:", "r": "---:"}
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(sep_map.get(al, "---") for al in alignments) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    st.markdown("\n".join([header_line, sep_line] + body_lines))


# ==============================================================================
# Streamlit Application
# ==============================================================================
def main() -> None:
    st.set_page_config(
        page_title="#38 · PCA Yield Curve",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Bilingual language selector at the top of the sidebar
    lang_choice = st.sidebar.radio(
        "Language / 语言",
        options=["en", "zh"],
        format_func=lambda code: "English" if code == "en" else "中文",
        horizontal=True, key="flab::w::lab38::lang",
    )
    t = TRANSLATIONS[lang_choice]

    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    st.sidebar.header(t["sidebar_controls"])

    st.sidebar.subheader(t["sec_sim"])
    n_days = st.sidebar.slider(t["n_days_label"], min_value=250, max_value=5000, step=250, key="flab::w::lab38::n_days")
    tau_ns = st.sidebar.slider(t["tau_ns_label"], min_value=0.75, max_value=6.0, step=0.25, format="%.2f", key="flab::w::lab38::tau_ns")
    sigma1 = st.sidebar.slider(t["sigma1_label"], min_value=5.0, max_value=40.0, step=0.5, format="%.1f", key="flab::w::lab38::sigma1")
    sigma2 = st.sidebar.slider(t["sigma2_label"], min_value=2.0, max_value=20.0, step=0.5, format="%.1f", key="flab::w::lab38::sigma2")
    sigma3 = st.sidebar.slider(t["sigma3_label"], min_value=1.0, max_value=10.0, step=0.25, format="%.2f", key="flab::w::lab38::sigma3")
    sigma_id = st.sidebar.slider(t["sigma_id_label"], min_value=0.0, max_value=2.0, step=0.05, format="%.2f", key="flab::w::lab38::sigma_id")
    st.sidebar.caption(t["seed_note"])

    st.sidebar.subheader(t["sec_port"])
    port_keys = ["ladder", "bullet", "barbell", "steepener"]
    port_labels = {
        "ladder": t["port_ladder"],
        "bullet": t["port_bullet"],
        "barbell": t["port_barbell"],
        "steepener": t["port_steepener"],
    }
    selected_port = st.sidebar.selectbox(
        t["port_preset_label"],
        options=port_keys,
        format_func=lambda k: port_labels[k], key="flab::w::lab38::selected_port",
    )
    port_scale = st.sidebar.slider(t["port_scale_label"], min_value=0.25, max_value=5.0, step=0.25, format="%.2f", key="flab::w::lab38::port_scale")

    st.sidebar.subheader(t["sec_hedge"])
    idx_options = list(range(len(TENORS)))
    h1_idx = st.sidebar.selectbox(
        t["hedge1_label"], options=idx_options, index=3, format_func=lambda i: TENOR_LABELS[i], key="flab::w::lab38::h1_idx"
    )  # Default 2Y
    h2_idx = st.sidebar.selectbox(
        t["hedge2_label"], options=idx_options, index=7, format_func=lambda i: TENOR_LABELS[i], key="flab::w::lab38::h2_idx"
    )  # Default 10Y
    h3_idx = st.sidebar.selectbox(
        t["hedge3_label"], options=idx_options, index=10, format_func=lambda i: TENOR_LABELS[i], key="flab::w::lab38::h3_idx"
    )  # Default 30Y

    # ------------------------------------------------------------------
    # Friendly Input Validation
    # ------------------------------------------------------------------
    if not (sigma1 > sigma2 > sigma3 > 0.0):
        st.error(t["err_sigma_order"])
        return
    if sigma_id < 0.0:
        st.error(t["err_sigma_id"])
        return
    hedge_indices = [h1_idx, h2_idx, h3_idx]
    if len(set(hedge_indices)) != 3:
        st.error(t["err_distinct_hedges"])
        return

    mv_millions = PORTFOLIO_PRESETS[selected_port] * port_scale
    d_p = portfolio_key_rate_dv01(mv_millions, TENORS)
    if float(np.linalg.norm(d_p)) < 1e-10:
        st.error(t["err_zero_port"])
        return

    # ------------------------------------------------------------------
    # Core Computations (Live, Seed 42)
    # ------------------------------------------------------------------
    sigmas = np.array([sigma1, sigma2, sigma3], dtype=float)
    y0 = baseline_yield_curve(TENORS, tau_ns)
    L_true = build_true_factor_loadings(TENORS, tau_ns)
    pop_res = population_covariance_spectrum(L_true, sigmas, sigma_id)
    sim_res = simulate_yield_changes(L_true, sigmas, sigma_id, n_days=n_days, seed=SEED)
    pca_res = run_pca_numpy(sim_res["dY"], L_true)
    hedge_res = compute_pc_hedging(d_p, hedge_indices, TENORS, pca_res, sigma_id)

    if hedge_res.get("singular", False):
        st.error(t["err_singular_hedge"])
        return

    checks = run_verification_suite(n_days, sigma_id, pop_res, pca_res, hedge_res)
    n_pass = sum(1 for c in checks if c["passed"])
    n_total = len(checks)

    st.sidebar.markdown("---")
    st.sidebar.subheader(t["sidebar_verif_header"])
    if n_pass == n_total:
        st.sidebar.success(t["verif_all_pass"].format(passed=n_pass, total=n_total))
    else:
        st.sidebar.warning(t["verif_some_fail"].format(passed=n_pass, total=n_total))

    # ------------------------------------------------------------------
    # Main Navigation Tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_sim"], t["tab_pca"], t["tab_hedge"], t["tab_diag"], t["tab_verify"]]
    )

    # ==================================================================
    # TAB 1: Three-Factor Model & Yield-Curve Simulation
    # ==================================================================
    with tab1:
        st.markdown(t["sim_intro"])
        with st.expander(t["sim_math_title"], expanded=False):
            st.latex(
                r"\Delta \mathbf{y}_t = \mathbf{L}_{\text{true}} \mathbf{f}_t + \boldsymbol{\varepsilon}_t, "
                r"\qquad \mathbf{f}_t \sim \mathcal{N}\!\left(\mathbf{0}, \operatorname{diag}(\sigma_1^2, \sigma_2^2, \sigma_3^2)\right), "
                r"\qquad \boldsymbol{\varepsilon}_t \sim \mathcal{N}\!\left(\mathbf{0}, \sigma_{\text{id}}^2 \mathbf{I}_K\right)"
            )
            st.latex(
                r"\mathbf{L}_{\text{true}}^\top \mathbf{L}_{\text{true}} = \mathbf{I}_3 "
                r"\implies \boldsymbol{\Sigma}_{\text{pop}} = \mathbf{L}_{\text{true}} \operatorname{diag}(\sigma_1^2, \sigma_2^2, \sigma_3^2) \mathbf{L}_{\text{true}}^\top + \sigma_{\text{id}}^2 \mathbf{I}_K"
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t["kpi_days"], f"{n_days:,}")
        c2.metric(t["kpi_tenors"], f"{len(TENORS)}")
        c3.metric(t["kpi_total_var"], f"{pca_res['total_var']:.2f} bps²")
        c4.metric(t["kpi_signal_share"], f"{pop_res['signal_share'] * 100.0:.2f}%")

        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
        x_pos = np.arange(len(TENORS))
        ax1.plot(x_pos, L_true[:, 0], marker="o", linewidth=2.2, color="#1f77b4", label=t["lbl_level"])
        ax1.plot(x_pos, L_true[:, 1], marker="s", linewidth=2.2, color="#ff7f0e", label=t["lbl_slope"])
        ax1.plot(x_pos, L_true[:, 2], marker="^", linewidth=2.2, color="#2ca02c", label=t["lbl_curv"])
        ax1.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(TENOR_LABELS, fontsize=8.5)
        ax1.set_title(t["chart_true_loadings_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_tenor"])
        ax1.set_ylabel(t["axis_loading"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=9)

        # Cumulative yield changes for 2Y, 5Y, 10Y, 30Y
        plot_days = min(n_days, 500)
        cum_dY = np.cumsum(sim_res["dY"][:plot_days], axis=0)
        day_axis = np.arange(1, plot_days + 1)
        for idx_t, col_hex in [(3, "#1f77b4"), (5, "#ff7f0e"), (7, "#2ca02c"), (10, "#d62728")]:
            ax2.plot(day_axis, cum_dY[:, idx_t], linewidth=1.6, color=col_hex, label=TENOR_LABELS[idx_t])
        ax2.axhline(0.0, color="#555555", linewidth=0.8, linestyle=":")
        ax2.set_title(t["chart_cum_changes_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_day"])
        ax2.set_ylabel(t["axis_cum_bps"])
        ax2.grid(True, alpha=0.25)
        ax2.legend(frameon=False, fontsize=9, ncol=2)

        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

        st.subheader(t["tenor_table_title"])
        emp_stds = np.sqrt(np.diag(pca_res["cov_mat"]))
        theo_stds = np.sqrt(np.diag(pop_res["sigma_pop"]))
        rows_tenor = []
        for idx in range(len(TENORS)):
            rows_tenor.append(
                [
                    TENOR_LABELS[idx],
                    f"{y0[idx] * 100.0:.2f}%",
                    f"{emp_stds[idx]:.3f}",
                    f"{theo_stds[idx]:.3f}",
                    f"{L_true[idx, 0]:+.4f}",
                    f"{L_true[idx, 1]:+.4f}",
                    f"{L_true[idx, 2]:+.4f}",
                ]
            )
        render_markdown_table(
            [
                t["col_tenor"],
                t["col_y0"],
                t["col_emp_std"],
                t["col_theo_std"],
                t["col_l1"],
                t["col_l2"],
                t["col_l3"],
            ],
            rows_tenor,
            ["l", "r", "r", "r", "r", "r", "r"],
        )

    # ==================================================================
    # TAB 2: PCA Decomposition & Loading Recovery
    # ==================================================================
    with tab2:
        st.markdown(t["pca_intro"])
        with st.expander(t["pca_math_title"], expanded=False):
            st.latex(
                r"\mathbf{S} = \frac{1}{T - 1}\tilde{\mathbf{Y}}^\top \tilde{\mathbf{Y}} "
                r"= \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top, \qquad "
                r"\operatorname{tr}(\mathbf{S}) = \sum_{k=1}^K \lambda_k"
            )
            st.latex(
                r"\phi(\mathbf{v}_j, \mathbf{l}_j) = \frac{\mathbf{v}_j^\top \mathbf{l}_j}{\|\mathbf{v}_j\|_2 \|\mathbf{l}_j\|_2} "
                r"= \mathbf{v}_j^\top \mathbf{l}_j \quad (\text{after sign alignment so } \mathbf{v}_j^\top \mathbf{l}_j \ge 0)"
            )

        emp_sh = pca_res["var_shares"]
        pop_sh = pop_res["pop_shares"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            t["kpi_pc1"],
            f"{emp_sh[0] * 100.0:.2f}%",
            delta=t["delta_true_share"].format(val=pop_sh[0] * 100.0),
            delta_color="off",
        )
        c2.metric(
            t["kpi_pc2"],
            f"{emp_sh[1] * 100.0:.2f}%",
            delta=t["delta_true_share"].format(val=pop_sh[1] * 100.0),
            delta_color="off",
        )
        c3.metric(
            t["kpi_pc3"],
            f"{emp_sh[2] * 100.0:.2f}%",
            delta=t["delta_true_share"].format(val=pop_sh[2] * 100.0),
            delta_color="off",
        )
        c4.metric(
            t["kpi_pc123"],
            f"{np.sum(emp_sh[:3]) * 100.0:.2f}%",
            delta=t["delta_true_share"].format(val=np.sum(pop_sh[:3]) * 100.0),
            delta_color="off",
        )

        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
        x_pos = np.arange(len(TENORS))
        colors_pc = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        markers_pc = ["o", "s", "^"]
        names_pc = ["PC1", "PC2", "PC3"]

        for j in range(3):
            phi_j = float(pca_res["load_corrs"][j])
            ax1.plot(
                x_pos,
                L_true[:, j],
                linestyle="--",
                linewidth=2.0,
                color=colors_pc[j],
                alpha=0.65,
                label=f"{t['lbl_true_prefix']} {j + 1}",
            )
            ax1.plot(
                x_pos,
                pca_res["eigvecs"][:, j],
                marker=markers_pc[j],
                markersize=5,
                linewidth=1.8,
                color=colors_pc[j],
                label=f"{t['lbl_pca_prefix']} {names_pc[j]} (φ={phi_j:.4f})",
            )
        ax1.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(TENOR_LABELS, fontsize=8.5)
        ax1.set_title(t["chart_recovery_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_tenor"])
        ax1.set_ylabel(t["axis_loading"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=7.8, ncol=2)

        pc_idx = np.arange(1, len(TENORS) + 1)
        ax2_twin = ax2.twinx()
        bars = ax2.bar(pc_idx, pca_res["eigvals"], color="#1f77b4", alpha=0.78, label=t["lbl_eig_bar"])
        line_cum = ax2_twin.plot(
            pc_idx,
            pca_res["cum_shares"] * 100.0,
            color="#d62728",
            marker="o",
            linewidth=2.0,
            label=t["lbl_cum_line"],
        )
        if sigma_id > 0.0:
            line_fl = ax2.axhline(
                sigma_id ** 2,
                color="#2ca02c",
                linestyle="--",
                linewidth=1.6,
                label=t["lbl_noise_floor"],
            )
            handles = [bars, line_fl] + line_cum
        else:
            handles = [bars] + line_cum
        ax2.set_xticks(pc_idx)
        ax2.set_title(t["chart_scree_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_pc_idx"])
        ax2.set_ylabel(t["axis_eigval"], color="#1f77b4")
        ax2_twin.set_ylabel(t["axis_cum_var_pct"], color="#d62728")
        ax2_twin.set_ylim(0.0, 105.0)
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8.5, loc="center right")

        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

        # Correlation heatmap + Full eigenvalue spectrum side by side
        col_left, col_right = st.columns([1.05, 1.2])
        with col_left:
            fig2b, axc = plt.subplots(figsize=(5.8, 4.6))
            im = axc.imshow(pca_res["corr_mat"], cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
            axc.set_xticks(x_pos)
            axc.set_xticklabels(TENOR_LABELS, rotation=45, ha="right", fontsize=8)
            axc.set_yticks(x_pos)
            axc.set_yticklabels(TENOR_LABELS, fontsize=8)
            axc.set_title(t["chart_corr_title"], fontsize=10.5, fontweight="bold")
            fig2b.colorbar(im, ax=axc, fraction=0.046, pad=0.04)
            fig2b.tight_layout()
            st.pyplot(fig2b)
            plt.close(fig2b)

        with col_right:
            st.subheader(t["eig_table_title"])
            rows_eig = []
            for k in range(len(TENORS)):
                rows_eig.append(
                    [
                        f"PC{k + 1}",
                        f"{pca_res['eigvals'][k]:.4f}",
                        f"{pop_res['pop_eigs'][k]:.4f}",
                        f"{pca_res['var_shares'][k] * 100.0:.3f}%",
                        f"{pop_res['pop_shares'][k] * 100.0:.3f}%",
                        f"{pca_res['cum_shares'][k] * 100.0:.3f}%",
                    ]
                )
            render_markdown_table(
                [
                    t["col_pc"],
                    t["col_emp_eig"],
                    t["col_pop_eig"],
                    t["col_var_share"],
                    t["col_pop_share"],
                    t["col_cum_share"],
                ],
                rows_eig,
                ["l", "r", "r", "r", "r", "r"],
            )

    # ==================================================================
    # TAB 3: Bond Portfolio PC Hedging & Residual Risk
    # ==================================================================
    with tab3:
        st.markdown(t["hedge_intro"])
        with st.expander(t["hedge_math_title"], expanded=False):
            st.latex(
                r"\mathbf{d}_{\text{hedged}} = \mathbf{d}_p + \mathbf{H}\mathbf{w}, "
                r"\qquad \mathbf{V}_3^\top \mathbf{d}_{\text{hedged}} = \mathbf{0} "
                r"\implies \mathbf{w} = -(\mathbf{V}_3^\top \mathbf{H})^{-1}(\mathbf{V}_3^\top \mathbf{d}_p)"
            )
            st.latex(
                r"\operatorname{Var}(\Delta V_{\text{hedged}}) = \mathbf{d}_{\text{hedged}}^\top \mathbf{S}\,\mathbf{d}_{\text{hedged}} "
                r"= \sum_{j=4}^{K} \lambda_j (\mathbf{v}_j^\top \mathbf{d}_{\text{hedged}})^2 "
                r"\approx \sigma_{\text{id}}^2 \|\mathbf{d}_{\text{hedged}}\|_2^2"
            )

        stages = hedge_res["stages"]
        s0, s1, s2, s3 = stages
        gross_hedge_mv = float(np.sum(np.abs(hedge_res["hedge_mvs"])))

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(t["kpi_unhedged_std"], f"${s0['std']:,.0f}")
        c2.metric(t["kpi_hedged_std"], f"${s3['std']:,.0f}")
        c3.metric(t["kpi_var_red"], f"{hedge_res['var_reduction'] * 100.0:.3f}%")
        c4.metric(
            t["kpi_implied_id"],
            f"{hedge_res['implied_res_std']:.4f} bps",
            delta=t["delta_vs_input_id"].format(val=sigma_id),
            delta_color="off",
        )
        c5.metric(t["kpi_hedge_mv"], f"${gross_hedge_mv / 1e6:,.2f}M")

        if hedge_res["norm_d3"] < 1e-10:
            st.info(t["exact_rep_note"])
        else:
            rel_std_err = (
                abs(hedge_res["implied_res_std"] - sigma_id) / sigma_id * 100.0
                if sigma_id > 1e-12
                else 0.0
            )
            st.info(
                t["res_summary_note"].format(
                    emp_var=s3["var"],
                    theo_var=hedge_res["theo_res_var"],
                    emp_sig=hedge_res["implied_res_std"],
                    true_sig=sigma_id,
                    rel_err=rel_std_err,
                )
            )

        # Charts Row 1: Key-rate DV01 profile & Stage Volatility comparison
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
        x_pos = np.arange(len(TENORS))
        width = 0.38
        ax1.bar(x_pos - width / 2, d_p, width=width, color="#1f77b4", alpha=0.85, label=t["lbl_unhedged"])
        ax1.bar(x_pos + width / 2, s3["d_vec"], width=width, color="#2ca02c", alpha=0.85, label=t["lbl_hedged_3pc"])
        ax1.axhline(0.0, color="#444444", linewidth=0.9)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(TENOR_LABELS, fontsize=8.5)
        ax1.set_title(t["chart_dv01_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_tenor"])
        ax1.set_ylabel(t["axis_dv01"])
        ax1.grid(True, axis="y", alpha=0.25)
        ax1.legend(frameon=False, fontsize=9)

        stage_short_lbls = ["Unhedged", "1-PC", "2-PC", "3-PC"]
        stage_stds = [max(1e-6, stg["std"]) for stg in stages]
        bar_cols = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
        ax2.bar(stage_short_lbls, stage_stds, color=bar_cols, alpha=0.85)
        if hedge_res["theo_res_std"] > 0.0:
            ax2.axhline(
                hedge_res["theo_res_std"],
                color="#111111",
                linestyle="--",
                linewidth=1.8,
                label=t["lbl_theo_id_floor"],
            )
            ax2.legend(frameon=False, fontsize=8.5)
        ax2.set_yscale("log")
        ax2.set_title(t["chart_stage_vol_title"], fontsize=11, fontweight="bold")
        ax2.set_ylabel(t["axis_pnl_std"])
        ax2.grid(True, which="both", axis="y", alpha=0.25)

        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

        # Charts Row 2: Daily P&L distributions (Unhedged vs Hedged, and zoomed Residual vs Theoretical PDF)
        fig3b, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.1))
        ax1.hist(s0["pnl"], bins=45, density=True, alpha=0.45, color="#d62728", label=t["lbl_unhedged"])
        ax1.hist(s1["pnl"], bins=45, density=True, alpha=0.50, color="#ff7f0e", label=t["lbl_hedged_1pc"])
        ax1.set_title(t["chart_pnl_hist_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_daily_pnl"])
        ax1.set_ylabel(t["axis_density"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=9)

        if s3["std"] > 1e-6:
            ax2.hist(
                s3["pnl"],
                bins=45,
                density=True,
                alpha=0.55,
                color="#2ca02c",
                edgecolor="white",
                label=t["lbl_res_hist"],
            )
            theo_sd = float(hedge_res["theo_res_std"])
            if theo_sd > 1e-6:
                x_pdf = np.linspace(-4.0 * theo_sd, 4.0 * theo_sd, 250)
                y_pdf = np.exp(-0.5 * (x_pdf / theo_sd) ** 2) / (theo_sd * math.sqrt(2.0 * math.pi))
                ax2.plot(x_pdf, y_pdf, color="#111111", linewidth=2.2, linestyle="--", label=t["lbl_theo_res_pdf"])
        ax2.set_title(t["chart_res_hist_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_daily_pnl"])
        ax2.set_ylabel(t["axis_density"])
        ax2.grid(True, alpha=0.25)
        ax2.legend(frameon=False, fontsize=8.5)

        fig3b.tight_layout()
        st.pyplot(fig3b)
        plt.close(fig3b)

        # Tables: Hedge trade ticket & Progressive hedging stage summary
        st.subheader(t["trade_table_title"])
        rows_trade = []
        for j, h_idx in enumerate(hedge_indices):
            rows_trade.append(
                [
                    f"{TENOR_LABELS[h_idx]} Zero-Coupon Benchmark",
                    f"{hedge_res['w3_dv01'][j]:+,.2f}",
                    f"${hedge_res['hedge_mvs'][j]:+,.0f}",
                ]
            )
        render_markdown_table(
            [t["col_instr"], t["col_hedge_dv01"], t["col_hedge_mv"]],
            rows_trade,
            ["l", "r", "r"],
        )

        st.subheader(t["stage_table_title"])
        stage_names = [t["stage_unhedged"], t["stage_pc1"], t["stage_pc12"], t["stage_pc123"]]
        rows_stages = []
        base_var = float(s0["var"])
        for name, stg in zip(stage_names, stages, strict=True):
            red = (1.0 - float(stg["var"]) / base_var) * 100.0 if base_var > 0.0 else 0.0
            rows_stages.append(
                [
                    name,
                    f"{stg['pc_exp'][0]:+,.1f}",
                    f"{stg['pc_exp'][1]:+,.1f}",
                    f"{stg['pc_exp'][2]:+,.1f}",
                    f"${stg['std']:,.1f}",
                    f"{stg['var']:,.1f}",
                    f"${stg['var99']:,.1f}",
                    f"{red:.2f}%",
                ]
            )
        render_markdown_table(
            [
                t["col_stage"],
                t["col_pc1_exp"],
                t["col_pc2_exp"],
                t["col_pc3_exp"],
                t["col_pnl_std"],
                t["col_pnl_var"],
                t["col_var99"],
                t["col_var_red_pct"],
            ],
            rows_stages,
            ["l", "r", "r", "r", "r", "r", "r", "r"],
        )

    # ==================================================================
    # TAB 4: Idiosyncratic Noise & Sample-Size Diagnostics
    # ==================================================================
    with tab4:
        st.markdown(t["diag_intro"])

        # Sweep 1: Idiosyncratic noise sigma_id from 0.0 to 2.5 bps (using deterministic seed 42 draws)
        rng_diag = np.random.default_rng(SEED)
        f_base = rng_diag.normal(loc=0.0, scale=sigmas[None, :], size=(n_days, 3))
        eps_unit = rng_diag.normal(loc=0.0, scale=1.0, size=(n_days, len(TENORS)))
        signal_dY = f_base @ L_true.T

        noise_grid = np.linspace(0.0, 2.5, 16)
        emp_res_stds = np.empty_like(noise_grid)
        theo_res_stds = np.empty_like(noise_grid)
        unhedged_scaled = np.empty_like(noise_grid)

        for idx, s_id in enumerate(noise_grid):
            dY_s = signal_dY + float(s_id) * eps_unit
            pca_s = run_pca_numpy(dY_s, L_true)
            h_s = compute_pc_hedging(d_p, hedge_indices, TENORS, pca_s, float(s_id))
            emp_res_stds[idx] = float(h_s["stages"][3]["std"])
            theo_res_stds[idx] = float(h_s["theo_res_std"])
            unhedged_scaled[idx] = 0.05 * float(h_s["stages"][0]["std"])

        # Sweep 2: Sample size T from 100 to 5000 (seed 42)
        T_grid = np.array([100, 200, 400, 750, 1200, 2000, 3000, 5000], dtype=int)
        corr_paths = np.empty((len(T_grid), 3), dtype=float)
        max_T = int(T_grid[-1])
        sim_long = simulate_yield_changes(L_true, sigmas, sigma_id, n_days=max_T, seed=SEED)["dY"]
        for idx, T_val in enumerate(T_grid):
            pca_t = run_pca_numpy(sim_long[:T_val], L_true)
            corr_paths[idx] = pca_t["load_corrs"]

        fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
        ax1.plot(noise_grid, emp_res_stds, marker="o", linewidth=2.2, color="#2ca02c", label=t["lbl_emp_res_std"])
        ax1.plot(
            noise_grid,
            theo_res_stds,
            linestyle="--",
            linewidth=2.0,
            color="#111111",
            label=t["lbl_theo_res_std"],
        )
        ax1.plot(
            noise_grid,
            unhedged_scaled,
            linestyle=":",
            linewidth=1.8,
            color="#d62728",
            label=t["lbl_unhedged_std_ref"],
        )
        ax1.set_title(t["chart_noise_sweep_title"], fontsize=11, fontweight="bold")
        ax1.set_xlabel(t["axis_sigma_id_bps"])
        ax1.set_ylabel(t["axis_res_std_usd"])
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False, fontsize=8.5)

        ax2.semilogx(T_grid, corr_paths[:, 0], marker="o", linewidth=2.2, color="#1f77b4", label=t["lbl_level"])
        ax2.semilogx(T_grid, corr_paths[:, 1], marker="s", linewidth=2.2, color="#ff7f0e", label=t["lbl_slope"])
        ax2.semilogx(T_grid, corr_paths[:, 2], marker="^", linewidth=2.2, color="#2ca02c", label=t["lbl_curv"])
        ax2.axhline(0.99, color="#d62728", linestyle="--", linewidth=1.6, label=t["lbl_thresh_99"])
        ax2.set_ylim(min(0.95, float(np.min(corr_paths)) - 0.01), 1.003)
        ax2.set_title(t["chart_sample_sweep_title"], fontsize=11, fontweight="bold")
        ax2.set_xlabel(t["axis_sample_T"])
        ax2.set_ylabel(t["axis_corr_phi"])
        ax2.grid(True, which="both", alpha=0.25)
        ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

        st.info(t["diag_takeaways"])

    # ==================================================================
    # TAB 5: Automated Mathematical Verification Panel
    # ==================================================================
    with tab5:
        st.markdown(t["verify_intro"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        if n_pass == n_total:
            st.success(f"{t['verify_status_pass']} ({n_pass}/{n_total})")
        else:
            st.error(f"{t['verify_status_fail']} ({n_pass}/{n_total})")

        verif_rows = []
        for chk in checks:
            badge = f"✅ {t['status_pass']}" if chk["passed"] else f"❌ {t['status_fail']}"
            verif_rows.append(
                [
                    t[chk["key"]],
                    chk["computed"],
                    chk["reference"],
                    chk["error"],
                    chk["tol"],
                    badge,
                ]
            )
        render_markdown_table(
            [
                t["col_check"],
                t["col_computed"],
                t["col_reference"],
                t["col_error"],
                t["col_tol"],
                t["col_status"],
            ],
            verif_rows,
            ["l", "r", "r", "r", "r", "c"],
        )

        st.markdown("---")
        st.subheader(t["verify_notes_header"])
        st.markdown(t["verify_notes_body"])

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="PC loading correlations recover true factors",
                        name_zh="主成分载荷相关性还原真实三因子",
                        passed=bool(
                            checks[0]["passed"]
                            and checks[1]["passed"]
                            and checks[2]["passed"]
                        ),
                        expected="> 0.99 each (page badge)",
                        actual=(
                            f"{checks[0]['computed']} / {checks[1]['computed']} / "
                            f"{checks[2]['computed']}"
                        ),
                        tolerance="> 0.99",
                        detail_en="cosine similarities φ(v₁,l₁) / φ(v₂,l₂) / φ(v₃,l₃)",
                        detail_zh="余弦相似度 φ(v₁,l₁) / φ(v₂,l₂) / φ(v₃,l₃)",
                    ),
                    VerificationCheck(
                        name_en="PC variance shares match population shares",
                        name_zh="主成分方差占比与总体理论占比一致",
                        passed=bool(checks[3]["passed"] and checks[4]["passed"]),
                        expected=(
                            f"{checks[3]['reference']}; cum. {checks[4]['reference']}"
                        ),
                        actual=(
                            f"{checks[3]['computed']}; cum. {checks[4]['computed']}"
                        ),
                        tolerance=f"{checks[3]['tol']} / {checks[4]['tol']}",
                        detail_en=(
                            f"max indiv. diff {checks[3]['error']}; cumulative "
                            f"3-PC diff {checks[4]['error']}"
                        ),
                        detail_zh=(
                            f"单项最大差 {checks[3]['error']}；前 3 主成分累计差 "
                            f"{checks[4]['error']}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Eigenvalue sum equals covariance trace",
                        name_zh="特征值之和等于协方差矩阵迹",
                        passed=bool(checks[5]["passed"]),
                        expected=str(checks[5]["reference"]),
                        actual=str(checks[5]["computed"]),
                        tolerance=str(checks[5]["tol"]),
                        detail_en=f"abs err {checks[5]['error']} (Σλₖ vs tr(S))",
                        detail_zh=f"绝对误差 {checks[5]['error']}（Σλₖ 对比 tr(S)）",
                    ),
                    VerificationCheck(
                        name_en="PC hedge variance reduction",
                        name_zh="主成分对冲显著降低组合方差",
                        passed=bool(
                            checks[6]["passed"]
                            and checks[7]["passed"]
                            and checks[8]["passed"]
                        ),
                        expected=f"< {checks[6]['reference']}",
                        actual=str(checks[6]["computed"]),
                        tolerance=(
                            f"{checks[6]['tol']}; residual {checks[7]['tol']}; "
                            f"minor eigs {checks[8]['tol']}"
                        ),
                        detail_en=(
                            f"variance change {checks[6]['error']}; residual "
                            f"{checks[7]['computed']} vs {checks[7]['reference']} "
                            f"({checks[7]['error']}); minor eigs "
                            f"{checks[8]['computed']} vs {checks[8]['reference']} "
                            f"({checks[8]['error']})"
                        ),
                        detail_zh=(
                            f"方差变化 {checks[6]['error']}；残余风险 "
                            f"{checks[7]['computed']} 对比 {checks[7]['reference']}"
                            f"（{checks[7]['error']}）；次要特征值 "
                            f"{checks[8]['computed']} 对比 {checks[8]['reference']}"
                            f"（{checks[8]['error']}）"
                        ),
                    ),
                ],
                lang=lang_choice,
                show_heading=False,
            )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab38", PERSISTED_PARAMS)
