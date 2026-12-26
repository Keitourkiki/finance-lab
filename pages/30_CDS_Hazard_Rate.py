"""#30 · CDS Hazard Rate: Standalone Bilingual Streamlit Application.

Dependencies: Python standard library (math, typing), streamlit, numpy, matplotlib.
No SciPy, no pandas.
Run with: streamlit run app.py
"""

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.font_manager as fm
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
    'flab::w::lab30::lang': "English",
    'flab::w::lab30::s1_bps': 60.0,
    'flab::w::lab30::s3_bps': 95.0,
    'flab::w::lab30::s5_bps': 130.0,
    'flab::w::lab30::s7_bps': 155.0,
    'flab::w::lab30::s10_bps': 175.0,
    'flab::w::lab30::rec_pct': 40.0,
    'flab::w::lab30::r_pct': 3.5,
    'flab::w::lab30::trade_t': 5.0,
    'flab::w::lab30::coupon_bps': 100.0,
    'flab::w::lab30::notional_m': 10.0,
    'flab::w::lab30::side': NO_DEFAULT,
    'flab::w::lab30::n_paths': 10000,
    'flab::w::lab30::seed': 42,
}

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#30 · CDS Hazard Rate",
        "app_subtitle": (
            "Piecewise-constant hazard-rate bootstrapping from par CDS spreads (quarterly "
            "payments with accrued premium), off-market CDS pricing and upfronts, survival "
            "curves, parallel & bucketed CS01 sensitivity, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_curve_hdr": "Market Par CDS Curve (bps)",
        "sb_mkt_hdr": "Recovery & Interest Rate",
        "sb_trade_hdr": "Off-Market CDS Contract",
        "sb_sim_hdr": "Default-Time Simulation",
        "inp_s1": "1Y Par Spread (bps)",
        "inp_s3": "3Y Par Spread (bps)",
        "inp_s5": "5Y Par Spread (bps)",
        "inp_s7": "7Y Par Spread (bps)",
        "inp_s10": "10Y Par Spread (bps)",
        "inp_rec": "Recovery Rate R (%)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_trade_t": "Contract Maturity T (Years)",
        "inp_coupon": "Contract Running Coupon c (bps)",
        "inp_notional": "Notional Principal ($M)",
        "inp_side": "Position Direction",
        "side_buy": "Buy Protection",
        "side_sell": "Sell Protection",
        "inp_n_paths": "Simulated Default Paths",
        "inp_seed": "Random Seed (Default 42)",
        "help_rec": "Fraction of par recovered upon default; loss given default is (1 - R).",
        "help_coupon": "Standard corporate CDS coupons are typically 100 bps (IG) or 500 bps (HY).",
        "help_seed": "Fixed seed (default 42) guarantees reproducible inverse-CDF default-time draws.",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_spread_pos": "All par CDS spreads must be strictly positive (between 1 and 5000 bps).",
        "val_rec_range": "Recovery rate R must lie between 0% and 95%.",
        "val_r_range": "Risk-free rate r must lie between -2% and 15%.",
        "val_trade_t": "Contract maturity T must be between 0.25 and 10.0 years.",
        "val_coupon_nonneg": "Running coupon c must be non-negative.",
        "val_notional_pos": "Notional principal must be strictly positive.",
        "val_neg_hazard": (
            "Bootstrapping failed at the {tenor:.0f}Y tenor: the spread curve drops too steeply "
            "between {prev_t:.0f}Y and {tenor:.0f}Y, implying a negative forward hazard rate "
            "(arbitrageable input curve). Raise the {tenor:.0f}Y spread or lower earlier spreads."
        ),
        "val_bracket_fail": (
            "Could not bracket a finite hazard rate at the {tenor:.0f}Y tenor. "
            "Check that par spreads are realistic relative to loss given default (1 - R)."
        ),
        "warn_inverted": (
            "Input par CDS curve is inverted (1Y = {s1:.0f} bps > 10Y = {s10:.0f} bps): "
            "front-end hazard rates exceed long-term hazard rates, typical of near-term credit distress."
        ),
        # KPI strip
        "kpi_5y_surv": "5Y Survival Prob Q(5Y)",
        "kpi_5y_def": "5Y Cum. Default: {pd:.2f}%",
        "kpi_par_t": "{t_yr:.2f}Y Implied Par Spread",
        "kpi_par_diff": "Running c - Par = {diff:+.1f} bps",
        "kpi_upfront": "Upfront Payment ({side})",
        "kpi_upfront_pct": "{pct:+.3f}% of Notional",
        "kpi_cs01": "Parallel CS01 (+1 bp)",
        "kpi_cs01_sub": "RPV01 = {rpv01:.4f} yrs",
        # Tabs
        "tab_boot": "1. Hazard Bootstrap & Survival",
        "tab_price": "2. Off-Market Pricing & CS01",
        "tab_sim": "3. Default-Time Simulation",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Bootstrap & Survival
        "t1_hdr": "Piecewise-Constant Hazard-Rate Bootstrapping & Survival Curve",
        "t1_plain_hdr": "Plain-Language Intuition: Turning CDS Spreads into Default Probabilities",
        "t1_plain_body": (
            "A Credit Default Swap (CDS) is like fire insurance on corporate debt: the protection buyer "
            "pays a quarterly running spread (plus accrued premium if default occurs mid-quarter) in "
            "exchange for receiving (1 - R) of notional if the issuer defaults. Starting from the shortest "
            "maturity (1Y) and stepping out to 10Y, bootstrapping solves for the exact constant hazard "
            "rate lambda_k in each time bucket that makes the Protection Leg PV equal the Premium Leg PV."
        ),
        "t1_tbl_hdr": "Bootstrapped Hazard-Rate Curve & Par Spread Repricing Table",
        "col_tenor": "Tenor",
        "col_bucket": "Bucket",
        "col_par_in": "Input Par (bps)",
        "col_hazard": "Hazard lambda_k (%)",
        "col_surv": "Survival Q(T)",
        "col_cum_pd": "Cum. Default 1 - Q(T)",
        "col_rpv01": "Risky PV01",
        "col_reprice": "Repriced Par (bps)",
        "col_err_bps": "Reprice Err (bps)",
        "plt_haz_title": "Bootstrapped Piecewise-Constant Hazard Rate & Par Spread Curve",
        "plt_haz_x": "Maturity / Time t (Years)",
        "plt_haz_y1": "Forward Hazard Rate lambda(t) (%)",
        "plt_haz_y2": "Par CDS Spread (bps)",
        "plt_haz_step": "Piecewise-Constant lambda(t)",
        "plt_haz_par": "Input Par Spreads",
        "plt_haz_approx": "Flat Approx s / (1 - R)",
        "plt_surv_title": "Bootstrapped Survival Probability Q(t) & Cumulative Default 1 - Q(t)",
        "plt_surv_y": "Probability (%)",
        "plt_surv_q": "Survival Probability Q(t)",
        "plt_surv_pd": "Cumulative Default Prob 1 - Q(t)",
        # Tab 2: Off-Market Pricing & CS01
        "t2_hdr": "Off-Market CDS Valuation, Upfront Payment & CS01 Sensitivity",
        "t2_plain_hdr": "Plain-Language Intuition: Why Standardized Coupons Create Upfront Cash Payments",
        "t2_plain_body": (
            "Modern CDS contracts trade with standardized running coupons (such as 100 bps or 500 bps) "
            "rather than custom par spreads. If the fair par spread is higher than the running coupon "
            "(c < s_par), the protection buyer pays an upfront fee to make up the gap. If the running "
            "coupon exceeds the par spread (c > s_par), the buyer receives an upfront rebate from the "
            "seller. CS01 measures how many dollars the contract value changes when credit spreads widen "
            "by 1 basis point."
        ),
        "t2_tbl_hdr": "Off-Market CDS Valuation Summary ({t_yr:.2f}Y, c = {c:.0f} bps, Notional = ${n:.1f}M)",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_notes": "Interpretation",
        "row_par_t": "Implied Par Spread at T",
        "note_par_t": "Fair zero-upfront running spread implied by the bootstrapped curve",
        "row_coupon": "Contractual Running Coupon (c)",
        "note_coupon": "Quarterly running fee paid by protection buyer until default or T",
        "row_prot_pv": "Protection Leg PV",
        "note_prot_pv": "Expected discounted default payout (1 - R) * N",
        "row_prem_pv": "Premium Leg PV (Scheduled + Accrued)",
        "note_prem_pv": "c * RPV01 * N (includes exact mid-quarter accrued premium on default)",
        "row_rpv01_t": "Risky PV01 (RPV01)",
        "note_rpv01_t": "Present value of 1 unit of running spread per $1 notional (years)",
        "row_upf_buy": "Protection Buyer Upfront (Prot - Prem)",
        "note_upf_buy": "Positive = buyer pays seller upfront; negative = seller pays buyer",
        "row_upf_pos": "Position Upfront / MtM ({side})",
        "note_upf_pos": "Signed upfront value from the chosen position direction",
        "row_cs01_par": "Parallel CS01 (+1 bp All Tenors)",
        "note_cs01_par": "Position MtM change when the entire par curve shifts up by +1 bp",
        "row_cs01_sum": "Sum of Bucketed CS01s",
        "note_cs01_sum": "Sum of individual tenor bumps (reconciles closely with Parallel CS01)",
        "row_ir01": "Interest Rate IR01 (+1 bp r)",
        "note_ir01": "Position MtM change when risk-free rate r rises by +1 bp",
        "plt_upf_title": "Protection Buyer Upfront (% Notional) vs Running Coupon c",
        "plt_upf_x": "Contract Running Coupon c (bps)",
        "plt_upf_y": "Protection Buyer Upfront (% of Notional)",
        "plt_upf_line": "Buyer Upfront = (s_par - c) * RPV01",
        "plt_upf_par": "Par Spread ({p:.1f} bps -> 0 Upfront)",
        "plt_upf_cur": "Current c ({c:.0f} bps)",
        "plt_cs01_title": "Bucketed (Key-Rate) CS01 Profile Across Input Tenors",
        "plt_cs01_x": "Bumped Par Curve Tenor",
        "plt_cs01_y": "Position MtM Change per +1 bp ($)",
        "plt_cs01_bar": "Bucketed CS01 ($)",
        "plt_shift_title": "Off-Market Position MtM Under Parallel Credit Spread Shifts",
        "plt_shift_x": "Parallel Curve Shift (bps)",
        "plt_shift_y": "Position MtM ($ thousands)",
        "plt_shift_exact": "Exact Re-Bootstrapped MtM",
        "plt_shift_lin": "Linear CS01 Tangent",
        # Tab 3: Default-Time Simulation
        "t3_hdr": "Seed-Fixed Default-Time Monte Carlo Cross-Check",
        "t3_plain_hdr": "Plain-Language Intuition: Simulating Random Default Times from the Survival Curve",
        "t3_plain_body": (
            "Because the survival probability Q(t) equals exp(-Lambda(t)), drawing a uniform random "
            "number U in (0, 1) and solving Lambda(tau) = -ln(U) produces exact random default times "
            "consistent with our bootstrapped hazard curve. Averaging discounted protection payouts "
            "and quarterly premium cash flows across thousands of simulated paths provides an "
            "independent Monte Carlo sanity check on our closed-form CDS pricer."
        ),
        "t3_tbl_hdr": "Analytic vs Seed-Fixed Monte Carlo CDS Pricing ({paths} Paths, Seed = {seed})",
        "col_ana": "Analytic Formula",
        "col_mc": "Monte Carlo Mean",
        "col_mc_se": "MC Std Error",
        "col_z": "|Diff| / SE",
        "row_mc_prot": "Protection Leg PV ($)",
        "row_mc_prem": "Premium Leg PV ($)",
        "row_mc_upf": "Buyer Upfront ($)",
        "row_mc_pd": "Default Prob by T (%)",
        "plt_mc_q_title": "Analytic vs Empirical Survival Curve (Seed = {seed})",
        "plt_mc_q_ana": "Analytic Q(t)",
        "plt_mc_q_emp": "Empirical MC Q_hat(t)",
        "plt_mc_h_title": "Distribution of Simulated Default Times (Conditional on tau <= 10Y)",
        "plt_mc_h_x": "Simulated Default Time tau (Years)",
        "plt_mc_h_y": "Probability Density",
        "plt_mc_h_bars": "Simulated Defaults",
        "plt_mc_h_pdf": "Analytic Density f(t) = lambda(t)*Q(t)",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently verifies all four Lab Z requirements: machine-precision par "
            "spread repricing, strict survival monotonicity, flat continuous-limit convergence to "
            "lambda * (1 - R), and exact upfront sign reversal around par."
        ),
        "ver_pass_banner": "All verification checks passed ({passed}/{total}).",
        "ver_warn_banner": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Error / Margin",
        "col_crit": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1_name": "1. Bootstrapped Curve Reprices Every Input Par Spread Within 1e-8",
        "chk1_crit": "Max |s_rep - s_in| <= 1e-8",
        "chk2_name": "2. Survival Probabilities Decrease Strictly Monotonically on [0, 10Y]",
        "chk2_ref": "Q(0)=1 & Q(t_{i+1}) < Q(t_i)",
        "chk2_comp": "Q(0)={q0:.4f} -> Q(10Y)={q10:.4f}",
        "chk2_err": "Max step dQ = {max_dq:+.2e}",
        "chk2_crit": "Every step dQ < 0 & Q in (0, 1]",
        "chk3_name": "3. Flat Continuous Limit: Par Spread -> lambda * (1 - R) as Freq -> inf",
        "chk3_crit": "Monotone decay & |Err(m=2000)| <= {tol:.1e}",
        "chk4_name": "4. Protection Buyer Upfront Sign Flips Around Par (c < par, c == par, c > par)",
        "chk4_ref": "(+) at c<par | 0 at par | (-) at c>par",
        "chk4_comp": "{u_lo:+.2f}% | {u_eq:+.1e}% | {u_hi:+.2f}%",
        "chk4_err": "|Upfront(par)| = {err0:.2e}",
        "chk4_crit": "u_lo > 0, |u_par| <= 1e-12, u_hi < 0",
        "plt_ver_lim_title": "Verification: Flat-Hazard Par Spread -> lambda * (1 - R) as Freq m -> inf",
        "plt_ver_lim_x": "Payment Frequency m (payments/year, log scale)",
        "plt_ver_lim_y": "|s_par(m) - lambda*(1 - R)| (bps, log scale)",
        "plt_ver_lim_lbl": "|s_par(m) - lambda*(1 - R)|",
        "plt_ver_upf_title": "Verification: Upfront Sign Flips Cleanly Around Par Spread",
        "t4_lim_hdr": "Verification Detail: Flat Continuous-Limit Convergence Table (lambda = {lam:.2f}%, R = {rec:.0f}%)",
        "col_freq": "Payments / Year (m)",
        "col_spar_m": "Par Spread s_par(m) (bps)",
        "col_lim_ref": "Limit lambda*(1-R) (bps)",
        "col_lim_err": "Abs Error (bps)",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core CDS Hazard-Rate Equations",
        "g1_hdr": "1. Hazard Rate & Survival Probability",
        "g1_body": (
            "The hazard rate lambda(t) is the instantaneous default intensity conditional on having "
            "survived up to time t. Under a piecewise-constant hazard curve, survival probability "
            "decays exponentially inside each tenor bucket."
        ),
        "g2_hdr": "2. Protection Leg vs Premium Leg (with Accrued Premium)",
        "g2_body": (
            "The Protection Leg pays (1 - R) at random default time tau <= T. The Premium Leg collects "
            "quarterly coupons c * Delta_i if the issuer survives to payment date t_i, plus exact "
            "accrued premium c * (tau - t_{i-1}) if default occurs mid-quarter."
        ),
        "g3_hdr": "3. Bootstrapping & the Continuous Credit Triangle",
        "g3_body": (
            "Bootstrapping solves sequentially for lambda_1, ..., lambda_K so Protection PV equals "
            "Premium PV at every market tenor. When the hazard rate is flat and premiums are paid "
            "continuously (m -> infinity), the credit triangle s_par = lambda * (1 - R) becomes exact."
        ),
        "g4_hdr": "4. Off-Market Upfront & CS01",
        "g4_body": (
            "With a fixed contractual coupon c, the protection buyer's upfront payment equals "
            "N * (s_par - c) * RPV01. Shifting the par spread curve by +1 bp and re-bootstrapping "
            "measures exact parallel and bucketed credit-spread sensitivity (CS01)."
        ),
    },
    "zh": {
        "app_title": "#30 · CDS 违约强度与曲线拔靴",
        "app_subtitle": (
            "从平价 CDS 利差曲线自助法反推分段常数违约强度（含季度付息与违约应计保费）、"
            "非平价 CDS 定价与前期费用 (Upfront)、生存概率曲线、平行与关键期限 CS01 敏感性及数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_curve_hdr": "市场平价 CDS 利差曲线 (bps)",
        "sb_mkt_hdr": "回收率与无风险利率",
        "sb_trade_hdr": "非平价 CDS 合约设置",
        "sb_sim_hdr": "违约时间蒙特卡洛验证",
        "inp_s1": "1年期平价利差 (bps)",
        "inp_s3": "3年期平价利差 (bps)",
        "inp_s5": "5年期平价利差 (bps)",
        "inp_s7": "7年期平价利差 (bps)",
        "inp_s10": "10年期平价利差 (bps)",
        "inp_rec": "回收率 R (%)",
        "inp_r": "无风险利率 r (%)",
        "inp_trade_t": "合约到期期限 T（年）",
        "inp_coupon": "合约固定票息 c (bps)",
        "inp_notional": "名义本金（百万美元）",
        "inp_side": "交易方向",
        "side_buy": "买入信用保护 (Buy Protection)",
        "side_sell": "卖出信用保护 (Sell Protection)",
        "inp_n_paths": "模拟违约路径数",
        "inp_seed": "固定随机种子（默认 42）",
        "help_rec": "违约时的回收比例；违约损失率 LGD = 1 - R。",
        "help_coupon": "标准化企业 CDS 票息通常为 100 bps（投资级）或 500 bps（高收益）。",
        "help_seed": "固定种子（默认 42）确保逆变换抽样违约时间完全可复现。",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_spread_pos": "所有平价 CDS 利差必须严格大于 0（1 至 5000 bps 之间）。",
        "val_rec_range": "回收率 R 必须位于 0% 至 95% 之间。",
        "val_r_range": "无风险利率 r 必须位于 -2% 至 15% 之间。",
        "val_trade_t": "合约期限 T 必须位于 0.25 至 10.0 年之间。",
        "val_coupon_nonneg": "固定运行票息 c 不能为负数。",
        "val_notional_pos": "名义本金必须严格大于 0。",
        "val_neg_hazard": (
            "{tenor:.0f}年期自助法求解失败：{prev_t:.0f}年至{tenor:.0f}年利差曲线下行过陡，"
            "隐含远期违约强度为负（存在无套利冲突）。请提高{tenor:.0f}年利差或调低前端利差。"
        ),
        "val_bracket_fail": (
            "无法在{tenor:.0f}年期找到有限违约强度区间，请检查平价利差相对违约损失率 (1 - R) 是否合理。"
        ),
        "warn_inverted": (
            "当前平价 CDS 曲线呈倒挂形态（1Y = {s1:.0f} bps > 10Y = {s10:.0f} bps）："
            "前端违约强度高于远端，反映近期信用压力较大。"
        ),
        # KPI strip
        "kpi_5y_surv": "5年期生存概率 Q(5Y)",
        "kpi_5y_def": "5年累计违约率：{pd:.2f}%",
        "kpi_par_t": "{t_yr:.2f}年期隐含平价利差",
        "kpi_par_diff": "固定票息 c - 平价 = {diff:+.1f} bps",
        "kpi_upfront": "前期费用 Upfront（{side}）",
        "kpi_upfront_pct": "占名义本金 {pct:+.3f}%",
        "kpi_cs01": "平行 CS01（+1 bp）",
        "kpi_cs01_sub": "风险久期 RPV01 = {rpv01:.4f} 年",
        # Tabs
        "tab_boot": "1. 违约强度自助法与生存曲线",
        "tab_price": "2. 非平价定价、Upfront 与 CS01",
        "tab_sim": "3. 违约时间蒙特卡洛核验",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Bootstrap & Survival
        "t1_hdr": "分段常数违约强度自助法反推与生存概率曲线",
        "t1_plain_hdr": "通俗理解：如何把市场 CDS 利差翻译成违约概率？",
        "t1_plain_body": (
            "信用违约互换 (CDS) 好比企业债的「火灾保险」：保护买方按季度支付保费（若在季度中途违约，"
            "还需补交应计保费），换取发行人违约时获得 (1 - R) 倍名义本金的赔付。自助法从最短期限 "
            "(1Y) 依次递推至 10Y，在每个时间段内精确求解常数违约强度 lambda_k，使得保护腿现值严格等于保费腿现值。"
        ),
        "t1_tbl_hdr": "自助法反推违约强度与平价利差回代检验表",
        "col_tenor": "期限",
        "col_bucket": "分段区间",
        "col_par_in": "输入平价 (bps)",
        "col_hazard": "违约强度 lambda_k (%)",
        "col_surv": "生存概率 Q(T)",
        "col_cum_pd": "累计违约 1 - Q(T)",
        "col_rpv01": "风险久期 RPV01",
        "col_reprice": "回代平价 (bps)",
        "col_err_bps": "回代误差 (bps)",
        "plt_haz_title": "自助法分段常数违约强度与市场平价利差曲线",
        "plt_haz_x": "期限 / 时间 t（年）",
        "plt_haz_y1": "远期违约强度 lambda(t) (%)",
        "plt_haz_y2": "平价 CDS 利差 (bps)",
        "plt_haz_step": "分段常数违约强度 lambda(t)",
        "plt_haz_par": "输入平价利差",
        "plt_haz_approx": "信用三角近似 s / (1 - R)",
        "plt_surv_title": "生存概率曲线 Q(t) 与累计违约概率 1 - Q(t)",
        "plt_surv_y": "概率 (%)",
        "plt_surv_q": "生存概率 Q(t)",
        "plt_surv_pd": "累计违约概率 1 - Q(t)",
        # Tab 2: Off-Market Pricing & CS01
        "t2_hdr": "非平价 CDS 估值、前期费用 (Upfront) 与 CS01 敏感性",
        "t2_plain_hdr": "通俗理解：为什么标准化固定票息会产生前期现金交割？",
        "t2_plain_body": (
            "现代 CDS 市场采用统一标准票息（例如 100 bps 或 500 bps），而非逐笔定制平价利差。"
            "当公允平价利差高于固定票息 (c < s_par) 时，保护买方需期初支付正的 Upfront 补齐差额；"
            "当固定票息高于平价利差 (c > s_par) 时，保护买方反而从卖方收到前期返还（买方 Upfront 为负）。"
            "CS01 衡量整个信用利差曲线上移 1 个基点时合约净值的美元变动。"
        ),
        "t2_tbl_hdr": "非平价 CDS 估值明细（{t_yr:.2f}年，票息 c = {c:.0f} bps，名义本金 = ${n:.1f}M）",
        "col_metric": "指标",
        "col_value": "数值",
        "col_notes": "含义说明",
        "row_par_t": "T 期限隐含平价利差",
        "note_par_t": "由已校准违约强度曲线推出的零前期费公允利差",
        "row_coupon": "合约固定运行票息 (c)",
        "note_coupon": "保护买方在违约或到期前每季度支付的约定费率",
        "row_prot_pv": "保护腿现值 (Protection Leg)",
        "note_prot_pv": "风险中性期望折现违约赔付 (1 - R) * N",
        "row_prem_pv": "保费腿现值（定期 + 应计）",
        "note_prem_pv": "c * RPV01 * N（包含违约时精确季度内应计保费）",
        "row_rpv01_t": "风险年金 / 久期 (RPV01)",
        "note_rpv01_t": "每 1 美元本金对应 1 单位运行利差的现值（年）",
        "row_upf_buy": "保护买方前期费用 (保护腿 - 保费腿)",
        "note_upf_buy": "正值 = 买方期初支付卖方；负值 = 卖方期初返还买方",
        "row_upf_pos": "当前持仓前期费用 / 市值（{side}）",
        "note_upf_pos": "按所选买入或卖出方向计价的有符号前期费用",
        "row_cs01_par": "平行 CS01（全曲线 +1 bp）",
        "note_cs01_par": "所有期限平价利差同步上移 1 bp 时的持仓市值变化",
        "row_cs01_sum": "分期限关键点 CS01 之和",
        "note_cs01_sum": "逐一扰动各输入期限利差所得 CS01 的加总（与平行 CS01 高度一致）",
        "row_ir01": "利率敏感性 IR01（r +1 bp）",
        "note_ir01": "无风险利率上移 1 bp 时的持仓市值变化",
        "plt_upf_title": "保护买方前期费用（% 本金）随合约票息 c 的变化",
        "plt_upf_x": "合约固定运行票息 c (bps)",
        "plt_upf_y": "保护买方前期费用（占名义本金 %）",
        "plt_upf_line": "买方 Upfront = (s_par - c) * RPV01",
        "plt_upf_par": "平价利差 ({p:.1f} bps -> 零前期费)",
        "plt_upf_cur": "当前票息 c ({c:.0f} bps)",
        "plt_cs01_title": "分期限（关键点）CS01 敏感性分布",
        "plt_cs01_x": "扰动平价曲线期限",
        "plt_cs01_y": "单期限 +1 bp 对应持仓市值变化 ($)",
        "plt_cs01_bar": "分期限 CS01 ($)",
        "plt_shift_title": "平行利差冲击下的非平价持仓市值（精确重校准 vs 线性 CS01）",
        "plt_shift_x": "平价曲线平行移动幅度 (bps)",
        "plt_shift_y": "持仓市值（千美元）",
        "plt_shift_exact": "精确重自助法估值",
        "plt_shift_lin": "线性 CS01 切线近似",
        # Tab 3: Default-Time Simulation
        "t3_hdr": "固定种子违约时间蒙特卡洛交叉核验",
        "t3_plain_hdr": "通俗理解：如何从生存概率曲线抽样随机违约时间？",
        "t3_plain_body": (
            "由于生存概率满足 Q(t) = exp(-Lambda(t))，只需抽取 (0, 1) 均匀随机数 U 并反解 "
            "Lambda(tau) = -ln(U)，即可得到与自助法违约强度曲线严格一致的随机违约时刻 tau。"
            "对数千条路径上的折现赔付与季度保费取均值，即可独立交叉检验解析定价引擎的正确性。"
        ),
        "t3_tbl_hdr": "解析公式 vs 固定种子蒙特卡洛核验（{paths} 条路径，种子 = {seed}）",
        "col_ana": "解析精确值",
        "col_mc": "蒙特卡洛均值",
        "col_mc_se": "MC 标准误",
        "col_z": "|差值| / SE",
        "row_mc_prot": "保护腿现值 ($)",
        "row_mc_prem": "保费腿现值 ($)",
        "row_mc_upf": "买方前期费用 ($)",
        "row_mc_pd": "期限 T 内累计违约率 (%)",
        "plt_mc_q_title": "解析生存曲线 vs 蒙特卡洛经验生存曲线（种子 = {seed}）",
        "plt_mc_q_ana": "解析生存曲线 Q(t)",
        "plt_mc_q_emp": "蒙特卡洛经验 Q_hat(t)",
        "plt_mc_h_title": "模拟违约时间分布（条件于 tau <= 10年）",
        "plt_mc_h_x": "模拟违约时刻 tau（年）",
        "plt_mc_h_y": "概率密度",
        "plt_mc_h_bars": "模拟违约样本",
        "plt_mc_h_pdf": "解析违约密度 f(t) = lambda(t)*Q(t)",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab Z 的四项核心要求，展示基准参考值、计算值、误差指标与通过状态。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "误差 / 裕度",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1_name": "1. 自助法曲线在 1e-8 容差内精确回代所有输入平价利差",
        "chk1_crit": "最大 |s_rep - s_in| <= 1e-8",
        "chk2_name": "2. 生存概率在 [0, 10Y] 上严格单调递减",
        "chk2_ref": "Q(0)=1 且 Q(t_{i+1}) < Q(t_i)",
        "chk2_comp": "Q(0)={q0:.4f} -> Q(10Y)={q10:.4f}",
        "chk2_err": "最大步进 dQ = {max_dq:+.2e}",
        "chk2_crit": "每步 dQ < 0 且 Q 位于 (0, 1]",
        "chk3_name": "3. 平坦连续极限：付息频率趋无穷时平价利差收敛至 lambda * (1 - R)",
        "chk3_crit": "单调收敛且 |Err(m=2000)| <= {tol:.1e}",
        "chk4_name": "4. 保护买方前期费用符号在平价利差两侧正确翻转",
        "chk4_ref": "c<par 为正 | c=par 为 0 | c>par 为负",
        "chk4_comp": "{u_lo:+.2f}% | {u_eq:+.1e}% | {u_hi:+.2f}%",
        "chk4_err": "|Upfront(par)| = {err0:.2e}",
        "chk4_crit": "u_lo > 0, |u_par| <= 1e-12, u_hi < 0",
        "plt_ver_lim_title": "验证：平坦违约强度下平价利差随付息频率收敛至 lambda * (1 - R)",
        "plt_ver_lim_x": "每年付息次数 m（对数坐标）",
        "plt_ver_lim_y": "|s_par(m) - lambda*(1 - R)|（bps，对数坐标）",
        "plt_ver_lim_lbl": "|s_par(m) - lambda*(1 - R)|",
        "plt_ver_upf_title": "验证：保护买方 Upfront 符号在平价处精确过零翻转",
        "t4_lim_hdr": "验证明细：平坦连续极限收敛表（lambda = {lam:.2f}%, R = {rec:.0f}%）",
        "col_freq": "每年付息次数 (m)",
        "col_spar_m": "平价利差 s_par(m) (bps)",
        "col_lim_ref": "极限 lambda*(1-R) (bps)",
        "col_lim_err": "绝对误差 (bps)",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与 CDS 违约强度核心公式",
        "g1_hdr": "1. 违约强度与生存概率",
        "g1_body": (
            "违约强度 lambda(t) 表示在存活至时刻 t 的条件下瞬时违约的条件速率。"
            "在分段常数假设下，生存概率在每个期限段内按指数规律衰减。"
        ),
        "g2_hdr": "2. 保护腿与保费腿（含季度付息与违约应计保费）",
        "g2_body": (
            "保护腿在随机违约时刻 tau <= T 赔付 (1 - R)。保费腿在每个未违约季度付息日 t_i 收取 "
            "c * Delta_i，若在季度中途违约，则买方需补交精确应计保费 c * (tau - t_{i-1})。"
        ),
        "g3_hdr": "3. 自助法校准与连续信用三角公式",
        "g3_body": (
            "自助法按期限顺序依次求解 lambda_1, ..., lambda_K 使各市场节点保护腿与保费腿现值相等。"
            "当违约强度平坦且付息趋于连续 (m -> 无穷) 时，平价利差严格等于 lambda * (1 - R)。"
        ),
        "g4_hdr": "4. 非平价前期费用 (Upfront) 与 CS01",
        "g4_body": (
            "给定标准固定票息 c，保护买方前期费用等于 N * (s_par - c) * RPV01。"
            "将平价利差曲线上移 1 bp 并重新自助法求解违约强度，即可得到精确的平行与关键期限 CS01。"
        ),
    },
}


# =============================================================================
# 2. Matplotlib Font Utility (Avoids Missing CJK Glyph Boxes on Minimal OS)
# =============================================================================

@st.cache_resource
def detect_cjk_font() -> str:
    """Return an installed CJK-capable font name if available, else empty string."""
    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return ""


def configure_matplotlib_fonts(lang: str) -> bool:
    """Configure Matplotlib fonts and return True if Chinese plot text renders cleanly."""
    plt.rcParams["axes.unicode_minus"] = False
    if lang == "zh":
        cjk_font = detect_cjk_font()
        if cjk_font:
            plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


# =============================================================================
# 3. Core CDS Pricing & Piecewise-Constant Hazard Bootstrap Engine (Pure NumPy)
# =============================================================================

def _int_exp(theta: float, delta: float) -> float:
    """Exact integral int_0^delta exp(-theta * s) ds with Taylor guard near theta*delta = 0."""
    x = theta * delta
    if abs(x) < 1e-6:
        return delta * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)
    return (1.0 - math.exp(-x)) / theta


def _int_s_exp(theta: float, delta: float) -> float:
    """Exact integral int_0^delta s * exp(-theta * s) ds with Taylor guard near theta*delta = 0."""
    x = theta * delta
    if abs(x) < 1e-4:
        return (delta * delta) * (0.5 - x / 3.0 + (x * x) / 8.0 - (x * x * x) / 30.0)
    return (1.0 - (1.0 + x) * math.exp(-x)) / (theta * theta)


def cumulative_hazard(t: float, tenors: tuple[float, ...], lambdas: tuple[float, ...]) -> float:
    """Evaluate cumulative hazard Lambda(t) = int_0^t lambda(u) du for piecewise-constant curve."""
    if t <= 0.0:
        return 0.0
    cum = 0.0
    prev = 0.0
    for tk, lam in zip(tenors, lambdas, strict=True):
        if t <= tk:
            cum += lam * (t - prev)
            return cum
        cum += lam * (tk - prev)
        prev = tk
    # Flat extrapolation beyond last tenor if queried
    cum += lambdas[-1] * (t - prev)
    return cum


def survival_prob_scalar(t: float, tenors: tuple[float, ...], lambdas: tuple[float, ...]) -> float:
    """Survival probability Q(t) = exp(-Lambda(t))."""
    return math.exp(-cumulative_hazard(t, tenors, lambdas))


def survival_prob_array(t_arr: np.ndarray, tenors: tuple[float, ...], lambdas: tuple[float, ...]) -> np.ndarray:
    """Vectorized survival probability evaluation over a 1D array of times."""
    return np.array([survival_prob_scalar(float(tv), tenors, lambdas) for tv in t_arr], dtype=float)


def hazard_rate_at(t: float, tenors: tuple[float, ...], lambdas: tuple[float, ...]) -> float:
    """Instantaneous hazard rate lambda(t) on a piecewise-constant curve."""
    for tk, lam in zip(tenors, lambdas, strict=True):
        if t <= tk + 1e-12:
            return lam
    return lambdas[-1]


def build_payment_schedule(maturity: float, freq: int = 4) -> list[float]:
    """Build strictly positive payment dates ending at maturity T (default quarterly)."""
    dt = 1.0 / float(freq)
    n_full = int(math.floor(maturity * freq + 1e-9))
    dates = [i * dt for i in range(1, n_full + 1)]
    if not dates or abs(dates[-1] - maturity) > 1e-9:
        dates.append(maturity)
    else:
        dates[-1] = maturity
    return dates


def cds_legs_unit(
    maturity: float,
    tenors: tuple[float, ...],
    lambdas: tuple[float, ...],
    r: float,
    recovery: float,
    freq: int = 4,
) -> dict[str, float]:
    """Compute exact unit Protection Leg PV, unit RPV01 (scheduled + accrued), and par spread."""
    pay_dates = build_payment_schedule(maturity, freq)
    lgd = 1.0 - recovery

    prot_pv = 0.0
    sched_rpv01 = 0.0
    accr_rpv01 = 0.0

    t_prev = 0.0
    for t_pay in pay_dates:
        # Scheduled coupon paid at t_pay if issuer survives to t_pay
        q_pay = survival_prob_scalar(t_pay, tenors, lambdas)
        d_pay = math.exp(-r * t_pay)
        sched_rpv01 += (t_pay - t_prev) * d_pay * q_pay

        # Split [t_prev, t_pay] at any interior hazard-curve knots for exact closed-form integrals
        knots = [t_prev]
        for tk in tenors:
            if t_prev + 1e-12 < tk < t_pay - 1e-12:
                knots.append(tk)
        knots.append(t_pay)

        for idx in range(len(knots) - 1):
            a = knots[idx]
            b = knots[idx + 1]
            delta = b - a
            if delta <= 1e-15:
                continue
            mid = 0.5 * (a + b)
            lam = hazard_rate_at(mid, tenors, lambdas)
            if lam <= 0.0:
                continue
            q_a = survival_prob_scalar(a, tenors, lambdas)
            d_a = math.exp(-r * a)
            theta = r + lam
            i0 = _int_exp(theta, delta)
            i1 = _int_s_exp(theta, delta)

            prot_pv += lgd * d_a * q_a * lam * i0
            accr_rpv01 += d_a * q_a * lam * ((a - t_prev) * i0 + i1)

        t_prev = t_pay

    rpv01 = sched_rpv01 + accr_rpv01
    par_spread = prot_pv / max(rpv01, 1e-18)

    return {
        "prot_pv": prot_pv,
        "sched_rpv01": sched_rpv01,
        "accr_rpv01": accr_rpv01,
        "rpv01": rpv01,
        "par_spread": par_spread,
    }


def bootstrap_hazard_curve(
    tenors: tuple[float, ...],
    par_spreads: tuple[float, ...],
    r: float,
    recovery: float,
    freq: int = 4,
) -> dict[str, Any]:
    """Sequentially bootstrap piecewise-constant hazard rates from market par CDS spreads."""
    solved_tenors: list[float] = []
    solved_lambdas: list[float] = []
    repricing_rows: list[dict[str, float]] = []

    prev_t = 0.0
    for _idx, (tk, s_mkt) in enumerate(zip(tenors, par_spreads, strict=True)):
        cur_tenors = tuple(solved_tenors + [tk])

        def objective(lam_try: float, tk=tk, cur_tenors=cur_tenors, s_mkt=s_mkt) -> float:
            cur_lams = tuple(solved_lambdas + [lam_try])
            legs = cds_legs_unit(tk, cur_tenors, cur_lams, r, recovery, freq)
            return legs["prot_pv"] - s_mkt * legs["rpv01"]

        f0 = objective(0.0)
        if f0 > 1e-14:
            return {
                "ok": False,
                "error_code": "neg_hazard",
                "fail_tenor": tk,
                "prev_tenor": prev_t,
            }
        if abs(f0) <= 1e-14:
            lam_star = 0.0
        else:
            lo = 0.0
            hi = max(0.05, 2.0 * s_mkt / max(1.0 - recovery, 0.05))
            f_hi = objective(hi)
            while f_hi < 0.0 and hi < 50.0:
                hi *= 2.0
                f_hi = objective(hi)
            if f_hi < 0.0:
                return {
                    "ok": False,
                    "error_code": "bracket_fail",
                    "fail_tenor": tk,
                    "prev_tenor": prev_t,
                }

            # 80 bisection iterations shrink bracket to < 1e-22 -> machine precision repricing
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                f_mid = objective(mid)
                if f_mid < 0.0:
                    lo = mid
                else:
                    hi = mid
                if (hi - lo) <= 1e-15:
                    break
            lam_star = 0.5 * (lo + hi)

        solved_tenors.append(tk)
        solved_lambdas.append(lam_star)

        legs_k = cds_legs_unit(tk, tuple(solved_tenors), tuple(solved_lambdas), r, recovery, freq)
        q_k = survival_prob_scalar(tk, tuple(solved_tenors), tuple(solved_lambdas))
        repricing_rows.append(
            {
                "tenor": tk,
                "prev_t": prev_t,
                "par_in": s_mkt,
                "lambda_k": lam_star,
                "surv_q": q_k,
                "cum_pd": 1.0 - q_k,
                "rpv01": legs_k["rpv01"],
                "par_rep": legs_k["par_spread"],
                "abs_err": abs(legs_k["par_spread"] - s_mkt),
            }
        )
        prev_t = tk

    return {
        "ok": True,
        "tenors": tuple(solved_tenors),
        "lambdas": tuple(solved_lambdas),
        "rows": repricing_rows,
        "max_reprice_err": max(row["abs_err"] for row in repricing_rows),
    }


def price_off_market_cds(
    maturity: float,
    coupon: float,
    notional: float,
    is_buyer: bool,
    tenors: tuple[float, ...],
    lambdas: tuple[float, ...],
    r: float,
    recovery: float,
    freq: int = 4,
) -> dict[str, float]:
    """Price an off-market CDS and return legs, par spread, buyer upfront, and signed MtM."""
    legs = cds_legs_unit(maturity, tenors, lambdas, r, recovery, freq)
    prot_dlr = notional * legs["prot_pv"]
    prem_dlr = notional * coupon * legs["rpv01"]
    buyer_upfront_unit = legs["prot_pv"] - coupon * legs["rpv01"]
    buyer_upfront_dlr = notional * buyer_upfront_unit
    sign = 1.0 if is_buyer else -1.0

    return {
        "par_spread": legs["par_spread"],
        "rpv01": legs["rpv01"],
        "prot_dlr": prot_dlr,
        "prem_dlr": prem_dlr,
        "buyer_upfront_unit": buyer_upfront_unit,
        "buyer_upfront_dlr": buyer_upfront_dlr,
        "position_mtm": sign * buyer_upfront_dlr,
        "position_pct": sign * buyer_upfront_unit * 100.0,
    }


@st.cache_data(show_spinner=False)
def compute_cs01_and_ir01(
    tenors: tuple[float, ...],
    par_spreads: tuple[float, ...],
    r: float,
    recovery: float,
    maturity: float,
    coupon: float,
    notional: float,
    is_buyer: bool,
) -> dict[str, Any]:
    """Compute exact re-bootstrapped Parallel CS01, Bucketed CS01s, and IR01."""
    bump = 0.00005  # +/- 0.5 bp central bump -> exact 1 bp slope
    # Parallel CS01
    s_up = tuple(s + bump for s in par_spreads)
    s_dn = tuple(max(1e-6, s - bump) for s in par_spreads)
    b_up = bootstrap_hazard_curve(tenors, s_up, r, recovery)
    b_dn = bootstrap_hazard_curve(tenors, s_dn, r, recovery)
    if b_up["ok"] and b_dn["ok"]:
        p_up = price_off_market_cds(maturity, coupon, notional, is_buyer, tenors, b_up["lambdas"], r, recovery)
        p_dn = price_off_market_cds(maturity, coupon, notional, is_buyer, tenors, b_dn["lambdas"], r, recovery)
        parallel_cs01 = (p_up["position_mtm"] - p_dn["position_mtm"]) / ((2.0 * bump) * 10000.0)
    else:
        parallel_cs01 = float("nan")

    # Bucketed CS01 for each input tenor
    bucket_cs01: list[float] = []
    for k in range(len(tenors)):
        su_k = list(par_spreads)
        sd_k = list(par_spreads)
        su_k[k] += bump
        sd_k[k] = max(1e-6, sd_k[k] - bump)
        bu_k = bootstrap_hazard_curve(tenors, tuple(su_k), r, recovery)
        bd_k = bootstrap_hazard_curve(tenors, tuple(sd_k), r, recovery)
        if bu_k["ok"] and bd_k["ok"]:
            pu_k = price_off_market_cds(
                maturity, coupon, notional, is_buyer, tenors, bu_k["lambdas"], r, recovery
            )
            pd_k = price_off_market_cds(
                maturity, coupon, notional, is_buyer, tenors, bd_k["lambdas"], r, recovery
            )
            val_k = (pu_k["position_mtm"] - pd_k["position_mtm"]) / ((2.0 * bump) * 10000.0)
        else:
            # One-sided fallback near arbitrage boundary
            b_base = bootstrap_hazard_curve(tenors, par_spreads, r, recovery)
            p_base = price_off_market_cds(
                maturity, coupon, notional, is_buyer, tenors, b_base["lambdas"], r, recovery
            )
            if bu_k["ok"]:
                pu_k = price_off_market_cds(
                    maturity, coupon, notional, is_buyer, tenors, bu_k["lambdas"], r, recovery
                )
                val_k = (pu_k["position_mtm"] - p_base["position_mtm"]) / (bump * 10000.0)
            elif bd_k["ok"]:
                pd_k = price_off_market_cds(
                    maturity, coupon, notional, is_buyer, tenors, bd_k["lambdas"], r, recovery
                )
                val_k = (p_base["position_mtm"] - pd_k["position_mtm"]) / (bump * 10000.0)
            else:
                val_k = 0.0
        bucket_cs01.append(val_k)

    # Interest Rate IR01 (+1 bp shift in r, holding par spreads fixed)
    dr = 0.00005
    br_up = bootstrap_hazard_curve(tenors, par_spreads, r + dr, recovery)
    br_dn = bootstrap_hazard_curve(tenors, par_spreads, r - dr, recovery)
    if br_up["ok"] and br_dn["ok"]:
        pr_up = price_off_market_cds(
            maturity, coupon, notional, is_buyer, tenors, br_up["lambdas"], r + dr, recovery
        )
        pr_dn = price_off_market_cds(
            maturity, coupon, notional, is_buyer, tenors, br_dn["lambdas"], r - dr, recovery
        )
        ir01 = (pr_up["position_mtm"] - pr_dn["position_mtm"]) / ((2.0 * dr) * 10000.0)
    else:
        ir01 = float("nan")

    return {
        "parallel_cs01": parallel_cs01,
        "bucket_cs01": bucket_cs01,
        "sum_bucket_cs01": float(np.sum(bucket_cs01)),
        "ir01": ir01,
    }


# =============================================================================
# 4. Seed-Fixed Default-Time Monte Carlo Cross-Check
# =============================================================================

@st.cache_data(show_spinner=False)
def simulate_default_times_mc(
    tenors: tuple[float, ...],
    lambdas: tuple[float, ...],
    r: float,
    recovery: float,
    maturity: float,
    coupon: float,
    notional: float,
    n_paths: int,
    seed: int,
) -> dict[str, Any]:
    """Exact inverse-CDF default-time simulation from piecewise-constant hazard curve."""
    rng = np.random.default_rng(int(seed))
    u = rng.uniform(1e-15, 1.0, size=n_paths)
    exp_draw = -np.log(u)

    # Piecewise-linear cumulative hazard knots
    knot_t = np.array([0.0] + list(tenors), dtype=float)
    knot_lam = np.zeros(len(knot_t), dtype=float)
    for idx in range(len(tenors)):
        knot_lam[idx + 1] = knot_lam[idx] + lambdas[idx] * (tenors[idx] - knot_t[idx])

    tau = np.empty(n_paths, dtype=float)
    for idx in range(len(tenors)):
        lo_l = knot_lam[idx]
        hi_l = knot_lam[idx + 1]
        mask = (exp_draw >= lo_l) & (exp_draw < hi_l)
        if np.any(mask):
            lam_k = max(lambdas[idx], 1e-15)
            tau[mask] = knot_t[idx] + (exp_draw[mask] - lo_l) / lam_k

    # Beyond last tenor: flat extrapolation using final hazard rate
    mask_tail = exp_draw >= knot_lam[-1]
    if np.any(mask_tail):
        lam_last = max(lambdas[-1], 1e-15)
        tau[mask_tail] = knot_t[-1] + (exp_draw[mask_tail] - knot_lam[-1]) / lam_last

    # Compute per-path discounted Protection and Premium Leg PVs
    pay_dates = build_payment_schedule(maturity, 4)
    lgd = 1.0 - recovery
    prot_paths = np.where(tau <= maturity, lgd * notional * np.exp(-r * tau), 0.0)
    prem_paths = np.zeros(n_paths, dtype=float)

    t_prev = 0.0
    for t_pay in pay_dates:
        dt_i = t_pay - t_prev
        surv_mask = tau > t_pay
        prem_paths += np.where(surv_mask, coupon * dt_i * notional * math.exp(-r * t_pay), 0.0)
        accr_mask = (tau > t_prev) & (tau <= t_pay)
        prem_paths += np.where(accr_mask, coupon * (tau - t_prev) * notional * np.exp(-r * tau), 0.0)
        t_prev = t_pay

    upf_paths = prot_paths - prem_paths
    def_ind = (tau <= maturity).astype(float)

    # Empirical survival curve on [0, 10Y]
    t_grid = np.linspace(0.0, tenors[-1], 81)
    q_emp = np.array([float(np.mean(tau > tv)) for tv in t_grid], dtype=float)
    q_ana = survival_prob_array(t_grid, tenors, lambdas)

    return {
        "tau": tau,
        "prot_mean": float(np.mean(prot_paths)),
        "prot_se": float(np.std(prot_paths, ddof=1) / math.sqrt(n_paths)),
        "prem_mean": float(np.mean(prem_paths)),
        "prem_se": float(np.std(prem_paths, ddof=1) / math.sqrt(n_paths)),
        "upf_mean": float(np.mean(upf_paths)),
        "upf_se": float(np.std(upf_paths, ddof=1) / math.sqrt(n_paths)),
        "pd_mean": float(np.mean(def_ind)),
        "pd_se": float(np.std(def_ind, ddof=1) / math.sqrt(n_paths)),
        "t_grid": t_grid,
        "q_emp": q_emp,
        "q_ana": q_ana,
    }


# =============================================================================
# 5. Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def run_verification_suite(
    tenors: tuple[float, ...],
    lambdas: tuple[float, ...],
    r: float,
    recovery: float,
    maturity: float,
    max_reprice_err: float,
) -> dict[str, Any]:
    """Run all four required Lab Z verification audits independently."""
    # Check 2: Survival monotonicity on fine grid [0, T_max]
    t_fine = np.linspace(0.0, tenors[-1], 201)
    q_fine = survival_prob_array(t_fine, tenors, lambdas)
    dq = np.diff(q_fine)
    surv_mono = (
        (abs(q_fine[0] - 1.0) <= 1e-15)
        and bool(np.all(dq < 0.0))
        and bool(np.all((q_fine > 0.0) & (q_fine <= 1.0 + 1e-15)))
    )

    # Check 3: Flat continuous limit s_par(m) -> lambda * (1 - R) as payment freq m -> inf
    lam_flat = float(np.mean(lambdas))
    ref_flat_spread = lam_flat * (1.0 - recovery)
    freq_ladder = [1, 4, 12, 52, 365, 2000]
    flat_rows: list[dict[str, float]] = []
    for m_freq in freq_ladder:
        legs_m = cds_legs_unit(5.0, (5.0,), (lam_flat,), r, recovery, freq=m_freq)
        s_m = legs_m["par_spread"]
        flat_rows.append(
            {
                "freq": float(m_freq),
                "par_spread": s_m,
                "ref_spread": ref_flat_spread,
                "abs_err": abs(s_m - ref_flat_spread),
            }
        )

    # Check 4: Upfront sign flips cleanly around par spread
    legs_t = cds_legs_unit(maturity, tenors, lambdas, r, recovery, freq=4)
    s_par_t = legs_t["par_spread"]
    dc = max(0.0025, 0.25 * s_par_t)  # +/- 25 bps or 25% of par
    c_lo = max(0.0, s_par_t - dc)
    c_hi = s_par_t + dc
    u_lo = legs_t["prot_pv"] - c_lo * legs_t["rpv01"]
    u_eq = legs_t["prot_pv"] - s_par_t * legs_t["rpv01"]
    u_hi = legs_t["prot_pv"] - c_hi * legs_t["rpv01"]

    return {
        "max_reprice_err": max_reprice_err,
        "q0": float(q_fine[0]),
        "q_end": float(q_fine[-1]),
        "max_dq": float(np.max(dq)),
        "surv_mono": surv_mono,
        "lam_flat": lam_flat,
        "ref_flat_spread": ref_flat_spread,
        "flat_rows": flat_rows,
        "s_par_t": s_par_t,
        "u_lo": u_lo,
        "u_eq": u_eq,
        "u_hi": u_hi,
    }


# =============================================================================
# 6. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    spreads_bps: tuple[float, ...],
    recovery_pct: float,
    r_pct: float,
    trade_t: float,
    coupon_bps: float,
    notional_m: float,
    t: dict[str, str],
) -> list[str]:
    """Return localized input validation errors (empty list if all inputs are valid)."""
    errs: list[str] = []
    if any((s < 1.0 or s > 5000.0) for s in spreads_bps):
        errs.append(t["val_spread_pos"])
    if recovery_pct < 0.0 or recovery_pct > 95.0:
        errs.append(t["val_rec_range"])
    if r_pct < -2.0 or r_pct > 15.0:
        errs.append(t["val_r_range"])
    if trade_t < 0.25 or trade_t > 10.0:
        errs.append(t["val_trade_t"])
    if coupon_bps < 0.0:
        errs.append(t["val_coupon_nonneg"])
    if notional_m <= 0.0:
        errs.append(t["val_notional_pos"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 7. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#30 · CDS Hazard Rate", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab30::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Market Par CDS Curve
    st.sidebar.markdown(f"### {t['sb_curve_hdr']}")
    s1_bps = st.sidebar.slider(t["inp_s1"], min_value=5.0, max_value=1200.0, step=5.0, key="flab::w::lab30::s1_bps")
    s3_bps = st.sidebar.slider(t["inp_s3"], min_value=5.0, max_value=1200.0, step=5.0, key="flab::w::lab30::s3_bps")
    s5_bps = st.sidebar.slider(t["inp_s5"], min_value=5.0, max_value=1200.0, step=5.0, key="flab::w::lab30::s5_bps")
    s7_bps = st.sidebar.slider(t["inp_s7"], min_value=5.0, max_value=1200.0, step=5.0, key="flab::w::lab30::s7_bps")
    s10_bps = st.sidebar.slider(t["inp_s10"], min_value=5.0, max_value=1200.0, step=5.0, key="flab::w::lab30::s10_bps")

    # Sidebar: Recovery & Interest Rate
    st.sidebar.markdown(f"### {t['sb_mkt_hdr']}")
    rec_pct = st.sidebar.slider(
        t["inp_rec"], min_value=0.0, max_value=80.0, step=5.0, help=t["help_rec"], key="flab::w::lab30::rec_pct"
    )
    r_pct = st.sidebar.slider(t["inp_r"], min_value=0.0, max_value=10.0, step=0.25, key="flab::w::lab30::r_pct")

    # Sidebar: Off-Market CDS Contract
    st.sidebar.markdown(f"### {t['sb_trade_hdr']}")
    trade_t = st.sidebar.slider(t["inp_trade_t"], min_value=0.5, max_value=10.0, step=0.25, key="flab::w::lab30::trade_t")
    coupon_bps = st.sidebar.slider(
        t["inp_coupon"], min_value=0.0, max_value=800.0, step=25.0, help=t["help_coupon"], key="flab::w::lab30::coupon_bps"
    )
    notional_m = st.sidebar.number_input(
        t["inp_notional"], min_value=1.0, max_value=500.0, step=1.0, key="flab::w::lab30::notional_m"
    )
    side = st.sidebar.radio(
        t["inp_side"], options=["side_buy", "side_sell"],
        format_func=t.__getitem__, key="flab::w::lab30::side",
    )
    is_buyer = side == "side_buy"
    side_choice = t[side]

    # Sidebar: Simulation
    st.sidebar.markdown(f"### {t['sb_sim_hdr']}")
    n_paths = st.sidebar.slider(t["inp_n_paths"], min_value=2000, max_value=30000, step=2000, key="flab::w::lab30::n_paths")
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab30::seed"
    )

    tenors = (1.0, 3.0, 5.0, 7.0, 10.0)
    spreads_bps = (s1_bps, s3_bps, s5_bps, s7_bps, s10_bps)
    par_spreads = tuple(s / 10000.0 for s in spreads_bps)
    recovery = rec_pct / 100.0
    r = r_pct / 100.0
    coupon = coupon_bps / 10000.0
    notional = notional_m * 1e6

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Basic input validation
    val_errs = validate_inputs(spreads_bps, rec_pct, r_pct, trade_t, coupon_bps, notional_m, t)
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Bootstrap piecewise-constant hazard curve
    boot = bootstrap_hazard_curve(tenors, par_spreads, r, recovery, freq=4)
    if not boot["ok"]:
        st.error(t["val_err_hdr"])
        if boot["error_code"] == "neg_hazard":
            st.markdown(
                "- "
                + t["val_neg_hazard"].format(
                    tenor=boot["fail_tenor"], prev_t=boot["prev_tenor"]
                )
            )
        else:
            st.markdown("- " + t["val_bracket_fail"].format(tenor=boot["fail_tenor"]))
        st.stop()

    lambdas = boot["lambdas"]

    # Advisory on inverted credit curve
    if s1_bps > s10_bps:
        st.info(t["warn_inverted"].format(s1=s1_bps, s10=s10_bps))

    # Price off-market CDS, CS01/IR01, MC cross-check, and verification suite
    pricing = price_off_market_cds(trade_t, coupon, notional, is_buyer, tenors, lambdas, r, recovery, freq=4)
    sens = compute_cs01_and_ir01(tenors, par_spreads, r, recovery, trade_t, coupon, notional, is_buyer)
    mc_sim = simulate_default_times_mc(
        tenors, lambdas, r, recovery, trade_t, coupon, notional, n_paths, int(seed)
    )
    verif = run_verification_suite(tenors, lambdas, r, recovery, trade_t, boot["max_reprice_err"])

    # Top KPI Strip
    q_5y = survival_prob_scalar(5.0, tenors, lambdas)
    par_t_bps = pricing["par_spread"] * 10000.0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_5y_surv"],
        f"{q_5y * 100.0:.2f}%",
        t["kpi_5y_def"].format(pd=(1.0 - q_5y) * 100.0),
    )
    k2.metric(
        t["kpi_par_t"].format(t_yr=trade_t),
        f"{par_t_bps:.2f} bps",
        t["kpi_par_diff"].format(diff=coupon_bps - par_t_bps),
    )
    k3.metric(
        t["kpi_upfront"].format(side=side_choice),
        f"${pricing['position_mtm']:+,.0f}",
        t["kpi_upfront_pct"].format(pct=pricing["position_pct"]),
    )
    k4.metric(
        t["kpi_cs01"],
        f"${sens['parallel_cs01']:+,.0f}",
        t["kpi_cs01_sub"].format(rpv01=pricing["rpv01"]),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_boot"], t["tab_price"], t["tab_sim"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Hazard Bootstrap & Survival Curve
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"Q(t) = \exp\!\left(-\int_0^t \lambda(u)\,du\right), \qquad "
                r"V_{\mathrm{prot}}(T_k) = s_k \cdot \mathrm{RPV01}(T_k)"
            )

        st.markdown(f"#### {t['t1_tbl_hdr']}")
        boot_tbl = [
            [
                f"{row['tenor']:.0f}Y",
                f"({row['prev_t']:.0f}Y, {row['tenor']:.0f}Y]",
                f"{row['par_in'] * 10000.0:.2f}",
                f"**{row['lambda_k'] * 100.0:.4f}%**",
                f"{row['surv_q'] * 100.0:.3f}%",
                f"{row['cum_pd'] * 100.0:.3f}%",
                f"{row['rpv01']:.4f}",
                f"{row['par_rep'] * 10000.0:.6f}",
                f"{row['abs_err'] * 10000.0:.2e}",
            ]
            for row in boot["rows"]
        ]
        st.markdown(
            markdown_table(
                [
                    t["col_tenor"],
                    t["col_bucket"],
                    t["col_par_in"],
                    t["col_hazard"],
                    t["col_surv"],
                    t["col_cum_pd"],
                    t["col_rpv01"],
                    t["col_reprice"],
                    t["col_err_bps"],
                ],
                boot_tbl,
            )
        )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig1, ax1a = plt.subplots(figsize=(6.2, 4.0))
            step_x = [0.0] + list(tenors)
            step_y = [lambdas[0] * 100.0] + [lv * 100.0 for lv in lambdas]
            ax1a.step(step_x, step_y, where="pre", color="#1f77b4", lw=2.3, label=pt["plt_haz_step"])
            approx_lam = [(s / max(1.0 - recovery, 1e-6)) * 100.0 for s in par_spreads]
            ax1a.plot(
                tenors, approx_lam, marker="^", ls=":", lw=1.5, color="#2ca02c", label=pt["plt_haz_approx"]
            )
            ax1a.set_xlabel(pt["plt_haz_x"])
            ax1a.set_ylabel(pt["plt_haz_y1"], color="#1f77b4")
            ax1a.tick_params(axis="y", labelcolor="#1f77b4")
            ax1a.grid(alpha=0.25)

            ax1b = ax1a.twinx()
            ax1b.plot(
                tenors, spreads_bps, marker="o", ls="--", lw=1.8, color="#d62728", label=pt["plt_haz_par"]
            )
            ax1b.set_ylabel(pt["plt_haz_y2"], color="#d62728")
            ax1b.tick_params(axis="y", labelcolor="#d62728")

            l1, lb1 = ax1a.get_legend_handles_labels()
            l2, lb2 = ax1b.get_legend_handles_labels()
            ax1a.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")
            ax1a.set_title(pt["plt_haz_title"])
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_b2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            t_dense = np.linspace(0.0, 10.0, 200)
            q_dense = survival_prob_array(t_dense, tenors, lambdas)
            ax2.plot(t_dense, q_dense * 100.0, color="#2ca02c", lw=2.3, label=pt["plt_surv_q"])
            ax2.plot(
                t_dense, (1.0 - q_dense) * 100.0, color="#d62728", ls="--", lw=2.1, label=pt["plt_surv_pd"]
            )
            q_knots = [row["surv_q"] * 100.0 for row in boot["rows"]]
            ax2.scatter(tenors, q_knots, color="#2ca02c", s=40, zorder=5)
            ax2.set_title(pt["plt_surv_title"])
            ax2.set_xlabel(pt["plt_haz_x"])
            ax2.set_ylabel(pt["plt_surv_y"])
            ax2.set_ylim(-2.0, 104.0)
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.3)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    # -------------------------------------------------------------------------
    # TAB 2: Off-Market Pricing, Upfront & CS01
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"\mathrm{Upfront}_{\mathrm{buyer}} = N \left(V_{\mathrm{prot}}(T) - c\,\mathrm{RPV01}(T)\right) = "
                r"N \left(s_{\mathrm{par}}(T) - c\right)\mathrm{RPV01}(T)"
            )

        st.markdown(f"#### {t['t2_tbl_hdr'].format(t_yr=trade_t, c=coupon_bps, n=notional_m)}")
        t2_rows = [
            [t["row_par_t"], f"**{par_t_bps:.2f} bps**", t["note_par_t"]],
            [t["row_coupon"], f"{coupon_bps:.1f} bps", t["note_coupon"]],
            [t["row_prot_pv"], f"${pricing['prot_dlr']:,.2f}", t["note_prot_pv"]],
            [t["row_prem_pv"], f"${pricing['prem_dlr']:,.2f}", t["note_prem_pv"]],
            [t["row_rpv01_t"], f"{pricing['rpv01']:.5f} yrs", t["note_rpv01_t"]],
            [
                t["row_upf_buy"],
                f"**${pricing['buyer_upfront_dlr']:+,.2f}** ({pricing['buyer_upfront_unit'] * 100.0:+.4f}%)",
                t["note_upf_buy"],
            ],
            [
                t["row_upf_pos"].format(side=side_choice),
                f"**${pricing['position_mtm']:+,.2f}** ({pricing['position_pct']:+.4f}%)",
                t["note_upf_pos"],
            ],
            [t["row_cs01_par"], f"**${sens['parallel_cs01']:+,.2f}**", t["note_cs01_par"]],
            [t["row_cs01_sum"], f"${sens['sum_bucket_cs01']:+,.2f}", t["note_cs01_sum"]],
            [t["row_ir01"], f"${sens['ir01']:+,.2f}", t["note_ir01"]],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_value"], t["col_notes"]], t2_rows))

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            c_hi_plot = max(550.0, par_t_bps * 1.8, coupon_bps * 1.3)
            c_grid_bps = np.linspace(0.0, c_hi_plot, 100)
            upf_pct_line = ((pricing["par_spread"] - c_grid_bps / 10000.0) * pricing["rpv01"]) * 100.0

            fig_u, ax_u = plt.subplots(figsize=(6.2, 4.0))
            ax_u.plot(c_grid_bps, upf_pct_line, color="#1f77b4", lw=2.2, label=pt["plt_upf_line"])
            ax_u.axhline(0.0, color="#333333", lw=1.0, ls="-")
            ax_u.axvline(
                par_t_bps, color="#2ca02c", ls="--", lw=1.5, label=pt["plt_upf_par"].format(p=par_t_bps)
            )
            ax_u.scatter([par_t_bps], [0.0], color="#2ca02c", s=55, zorder=6)
            ax_u.scatter(
                [coupon_bps],
                [pricing["buyer_upfront_unit"] * 100.0],
                color="#d62728",
                s=65,
                zorder=6,
                label=pt["plt_upf_cur"].format(c=coupon_bps),
            )
            ax_u.set_title(pt["plt_upf_title"])
            ax_u.set_xlabel(pt["plt_upf_x"])
            ax_u.set_ylabel(pt["plt_upf_y"])
            ax_u.grid(alpha=0.25)
            ax_u.legend(fontsize=8.0)
            fig_u.tight_layout()
            st.pyplot(fig_u)
            plt.close(fig_u)

        with col_p2:
            fig_b, ax_b = plt.subplots(figsize=(6.2, 4.0))
            x_t = np.arange(len(tenors))
            b_vals = sens["bucket_cs01"]
            b_cols = ["#1f77b4" if v >= 0.0 else "#d62728" for v in b_vals]
            bars = ax_b.bar(x_t, b_vals, width=0.55, color=b_cols, label=pt["plt_cs01_bar"])
            ax_b.axhline(0.0, color="#333333", lw=1.0)
            for rect, val in zip(bars, b_vals, strict=True):
                ax_b.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    val,
                    f"{val:+.0f}",
                    ha="center",
                    va="bottom" if val >= 0.0 else "top",
                    fontsize=8.3,
                )
            ax_b.set_xticks(x_t)
            ax_b.set_xticklabels([f"{tk:.0f}Y" for tk in tenors])
            ax_b.set_title(pt["plt_cs01_title"])
            ax_b.set_xlabel(pt["plt_cs01_x"])
            ax_b.set_ylabel(pt["plt_cs01_y"])
            ax_b.grid(axis="y", alpha=0.25)
            fig_b.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)

        # Nonlinear MtM under Parallel Spread Shifts
        shifts_bps = np.linspace(-min(0.75 * min(spreads_bps), 100.0), 200.0, 17)
        exact_mtms_k: list[float] = []
        valid_shifts: list[float] = []
        for sh in shifts_bps:
            s_sh = tuple((sp + sh) / 10000.0 for sp in spreads_bps)
            b_sh = bootstrap_hazard_curve(tenors, s_sh, r, recovery, freq=4)
            if b_sh["ok"]:
                p_sh = price_off_market_cds(
                    trade_t, coupon, notional, is_buyer, tenors, b_sh["lambdas"], r, recovery, freq=4
                )
                valid_shifts.append(float(sh))
                exact_mtms_k.append(p_sh["position_mtm"] / 1000.0)

        lin_mtms_k = [
            (pricing["position_mtm"] + sens["parallel_cs01"] * sh) / 1000.0 for sh in valid_shifts
        ]
        fig_sh, ax_sh = plt.subplots(figsize=(9.5, 3.4))
        ax_sh.plot(valid_shifts, exact_mtms_k, marker="o", ms=4.0, lw=2.2, color="#1f77b4", label=pt["plt_shift_exact"])
        ax_sh.plot(valid_shifts, lin_mtms_k, ls="--", lw=1.8, color="#d62728", label=pt["plt_shift_lin"])
        ax_sh.axvline(0.0, color="#666666", ls=":", lw=1.1)
        ax_sh.axhline(0.0, color="#666666", ls=":", lw=1.1)
        ax_sh.set_title(pt["plt_shift_title"])
        ax_sh.set_xlabel(pt["plt_shift_x"])
        ax_sh.set_ylabel(pt["plt_shift_y"])
        ax_sh.grid(alpha=0.25)
        ax_sh.legend(fontsize=8.5)
        fig_sh.tight_layout()
        st.pyplot(fig_sh)
        plt.close(fig_sh)

    # -------------------------------------------------------------------------
    # TAB 3: Default-Time Simulation Cross-Check
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"U \sim \mathrm{Uniform}(0, 1), \qquad \Lambda(\tau) = -\ln(U) \;\Longrightarrow\; "
                r"\mathbb{P}(\tau > t) = e^{-\Lambda(t)} = Q(t)"
            )

        st.markdown(f"#### {t['t3_tbl_hdr'].format(paths=n_paths, seed=int(seed))}")
        ana_pd_t = 1.0 - survival_prob_scalar(trade_t, tenors, lambdas)
        mc_rows = [
            [
                t["row_mc_prot"],
                f"${pricing['prot_dlr']:,.2f}",
                f"${mc_sim['prot_mean']:,.2f}",
                f"${mc_sim['prot_se']:,.2f}",
                f"{abs(mc_sim['prot_mean'] - pricing['prot_dlr']) / max(mc_sim['prot_se'], 1e-12):.2f}",
            ],
            [
                t["row_mc_prem"],
                f"${pricing['prem_dlr']:,.2f}",
                f"${mc_sim['prem_mean']:,.2f}",
                f"${mc_sim['prem_se']:,.2f}",
                f"{abs(mc_sim['prem_mean'] - pricing['prem_dlr']) / max(mc_sim['prem_se'], 1e-12):.2f}",
            ],
            [
                t["row_mc_upf"],
                f"${pricing['buyer_upfront_dlr']:+,.2f}",
                f"${mc_sim['upf_mean']:+,.2f}",
                f"${mc_sim['upf_se']:,.2f}",
                f"{abs(mc_sim['upf_mean'] - pricing['buyer_upfront_dlr']) / max(mc_sim['upf_se'], 1e-12):.2f}",
            ],
            [
                t["row_mc_pd"],
                f"{ana_pd_t * 100.0:.3f}%",
                f"{mc_sim['pd_mean'] * 100.0:.3f}%",
                f"{mc_sim['pd_se'] * 100.0:.3f}%",
                f"{abs(mc_sim['pd_mean'] - ana_pd_t) / max(mc_sim['pd_se'], 1e-12):.2f}",
            ],
        ]
        st.markdown(
            markdown_table([t["col_metric"], t["col_ana"], t["col_mc"], t["col_mc_se"], t["col_z"]], mc_rows)
        )

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fig_m1, ax_m1 = plt.subplots(figsize=(6.2, 4.0))
            ax_m1.plot(mc_sim["t_grid"], mc_sim["q_ana"] * 100.0, color="#1f77b4", lw=2.3, label=pt["plt_mc_q_ana"])
            ax_m1.plot(
                mc_sim["t_grid"], mc_sim["q_emp"] * 100.0, color="#d62728", ls="--", lw=1.8, label=pt["plt_mc_q_emp"]
            )
            ax_m1.set_title(pt["plt_mc_q_title"].format(seed=int(seed)))
            ax_m1.set_xlabel(pt["plt_haz_x"])
            ax_m1.set_ylabel(pt["plt_surv_y"])
            ax_m1.grid(alpha=0.25)
            ax_m1.legend(fontsize=8.5)
            fig_m1.tight_layout()
            st.pyplot(fig_m1)
            plt.close(fig_m1)

        with col_m2:
            fig_m2, ax_m2 = plt.subplots(figsize=(6.2, 4.0))
            def_in_10 = mc_sim["tau"][mc_sim["tau"] <= 10.0]
            if len(def_in_10) > 10:
                ax_m2.hist(
                    def_in_10, bins=25, density=True, alpha=0.45, color="#ff7f0e", label=pt["plt_mc_h_bars"]
                )
            t_pdf = np.linspace(0.01, 10.0, 200)
            p_def_10 = max(1.0 - survival_prob_scalar(10.0, tenors, lambdas), 1e-9)
            cond_pdf = np.array(
                [
                    hazard_rate_at(float(tv), tenors, lambdas)
                    * survival_prob_scalar(float(tv), tenors, lambdas)
                    / p_def_10
                    for tv in t_pdf
                ],
                dtype=float,
            )
            ax_m2.plot(t_pdf, cond_pdf, color="#1f77b4", lw=2.1, label=pt["plt_mc_h_pdf"])
            ax_m2.set_title(pt["plt_mc_h_title"])
            ax_m2.set_xlabel(pt["plt_mc_h_x"])
            ax_m2.set_ylabel(pt["plt_mc_h_y"])
            ax_m2.grid(alpha=0.25)
            ax_m2.legend(fontsize=8.2)
            fig_m2.tight_layout()
            st.pyplot(fig_m2)
            plt.close(fig_m2)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        tol_rep = 1e-8
        tol_flat = 1e-5
        tol_zero = 1e-12

        # Check 1: Bootstrapped curve reprices every input par spread within 1e-8
        chk1_ok = verif["max_reprice_err"] <= tol_rep

        # Check 2: Survival probabilities decrease strictly monotonically
        chk2_ok = verif["surv_mono"]

        # Check 3: Flat continuous limit s_par(m) -> lambda * (1 - R)
        f_rows = verif["flat_rows"]
        f_errs = [row["abs_err"] for row in f_rows]
        f_mono = all(f_errs[i] >= f_errs[i + 1] - 1e-15 for i in range(len(f_errs) - 1))
        chk3_ok = f_mono and (f_errs[-1] <= tol_flat)

        # Check 4: Upfront sign flips around par
        chk4_ok = (verif["u_lo"] > 0.0) and (abs(verif["u_eq"]) <= tol_zero) and (verif["u_hi"] < 0.0)

        checks_all = [chk1_ok, chk2_ok, chk3_ok, chk4_ok]
        n_pass = sum(checks_all)
        n_tot = len(checks_all)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        ver_tbl = [
            [
                t["chk1_name"],
                "0.0 (5 tenors)",
                f"Max = {verif['max_reprice_err']:.2e} ({verif['max_reprice_err'] * 10000.0:.2e} bps)",
                f"{verif['max_reprice_err']:.2e}",
                t["chk1_crit"],
                badge(chk1_ok),
            ],
            [
                t["chk2_name"],
                t["chk2_ref"],
                t["chk2_comp"].format(q0=verif["q0"], q10=verif["q_end"]),
                t["chk2_err"].format(max_dq=verif["max_dq"]),
                t["chk2_crit"],
                badge(chk2_ok),
            ],
            [
                t["chk3_name"],
                f"{verif['ref_flat_spread'] * 10000.0:.6f} bps",
                f"{f_rows[-1]['par_spread'] * 10000.0:.6f} bps (m=2000)",
                f"{f_errs[-1]:.2e} ({f_errs[-1] * 10000.0:.2e} bps)",
                t["chk3_crit"].format(tol=tol_flat),
                badge(chk3_ok),
            ],
            [
                t["chk4_name"],
                t["chk4_ref"],
                t["chk4_comp"].format(
                    u_lo=verif["u_lo"] * 100.0,
                    u_eq=verif["u_eq"] * 100.0,
                    u_hi=verif["u_hi"] * 100.0,
                ),
                t["chk4_err"].format(err0=abs(verif["u_eq"])),
                t["chk4_crit"],
                badge(chk4_ok),
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_check"], t["col_ref"], t["col_comp"], t["col_err"], t["col_crit"], t["col_status"]],
                ver_tbl,
            )
        )

        # Verification Plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_v1, ax_v1 = plt.subplots(figsize=(6.2, 3.8))
            fx = [row["freq"] for row in f_rows]
            fy = [max(row["abs_err"] * 10000.0, 1e-12) for row in f_rows]
            ax_v1.loglog(fx, fy, marker="o", lw=2.2, color="#1f77b4", label=pt["plt_ver_lim_lbl"])
            ax_v1.set_title(pt["plt_ver_lim_title"])
            ax_v1.set_xlabel(pt["plt_ver_lim_x"])
            ax_v1.set_ylabel(pt["plt_ver_lim_y"])
            ax_v1.grid(True, which="both", alpha=0.25)
            ax_v1.legend(fontsize=8.2)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            s_p_bps = verif["s_par_t"] * 10000.0
            c_v_grid = np.linspace(max(0.0, 0.4 * s_p_bps), 1.6 * s_p_bps, 60)
            u_v_grid = ((verif["s_par_t"] - c_v_grid / 10000.0) * pricing["rpv01"]) * 100.0
            ax_v2.plot(c_v_grid, u_v_grid, color="#1f77b4", lw=2.2, label=pt["plt_upf_line"])
            ax_v2.fill_between(c_v_grid, 0.0, u_v_grid, where=(u_v_grid >= 0.0), color="#2ca02c", alpha=0.18)
            ax_v2.fill_between(c_v_grid, 0.0, u_v_grid, where=(u_v_grid < 0.0), color="#d62728", alpha=0.18)
            ax_v2.axhline(0.0, color="#333333", lw=1.0)
            ax_v2.axvline(s_p_bps, color="#333333", ls="--", lw=1.2)
            ax_v2.scatter([s_p_bps], [0.0], color="black", s=55, zorder=6)
            ax_v2.set_title(pt["plt_ver_upf_title"])
            ax_v2.set_xlabel(pt["plt_upf_x"])
            ax_v2.set_ylabel(pt["plt_upf_y"])
            ax_v2.grid(alpha=0.25)
            ax_v2.legend(fontsize=8.2)
            fig_v2.tight_layout()
            st.pyplot(fig_v2)
            plt.close(fig_v2)

        # Flat continuous-limit table
        st.markdown(
            f"#### {t['t4_lim_hdr'].format(lam=verif['lam_flat'] * 100.0, rec=rec_pct)}"
        )
        flat_tbl = [
            [
                f"{int(row['freq'])}",
                f"{row['par_spread'] * 10000.0:.6f}",
                f"{row['ref_spread'] * 10000.0:.6f}",
                f"{row['abs_err'] * 10000.0:.2e}",
            ]
            for row in f_rows
        ]
        st.markdown(
            markdown_table([t["col_freq"], t["col_spar_m"], t["col_lim_ref"], t["col_lim_err"]], flat_tbl)
        )

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Bootstrapped curve reprices all input par spreads",
                        name_zh="\u62d4\u9774\u8fdd\u7ea6\u5f3a\u5ea6\u66f2\u7ebf\u7cbe\u786e\u91cd\u5b9a\u4ef7\u6240\u6709\u8f93\u5165\u5e73\u4ef7\u5229\u5dee",
                        passed=bool(chk1_ok),
                        expected=0.0,
                        actual=float(verif["max_reprice_err"]),
                        tolerance=tol_rep,
                        detail_en=(
                            f"max repricing error over 5 tenors shown "
                            f"({verif['max_reprice_err'] * 10000.0:.2e} bps)"
                        ),
                        detail_zh=(
                            f"\u663e\u793a 5 \u4e2a\u671f\u9650\u7684\u6700\u5927\u91cd\u5b9a\u4ef7\u8bef\u5dee"
                            f"\uff08{verif['max_reprice_err'] * 10000.0:.2e} bps\uff09"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Survival probability curve monotone decreasing",
                        name_zh="\u751f\u5b58\u6982\u7387\u66f2\u7ebf\u4e25\u683c\u5355\u8c03\u9012\u51cf",
                        passed=bool(chk2_ok),
                        expected="strictly decreasing on [0, 10Y]",
                        actual=float(verif["max_dq"]),
                        tolerance="max step increase < 0",
                        detail_en=(
                            f"Q(0) = {verif['q0']:.4f} \u2192 Q(10Y) = "
                            f"{verif['q_end']:.4f}; max step change shown"
                        ),
                        detail_zh=(
                            f"Q(0) = {verif['q0']:.4f} \u2192 Q(10Y) = "
                            f"{verif['q_end']:.4f}\uff1b\u663e\u793a\u5355\u6b65\u53d8\u5316\u6700\u5927\u503c"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Flat-hazard par spread \u2192 \u03bb(1 \u2212 R) as frequency \u2192 \u221e",
                        name_zh="\u5e73\u5766\u8fdd\u7ea6\u5f3a\u5ea6\u4e0b\u5e73\u4ef7\u5229\u5dee\u968f\u4ed8\u606f\u9891\u7387\u6536\u655b\u81f3 \u03bb(1 \u2212 R)",
                        passed=bool(chk3_ok),
                        expected=float(verif["ref_flat_spread"]),
                        actual=float(f_rows[-1]["par_spread"]),
                        tolerance=tol_flat,
                        detail_en=(
                            f"abs err {f_errs[-1]:.2e} at m=2000; monotone decay: "
                            f"{f_mono}"
                        ),
                        detail_zh=(
                            f"m=2000 \u65f6\u7edd\u5bf9\u8bef\u5dee {f_errs[-1]:.2e}\uff1b"
                            f"\u5355\u8c03\u8870\u51cf\uff1a{f_mono}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Upfront sign flips cleanly around par spread",
                        name_zh="\u4fdd\u62a4\u4e70\u65b9 Upfront \u7b26\u53f7\u5728\u5e73\u4ef7\u5229\u5dee\u4e24\u4fa7\u7cbe\u786e\u7ffb\u8f6c",
                        passed=bool(chk4_ok),
                        expected="u(c<par) > 0, u(par) = 0, u(c>par) < 0",
                        actual=(
                            f"{verif['u_lo'] * 100.0:+.4f}% / "
                            f"{verif['u_eq'] * 100.0:+.2e}% / "
                            f"{verif['u_hi'] * 100.0:+.4f}%"
                        ),
                        tolerance=tol_zero,
                        detail_en="upfront at coupon below / at / above par shown",
                        detail_zh="\u663e\u793a\u7968\u606f\u4f4e\u4e8e / \u7b49\u4e8e / \u9ad8\u4e8e\u5e73\u4ef7\u5229\u5dee\u65f6\u7684\u524d\u671f\u8d39\u7528",
                    ),
                ],
                lang=lang,
                show_heading=False,
            )

    # -------------------------------------------------------------------------
    # TAB 5: Plain-Language Guide & Core Formulas
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["t5_hdr"])

        st.markdown(f"#### {t['g1_hdr']}")
        st.write(t["g1_body"])
        st.latex(
            r"\Lambda(t) = \int_0^t \lambda(u)\,du, \qquad "
            r"Q(t) = \mathbb{P}(\tau > t) = e^{-\Lambda(t)}, \qquad "
            r"\mathrm{PD}(t) = 1 - Q(t)"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"V_{\mathrm{prot}}(T) = (1 - R)\int_0^T D(u) Q(u)\lambda(u)\,du"
        )
        st.latex(
            r"\mathrm{RPV01}(T) = \sum_{i=1}^{N}\Delta_i D(t_i)Q(t_i) + "
            r"\sum_{i=1}^{N}\int_{t_{i-1}}^{t_i} D(u)(u - t_{i-1})Q(u)\lambda(u)\,du"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"s_{\mathrm{par}}(T) = \frac{V_{\mathrm{prot}}(T)}{\mathrm{RPV01}(T)} "
            r"\;\xrightarrow[\text{flat }\lambda,\; m \to \infty]{}\; \lambda(1 - R)"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\mathrm{Upfront}_{\mathrm{buyer}} = N\left(s_{\mathrm{par}}(T) - c\right)\mathrm{RPV01}(T), \qquad "
            r"\mathrm{CS01} = \frac{\partial\,\mathrm{MtM}}{\partial s}\cdot 1\text{ bp}"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab30", PERSISTED_PARAMS)
