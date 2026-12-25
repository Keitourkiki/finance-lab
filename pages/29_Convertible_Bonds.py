"""#29 · Convertible Bonds: Standalone Bilingual Streamlit Application.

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
from mc_lab.state_store import run_with_state_persistence  # noqa: E402

# R5 cross-page edit persistence allowlist: session key -> default
# (NO_DEFAULT = page init/default applies; "*" = dynamic key prefix;
# language value is carried by canonical flab::lang, default declares style).
PERSISTED_PARAMS = {
    'flab::w::lab29::lang': "English",
    'flab::w::lab29::face': 100.0,
    'flab::w::lab29::coupon_pct': 3.0,
    'flab::w::lab29::freq': 2,
    'flab::w::lab29::maturity': 5.0,
    'flab::w::lab29::conv_ratio': 1.0,
    'flab::w::lab29::s0': 85.0,
    'flab::w::lab29::sigma_pct': 30.0,
    'flab::w::lab29::q_pct': 1.0,
    'flab::w::lab29::r_pct': 4.0,
    'flab::w::lab29::spread_bps': 250.0,
    'flab::w::lab29::callable_flag': False,
    'flab::w::lab29::call_price': 115.0,
    'flab::w::lab29::puttable_flag': False,
    'flab::w::lab29::put_price': 95.0,
    'flab::w::lab29::n_steps': 120,
    'flab::w::lab29::seed': 42,
}

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#29 · Convertible Bonds",
        "app_subtitle": (
            "Tsiveriotis-Fernandes binomial tree valuation splitting equity and credit-risky "
            "debt components, bond floor and conversion premium analytics, optional issuer call "
            "and investor put features, sensitivity heatmaps, and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_bond_hdr": "Convertible Bond Terms",
        "sb_mkt_hdr": "Equity & Credit Market",
        "sb_feat_hdr": "Optional Call & Put Features",
        "sb_num_hdr": "Tree & Path Settings",
        "inp_face": "Face Value F ($)",
        "inp_coupon": "Annual Coupon Rate (%)",
        "inp_freq": "Coupon Frequency (per Year)",
        "inp_t": "Maturity T (Years)",
        "inp_cr": "Conversion Ratio (Shares / Bond)",
        "inp_s0": "Current Stock Price S0 ($)",
        "inp_sigma": "Stock Volatility sigma (%)",
        "inp_q": "Dividend Yield q (%)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_spread": "Credit Spread s (bps)",
        "inp_call_on": "Enable Issuer Call",
        "inp_call_px": "Clean Call Price ($)",
        "inp_call_prot": "Hard Call Protection (Years)",
        "inp_put_on": "Enable Investor Put",
        "inp_put_px": "Clean Put Price ($)",
        "inp_put_start": "Put Earliest Date (Years)",
        "inp_n_steps": "Binomial Tree Steps (N)",
        "inp_seed": "Path Simulation Seed (Default 42)",
        "help_cr": "Number of common shares received upon converting one bond (Conversion Price = F / CR).",
        "help_spread": "Issuer credit spread over the risk-free rate; used to discount the cash/debt component B.",
        "help_call": "Allows the issuer to redeem the bond at Call Price (holder may convert instead: forced conversion).",
        "help_put": "Allows the investor to sell the bond back to the issuer at Put Price for downside protection.",
        "help_seed": "Fixed seed (default 42) guarantees reproducible sample stock paths on the policy map.",
        "sb_conv_px_hint": "Implied Conversion Price: ${k_conv:.2f} | Parity: ${parity:.2f}",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_face_pos": "Face value F must be strictly positive.",
        "val_cr_pos": "Conversion ratio must be strictly positive.",
        "val_s0_pos": "Current stock price S0 must be strictly positive.",
        "val_t_range": "Maturity T must be between 0.5 and 15.0 years.",
        "val_sigma_range": "Stock volatility sigma must be between 1% and 150%.",
        "val_spread_nonneg": "Credit spread must be non-negative.",
        "val_steps_min": "Binomial tree steps N must be at least 20.",
        "val_call_put_px": "Call price must be strictly positive and Put price must be non-negative.",
        "val_call_lt_put": (
            "Call price (${cpx:.2f}) cannot be strictly lower than Put price (${ppx:.2f}) when both "
            "features are enabled simultaneously."
        ),
        "warn_call_below_bf": (
            "Active Call Price (${cpx:.2f}) is below the non-callable straight bond floor (${bf:.2f}); "
            "issuer calling caps the active bond below the non-callable bond floor."
        ),
        "warn_high_q": (
            "Dividend yield q ({q:.1f}%) exceeds coupon yield ({c:.1f}%): early voluntary conversion "
            "becomes attractive at high stock prices."
        ),
        # KPI strip
        "kpi_cb_px": "Convertible Bond Price",
        "kpi_cb_split": "Equity E = ${e:.2f} | Debt B = ${b:.2f}",
        "kpi_bf": "Bond Floor (Straight Debt)",
        "kpi_bf_delta": "Inv. Premium: {prem:+.1f}% (+${dlr:.2f})",
        "kpi_parity": "Conversion Value (Parity)",
        "kpi_parity_delta": "Conv. Premium: {prem:+.1f}% (+${dlr:.2f})",
        "kpi_delta": "Convertible Delta / Vega",
        "kpi_delta_sub": "Vega = {vega:+.2f} | CS01 = {cs01:+.3f}",
        # Tabs
        "tab_val": "1. TF Valuation & Profile",
        "tab_feat": "2. Call & Put Features",
        "tab_sens": "3. Vol & Credit Spread",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: TF Valuation & Profile
        "t1_hdr": "Tsiveriotis-Fernandes Binomial Valuation & Hybrid Payoff Profile",
        "t1_plain_hdr": "Plain-Language Intuition: Why a Convertible Splits into Risk-Free Equity and Risky Debt",
        "t1_plain_body": (
            "A convertible bond behaves like a corporate bond when the stock falls (protected by its "
            "Bond Floor) and like stock when the shares soar (tracking its Conversion Value). "
            "Tsiveriotis & Fernandes (1998) recognized that equity conversion carries no cash default "
            "risk—the issuer can always print its own shares—whereas coupons and face redemption are "
            "cash obligations exposed to credit default. Their tree splits total value U into an "
            "equity component E discounted at risk-free rate r and a cash/debt component B discounted "
            "at the risky rate r + s."
        ),
        "t1_tbl_hdr": "Convertible Bond Valuation, Premiums & Risk Greeks",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_notes": "Interpretation",
        "row_cb_px": "Convertible Bond Price (U0 = E0 + B0)",
        "note_cb_px": "Fair dirty price from Tsiveriotis-Fernandes binomial tree",
        "row_e0": "TF Equity Component (E0)",
        "note_e0": "Portion expected to finish in shares (discounted at risk-free rate r)",
        "row_b0": "TF Cash / Debt Component (B0)",
        "note_b0": "Portion expected to finish in cash coupons/redemption (discounted at r + s)",
        "row_bf": "Straight Bond Floor (BF0)",
        "note_bf": "Analytic value of identical non-convertible bond discounted at r + s",
        "row_parity": "Conversion Value / Parity (CR * S0)",
        "note_parity": "Immediate stock value if converted today",
        "row_conv_prem": "Conversion Premium",
        "note_conv_prem": "Dollar and % price paid above immediate conversion value",
        "row_inv_prem": "Investment Premium (Over Bond Floor)",
        "note_inv_prem": "Downside exposure if equity falls toward zero (price above straight bond)",
        "row_opt_val": "Embedded Option Value",
        "note_opt_val": "U0 minus max(Bond Floor, Conversion Value): pure convexity/time value",
        "row_delta": "Delta (dU / dS) & Parity Delta",
        "note_delta": "Dollar price change per +$1 stock move (and % of conversion ratio CR)",
        "row_gamma": "Gamma (d2U / dS2)",
        "note_gamma": "Convexity: peaks in the balanced hybrid region near conversion price",
        "row_vega": "Vega (per +1% Vol)",
        "note_vega": "Dollar price gain when stock volatility sigma increases by 1 percentage point",
        "row_cs01": "Credit CS01 (per +1 bp Spread)",
        "note_cs01": "Dollar price change when credit spread s widens by 1 basis point",
        "row_dv01": "Interest Rate DV01 (per +1 bp r)",
        "note_dv01": "Dollar price change when risk-free rate r rises by 1 basis point",
        "plt_prof_title": "Convertible Bond Payoff Profile vs Stock Price S",
        "plt_prof_x": "Stock Price S ($)",
        "plt_prof_y": "Bond Value ($)",
        "plt_prof_cb": "Convertible Bond Price U(S)",
        "plt_prof_bf": "Straight Bond Floor (${bf:.1f})",
        "plt_prof_par": "Conversion Value (CR * S)",
        "plt_prof_cur": "Current S0 (${s0:.1f})",
        "plt_prof_prem": "Embedded Option Premium",
        "plt_tf_title": "Tsiveriotis-Fernandes Split: Equity (E) vs Debt (B) Across S",
        "plt_tf_y": "Component Value ($)",
        "plt_tf_e": "Equity Component E(S) [disc @ r]",
        "plt_tf_b": "Debt Component B(S) [disc @ r + s]",
        "plt_tf_tot": "Total CB Price U(S) = E + B",
        "plt_grk_title": "Convertible Delta & Gamma Across Stock Price Regimes",
        "plt_grk_y1": "Normalized Delta (Delta / CR)",
        "plt_grk_y2": "Gamma (d2U / dS2)",
        "plt_grk_d": "Delta / CR (0 = Bond-like, 1 = Equity-like)",
        "plt_grk_g": "Gamma (Convexity)",
        # Tab 2: Call & Put Features
        "t2_hdr": "Embedded Issuer Call & Investor Put Features",
        "t2_plain_hdr": "Plain-Language Intuition: How Call and Put Clauses Shift Value Between Issuer and Investor",
        "t2_plain_body": (
            "An issuer call gives the company the right (after call protection ends) to redeem the bond "
            "early at the Call Price; if conversion value exceeds the call price, investors are forced "
            "to convert into stock, cutting off future bond-floor protection and reducing the bond's price. "
            "An investor put gives the holder the right to sell the bond back at the Put Price, lifting "
            "the downside floor and increasing the bond's price."
        ),
        "t2_tbl_hdr": "Side-by-Side Feature Comparison (Call = ${cpx:.0f} after {cpr:.1f}y, Put = ${ppx:.0f} after {pst:.1f}y)",
        "col_variant": "Convertible Structure",
        "col_px": "Price ($)",
        "col_diff_plain": "vs Plain CB ($)",
        "col_e_comp": "Equity E0 ($)",
        "col_b_comp": "Debt B0 ($)",
        "col_delta_col": "Delta / CR",
        "col_vega_col": "Vega (+1%)",
        "col_cs01_col": "CS01 (+1bp)",
        "var_plain": "Plain Convertible (No Call / No Put)",
        "var_call": "Callable Only",
        "var_put": "Puttable Only",
        "var_both": "Callable + Puttable",
        "plt_feat_title": "Payoff Profile Across Call & Put Structures",
        "plt_pol_title": "Optimal Node Policy Map (Active Structure) & Sample Stock Paths (Seed = {seed})",
        "plt_pol_x": "Time t (Years)",
        "plt_pol_y": "Stock Price S(t) ($)",
        "pol_hold": "Hold",
        "pol_vconv": "Voluntary Convert",
        "pol_fconv": "Forced Convert (Call)",
        "pol_ccall": "Cash Call",
        "pol_put": "Investor Put",
        "pol_path": "Sample Stock Paths",
        # Tab 3: Volatility & Credit Spread Sensitivity
        "t3_hdr": "Volatility (Vega) & Credit Spread (CS01) Sensitivity Analysis",
        "t3_plain_hdr": "Plain-Language Intuition: Long Equity Volatility, Short Credit Spread",
        "t3_plain_body": (
            "Higher stock volatility makes the embedded conversion option more valuable without hurting "
            "the bond floor, so convertible bond prices rise with sigma. Conversely, a wider credit spread "
            "discounts future cash coupons and principal more steeply, lowering the Bond Floor and reducing "
            "the convertible's value—especially when the stock price is low and debt component B dominates."
        ),
        "plt_vol_title": "Convertible Price vs Stock Volatility sigma",
        "plt_vol_x": "Stock Volatility sigma (%)",
        "plt_vol_y": "Price ($)",
        "plt_vol_plain": "Plain Convertible",
        "plt_vol_active": "Active Configuration",
        "plt_vol_cur": "Current sigma ({s:.0f}%)",
        "plt_spr_title": "Convertible Price & Bond Floor vs Credit Spread s",
        "plt_spr_x": "Credit Spread s (bps)",
        "plt_spr_bf": "Straight Bond Floor",
        "plt_spr_cur": "Current s ({s:.0f} bps)",
        "plt_hm_title": "Convertible Bond Price Heatmap: Stock Volatility vs Credit Spread ($)",
        "plt_hm_x": "Credit Spread s (bps)",
        "plt_hm_y": "Stock Volatility sigma (%)",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently verifies all four Lab Y mathematical requirements against "
            "closed-form straight-bond references, conversion parity asymptotes, and comparative statics."
        ),
        "ver_pass_banner": "All verification checks passed ({passed}/{total}).",
        "ver_warn_banner": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "ver_hybrid_note": (
            "Note: Because current stock price S0 (${s0:.1f}) sits far outside the balanced hybrid zone, "
            "Check 4 (volatility & spread monotonicity) was evaluated at balanced S = ${sv:.1f} so "
            "both equity optionality and credit-risky debt are active."
        ),
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Error / Margin",
        "col_crit": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1a_name": "1a. TF Tree Price >= max(Bond Floor, Conversion Value) [Plain CB]",
        "chk1b_name": "1b. Feature Ordering (Callable <= Plain <= Puttable) & TF Split (E + B == U)",
        "chk1_crit": "Margin >= 0 (within 1e-9)",
        "chk1b_crit": "Call <= Plain <= Put & |E+B-U| <= 1e-12",
        "chk2_name": "2. Price -> Straight Bond Floor as Stock Price S0 -> 0",
        "chk2_crit": "|U(0.01) - BF| <= {tol:.0e}",
        "chk3_name": "3. Price -> Conversion Value (CR * S0) as Stock Price S0 -> Large",
        "chk3_crit": "Rel Err(S=5000) <= {tol:.2f}% & monotone decay",
        "chk4a_name": "4a. Price Strictly Increases with Volatility sigma (10% -> 50%)",
        "chk4b_name": "4b. Price Strictly Decreases with Credit Spread s (0 -> 800 bps)",
        "chk4a_crit": "Every delta U(sigma) > 0",
        "chk4b_crit": "Every delta U(spread) < 0",
        "plt_ver_lim_title": "Verification: Asymptotic Limits (S0 -> 0 and S0 -> Large)",
        "plt_ver_lim_x": "Stock Price Scale Factor (log scale)",
        "plt_ver_lim_y": "Relative Error vs Limit (log scale)",
        "plt_ver_lim_low": "|U(S) - Bond Floor| / BF  (as S -> 0)",
        "plt_ver_lim_hi": "|U(S) - CR*S| / (CR*S)  (as S -> Large)",
        "plt_ver_mon_title": "Verification: Monotonicity in Volatility & Credit Spread",
        "plt_ver_mon_x": "Step Index Across Ladder (1 -> 5)",
        "plt_ver_mon_y": "Plain Convertible Price ($)",
        "plt_ver_mon_v": "Increasing sigma (10% -> 50%)",
        "plt_ver_mon_s": "Increasing Spread s (0 -> 800 bps)",
        "t4_lim_hdr": "Verification Detail: Low-Stock (S -> 0) & High-Stock (S -> Large) Ladders",
        "col_s_low": "Low S0 ($)",
        "col_u_low": "Tree U(S0) ($)",
        "col_err_bf": "|U - Bond Floor| ($)",
        "col_s_hi": "High S0 ($)",
        "col_u_hi": "Tree U(S0) ($)",
        "col_rel_par": "|U - CR*S0| / (CR*S0)",
        "t4_mon_hdr": "Verification Detail: Volatility & Credit Spread Monotonicity Ladders",
        "col_sig_lad": "Volatility sigma",
        "col_u_sig": "Price U(sigma) ($)",
        "col_d_sig": "Step delta ($)",
        "col_spr_lad": "Spread s (bps)",
        "col_u_spr": "Price U(s) ($)",
        "col_d_spr": "Step delta ($)",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Tsiveriotis-Fernandes Equations",
        "g1_hdr": "1. Bond Floor, Conversion Value & Premiums",
        "g1_body": (
            "The straight Bond Floor is the present value of all coupons and face redemption discounted "
            "at the risky rate r + s. Conversion Value (parity) is CR * S0. A plain convertible always "
            "trades at or above both values; the excess over max(Bond Floor, Parity) is the pure "
            "embedded option value."
        ),
        "g2_hdr": "2. Tsiveriotis-Fernandes (1998) Equity / Debt Split",
        "g2_body": (
            "At every tree node, continuation splits into an equity-linked piece E discounted at the "
            "risk-free rate r and a cash-only piece B discounted at r + s. Upon conversion, the bond "
            "becomes 100% equity (E = CR*S, B = 0); upon cash call, put, or maturity redemption, it "
            "becomes 100% cash (E = 0, B = cash payoff)."
        ),
        "g3_hdr": "3. Issuer Call & Investor Put Boundary Conditions",
        "g3_body": (
            "When an issuer calls at dirty call price K_call, rational holders force-convert if "
            "conversion value exceeds K_call, capping the issuer's liability at max(K_call, CR*S). "
            "When a put is active, holders can always redeem for dirty put price K_put, lifting the floor."
        ),
        "g4_hdr": "4. Asymptotic Regimes & Comparative Statics",
        "g4_body": (
            "As S0 -> 0, the conversion option expires worthless and the bond converges to the straight "
            "Bond Floor. As S0 -> infinity, equity dominates and U / (CR * S0) -> 1. Higher volatility "
            "lifts option value (Vega > 0), while wider credit spreads depress cash value B (CS01 < 0)."
        ),
    },
    "zh": {
        "app_title": "#29 · 可转换债券定价",
        "app_subtitle": (
            "基于 Tsiveriotis-Fernandes 二叉树拆解股性/债性成分并分别按无风险利率与含信用利差利率贴现，"
            "展示债底、转股价值与溢价率，支持可选赎回/回售条款、波动率与信用利差敏感性及数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_bond_hdr": "可转债合约条款",
        "sb_mkt_hdr": "股票与信用市场参数",
        "sb_feat_hdr": "可选赎回 (Call) 与回售 (Put) 条款",
        "sb_num_hdr": "二叉树与路径设置",
        "inp_face": "面值 F ($)",
        "inp_coupon": "年票面利率 (%)",
        "inp_freq": "每年付息次数",
        "inp_t": "到期期限 T（年）",
        "inp_cr": "转股比例 CR（股 / 每张债）",
        "inp_s0": "当前正股价格 S0 ($)",
        "inp_sigma": "正股年化波动率 sigma (%)",
        "inp_q": "正股股息率 q (%)",
        "inp_r": "无风险利率 r (%)",
        "inp_spread": "信用利差 s (bps)",
        "inp_call_on": "启用发行人赎回条款 (Call)",
        "inp_call_px": "净价赎回价格 ($)",
        "inp_call_prot": "硬赎回保护期（年）",
        "inp_put_on": "启用投资者回售条款 (Put)",
        "inp_put_px": "净价回售价格 ($)",
        "inp_put_start": "最早可回售时间（年）",
        "inp_n_steps": "二叉树步数 (N)",
        "inp_seed": "路径模拟随机种子（默认 42）",
        "help_cr": "每张可转债可转换的普通股股数（转股价格 = 面值 / 转股比例）。",
        "help_spread": "发行人相对无风险利率的信用利差，用于对纯现金/债性成分 B 贴现。",
        "help_call": "允许发行人在保护期后按赎回价提前赎回（若转股价值更高，持有人可强制转股）。",
        "help_put": "允许持有人在回售期按回售价将债券卖回给发行人，提供额外下行保护。",
        "help_seed": "固定种子（默认 42）确保决策区域图上的样本股价路径完全可复现。",
        "sb_conv_px_hint": "隐含转股价格：${k_conv:.2f} | 当前转股价值：${parity:.2f}",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_face_pos": "面值 F 必须严格大于 0。",
        "val_cr_pos": "转股比例 CR 必须严格大于 0。",
        "val_s0_pos": "当前正股价格 S0 必须严格大于 0。",
        "val_t_range": "到期期限 T 须位于 0.5 至 15.0 年之间。",
        "val_sigma_range": "正股波动率 sigma 须位于 1% 至 150% 之间。",
        "val_spread_nonneg": "信用利差不能为负数。",
        "val_steps_min": "二叉树步数 N 至少为 20。",
        "val_call_put_px": "赎回价格必须严格大于 0，回售价格不能为负数。",
        "val_call_lt_put": (
            "同时启用赎回与回售条款时，赎回价格 (${cpx:.2f}) 不能严格低于回售价格 (${ppx:.2f})。"
        ),
        "warn_call_below_bf": (
            "当前赎回价格 (${cpx:.2f}) 低于不可赎回纯债底 (${bf:.2f})，发行人提前赎回会将含权转债压低至纯债底下方。"
        ),
        "warn_high_q": (
            "当前正股股息率 q ({q:.1f}%) 高于债券票息率 ({c:.1f}%)：高股价区域主动提前转股将变得有利可图。"
        ),
        # KPI strip
        "kpi_cb_px": "可转债理论价格",
        "kpi_cb_split": "股性 E = ${e:.2f} | 债性 B = ${b:.2f}",
        "kpi_bf": "纯债价值（债底）",
        "kpi_bf_delta": "纯债溢价率：{prem:+.1f}% (+${dlr:.2f})",
        "kpi_parity": "转股价值（平价）",
        "kpi_parity_delta": "转股溢价率：{prem:+.1f}% (+${dlr:.2f})",
        "kpi_delta": "可转债 Delta / Vega",
        "kpi_delta_sub": "Vega = {vega:+.2f} | CS01 = {cs01:+.3f}",
        # Tabs
        "tab_val": "1. TF 估值与收益形态",
        "tab_feat": "2. 赎回与回售条款",
        "tab_sens": "3. 波动率与信用利差",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: TF Valuation & Profile
        "t1_hdr": "Tsiveriotis-Fernandes 二叉树估值与股债混合形态",
        "t1_plain_hdr": "通俗理解：为什么要把可转债拆成「无风险股性」与「含违约风险债性」？",
        "t1_plain_body": (
            "可转债兼具「下跌有债底保护、上涨跟正股腾飞」的非对称特征。Tsiveriotis 与 Fernandes (1998) "
            "指出：转股交付的是公司自家股票，不存在现金违约风险，因此股性部分 E 应按无风险利率 r 贴现；"
            "而票息与到期还本属于现金偿付义务，存在信用违约风险，因此债性/纯现金部分 B 应按含信用利差利率 "
            "r + s 贴现。二叉树每一步将总价值 U 拆为 E + B 分别逆向贴现。"
        ),
        "t1_tbl_hdr": "可转债估值、溢价指标与风险希腊值汇总",
        "col_metric": "指标",
        "col_value": "数值",
        "col_notes": "含义说明",
        "row_cb_px": "可转债理论全价 (U0 = E0 + B0)",
        "note_cb_px": "Tsiveriotis-Fernandes 二叉树计算所得公允价格",
        "row_e0": "TF 股性成分 (E0)",
        "note_e0": "预期最终以股票交付的部分（按无风险利率 r 贴现）",
        "row_b0": "TF 债性 / 纯现金成分 (B0)",
        "note_b0": "预期以现金票息或还本交付的部分（按 r + s 贴现）",
        "row_bf": "纯债底线 (BF0)",
        "note_bf": "剔除转股权后同条款普通信用债的解析现值（按 r + s 贴现）",
        "row_parity": "转股价值 / 平价 (CR * S0)",
        "note_parity": "今日立即全部转股对应的正股市值",
        "row_conv_prem": "转股溢价",
        "note_conv_prem": "转债价格高于立即转股价值的金额与百分比",
        "row_inv_prem": "纯债溢价（相对债底）",
        "note_inv_prem": "转债价格高于纯债底的部分，衡量正股暴跌时的理论下行空间",
        "row_opt_val": "内嵌期权纯时间价值",
        "note_opt_val": "U0 减去 max(债底, 转股价值)：体现非对称凸性溢价",
        "row_delta": "Delta (dU / dS) 与平价 Delta",
        "note_delta": "正股每涨 $1 时转债价格变动（及占转股比例 CR 的百分比）",
        "row_gamma": "Gamma (d2U / dS2)",
        "note_gamma": "价格凸性：在转股价附近的平衡型区间达到峰值",
        "row_vega": "Vega（每 +1% 波动率）",
        "note_vega": "正股波动率上升 1 个百分点时的转债美元涨幅",
        "row_cs01": "信用利差 CS01（每 +1 bp 利差）",
        "note_cs01": "发行人信用利差走阔 1 个基点时的转债价格变动",
        "row_dv01": "无风险利率 DV01（每 +1 bp 利率）",
        "note_dv01": "无风险利率上升 1 个基点时的转债价格变动",
        "plt_prof_title": "可转债价格形态 vs 正股价格 S",
        "plt_prof_x": "正股价格 S ($)",
        "plt_prof_y": "债券价值 ($)",
        "plt_prof_cb": "可转债价格 U(S)",
        "plt_prof_bf": "纯债底 (${bf:.1f})",
        "plt_prof_par": "转股价值 (CR * S)",
        "plt_prof_cur": "当前 S0 (${s0:.1f})",
        "plt_prof_prem": "内嵌期权溢价",
        "plt_tf_title": "Tsiveriotis-Fernandes 拆解：股性 (E) 与债性 (B) 随 S 变化",
        "plt_tf_y": "成分价值 ($)",
        "plt_tf_e": "股性成分 E(S) [按 r 贴现]",
        "plt_tf_b": "债性成分 B(S) [按 r + s 贴现]",
        "plt_tf_tot": "可转债总价 U(S) = E + B",
        "plt_grk_title": "不同正股区间下的可转债 Delta 与 Gamma",
        "plt_grk_y1": "标准化 Delta (Delta / CR)",
        "plt_grk_y2": "Gamma (d2U / dS2)",
        "plt_grk_d": "Delta / CR（0 = 偏债型，1 = 偏股型）",
        "plt_grk_g": "Gamma（凸性）",
        # Tab 2: Call & Put Features
        "t2_hdr": "内嵌发行人赎回 (Call) 与投资者回售 (Put) 条款",
        "t2_plain_hdr": "通俗理解：赎回与回售条款如何在发行人与投资者之间重新分配价值？",
        "t2_plain_body": (
            "发行人赎回权允许公司在保护期满后按赎回价提前买回债券；若此时转股价值高于赎回价，持有人会被迫"
            "「强制转股」，提前丧失未来债底保护，从而压低转债价值。投资者回售权则赋予持有人按回售价把债券"
            "卖回公司的权利，抬高了下行底线，从而提升转债价值。"
        ),
        "t2_tbl_hdr": "四类条款结构横向对比（赎回 = ${cpx:.0f} / {cpr:.1f}年后，回售 = ${ppx:.0f} / {pst:.1f}年后）",
        "col_variant": "可转债结构",
        "col_px": "理论价格 ($)",
        "col_diff_plain": "较基础转债 ($)",
        "col_e_comp": "股性 E0 ($)",
        "col_b_comp": "债性 B0 ($)",
        "col_delta_col": "Delta / CR",
        "col_vega_col": "Vega (+1%)",
        "col_cs01_col": "CS01 (+1bp)",
        "var_plain": "基础可转债（无赎回 / 无回售）",
        "var_call": "仅含发行人赎回 (Callable)",
        "var_put": "仅含投资者回售 (Puttable)",
        "var_both": "同时含赎回与回售 (Call + Put)",
        "plt_feat_title": "四种赎回/回售条款结构下的价格曲线对比",
        "plt_pol_title": "当前条款格点最优决策区域图与样本股价路径（种子 = {seed}）",
        "plt_pol_x": "时间 t（年）",
        "plt_pol_y": "正股价格 S(t) ($)",
        "pol_hold": "继续持有",
        "pol_vconv": "主动转股",
        "pol_fconv": "触发赎回-强制转股",
        "pol_ccall": "现金赎回",
        "pol_put": "投资者回售",
        "pol_path": "样本股价路径",
        # Tab 3: Volatility & Credit Spread Sensitivity
        "t3_hdr": "正股波动率 (Vega) 与信用利差 (CS01) 敏感性分析",
        "t3_plain_hdr": "通俗理解：做多股票波动率，做空信用利差",
        "t3_plain_body": (
            "更高的正股波动率提升内嵌转股看涨期权的价值且不损伤债底，因此可转债价格随 sigma 上升。"
            "相反，信用利差走阔会压低未来现金票息和本金的贴现值，直接拉低债底与转债价格——尤其在正股低迷、"
            "债性成分 B 占主导时影响最显著。"
        ),
        "plt_vol_title": "可转债价格随正股波动率 sigma 变化",
        "plt_vol_x": "正股年化波动率 sigma (%)",
        "plt_vol_y": "价格 ($)",
        "plt_vol_plain": "基础可转债",
        "plt_vol_active": "当前配置",
        "plt_vol_cur": "当前波动率 ({s:.0f}%)",
        "plt_spr_title": "可转债价格与纯债底随信用利差 s 变化",
        "plt_spr_x": "信用利差 s (bps)",
        "plt_spr_bf": "纯债底",
        "plt_spr_cur": "当前利差 ({s:.0f} bps)",
        "plt_hm_title": "可转债价格二维热力图：波动率 vs 信用利差 ($)",
        "plt_hm_x": "信用利差 s (bps)",
        "plt_hm_y": "正股波动率 sigma (%)",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab Y 的四项核心数学性质，对照解析纯债底、转股平价极限与比较静态单调性，"
            "完整展示参考值、计算值与误差指标。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "ver_hybrid_note": (
            "提示：由于当前股价 S0 (${s0:.1f}) 远离平衡型股债混合区间，验证项 4（波动率与信用利差单调性）"
            "在平衡股价 S = ${sv:.1f} 处评估，以确保股性期权与信用债性均处于激活状态。"
        ),
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "误差 / 裕度",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1a_name": "1a. TF 二叉树价格 >= max(纯债底, 转股价值) [基础转债]",
        "chk1b_name": "1b. 条款排序 (可赎回 <= 基础 <= 可回售) 与 TF 拆解 (E + B == U)",
        "chk1_crit": "裕度 >= 0（容差 1e-9）",
        "chk1b_crit": "Call <= Plain <= Put 且 |E+B-U| <= 1e-12",
        "chk2_name": "2. 正股价格 S0 -> 0 时可转债价格收敛至纯债底",
        "chk2_crit": "|U(0.01) - 债底| <= {tol:.0e}",
        "chk3_name": "3. 正股价格 S0 -> 极大时价格收敛至转股价值 (CR * S0)",
        "chk3_crit": "相对误差(S=5000) <= {tol:.2f}% 且单调收敛",
        "chk4a_name": "4a. 价格随波动率 sigma 严格递增 (10% -> 50%)",
        "chk4b_name": "4b. 价格随信用利差 s 严格递减 (0 -> 800 bps)",
        "chk4a_crit": "每步 delta U(sigma) > 0",
        "chk4b_crit": "每步 delta U(spread) < 0",
        "plt_ver_lim_title": "验证：极端股价渐近收敛（S0 -> 0 与 S0 -> 极大）",
        "plt_ver_lim_x": "正股价格缩放倍数（对数坐标）",
        "plt_ver_lim_y": "相对极限误差（对数坐标）",
        "plt_ver_lim_low": "|U(S) - 纯债底| / 纯债底（S -> 0）",
        "plt_ver_lim_hi": "|U(S) - CR*S| / (CR*S)（S -> 极大）",
        "plt_ver_mon_title": "验证：波动率递增与信用利差递减单调性",
        "plt_ver_mon_x": "检验阶梯步序 (1 -> 5)",
        "plt_ver_mon_y": "基础可转债价格 ($)",
        "plt_ver_mon_v": "波动率上升 (10% -> 50%)",
        "plt_ver_mon_s": "信用利差上升 (0 -> 800 bps)",
        "t4_lim_hdr": "验证明细：低股价 (S -> 0) 与高股价 (S -> 极大) 收敛阶梯表",
        "col_s_low": "低股价 S0 ($)",
        "col_u_low": "二叉树 U(S0) ($)",
        "col_err_bf": "|U - 债底| ($)",
        "col_s_hi": "高股价 S0 ($)",
        "col_u_hi": "二叉树 U(S0) ($)",
        "col_rel_par": "|U - CR*S0| / (CR*S0)",
        "t4_mon_hdr": "验证明细：波动率与信用利差单调性阶梯表",
        "col_sig_lad": "波动率 sigma",
        "col_u_sig": "价格 U(sigma) ($)",
        "col_d_sig": "步进增量 ($)",
        "col_spr_lad": "信用利差 s (bps)",
        "col_u_spr": "价格 U(s) ($)",
        "col_d_spr": "步进增量 ($)",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与 Tsiveriotis-Fernandes 核心公式",
        "g1_hdr": "1. 纯债底、转股价值与溢价率",
        "g1_body": (
            "纯债底是将所有未来票息与到期本金按含信用利差利率 r + s 贴现的现值；转股价值（平价）为 CR * S0。"
            "基础可转债价格恒大于等于两者较大值，超出部分即为纯内嵌期权时间价值。"
        ),
        "g2_hdr": "2. Tsiveriotis-Fernandes (1998) 股债双轨贴现模型",
        "g2_body": (
            "在二叉树每个节点上，继续持有的价值拆为按无风险利率 r 贴现的股性成分 E 与按 r + s 贴现的"
            "债性成分 B。一旦转股则完全变为股性 (E = CR*S, B = 0)；一旦现金赎回、回售或到期还本则完全变为债性 "
            "(E = 0, B = 现金收益)。"
        ),
        "g3_hdr": "3. 发行人赎回与投资者回售边界条件",
        "g3_body": (
            "发行人按全价 K_call 发出赎回时，理性持有人会在转股价值高于 K_call 时强制转股，因此发行人"
            "支付上限为 max(K_call, CR*S)。投资者回售激活时，持有人可按全价 K_put 卖回债券，抬升底线。"
        ),
        "g4_hdr": "4. 渐近极限与比较静态规律",
        "g4_body": (
            "当 S0 -> 0 时转股期权归零，转债价格严格收敛于纯债底；当 S0 -> 无穷大时股性主导，U / (CR * S0) -> 1。"
            "正股波动率上升提高期权价值 (Vega > 0)，信用利差扩大压低现金成分 B (CS01 < 0)。"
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
# 3. Core Tsiveriotis-Fernandes (1998) Convertible Bond Engine (Pure NumPy)
# =============================================================================

def build_coupon_schedule(maturity: float, freq: int) -> list[float]:
    """Return strictly positive sorted coupon payment times ending at maturity T."""
    step = 1.0 / float(freq)
    times: list[float] = []
    t_cur = maturity
    while t_cur > 1e-9:
        times.append(t_cur)
        t_cur -= step
    times.reverse()
    return times


def analytic_straight_bond_floor(
    face: float,
    coupon_rate: float,
    freq: int,
    maturity: float,
    r: float,
    spread: float,
) -> float:
    """Closed-form straight risky bond value discounted at continuous rate r + spread."""
    rc = r + spread
    cpn = face * (coupon_rate / float(freq))
    times = build_coupon_schedule(maturity, freq)
    pv = face * math.exp(-rc * maturity)
    for tk in times:
        pv += cpn * math.exp(-rc * tk)
    return pv


def _accrued_interest_at(t_now: float, coupon_times: list[float], cpn_amt: float, freq: int) -> float:
    """Linear accrued interest between the previous and next coupon dates (0 on coupon date)."""
    if cpn_amt <= 0.0 or t_now <= 1e-12:
        return 0.0
    period = 1.0 / float(freq)
    t_prev = 0.0
    t_next = coupon_times[0] if coupon_times else period
    for tk in coupon_times:
        if abs(t_now - tk) <= 1e-9:
            return 0.0
        if tk > t_now:
            t_next = tk
            break
        t_prev = tk
    span = max(t_next - t_prev, 1e-9)
    frac = max(0.0, min(1.0, (t_now - t_prev) / span))
    return cpn_amt * frac


def price_convertible_tf(
    s0: float,
    face: float,
    coupon_rate: float,
    freq: int,
    maturity: float,
    conv_ratio: float,
    r: float,
    q: float,
    sigma: float,
    spread: float,
    n_steps: int,
    callable_flag: bool = False,
    call_price: float = 115.0,
    call_prot: float = 2.0,
    puttable_flag: bool = False,
    put_price: float = 95.0,
    put_start: float = 2.0,
    return_policy: bool = False,
) -> dict[str, Any]:
    """Price a convertible bond using the Tsiveriotis-Fernandes (1998) binomial tree.

    Splits value U = E + B:
      - E (equity component) discounted at risk-free rate r
      - B (cash / debt component) discounted at risky rate r + spread
    """
    dt = maturity / float(n_steps)
    sqrt_dt = math.sqrt(dt)
    drift = (r - q - 0.5 * sigma * sigma) * dt
    step_s = sigma * sqrt_dt
    u = math.exp(drift + step_s)
    d = math.exp(drift - step_s)
    p = (math.exp((r - q) * dt) - d) / max(u - d, 1e-15)
    p = max(0.0, min(1.0, p))

    disc_rf = math.exp(-r * dt)
    disc_rc = math.exp(-(r + spread) * dt)

    # Map exact coupon schedule to tree steps with exact PV adjustment so S -> 0 matches analytic BF
    cpn_amt = face * (coupon_rate / float(freq))
    coupon_times = build_coupon_schedule(maturity, freq)
    step_coupons = np.zeros(n_steps + 1, dtype=float)
    for tk in coupon_times:
        idx_k = min(n_steps, max(1, int(round(tk / dt))))
        # Adjust cash flow for any sub-step rounding so PV at t=0 equals cpn_amt * exp(-(r+s)*tk)
        step_coupons[idx_k] += cpn_amt * math.exp((r + spread) * (idx_k * dt - tk))

    # Terminal layer i = N
    j_n = np.arange(n_steps + 1, dtype=float)
    s_n = s0 * np.exp(n_steps * drift + (2.0 * j_n - n_steps) * step_s)
    conv_n = conv_ratio * s_n
    redemp_n = face + step_coupons[n_steps]

    conv_mask_n = conv_n >= redemp_n
    e_vals = np.where(conv_mask_n, conv_n, 0.0)
    b_vals = np.where(conv_mask_n, 0.0, redemp_n)

    # Policy map storage (codes: 0=Hold, 1=VolConvert, 2=ForcedConvert, 3=CashCall, 4=Put)
    pol_t: list[float] = []
    pol_s: list[float] = []
    pol_c: list[int] = []
    t_stride = max(1, n_steps // 36)

    for i in range(n_steps - 1, -1, -1):
        t_cur = i * dt
        j_i = np.arange(i + 1, dtype=float)
        s_i = s0 * np.exp(i * drift + (2.0 * j_i - i) * step_s)
        conv_i = conv_ratio * s_i
        cpn_i = step_coupons[i]

        # Tsiveriotis-Fernandes dual-rate continuation discounting
        e_cont = disc_rf * (p * e_vals[1:] + (1.0 - p) * e_vals[:-1])
        b_cont = disc_rc * (p * b_vals[1:] + (1.0 - p) * b_vals[:-1]) + cpn_i
        u_cur = e_cont + b_cont

        e_new = e_cont.copy()
        b_new = b_cont.copy()
        codes = np.zeros(i + 1, dtype=int)

        ai_i = cpn_i if cpn_i > 0.0 else _accrued_interest_at(t_cur, coupon_times, cpn_amt, freq)

        # 1. Optional Investor Put (holder right -> lifts floor)
        if puttable_flag and (t_cur >= put_start - 1e-9):
            dirty_put = put_price + ai_i
            put_mask = dirty_put > u_cur + 1e-12
            if np.any(put_mask):
                u_cur = np.where(put_mask, dirty_put, u_cur)
                e_new = np.where(put_mask, 0.0, e_new)
                b_new = np.where(put_mask, dirty_put, b_new)
                codes = np.where(put_mask, 4, codes)

        # 2. Optional Issuer Call (issuer right -> caps value, holder may force-convert)
        if callable_flag and (t_cur >= call_prot - 1e-9):
            dirty_call = call_price + ai_i
            call_mask = u_cur > dirty_call + 1e-12
            if np.any(call_mask):
                force_conv = call_mask & (conv_i >= dirty_call)
                cash_call = call_mask & (~force_conv)
                u_cur = np.where(force_conv, conv_i, np.where(cash_call, dirty_call, u_cur))
                e_new = np.where(force_conv, conv_i, np.where(cash_call, 0.0, e_new))
                b_new = np.where(force_conv, 0.0, np.where(cash_call, dirty_call, b_new))
                codes = np.where(force_conv, 2, np.where(cash_call, 3, codes))

        # 3. Voluntary Conversion (holder right -> always >= conversion parity)
        vconv_mask = conv_i > u_cur + 1e-12
        if np.any(vconv_mask):
            u_cur = np.where(vconv_mask, conv_i, u_cur)
            e_new = np.where(vconv_mask, conv_i, e_new)
            b_new = np.where(vconv_mask, 0.0, b_new)
            codes = np.where(vconv_mask, 1, codes)

        e_vals = e_new
        b_vals = b_new

        if return_policy and (i % t_stride == 0 or i == 0):
            n_stride = max(1, (i + 1) // 42)
            for idx_n in range(0, i + 1, n_stride):
                pol_t.append(t_cur)
                pol_s.append(float(s_i[idx_n]))
                pol_c.append(int(codes[idx_n]))

    e0 = float(e_vals[0])
    b0 = float(b_vals[0])
    u0 = e0 + b0

    out: dict[str, Any] = {
        "price": u0,
        "equity_comp": e0,
        "debt_comp": b0,
        "split_err": abs((e0 + b0) - u0),
        "p_up": p,
        "u_fac": u,
        "d_fac": d,
    }
    if return_policy:
        out["policy_t"] = np.asarray(pol_t, dtype=float)
        out["policy_s"] = np.asarray(pol_s, dtype=float)
        out["policy_code"] = np.asarray(pol_c, dtype=int)
    return out


def compute_cb_greeks(
    s0: float,
    face: float,
    coupon_rate: float,
    freq: int,
    maturity: float,
    conv_ratio: float,
    r: float,
    q: float,
    sigma: float,
    spread: float,
    n_steps: int,
    callable_flag: bool,
    call_price: float,
    call_prot: float,
    puttable_flag: bool,
    put_price: float,
    put_start: float,
) -> dict[str, float]:
    """Compute central finite-difference Delta, Gamma, Vega (+1%), CS01 (+1bp), DV01 (+1bp)."""
    base = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]

    ds = max(0.01 * s0, 0.25)
    u_sp = price_convertible_tf(
        s0 + ds, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    u_sm = price_convertible_tf(
        max(s0 - ds, 1e-4), face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    delta = (u_sp - u_sm) / (2.0 * ds)
    gamma = (u_sp - 2.0 * base + u_sm) / (ds * ds)

    dsig = 0.01
    u_vp = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma + dsig, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    sig_dn = max(0.005, sigma - dsig)
    u_vm = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sig_dn, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    vega_1pct = (u_vp - u_vm) / ((sigma + dsig - sig_dn) / 0.01)

    dspr = 0.0005  # 5 bps central bump scaled to +1 bp
    u_cp = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread + dspr, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    spr_dn = max(0.0, spread - dspr)
    u_cm = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spr_dn, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    cs01 = (u_cp - u_cm) / max((spread + dspr - spr_dn) * 10000.0, 1e-9)

    dr = 0.0005
    u_rp = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r + dr, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    u_rm = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r - dr, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )["price"]
    dv01 = (u_rp - u_rm) / (2.0 * dr * 10000.0)

    return {
        "delta": delta,
        "parity_delta": delta / max(conv_ratio, 1e-12),
        "gamma": gamma,
        "vega_1pct": vega_1pct,
        "cs01": cs01,
        "dv01": dv01,
    }


@st.cache_data(show_spinner=False)
def simulate_stock_paths(
    s0: float,
    r: float,
    q: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Seed-fixed risk-neutral GBM stock trajectories for policy-map visualization."""
    rng = np.random.default_rng(int(seed))
    dt = maturity / float(n_steps)
    drift = (r - q - 0.5 * sigma * sigma) * dt
    vol_s = sigma * math.sqrt(dt)
    z = rng.standard_normal((n_steps, n_paths))
    log_s = np.zeros((n_steps + 1, n_paths), dtype=float)
    log_s[1:] = np.cumsum(drift + vol_s * z, axis=0)
    return np.linspace(0.0, maturity, n_steps + 1), s0 * np.exp(log_s)


# =============================================================================
# 4. Cached Curves, Heatmap & Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def compute_profile_curves(
    face: float,
    coupon_rate: float,
    freq: int,
    maturity: float,
    conv_ratio: float,
    r: float,
    q: float,
    sigma: float,
    spread: float,
    n_steps: int,
    s_min: float,
    s_max: float,
    callable_flag: bool,
    call_price: float,
    call_prot: float,
    puttable_flag: bool,
    put_price: float,
    put_start: float,
) -> dict[str, Any]:
    """Compute payoff, TF split, Delta/Gamma, and feature curves across stock prices."""
    s_grid = np.linspace(s_min, s_max, 36)
    n_fast = min(n_steps, 80)

    u_act, e_act, b_act = [], [], []
    u_plain, u_call, u_put, u_both = [], [], [], []
    for sv in s_grid:
        sf = float(sv)
        res_a = price_convertible_tf(
            sf, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_fast,
            callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
        )
        u_act.append(res_a["price"])
        e_act.append(res_a["equity_comp"])
        b_act.append(res_a["debt_comp"])

        u_plain.append(
            price_convertible_tf(
                sf, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_fast,
                False, call_price, call_prot, False, put_price, put_start,
            )["price"]
        )
        u_call.append(
            price_convertible_tf(
                sf, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_fast,
                True, call_price, call_prot, False, put_price, put_start,
            )["price"]
        )
        u_put.append(
            price_convertible_tf(
                sf, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_fast,
                False, call_price, call_prot, True, put_price, put_start,
            )["price"]
        )
        u_both.append(
            price_convertible_tf(
                sf, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_fast,
                True, call_price, call_prot, True, put_price, put_start,
            )["price"]
        )

    u_act_arr = np.asarray(u_act, dtype=float)
    deltas = np.gradient(u_act_arr, s_grid)
    gammas = np.gradient(deltas, s_grid)

    return {
        "s_grid": s_grid,
        "u_act": u_act_arr,
        "e_act": np.asarray(e_act, dtype=float),
        "b_act": np.asarray(b_act, dtype=float),
        "u_plain": np.asarray(u_plain, dtype=float),
        "u_call": np.asarray(u_call, dtype=float),
        "u_put": np.asarray(u_put, dtype=float),
        "u_both": np.asarray(u_both, dtype=float),
        "parity_delta": deltas / max(conv_ratio, 1e-12),
        "gammas": gammas,
    }


@st.cache_data(show_spinner=False)
def compute_vol_spread_grid(
    s0: float,
    face: float,
    coupon_rate: float,
    freq: int,
    maturity: float,
    conv_ratio: float,
    r: float,
    q: float,
    sigma: float,
    spread: float,
    n_steps: int,
    callable_flag: bool,
    call_price: float,
    call_prot: float,
    puttable_flag: bool,
    put_price: float,
    put_start: float,
) -> dict[str, Any]:
    """Compute 1D vol/spread curves and 2D (vol x spread) price heatmap."""
    n_fast = min(n_steps, 70)
    vol_vals = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60], dtype=float)
    spr_vals = np.array([0.0, 0.01, 0.025, 0.05, 0.08, 0.12], dtype=float)

    u_vs_vol_plain = [
        price_convertible_tf(
            s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, float(v), spread, n_fast, False
        )["price"]
        for v in vol_vals
    ]
    u_vs_vol_act = [
        price_convertible_tf(
            s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, float(v), spread, n_fast,
            callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
        )["price"]
        for v in vol_vals
    ]
    u_vs_spr_plain = [
        price_convertible_tf(
            s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, float(sp), n_fast, False
        )["price"]
        for sp in spr_vals
    ]
    u_vs_spr_act = [
        price_convertible_tf(
            s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, float(sp), n_fast,
            callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
        )["price"]
        for sp in spr_vals
    ]
    bf_vs_spr = [
        analytic_straight_bond_floor(face, coupon_rate, freq, maturity, r, float(sp))
        for sp in spr_vals
    ]

    heat = np.empty((len(vol_vals), len(spr_vals)), dtype=float)
    for iv, v in enumerate(vol_vals):
        for js, sp in enumerate(spr_vals):
            heat[iv, js] = price_convertible_tf(
                s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, float(v), float(sp), n_fast,
                callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
            )["price"]

    return {
        "vol_vals": vol_vals,
        "spr_vals": spr_vals,
        "u_vs_vol_plain": u_vs_vol_plain,
        "u_vs_vol_act": u_vs_vol_act,
        "u_vs_spr_plain": u_vs_spr_plain,
        "u_vs_spr_act": u_vs_spr_act,
        "bf_vs_spr": bf_vs_spr,
        "heat": heat,
    }


@st.cache_data(show_spinner=False)
def run_verification_suite(
    s0: float,
    face: float,
    coupon_rate: float,
    freq: int,
    maturity: float,
    conv_ratio: float,
    r: float,
    q: float,
    sigma: float,
    spread: float,
    n_steps: int,
    call_price: float,
    call_prot: float,
    put_price: float,
    put_start: float,
) -> dict[str, Any]:
    """Independently run all four Lab Y verification checks."""
    bf = analytic_straight_bond_floor(face, coupon_rate, freq, maturity, r, spread)
    k_conv = face / conv_ratio
    parity = conv_ratio * s0

    # 1. Lower bound & feature ordering
    res_plain = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps, False
    )
    res_call = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps,
        True, call_price, call_prot, False, put_price, put_start,
    )
    res_put = price_convertible_tf(
        s0, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps,
        False, call_price, call_prot, True, put_price, put_start,
    )

    # 2. S0 -> 0 straight bond limit
    low_scales = [0.50, 0.20, 0.05, 0.01, 0.0001]
    low_rows: list[dict[str, float]] = []
    for sc in low_scales:
        s_lo = sc * k_conv
        u_lo = price_convertible_tf(
            s_lo, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps, False
        )["price"]
        low_rows.append(
            {
                "scale": sc,
                "s0": s_lo,
                "price": u_lo,
                "abs_err": abs(u_lo - bf),
                "rel_err": abs(u_lo - bf) / max(bf, 1e-12),
            }
        )

    # 3. S0 -> large conversion value limit
    hi_scales = [1.5, 3.0, 6.0, 15.0, 50.0]
    hi_rows: list[dict[str, float]] = []
    for sc in hi_scales:
        s_hi = sc * k_conv
        par_hi = conv_ratio * s_hi
        u_hi = price_convertible_tf(
            s_hi, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, spread, n_steps, False
        )["price"]
        hi_rows.append(
            {
                "scale": sc,
                "s0": s_hi,
                "parity": par_hi,
                "price": u_hi,
                "abs_err": abs(u_hi - par_hi),
                "rel_err": abs(u_hi - par_hi) / max(par_hi, 1e-12),
            }
        )

    # 4. Monotonicity in volatility (increasing) & credit spread (decreasing)
    used_hybrid_s = (s0 < 0.35 * k_conv) or (s0 > 1.80 * k_conv)
    s_mon = 0.85 * k_conv if used_hybrid_s else s0

    vol_ladder = [0.10, 0.20, 0.30, 0.40, 0.50]
    vol_prices = [
        price_convertible_tf(
            s_mon, face, coupon_rate, freq, maturity, conv_ratio, r, q, vv, spread, n_steps, False
        )["price"]
        for vv in vol_ladder
    ]
    spr_ladder = [0.000, 0.010, 0.025, 0.050, 0.080]
    spr_prices = [
        price_convertible_tf(
            s_mon, face, coupon_rate, freq, maturity, conv_ratio, r, q, sigma, sp, n_steps, False
        )["price"]
        for sp in spr_ladder
    ]

    return {
        "bf": bf,
        "parity": parity,
        "res_plain": res_plain,
        "res_call": res_call,
        "res_put": res_put,
        "low_rows": low_rows,
        "hi_rows": hi_rows,
        "used_hybrid_s": used_hybrid_s,
        "s_mon": s_mon,
        "vol_ladder": vol_ladder,
        "vol_prices": vol_prices,
        "spr_ladder": spr_ladder,
        "spr_prices": spr_prices,
    }


# =============================================================================
# 5. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    face: float,
    conv_ratio: float,
    s0: float,
    maturity: float,
    sigma: float,
    spread: float,
    n_steps: int,
    callable_flag: bool,
    call_price: float,
    puttable_flag: bool,
    put_price: float,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty if all inputs are valid)."""
    errs: list[str] = []
    if face <= 0.0:
        errs.append(t["val_face_pos"])
    if conv_ratio <= 0.0:
        errs.append(t["val_cr_pos"])
    if s0 <= 0.0:
        errs.append(t["val_s0_pos"])
    if maturity < 0.5 or maturity > 15.0:
        errs.append(t["val_t_range"])
    if sigma < 0.01 or sigma > 1.50:
        errs.append(t["val_sigma_range"])
    if spread < 0.0:
        errs.append(t["val_spread_nonneg"])
    if n_steps < 20:
        errs.append(t["val_steps_min"])
    if call_price <= 0.0 or put_price < 0.0:
        errs.append(t["val_call_put_px"])
    if callable_flag and puttable_flag and call_price < put_price:
        errs.append(t["val_call_lt_put"].format(cpx=call_price, ppx=put_price))
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


# =============================================================================
# 6. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#29 · Convertible Bonds", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab29::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Bond Terms
    st.sidebar.markdown(f"### {t['sb_bond_hdr']}")
    face = st.sidebar.number_input(t["inp_face"], min_value=10.0, max_value=10000.0, step=10.0, key="flab::w::lab29::face")
    coupon_pct = st.sidebar.slider(t["inp_coupon"], min_value=0.0, max_value=12.0, step=0.25, key="flab::w::lab29::coupon_pct")
    freq = st.sidebar.selectbox(t["inp_freq"], options=[1, 2], key="flab::w::lab29::freq")
    maturity = st.sidebar.slider(t["inp_t"], min_value=1.0, max_value=10.0, step=0.5, key="flab::w::lab29::maturity")
    conv_ratio = st.sidebar.number_input(
        t["inp_cr"], min_value=0.05, max_value=100.0, step=0.05, format="%.2f", help=t["help_cr"], key="flab::w::lab29::conv_ratio"
    )

    # Sidebar: Equity & Credit Market
    st.sidebar.markdown(f"### {t['sb_mkt_hdr']}")
    s0 = st.sidebar.number_input(t["inp_s0"], min_value=1.0, max_value=5000.0, step=5.0, key="flab::w::lab29::s0")
    k_conv = face / max(conv_ratio, 1e-9)
    st.sidebar.caption(t["sb_conv_px_hint"].format(k_conv=k_conv, parity=conv_ratio * s0))
    sigma_pct = st.sidebar.slider(t["inp_sigma"], min_value=5.0, max_value=90.0, step=1.0, key="flab::w::lab29::sigma_pct")
    q_pct = st.sidebar.slider(t["inp_q"], min_value=0.0, max_value=8.0, step=0.25, key="flab::w::lab29::q_pct")
    r_pct = st.sidebar.slider(t["inp_r"], min_value=0.0, max_value=10.0, step=0.25, key="flab::w::lab29::r_pct")
    spread_bps = st.sidebar.slider(
        t["inp_spread"], min_value=0.0, max_value=1000.0, step=25.0, help=t["help_spread"], key="flab::w::lab29::spread_bps"
    )

    # Sidebar: Optional Call & Put Features
    st.sidebar.markdown(f"### {t['sb_feat_hdr']}")
    callable_flag = st.sidebar.checkbox(t["inp_call_on"], help=t["help_call"], key="flab::w::lab29::callable_flag")
    call_price = st.sidebar.number_input(
        t["inp_call_px"], min_value=10.0, max_value=10000.0, step=5.0, key="flab::w::lab29::call_price"
    )
    call_prot = st.sidebar.slider(
        t["inp_call_prot"], min_value=0.0, max_value=float(maturity), value=min(2.0, float(maturity)), step=0.5, key="flab::w::lab29::call_prot"
    )
    puttable_flag = st.sidebar.checkbox(t["inp_put_on"], help=t["help_put"], key="flab::w::lab29::puttable_flag")
    put_price = st.sidebar.number_input(
        t["inp_put_px"], min_value=0.0, max_value=10000.0, step=5.0, key="flab::w::lab29::put_price"
    )
    put_start = st.sidebar.slider(
        t["inp_put_start"], min_value=0.0, max_value=float(maturity), value=min(2.0, float(maturity)), step=0.5, key="flab::w::lab29::put_start"
    )

    # Sidebar: Numerical Settings
    st.sidebar.markdown(f"### {t['sb_num_hdr']}")
    n_steps = st.sidebar.slider(t["inp_n_steps"], min_value=40, max_value=300, step=20, key="flab::w::lab29::n_steps")
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab29::seed"
    )

    coupon_rate = coupon_pct / 100.0
    sigma = sigma_pct / 100.0
    q = q_pct / 100.0
    r = r_pct / 100.0
    spread = spread_bps / 10000.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Input validation
    val_errs = validate_inputs(
        face, conv_ratio, s0, maturity, sigma, spread, n_steps,
        callable_flag, call_price, puttable_flag, put_price, t,
    )
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Core valuation
    bf_0 = analytic_straight_bond_floor(face, coupon_rate, int(freq), maturity, r, spread)
    parity_0 = conv_ratio * s0

    cb_active = price_convertible_tf(
        s0, face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start, return_policy=True,
    )
    greeks_act = compute_cb_greeks(
        s0, face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )

    # Advisories
    if callable_flag and call_price < bf_0:
        st.warning(t["warn_call_below_bf"].format(cpx=call_price, bf=bf_0))
    if q_pct > coupon_pct + 0.01:
        st.info(t["warn_high_q"].format(q=q_pct, c=coupon_pct))

    # Curves, heatmap & verification suite
    s_min_p = max(1.0, 0.15 * k_conv)
    s_max_p = max(2.2 * k_conv, 1.45 * s0)
    prof = compute_profile_curves(
        face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, n_steps,
        s_min_p, s_max_p, callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )
    sens = compute_vol_spread_grid(
        s0, face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, n_steps,
        callable_flag, call_price, call_prot, puttable_flag, put_price, put_start,
    )
    verif = run_verification_suite(
        s0, face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, n_steps,
        call_price, call_prot, put_price, put_start,
    )

    # Top KPI Strip
    u0 = cb_active["price"]
    inv_prem_dlr = u0 - bf_0
    inv_prem_pct = (inv_prem_dlr / max(bf_0, 1e-12)) * 100.0
    conv_prem_dlr = u0 - parity_0
    conv_prem_pct = (conv_prem_dlr / max(parity_0, 1e-12)) * 100.0
    opt_val_0 = u0 - max(bf_0, parity_0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_cb_px"],
        f"${u0:.2f}",
        t["kpi_cb_split"].format(e=cb_active["equity_comp"], b=cb_active["debt_comp"]),
    )
    k2.metric(
        t["kpi_bf"],
        f"${bf_0:.2f}",
        t["kpi_bf_delta"].format(prem=inv_prem_pct, dlr=inv_prem_dlr),
    )
    k3.metric(
        t["kpi_parity"],
        f"${parity_0:.2f}",
        t["kpi_parity_delta"].format(prem=conv_prem_pct, dlr=conv_prem_dlr),
    )
    k4.metric(
        t["kpi_delta"],
        f"{greeks_act['parity_delta'] * 100.0:.1f}%",
        t["kpi_delta_sub"].format(vega=greeks_act["vega_1pct"], cs01=greeks_act["cs01"]),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_val"], t["tab_feat"], t["tab_sens"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Tsiveriotis-Fernandes Valuation & Payoff Profile
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"U = E + B, \qquad "
                r"E_{\mathrm{cont}} = e^{-r\Delta t}\mathbb{E}^{\mathbb{Q}}[E_{t+\Delta t}], \qquad "
                r"B_{\mathrm{cont}} = e^{-(r+s)\Delta t}\mathbb{E}^{\mathbb{Q}}[B_{t+\Delta t}] + C_t"
            )

        st.markdown(f"#### {t['t1_tbl_hdr']}")
        t1_rows = [
            [t["row_cb_px"], f"**${u0:.4f}**", t["note_cb_px"]],
            [
                t["row_e0"],
                f"${cb_active['equity_comp']:.4f} ({cb_active['equity_comp'] / max(u0, 1e-9) * 100.0:.1f}%)",
                t["note_e0"],
            ],
            [
                t["row_b0"],
                f"${cb_active['debt_comp']:.4f} ({cb_active['debt_comp'] / max(u0, 1e-9) * 100.0:.1f}%)",
                t["note_b0"],
            ],
            [t["row_bf"], f"${bf_0:.4f}", t["note_bf"]],
            [t["row_parity"], f"${parity_0:.4f}", t["note_parity"]],
            [t["row_conv_prem"], f"${conv_prem_dlr:+.2f} ({conv_prem_pct:+.2f}%)", t["note_conv_prem"]],
            [t["row_inv_prem"], f"${inv_prem_dlr:+.2f} ({inv_prem_pct:+.2f}%)", t["note_inv_prem"]],
            [t["row_opt_val"], f"**${opt_val_0:+.4f}**", t["note_opt_val"]],
            [
                t["row_delta"],
                f"{greeks_act['delta']:.4f} ({greeks_act['parity_delta'] * 100.0:.1f}%)",
                t["note_delta"],
            ],
            [t["row_gamma"], f"{greeks_act['gamma']:.5f}", t["note_gamma"]],
            [t["row_vega"], f"${greeks_act['vega_1pct']:+.4f}", t["note_vega"]],
            [t["row_cs01"], f"${greeks_act['cs01']:+.5f}", t["note_cs01"]],
            [t["row_dv01"], f"${greeks_act['dv01']:+.5f}", t["note_dv01"]],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_value"], t["col_notes"]], t1_rows))

        col_p1, col_p2 = st.columns(2)
        sg = prof["s_grid"]
        par_curve = conv_ratio * sg
        lower_env = np.maximum(bf_0, par_curve)

        with col_p1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.1))
            ax1.plot(sg, prof["u_act"], color="#1f77b4", lw=2.3, label=pt["plt_prof_cb"])
            ax1.axhline(bf_0, color="#2ca02c", ls="--", lw=1.6, label=pt["plt_prof_bf"].format(bf=bf_0))
            ax1.plot(sg, par_curve, color="#ff7f0e", ls="-.", lw=1.6, label=pt["plt_prof_par"])
            ax1.fill_between(
                sg,
                lower_env,
                np.maximum(prof["u_act"], lower_env),
                color="#1f77b4",
                alpha=0.14,
                label=pt["plt_prof_prem"],
            )
            ax1.axvline(s0, color="#d62728", ls=":", lw=1.4, label=pt["plt_prof_cur"].format(s0=s0))
            ax1.scatter([s0], [u0], color="#d62728", s=58, zorder=6)
            ax1.set_title(pt["plt_prof_title"])
            ax1.set_xlabel(pt["plt_prof_x"])
            ax1.set_ylabel(pt["plt_prof_y"])
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=7.8)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_p2:
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.1))
            ax2.fill_between(sg, 0.0, prof["b_act"], color="#4e79a7", alpha=0.45, label=pt["plt_tf_b"])
            ax2.fill_between(
                sg, prof["b_act"], prof["u_act"], color="#f28e2b", alpha=0.45, label=pt["plt_tf_e"]
            )
            ax2.plot(sg, prof["u_act"], color="#222222", lw=2.0, label=pt["plt_tf_tot"])
            ax2.axvline(s0, color="#d62728", ls=":", lw=1.4)
            ax2.set_title(pt["plt_tf_title"])
            ax2.set_xlabel(pt["plt_prof_x"])
            ax2.set_ylabel(pt["plt_tf_y"])
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8.0)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        # Delta & Gamma plot
        fig3, ax3a = plt.subplots(figsize=(9.5, 3.3))
        ax3a.plot(sg, prof["parity_delta"], color="#1f77b4", lw=2.2, label=pt["plt_grk_d"])
        ax3a.axvline(s0, color="#555555", ls=":", lw=1.2)
        ax3a.set_xlabel(pt["plt_prof_x"])
        ax3a.set_ylabel(pt["plt_grk_y1"], color="#1f77b4")
        ax3a.tick_params(axis="y", labelcolor="#1f77b4")
        ax3a.grid(alpha=0.25)

        ax3b = ax3a.twinx()
        ax3b.plot(sg, prof["gammas"], color="#d62728", ls="--", lw=1.8, label=pt["plt_grk_g"])
        ax3b.set_ylabel(pt["plt_grk_y2"], color="#d62728")
        ax3b.tick_params(axis="y", labelcolor="#d62728")

        l1, lb1 = ax3a.get_legend_handles_labels()
        l2, lb2 = ax3b.get_legend_handles_labels()
        ax3a.legend(l1 + l2, lb1 + lb2, fontsize=8.3, loc="upper left")
        ax3a.set_title(pt["plt_grk_title"])
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    # -------------------------------------------------------------------------
    # TAB 2: Optional Call & Put Features
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"U_{\mathrm{callable}} \le U_{\mathrm{plain}} \le U_{\mathrm{puttable}}, \qquad "
                r"\text{Call Cap} = \max\!\left(K_{\mathrm{call}}^{\mathrm{dirty}},\; C_R S_t\right)"
            )

        st.markdown(
            f"#### {t['t2_tbl_hdr'].format(cpx=call_price, cpr=call_prot, ppx=put_price, pst=put_start)}"
        )
        variants_spec = [
            (t["var_plain"], False, False),
            (t["var_call"], True, False),
            (t["var_put"], False, True),
            (t["var_both"], True, True),
        ]
        plain_ref_px = verif["res_plain"]["price"]
        feat_rows: list[list[str]] = []
        for v_name, c_fl, p_fl in variants_spec:
            r_v = price_convertible_tf(
                s0, face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, n_steps,
                c_fl, call_price, call_prot, p_fl, put_price, put_start,
            )
            g_v = compute_cb_greeks(
                s0, face, coupon_rate, int(freq), maturity, conv_ratio, r, q, sigma, spread, min(n_steps, 80),
                c_fl, call_price, call_prot, p_fl, put_price, put_start,
            )
            feat_rows.append(
                [
                    v_name,
                    f"**${r_v['price']:.3f}**",
                    f"${r_v['price'] - plain_ref_px:+.3f}",
                    f"${r_v['equity_comp']:.2f}",
                    f"${r_v['debt_comp']:.2f}",
                    f"{g_v['parity_delta'] * 100.0:.1f}%",
                    f"${g_v['vega_1pct']:+.3f}",
                    f"${g_v['cs01']:+.4f}",
                ]
            )
        st.markdown(
            markdown_table(
                [
                    t["col_variant"],
                    t["col_px"],
                    t["col_diff_plain"],
                    t["col_e_comp"],
                    t["col_b_comp"],
                    t["col_delta_col"],
                    t["col_vega_col"],
                    t["col_cs01_col"],
                ],
                feat_rows,
            )
        )

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            fig_f1, ax_f1 = plt.subplots(figsize=(6.2, 4.1))
            ax_f1.plot(sg, prof["u_plain"], color="#1f77b4", lw=2.2, label=pt["var_plain"])
            ax_f1.plot(sg, prof["u_call"], color="#d62728", ls="--", lw=1.9, label=pt["var_call"])
            ax_f1.plot(sg, prof["u_put"], color="#2ca02c", ls="-.", lw=1.9, label=pt["var_put"])
            ax_f1.plot(sg, prof["u_both"], color="#9467bd", ls=":", lw=2.1, label=pt["var_both"])
            ax_f1.plot(sg, par_curve, color="#7f7f7f", lw=1.0, alpha=0.65, label=pt["plt_prof_par"])
            ax_f1.axvline(s0, color="#333333", ls=":", lw=1.0)
            ax_f1.set_title(pt["plt_feat_title"])
            ax_f1.set_xlabel(pt["plt_prof_x"])
            ax_f1.set_ylabel(pt["plt_prof_y"])
            ax_f1.grid(alpha=0.25)
            ax_f1.legend(fontsize=7.6)
            fig_f1.tight_layout()
            st.pyplot(fig_f1)
            plt.close(fig_f1)

        with col_f2:
            t_sim, s_paths = simulate_stock_paths(s0, r, q, sigma, maturity, n_steps, 6, int(seed))
            fig_f2, ax_f2 = plt.subplots(figsize=(6.2, 4.1))
            pt_arr = cb_active["policy_t"]
            ps_arr = cb_active["policy_s"]
            pc_arr = cb_active["policy_code"]
            y_hi_pol = max(2.8 * k_conv, float(np.percentile(s_paths, 96)) * 1.15)
            in_v = ps_arr <= y_hi_pol

            pol_styles = [
                (0, "#aec7e8", pt["pol_hold"]),
                (1, "#2ca02c", pt["pol_vconv"]),
                (2, "#d62728", pt["pol_fconv"]),
                (3, "#ff7f0e", pt["pol_ccall"]),
                (4, "#9467bd", pt["pol_put"]),
            ]
            for code, col, lbl in pol_styles:
                m = in_v & (pc_arr == code)
                if np.any(m):
                    ax_f2.scatter(pt_arr[m], ps_arr[m], s=14, alpha=0.75, color=col, label=lbl)

            for p_idx in range(s_paths.shape[1]):
                ax_f2.plot(
                    t_sim,
                    s_paths[:, p_idx],
                    color="#222222",
                    lw=0.95,
                    alpha=0.55,
                    label=pt["pol_path"] if p_idx == 0 else None,
                )

            ax_f2.set_ylim(0.0, y_hi_pol)
            ax_f2.set_title(pt["plt_pol_title"].format(seed=int(seed)))
            ax_f2.set_xlabel(pt["plt_pol_x"])
            ax_f2.set_ylabel(pt["plt_pol_y"])
            ax_f2.grid(alpha=0.25)
            ax_f2.legend(fontsize=7.5, markerscale=1.4)
            fig_f2.tight_layout()
            st.pyplot(fig_f2)
            plt.close(fig_f2)

    # -------------------------------------------------------------------------
    # TAB 3: Volatility & Credit Spread Sensitivity
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])
            st.latex(
                r"\frac{\partial U_{\mathrm{plain}}}{\partial \sigma} > 0 \;\;(\text{Long Vol}), \qquad "
                r"\frac{\partial U_{\mathrm{plain}}}{\partial s} < 0 \;\;(\text{Short Credit Spread})"
            )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_s1, ax_s1 = plt.subplots(figsize=(6.2, 4.0))
            ax_s1.plot(
                sens["vol_vals"] * 100.0,
                sens["u_vs_vol_plain"],
                marker="o",
                lw=2.2,
                color="#1f77b4",
                label=pt["plt_vol_plain"],
            )
            if callable_flag or puttable_flag:
                ax_s1.plot(
                    sens["vol_vals"] * 100.0,
                    sens["u_vs_vol_act"],
                    marker="s",
                    ls="--",
                    lw=1.9,
                    color="#d62728",
                    label=pt["plt_vol_active"],
                )
            ax_s1.axhline(bf_0, color="#2ca02c", ls=":", lw=1.4, label=pt["plt_prof_bf"].format(bf=bf_0))
            ax_s1.axvline(
                sigma_pct, color="#7f7f7f", ls="-.", lw=1.2, label=pt["plt_vol_cur"].format(s=sigma_pct)
            )
            ax_s1.set_title(pt["plt_vol_title"])
            ax_s1.set_xlabel(pt["plt_vol_x"])
            ax_s1.set_ylabel(pt["plt_vol_y"])
            ax_s1.grid(alpha=0.25)
            ax_s1.legend(fontsize=8.0)
            fig_s1.tight_layout()
            st.pyplot(fig_s1)
            plt.close(fig_s1)

        with col_s2:
            fig_s2, ax_s2 = plt.subplots(figsize=(6.2, 4.0))
            spr_x = sens["spr_vals"] * 10000.0
            ax_s2.plot(
                spr_x, sens["u_vs_spr_plain"], marker="o", lw=2.2, color="#1f77b4", label=pt["plt_vol_plain"]
            )
            if callable_flag or puttable_flag:
                ax_s2.plot(
                    spr_x, sens["u_vs_spr_act"], marker="s", ls="--", lw=1.9, color="#d62728", label=pt["plt_vol_active"]
                )
            ax_s2.plot(spr_x, sens["bf_vs_spr"], marker="^", ls=":", lw=1.8, color="#2ca02c", label=pt["plt_spr_bf"])
            ax_s2.axvline(
                spread_bps, color="#7f7f7f", ls="-.", lw=1.2, label=pt["plt_spr_cur"].format(s=spread_bps)
            )
            ax_s2.set_title(pt["plt_spr_title"])
            ax_s2.set_xlabel(pt["plt_spr_x"])
            ax_s2.set_ylabel(pt["plt_vol_y"])
            ax_s2.grid(alpha=0.25)
            ax_s2.legend(fontsize=8.0)
            fig_s2.tight_layout()
            st.pyplot(fig_s2)
            plt.close(fig_s2)

        # 2D Price Heatmap (Volatility x Credit Spread)
        fig_hm, ax_hm = plt.subplots(figsize=(9.0, 4.1))
        im = ax_hm.imshow(sens["heat"], aspect="auto", origin="lower", cmap="viridis")
        ax_hm.set_xticks(np.arange(len(sens["spr_vals"])))
        ax_hm.set_xticklabels([f"{sp * 10000.0:.0f}" for sp in sens["spr_vals"]])
        ax_hm.set_yticks(np.arange(len(sens["vol_vals"])))
        ax_hm.set_yticklabels([f"{v * 100.0:.0f}%" for v in sens["vol_vals"]])
        mid_val = float(np.median(sens["heat"]))
        for iv in range(len(sens["vol_vals"])):
            for js in range(len(sens["spr_vals"])):
                val = sens["heat"][iv, js]
                txt_col = "white" if val < mid_val else "black"
                ax_hm.text(js, iv, f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=8.5)
        fig_hm.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.03)
        ax_hm.set_title(pt["plt_hm_title"])
        ax_hm.set_xlabel(pt["plt_hm_x"])
        ax_hm.set_ylabel(pt["plt_hm_y"])
        fig_hm.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        if verif["used_hybrid_s"]:
            st.info(t["ver_hybrid_note"].format(s0=s0, sv=verif["s_mon"]))

        lb_ref = max(verif["bf"], verif["parity"])
        p_plain = verif["res_plain"]["price"]
        p_call = verif["res_call"]["price"]
        p_put = verif["res_put"]["price"]
        split_err = verif["res_plain"]["split_err"]

        # Check 1a: Plain TF CB >= max(Bond Floor, Conversion Value)
        chk1a_ok = p_plain >= lb_ref - 1e-9

        # Check 1b: Feature ordering (Callable <= Plain <= Puttable) & exact E + B == U
        chk1b_ok = (p_call <= p_plain + 1e-9) and (p_plain <= p_put + 1e-9) and (split_err <= 1e-12)

        # Check 2: Price -> straight bond floor as S0 -> 0
        tol_low = 1e-4
        low_last = verif["low_rows"][-1]
        chk2_ok = low_last["abs_err"] <= tol_low

        # Check 3: Price -> conversion value as S0 -> large
        tol_hi_pct = 1.0  # <= 1% relative error at S = 50 * K_conv (and monotone decay)
        hi_rels = [row["rel_err"] for row in verif["hi_rows"]]
        hi_mono = all(hi_rels[i] >= hi_rels[i + 1] - 1e-12 for i in range(len(hi_rels) - 1))
        chk3_ok = hi_mono and (hi_rels[-1] * 100.0 <= tol_hi_pct)

        # Check 4a: Strictly increases with volatility
        dv_steps = [
            verif["vol_prices"][i + 1] - verif["vol_prices"][i] for i in range(len(verif["vol_prices"]) - 1)
        ]
        chk4a_ok = all(d > 0.0 for d in dv_steps)

        # Check 4b: Strictly decreases with credit spread
        ds_steps = [
            verif["spr_prices"][i + 1] - verif["spr_prices"][i] for i in range(len(verif["spr_prices"]) - 1)
        ]
        chk4b_ok = all(d < 0.0 for d in ds_steps)

        checks_all = [chk1a_ok, chk1b_ok, chk2_ok, chk3_ok, chk4a_ok, chk4b_ok]
        n_pass = sum(checks_all)
        n_tot = len(checks_all)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        hi_last = verif["hi_rows"][-1]
        ver_tbl = [
            [
                t["chk1a_name"],
                f">= ${lb_ref:.4f}",
                f"${p_plain:.4f}",
                f"+${p_plain - lb_ref:.4f}",
                t["chk1_crit"],
                badge(chk1a_ok),
            ],
            [
                t["chk1b_name"],
                "Call <= Plain <= Put",
                f"{p_call:.2f} <= {p_plain:.2f} <= {p_put:.2f}",
                f"|E+B-U| = {split_err:.1e}",
                t["chk1b_crit"],
                badge(chk1b_ok),
            ],
            [
                t["chk2_name"],
                f"${verif['bf']:.6f} (BF)",
                f"${low_last['price']:.6f} (S=${low_last['s0']:.4f})",
                f"{low_last['abs_err']:.2e}",
                t["chk2_crit"].format(tol=tol_low),
                badge(chk2_ok),
            ],
            [
                t["chk3_name"],
                f"${hi_last['parity']:.2f} (CR*S)",
                f"${hi_last['price']:.2f} (S=${hi_last['s0']:.0f})",
                f"{hi_last['rel_err'] * 100.0:.4f}%",
                t["chk3_crit"].format(tol=tol_hi_pct),
                badge(chk3_ok),
            ],
            [
                t["chk4a_name"],
                f"Min delta > 0 ({len(dv_steps)} steps)",
                f"${verif['vol_prices'][0]:.2f} -> ${verif['vol_prices'][-1]:.2f}",
                f"Min step = {min(dv_steps):+.4f}",
                t["chk4a_crit"],
                badge(chk4a_ok),
            ],
            [
                t["chk4b_name"],
                f"Max delta < 0 ({len(ds_steps)} steps)",
                f"${verif['spr_prices'][0]:.2f} -> ${verif['spr_prices'][-1]:.2f}",
                f"Max step = {max(ds_steps):+.4f}",
                t["chk4b_crit"],
                badge(chk4b_ok),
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
            low_x = [1.0 / row["scale"] for row in verif["low_rows"]]
            low_y = [max(row["rel_err"], 1e-14) for row in verif["low_rows"]]
            hi_x = [row["scale"] for row in verif["hi_rows"]]
            hi_y = [max(row["rel_err"], 1e-14) for row in verif["hi_rows"]]
            ax_v1.loglog(low_x, low_y, marker="o", lw=2.1, color="#2ca02c", label=pt["plt_ver_lim_low"])
            ax_v1.loglog(hi_x, hi_y, marker="s", lw=2.1, color="#1f77b4", label=pt["plt_ver_lim_hi"])
            ax_v1.set_title(pt["plt_ver_lim_title"])
            ax_v1.set_xlabel(pt["plt_ver_lim_x"])
            ax_v1.set_ylabel(pt["plt_ver_lim_y"])
            ax_v1.grid(True, which="both", alpha=0.25)
            ax_v1.legend(fontsize=7.8)
            fig_v1.tight_layout()
            st.pyplot(fig_v1)
            plt.close(fig_v1)

        with col_v2:
            fig_v2, ax_v2 = plt.subplots(figsize=(6.2, 3.8))
            idx_m = np.arange(1, len(verif["vol_prices"]) + 1)
            ax_v2.plot(idx_m, verif["vol_prices"], marker="o", lw=2.2, color="#1f77b4", label=pt["plt_ver_mon_v"])
            ax_v2.plot(idx_m, verif["spr_prices"], marker="s", ls="--", lw=2.2, color="#d62728", label=pt["plt_ver_mon_s"])
            ax_v2.set_xticks(idx_m)
            ax_v2.set_title(pt["plt_ver_mon_title"])
            ax_v2.set_xlabel(pt["plt_ver_mon_x"])
            ax_v2.set_ylabel(pt["plt_ver_mon_y"])
            ax_v2.grid(alpha=0.25)
            ax_v2.legend(fontsize=8.2)
            fig_v2.tight_layout()
            st.pyplot(fig_v2)
            plt.close(fig_v2)

        # Detailed verification ladder tables
        st.markdown(f"#### {t['t4_lim_hdr']}")
        lim_tbl = []
        for lr, hr in zip(verif["low_rows"], verif["hi_rows"], strict=True):
            lim_tbl.append(
                [
                    f"${lr['s0']:.4f}",
                    f"${lr['price']:.6f}",
                    f"{lr['abs_err']:.2e}",
                    f"${hr['s0']:.1f}",
                    f"${hr['price']:.2f}",
                    f"{hr['rel_err'] * 100.0:.4f}%",
                ]
            )
        st.markdown(
            markdown_table(
                [t["col_s_low"], t["col_u_low"], t["col_err_bf"], t["col_s_hi"], t["col_u_hi"], t["col_rel_par"]],
                lim_tbl,
            )
        )

        st.markdown(f"#### {t['t4_mon_hdr']}")
        mon_tbl = []
        for idx_r in range(len(verif["vol_ladder"])):
            d_v = "—" if idx_r == 0 else f"{verif['vol_prices'][idx_r] - verif['vol_prices'][idx_r - 1]:+.4f}"
            d_s = "—" if idx_r == 0 else f"{verif['spr_prices'][idx_r] - verif['spr_prices'][idx_r - 1]:+.4f}"
            mon_tbl.append(
                [
                    f"{verif['vol_ladder'][idx_r] * 100.0:.0f}%",
                    f"${verif['vol_prices'][idx_r]:.4f}",
                    d_v,
                    f"{verif['spr_ladder'][idx_r] * 10000.0:.0f}",
                    f"${verif['spr_prices'][idx_r]:.4f}",
                    d_s,
                ]
            )
        st.markdown(
            markdown_table(
                [t["col_sig_lad"], t["col_u_sig"], t["col_d_sig"], t["col_spr_lad"], t["col_u_spr"], t["col_d_spr"]],
                mon_tbl,
            )
        )

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Price \u2265 max(bond floor, conversion value)",
                        name_zh="\u53ef\u8f6c\u503a\u4ef7\u683c\u4e0d\u4f4e\u4e8e\u7eaf\u503a\u5e95\u7ebf\u4e0e\u8f6c\u6362\u4ef7\u503c\u4e4b\u5927\u8005",
                        passed=bool(chk1a_ok and chk1b_ok),
                        expected=f">= {lb_ref:.4f}",
                        actual=float(p_plain),
                        tolerance="1e-9 (lower bound)",
                        detail_en=(
                            f"bond floor {verif['bf']:.4f}, conversion value "
                            f"{verif['parity']:.4f}; callable {p_call:.4f} <= plain "
                            f"{p_plain:.4f} <= puttable {p_put:.4f}; TF split err "
                            f"{split_err:.1e}"
                        ),
                        detail_zh=(
                            f"\u7eaf\u503a\u5e95 {verif['bf']:.4f}\uff0c\u8f6c\u80a1\u4ef7\u503c "
                            f"{verif['parity']:.4f}\uff1b\u53ef\u8d4e\u56de {p_call:.4f} <= \u57fa\u7840 "
                            f"{p_plain:.4f} <= \u53ef\u56de\u552e {p_put:.4f}\uff1bTF \u62c6\u89e3\u8bef\u5dee "
                            f"{split_err:.1e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Price \u2192 bond floor as S \u2192 0",
                        name_zh="\u80a1\u4ef7\u8d8b\u96f6\u65f6\u53ef\u8f6c\u503a\u4ef7\u683c\u6536\u655b\u81f3\u7eaf\u503a\u5e95\u7ebf",
                        passed=bool(chk2_ok),
                        expected=float(verif["bf"]),
                        actual=float(low_last["price"]),
                        tolerance=tol_low,
                        detail_en=(
                            f"abs err {low_last['abs_err']:.2e} at "
                            f"S = {low_last['s0']:.4f}"
                        ),
                        detail_zh=(
                            f"S = {low_last['s0']:.4f} \u65f6\u7edd\u5bf9\u8bef\u5dee "
                            f"{low_last['abs_err']:.2e}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Price \u2192 conversion value deep ITM (S \u2192 large)",
                        name_zh="\u6df1\u5ea6\u5b9e\u503c\u65f6\u4ef7\u683c\u6536\u655b\u81f3\u8f6c\u6362\u4ef7\u503c",
                        passed=bool(chk3_ok),
                        expected=float(hi_last["parity"]),
                        actual=float(hi_last["price"]),
                        tolerance=f"{tol_hi_pct:.0f}% relative",
                        detail_en=(
                            f"rel err {hi_last['rel_err'] * 100.0:.4f}% at "
                            f"S = {hi_last['s0']:.0f}; monotone decay: {hi_mono}"
                        ),
                        detail_zh=(
                            f"S = {hi_last['s0']:.0f} \u65f6\u76f8\u5bf9\u8bef\u5dee "
                            f"{hi_last['rel_err'] * 100.0:.4f}%\uff1b\u5355\u8c03\u8870\u51cf\uff1a{hi_mono}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Price monotonicity in volatility & credit spread",
                        name_zh="\u4ef7\u683c\u5bf9\u6ce2\u52a8\u7387\u4e0e\u4fe1\u7528\u5229\u5dee\u7684\u5355\u8c03\u6027",
                        passed=bool(chk4a_ok and chk4b_ok),
                        expected="min \u03c3-step > 0, max spread-step < 0",
                        actual=f"{min(dv_steps):+.4f} / {max(ds_steps):+.4f}",
                        tolerance="strict sign on every step",
                        detail_en=(
                            f"vol ladder {verif['vol_prices'][0]:.2f} \u2192 "
                            f"{verif['vol_prices'][-1]:.2f}; spread ladder "
                            f"{verif['spr_prices'][0]:.2f} \u2192 "
                            f"{verif['spr_prices'][-1]:.2f}"
                        ),
                        detail_zh=(
                            f"\u6ce2\u52a8\u7387\u9636\u68af {verif['vol_prices'][0]:.2f} \u2192 "
                            f"{verif['vol_prices'][-1]:.2f}\uff1b\u5229\u5dee\u9636\u68af "
                            f"{verif['spr_prices'][0]:.2f} \u2192 "
                            f"{verif['spr_prices'][-1]:.2f}"
                        ),
                    ),
                ],
                lang=lang,
                show_heading=False,
            )

    # -------------------------------------------------------------------------
    # TAB 5: Plain-Language Guide & Core Equations
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader(t["t5_hdr"])

        st.markdown(f"#### {t['g1_hdr']}")
        st.write(t["g1_body"])
        st.latex(
            r"\mathrm{BF}_0 = \sum_{k} C_k e^{-(r + s)t_k} + F e^{-(r + s)T}, \qquad "
            r"\mathrm{Parity}_0 = C_R S_0, \qquad "
            r"U_0 \ge \max(\mathrm{BF}_0,\, \mathrm{Parity}_0)"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"E_{\mathrm{cont}} = e^{-r\Delta t}\left(p E^+ + (1 - p)E^-\right), \qquad "
            r"B_{\mathrm{cont}} = e^{-(r+s)\Delta t}\left(p B^+ + (1 - p)B^-\right) + C_t, \qquad "
            r"U_{\mathrm{cont}} = E_{\mathrm{cont}} + B_{\mathrm{cont}}"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"\text{Convert: } (E, B) = (C_R S, 0), \qquad "
            r"\text{Cash Call / Put: } (E, B) = (0, K^{\mathrm{dirty}})"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\lim_{S_0 \to 0} U(S_0) = \mathrm{BF}_0, \qquad "
            r"\lim_{S_0 \to \infty} \frac{U(S_0)}{C_R S_0} = 1, \qquad "
            r"\frac{\partial U}{\partial \sigma} > 0, \qquad \frac{\partial U}{\partial s} < 0"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab29", PERSISTED_PARAMS)
