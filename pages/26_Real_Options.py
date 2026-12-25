"""#26 · Real Options: Standalone Bilingual Streamlit Application.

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
    'flab::w::lab26::lang': "English",
    'flab::w::lab26::v0': 115.0,
    'flab::w::lab26::capex': 100.0,
    'flab::w::lab26::r_pct': 4.0,
    'flab::w::lab26::delta_pct': 6.0,
    'flab::w::lab26::sigma_pct': 30.0,
    'flab::w::lab26::maturity': 3.0,
    'flab::w::lab26::exp_mult': 1.4,
    'flab::w::lab26::exp_cost': 45.0,
    'flab::w::lab26::salvage': 80.0,
    'flab::w::lab26::n_steps': 150,
    'flab::w::lab26::seed': 42,
    'flab::w::lab26::n_vis': 5,
}

# =============================================================================
# 1. Bilingual Translation Dictionary (English & Chinese)
#    Every key accessed via t[...] or pt[...] is defined identically in BOTH.
# =============================================================================

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "#26 · Real Options",
        "app_subtitle": (
            "Binomial lattice valuation for deferral (option to invest), expansion, and "
            "abandonment real options; comparison against static NPV; optimal investment "
            "trigger boundary; seed-fixed project paths; and numerical verification."
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_proj_hdr": "Project & Market Parameters",
        "sb_flex_hdr": "Expansion & Abandonment Options",
        "sb_num_hdr": "Lattice & Path Simulation",
        "inp_v0": "Current Project PV V0 ($M)",
        "inp_capex": "Initial Investment Cost I ($M)",
        "inp_r": "Risk-Free Rate r (%)",
        "inp_delta": "Cash-Flow Yield delta (%)",
        "inp_sigma": "Project Volatility sigma (%)",
        "inp_t": "Option Maturity T (Years)",
        "inp_exp_mult": "Expansion Scale Multiplier (e)",
        "inp_exp_cost": "Expansion Capex I_exp ($M)",
        "inp_salvage": "Abandonment Salvage Value S ($M)",
        "inp_n_steps": "Binomial Lattice Steps (N)",
        "inp_seed": "Path Random Seed (Default 42)",
        "help_delta": (
            "Annualized payout / forgone cash-flow yield while waiting. "
            "A positive delta creates an opportunity cost of waiting and a finite exercise trigger."
        ),
        "help_exp_mult": "Multiplier applied to project PV when expanded (e.g., 1.40 = +40% scale).",
        "help_salvage": "Net liquidation proceeds received if management abandons the project.",
        "help_seed": "Fixed seed guarantees reproducible simulated project-value trajectories.",
        # Validation & advisories
        "val_err_hdr": "Please adjust the highlighted input settings:",
        "val_v0_pos": "Current project value V0 must be strictly positive.",
        "val_capex_pos": "Initial investment cost I must be strictly positive.",
        "val_t_pos": "Option maturity T must be strictly positive (between 0.1 and 15 years).",
        "val_sigma_nonneg": "Volatility sigma must be non-negative (at most 150%).",
        "val_delta_nonneg": "Cash-flow yield delta must be non-negative.",
        "val_exp_mult": "Expansion multiplier must be strictly greater than 1.0.",
        "val_exp_cost": "Expansion capex must be strictly positive.",
        "val_salvage": "Salvage value must be non-negative.",
        "val_steps": "Lattice steps N must be at least 10.",
        "warn_zero_delta": (
            "Cash-flow yield delta = 0%: without forgone cash flows, it is never optimal to "
            "exercise a deferral call before maturity T (trigger V*(0) = infinity)."
        ),
        "warn_low_delta": (
            "Cash-flow yield delta ({delta_pct:.1f}%) <= risk-free rate r ({r_pct:.1f}%): "
            "even at zero volatility, waiting can beat immediate investment because PV(I) falls faster than PV(V)."
        ),
        # KPI strip
        "kpi_static_npv": "Static NPV (V0 - I)",
        "kpi_static_inv": "Static rule: Invest Now",
        "kpi_static_rej": "Static rule: Reject",
        "kpi_defer_val": "Deferral Option Value",
        "kpi_wait_prem": "Value of Waiting: +${prem:.2f}M",
        "kpi_trigger": "Investment Trigger V*(0)",
        "kpi_trig_wait": "Wait ({mult:.2f}x I; V0 < V*)",
        "kpi_trig_now": "Invest Now ({mult:.2f}x I; V0 >= V*)",
        "kpi_trig_inf": "Hold to Maturity T (delta = 0)",
        "kpi_flex_npv": "Flexible Project NPV",
        "kpi_flex_prem": "Expand/Abandon Value: +${prem:.2f}M",
        # Tabs
        "tab_defer": "1. Deferral & Trigger",
        "tab_flex": "2. Expansion & Abandonment",
        "tab_tree": "3. Binomial Lattice Explorer",
        "tab_verify": "4. Verification Panel",
        "tab_guide": "5. Plain-Language Guide",
        # Tab 1: Deferral Option
        "t1_hdr": "Option to Defer (Wait to Invest) vs Static NPV Rule",
        "t1_plain_hdr": "Plain-Language Intuition: Why Positive Static NPV Does Not Always Mean Invest Today",
        "t1_plain_body": (
            "The static NPV rule says to invest immediately whenever project value V0 exceeds cost I. "
            "However, irreversible capital spending kills the option to wait for better information. "
            "When project value is uncertain (sigma > 0), waiting protects you from locking in a bad "
            "outcome while keeping upside intact. You should invest today only when V0 crosses a higher "
            "investment trigger V*(0) > I, where forgone cash flows (delta * V) finally outweigh the "
            "insurance value of waiting."
        ),
        "t1_tbl_hdr": "Deferral Option Valuation & Decision Summary",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_notes": "Interpretation",
        "row_static_npv": "Static NPV (V0 - I)",
        "note_static_npv": "Naive now-or-never net present value without flexibility",
        "row_static_rule": "Static NPV Rule Value max(V0 - I, 0)",
        "note_static_rule": "Payoff from immediate invest-or-walk-away decision",
        "row_defer_val": "Binomial Deferral Option Value",
        "note_defer_val": "American call on project value V with strike I and yield delta",
        "row_wait_val": "Option Value of Waiting",
        "note_wait_val": "Deferral Option Value minus max(V0 - I, 0) (always >= 0)",
        "row_action": "Optimal Decision Today (t = 0)",
        "note_action": "Invest immediately if V0 >= V*(0), otherwise wait",
        "act_invest": "Invest Immediately",
        "act_wait": "Wait (Defer Investment)",
        "row_be": "Break-Even Level (NPV = 0)",
        "note_be": "Static NPV rule threshold V_BE = I",
        "row_trig0": "Investment Trigger Today V*(0)",
        "note_trig0": "Critical project PV where immediate investment beats waiting",
        "row_trig_mult": "Trigger-to-Cost Multiple V*(0) / I",
        "note_trig_mult": "Hurdle multiple above static break-even required to invest now",
        "row_dp_trig": "Perpetual Dixit-Pindyck Trigger (T -> inf)",
        "note_dp_trig": "Closed-form upper bound V*_inf = (beta1 / (beta1 - 1)) * I",
        "plt_def_v_title": "Deferral Option Value vs Static NPV Across Project Value V",
        "plt_def_v_x": "Current Project Value V ($M)",
        "plt_def_v_y": "Value ($M)",
        "plt_def_v_opt": "Deferral Option Value",
        "plt_def_v_npv": "Static NPV = V - I",
        "plt_def_v_cur": "Current V0 (${v0:.1f}M)",
        "plt_def_v_trig": "Trigger V*(0) (${vt:.1f}M)",
        "plt_def_v_be": "Break-Even I (${i:.1f}M)",
        "plt_bnd_title": "Optimal Investment Trigger Boundary V*(t) & Sample Paths (Seed = {seed})",
        "plt_bnd_x": "Time t (Years)",
        "plt_bnd_y": "Project Value V(t) ($M)",
        "plt_bnd_curve": "Trigger Boundary V*(t)",
        "plt_bnd_be": "Static Break-Even I",
        "plt_bnd_path": "Simulated GBM Paths",
        "plt_bnd_hit": "First Trigger Crossing",
        "plt_bnd_wait_lbl": "WAIT REGION",
        "plt_bnd_inv_lbl": "INVEST REGION",
        "plt_sig_title": "How Uncertainty (sigma) Lifts Deferral Value & Investment Trigger",
        "plt_sig_x": "Project Volatility sigma (%)",
        "plt_sig_y1": "Deferral Option Value ($M)",
        "plt_sig_y2": "Investment Trigger V*(0) ($M)",
        "plt_sig_opt": "Deferral Option Value",
        "plt_sig_npv": "Static max(NPV, 0)",
        "plt_sig_trig": "Investment Trigger V*(0)",
        # Tab 2: Expansion & Abandonment
        "t2_hdr": "Operational Flexibility: Expansion & Abandonment Options",
        "t2_plain_hdr": "Plain-Language Intuition: Upside Call + Downside Put Inside a Live Project",
        "t2_plain_body": (
            "Once a project is active, management still holds valuable managerial flexibility. "
            "An expansion option acts like an American call: if demand booms, pay I_exp to scale "
            "project value by e. An abandonment option acts like an American put: if the market "
            "crashes, liquidate for salvage value S. When both options coexist on the same project, "
            "exercising one can change or end the other, creating an interaction term."
        ),
        "t2_tbl_hdr": "Managerial Flexibility Valuation Breakdown",
        "row_base_pv": "Base Project PV (No Options)",
        "note_base_pv": "Present value of expected cash flows V0",
        "row_exp_only": "Standalone Expansion Option",
        "note_exp_only": "American call on (e - 1)*V with strike I_exp",
        "row_abn_only": "Standalone Abandonment Option",
        "note_abn_only": "American put on V with salvage strike S",
        "row_comb_flex": "Combined Flexibility (Expand or Abandon)",
        "note_comb_flex": "Joint lattice value when management can choose either action",
        "row_interact": "Option Interaction Term",
        "note_interact": "Combined minus (Expansion + Abandonment); <= 0 for mutually exclusive choices",
        "row_flex_pv": "Total Flexible Project PV",
        "note_flex_pv": "Base Project PV + Combined Flexibility Value",
        "row_flex_npv": "Expanded (Strategic) NPV",
        "note_flex_npv": "Static NPV + Combined Flexibility Value (always >= Static NPV)",
        "row_exp_trig": "Expansion Trigger Today V*_exp(0)",
        "note_exp_trig": "Project PV where expanding immediately beats waiting",
        "row_abn_trig": "Abandonment Trigger Today V*_abn(0)",
        "note_abn_trig": "Project PV where abandoning immediately beats continuing",
        "plt_flex_v_title": "Total Flexible Project Value vs Static Project Value",
        "plt_flex_v_x": "Base Project PV V ($M)",
        "plt_flex_v_y": "Total Project Value ($M)",
        "plt_flex_v_comb": "Project + Expand & Abandon",
        "plt_flex_v_exp": "Project + Expand Only",
        "plt_flex_v_abn": "Project + Abandon Only",
        "plt_flex_v_base": "Static Project Value (V)",
        "plt_flex_v_salv": "Salvage Floor (S = ${s:.0f}M)",
        "plt_bar_title": "Strategic NPV Decomposition ($M)",
        "plt_bar_y": "Value ($M)",
        "bar_static": "Static NPV",
        "bar_exp": "Expansion",
        "bar_abn": "Abandonment",
        "bar_int": "Interaction",
        "bar_total": "Flexible NPV",
        "plt_reg_title": "Optimal Operational Policy Map Across (t, V) Lattice",
        "plt_reg_x": "Time t (Years)",
        "plt_reg_y": "Project Value V ($M)",
        "reg_expand": "Expand",
        "reg_cont": "Continue",
        "reg_abandon": "Abandon",
        # Tab 3: Binomial Lattice Explorer
        "t3_hdr": "Drift-Centered Recombining Binomial Lattice Explorer",
        "t3_plain_hdr": "Plain-Language Intuition: How Backward Induction Prices Managerial Decisions",
        "t3_plain_body": (
            "A binomial lattice splits time into N small steps. At each step, project value either "
            "moves up by factor u or down by factor d under risk-neutral probabilities (p, 1 - p). "
            "Starting at maturity T and stepping backward to today, management compares immediate "
            "exercise against discounted expected continuation value at every single node."
        ),
        "t3_param_hdr": "Lattice Calibration Parameters (N = {n} Steps)",
        "col_sym": "Parameter",
        "col_val": "Value",
        "col_desc": "Formula / Meaning",
        "row_dt": "Time Step dt",
        "desc_dt": "T / N (years per binomial step)",
        "row_u": "Up Factor (u)",
        "desc_u": "exp((r - delta - 0.5*sigma^2)*dt + sigma*sqrt(dt))",
        "row_d": "Down Factor (d)",
        "desc_d": "exp((r - delta - 0.5*sigma^2)*dt - sigma*sqrt(dt))",
        "row_p": "Risk-Neutral Up Prob (p)",
        "desc_p": "(exp((r - delta)*dt) - d) / (u - d), guaranteed in (0, 1) for all sigma >= 0",
        "row_cont0": "Deferral Continuation Value C0",
        "desc_cont0": "Discounted expected option value if waiting at least one step",
        "row_ex0": "Immediate Exercise Payoff (V0 - I)",
        "desc_ex0": "Static NPV captured by investing immediately at t = 0",
        "tree_steps_lbl": "Preview Tree Depth (Coarse Steps for Visual Clarity)",
        "plt_tree_title": "Coarse Deferral Lattice Preview ({n_vis} Steps: Node V & Option Value)",
        "plt_tree_x": "Lattice Step",
        "plt_tree_y": "Project Value V ($M)",
        "plt_tree_wait": "Wait Node",
        "plt_tree_ex": "Exercise Node",
        # Tab 4: Verification Panel
        "t4_hdr": "Numerical & Mathematical Verification Panel",
        "t4_plain": (
            "This panel independently verifies all four Lab V mathematical requirements against "
            "analytic benchmarks, deterministic limits, and high-resolution lattice references."
        ),
        "ver_pass_banner": "All verification checks passed ({passed}/{total}).",
        "ver_warn_banner": "{passed}/{total} verification checks passed. Review flagged rows below.",
        "ver_canon_note": (
            "Note: Check 2 (sigma -> 0 with immediate exercise optimal) requires V0 > I and delta > r. "
            "Because current inputs do not satisfy both, Check 2 evaluated canonical positive-NPV "
            "parameters (V0 = ${v:.1f}M, I = ${i:.1f}M, r = {r:.1f}%, delta = {d:.1f}%)."
        ),
        "col_check": "Verification Check",
        "col_ref": "Reference Value",
        "col_comp": "Computed Value",
        "col_err": "Error / Margin",
        "col_crit": "Pass Criterion",
        "col_status": "Status",
        "status_pass": "PASS",
        "status_fail": "FAIL",
        "chk1a_name": "1a. Deferral Option Value >= Static NPV Rule max(V0 - I, 0)",
        "chk1b_name": "1b. Flexible Project NPV >= Static NPV (Expansion + Abandonment)",
        "chk1_crit": "Option Value >= Static NPV (margin >= 0)",
        "chk2_name": "2. Deferral Value -> Static NPV as sigma -> 0 (Immediate Exercise Optimal)",
        "chk2_crit": "|Opt - NPV| <= {tol:.0e} & Exercise Now = True",
        "chk3_name": "3. Investment Trigger V*(0) Exceeds Break-Even NPV = 0 Level (I)",
        "chk3_crit": "V*(0) > I (Trigger multiple > 1.0)",
        "chk4a_name": "4a. Deferral lattice envelope decay: max(Err(400,401)) < max(Err(25,26)) & < tol",
        "chk4b_name": "4b. Expand/Abandon Lattice Converges as Steps N Increase (vs N=1000)",
        "chk4_crit": "max(Err(400,401)) < max(Err(25,26)) & < {tol:.2f}",
        "chk4_caption": "Note: CRR binomial lattices exhibit O(1/N) even\u2013odd sawtooth oscillation depending on how nodes align with the investment strike. Convergence is therefore verified on the adjacent even\u2013odd envelope max(|V(N)\u2212V_ref|, |V(N+1)\u2212V_ref|) at N=25,26 vs N=400,401 against the unchanged tolerance.",
        "plt_ver_sig_title": "Verification: Deferral Option Value -> Static NPV as sigma -> 0",
        "plt_ver_sig_x": "Volatility sigma (%, log scale)",
        "plt_ver_sig_y": "|Deferral Value - Static NPV| ($M, log scale)",
        "plt_ver_sig_lbl": "|Opt(sigma) - Static NPV|",
        "plt_ver_conv_title": "Verification: Binomial Lattice Error Shrinks as Steps N Increase",
        "plt_ver_conv_x": "Number of Lattice Steps (N, log scale)",
        "plt_ver_conv_y": "|V(N) - V(N_ref=1000)| ($M, log scale)",
        "plt_ver_conv_d": "Deferral Option Error",
        "plt_ver_conv_f": "Expand/Abandon Flexibility Error",
        "t4_conv_hdr": "Lattice Step Convergence Table (Reference N_ref = 1000)",
        "col_n": "Steps (N)",
        "col_def_val": "Deferral Value ($M)",
        "col_def_err": "Deferral Abs Err ($M)",
        "col_flx_val": "Expand/Abandon Value ($M)",
        "col_flx_err": "Flexibility Abs Err ($M)",
        "t4_sig_hdr": "Volatility-to-Zero Convergence Table (Verify Limit -> Static NPV)",
        "col_sig_pct": "Volatility sigma (%)",
        "col_opt_v": "Deferral Option ($M)",
        "col_npv_ref": "Static NPV ($M)",
        "col_abs_diff": "|Opt - NPV| ($M)",
        "col_ex_now": "Immediate Exercise Optimal?",
        "yes_lbl": "Yes",
        "no_lbl": "No",
        # Tab 5: Guide
        "t5_hdr": "Plain-Language Guide & Core Real Options Equations",
        "g1_hdr": "1. Static NPV vs Real Options",
        "g1_body": (
            "Static discounted cash flow assumes a passive, locked-in operating plan. Real options "
            "analysis values management's active right—without obligation—to defer, expand, or abandon "
            "a capital project as uncertainty resolves over time."
        ),
        "g2_hdr": "2. Drift-Centered Recombining Binomial Lattice",
        "g2_body": (
            "Centering the up and down jumps around the risk-neutral log drift (r - delta - 0.5*sigma^2)*dt "
            "keeps the risk-neutral up probability p strictly inside (0, 1) for every volatility down to "
            "sigma -> 0, while matching exact risk-neutral mean and variance."
        ),
        "g3_hdr": "3. Optimal Deferral & the Dixit-Pindyck Trigger",
        "g3_body": (
            "At every node, the deferral option takes the maximum of immediate investment (V - I) and "
            "waiting. When cash-flow yield delta > 0, there is a finite trigger V*(t) > I above which "
            "immediate investment wins. As T -> infinity, V*(0) approaches the Dixit-Pindyck perpetual trigger."
        ),
        "g4_hdr": "4. Expansion, Abandonment & Option Interaction",
        "g4_body": (
            "Subtracting base project PV V from the flexible project value isolates exact incremental "
            "flexibility F. At every node, management selects the highest of continuing, expanding "
            "for payoff (e - 1)*V - I_exp, or abandoning for payoff S - V."
        ),
    },
    "zh": {
        "app_title": "#26 · 实物期权与投资决策",
        "app_subtitle": (
            "基于二叉树格点对延迟投资期权、扩张期权与放弃期权进行估值；与静态 NPV 法则对比；"
            "求解最优投资触发阈值与边界；固定种子项目路径模拟及数值基准验证。"
        ),
        "lang_label": "Language / 语言",
        # Sidebar headers & inputs
        "sb_proj_hdr": "项目与市场参数",
        "sb_flex_hdr": "扩张与放弃期权参数",
        "sb_num_hdr": "二叉树格点与路径模拟",
        "inp_v0": "当前项目现值 V0（百万美元）",
        "inp_capex": "初始投资成本 I（百万美元）",
        "inp_r": "无风险利率 r (%)",
        "inp_delta": "项目现金流收益率 delta (%)",
        "inp_sigma": "项目价值波动率 sigma (%)",
        "inp_t": "期权有效期限 T（年）",
        "inp_exp_mult": "扩张规模倍数 (e)",
        "inp_exp_cost": "扩张资本支出 I_exp（百万美元）",
        "inp_salvage": "放弃清算残值 S（百万美元）",
        "inp_n_steps": "二叉树步数 (N)",
        "inp_seed": "路径随机种子（默认 42）",
        "help_delta": (
            "等待期间因延迟投产而放弃的年化现金流收益率。正的 delta 产生等待机会成本，"
            "从而形成有限的最优投资触发阈值。"
        ),
        "help_exp_mult": "执行扩张后项目价值放大倍数（如 1.40 表示规模扩大 40%）。",
        "help_salvage": "管理层选择放弃项目时可回收的净残值。",
        "help_seed": "固定随机种子保证模拟项目价值轨迹完全可复现。",
        # Validation & advisories
        "val_err_hdr": "请修正以下输入参数后再运行：",
        "val_v0_pos": "当前项目现值 V0 必须严格大于 0。",
        "val_capex_pos": "初始投资成本 I 必须严格大于 0。",
        "val_t_pos": "期权期限 T 必须严格大于 0（建议 0.1 至 15 年）。",
        "val_sigma_nonneg": "项目波动率 sigma 不能为负（上限 150%）。",
        "val_delta_nonneg": "现金流收益率 delta 不能为负。",
        "val_exp_mult": "扩张倍数必须严格大于 1.0。",
        "val_exp_cost": "扩张资本支出必须严格大于 0。",
        "val_salvage": "放弃清算残值不能为负。",
        "val_steps": "二叉树步数 N 至少为 10。",
        "warn_zero_delta": (
            "当前现金流收益率 delta = 0%：等待没有现金流损失，因此永远不应在到期前提前执行延迟看涨期权"
            "（触发阈值 V*(0) = 无穷大）。"
        ),
        "warn_low_delta": (
            "当前现金流收益率 delta ({delta_pct:.1f}%) <= 无风险利率 r ({r_pct:.1f}%)："
            "即使零波动率下，等待仍可能因投资成本现值折旧更快而优于立即投资。"
        ),
        # KPI strip
        "kpi_static_npv": "静态 NPV (V0 - I)",
        "kpi_static_inv": "静态法则：立即投资",
        "kpi_static_rej": "静态法则：拒绝项目",
        "kpi_defer_val": "延迟投资期权价值",
        "kpi_wait_prem": "等待期权溢价：+${prem:.2f}M",
        "kpi_trigger": "最优投资触发值 V*(0)",
        "kpi_trig_wait": "继续等待（{mult:.2f}x I；V0 < V*）",
        "kpi_trig_now": "立即投资（{mult:.2f}x I；V0 >= V*）",
        "kpi_trig_inf": "持有至到期 T（delta = 0）",
        "kpi_flex_npv": "含灵活性战略 NPV",
        "kpi_flex_prem": "扩张/放弃期权价值：+${prem:.2f}M",
        # Tabs
        "tab_defer": "1. 延迟期权与触发阈值",
        "tab_flex": "2. 扩张与放弃期权",
        "tab_tree": "3. 二叉树格点浏览器",
        "tab_verify": "4. 数值验证面板",
        "tab_guide": "5. 通俗原理与公式",
        # Tab 1: Deferral Option
        "t1_hdr": "延迟投资期权（等待权）vs 静态 NPV 法则",
        "t1_plain_hdr": "通俗理解：为什么静态 NPV 为正，有时却应该继续等待？",
        "t1_plain_body": (
            "传统静态 NPV 法则认为只要项目现值 V0 > 成本 I 就应立刻投资。但不可逆资本开支会永久消灭"
            "「继续观察市场」的选择权。在不确定性 (sigma > 0) 存在时，等待相当于持有一份保险：既保留"
            "市场向好时的收益，又规避市场恶化时的套牢风险。只有当 V0 突破更高的投资触发阈值 V*(0) > I，"
            "延迟损失的现金流 (delta * V) 超过等待保险价值时，立即投资才是最优决策。"
        ),
        "t1_tbl_hdr": "延迟期权估值与投资决策汇总",
        "col_metric": "指标",
        "col_value": "数值",
        "col_notes": "含义说明",
        "row_static_npv": "静态 NPV (V0 - I)",
        "note_static_npv": "忽略管理灵活性的「非投即弃」静态净现值",
        "row_static_rule": "静态 NPV 法则价值 max(V0 - I, 0)",
        "note_static_rule": "立即决策（投或直接放弃）对应的当前价值",
        "row_defer_val": "二叉树延迟投资期权价值",
        "note_defer_val": "以项目价值 V 为标的、行权价 I、收益率 delta 的美式看涨期权",
        "row_wait_val": "等待期权溢价",
        "note_wait_val": "延迟期权价值减去 max(V0 - I, 0)（恒大于等于 0）",
        "row_action": "今日最优决策 (t = 0)",
        "note_action": "若 V0 >= V*(0) 则立即投资，否则继续等待",
        "act_invest": "立即投资",
        "act_wait": "继续等待（延迟投资）",
        "row_be": "静态盈亏平衡点 (NPV = 0)",
        "note_be": "静态 NPV 投资门槛 V_BE = I",
        "row_trig0": "今日最优投资触发值 V*(0)",
        "note_trig0": "立即投资恰好战胜继续等待的临界项目价值",
        "row_trig_mult": "触发值/成本倍数 V*(0) / I",
        "note_trig_mult": "相对静态盈亏平衡点所需的额外安全边际倍数",
        "row_dp_trig": "永续 Dixit-Pindyck 触发值 (T -> inf)",
        "note_dp_trig": "闭式上界 V*_inf = (beta1 / (beta1 - 1)) * I",
        "plt_def_v_title": "延迟投资期权价值 vs 静态 NPV（随项目价值 V 变化）",
        "plt_def_v_x": "当前项目现值 V（百万美元）",
        "plt_def_v_y": "价值（百万美元）",
        "plt_def_v_opt": "延迟投资期权价值",
        "plt_def_v_npv": "静态 NPV = V - I",
        "plt_def_v_cur": "当前 V0 (${v0:.1f}M)",
        "plt_def_v_trig": "投资触发值 V*(0) (${vt:.1f}M)",
        "plt_def_v_be": "盈亏平衡 I (${i:.1f}M)",
        "plt_bnd_title": "最优投资触发边界 V*(t) 与样本路径（种子 = {seed}）",
        "plt_bnd_x": "时间 t（年）",
        "plt_bnd_y": "项目价值 V(t)（百万美元）",
        "plt_bnd_curve": "触发边界 V*(t)",
        "plt_bnd_be": "静态平衡线 I",
        "plt_bnd_path": "模拟 GBM 路径",
        "plt_bnd_hit": "首次触及投资点",
        "plt_bnd_wait_lbl": "等待区域",
        "plt_bnd_inv_lbl": "立即投资区域",
        "plt_sig_title": "不确定性 (sigma) 如何抬升延迟期权价值与触发阈值",
        "plt_sig_x": "项目波动率 sigma (%)",
        "plt_sig_y1": "延迟期权价值（百万美元）",
        "plt_sig_y2": "投资触发值 V*(0)（百万美元）",
        "plt_sig_opt": "延迟期权价值",
        "plt_sig_npv": "静态 max(NPV, 0)",
        "plt_sig_trig": "投资触发值 V*(0)",
        # Tab 2: Expansion & Abandonment
        "t2_hdr": "经营灵活性：扩张期权与放弃期权估值",
        "t2_plain_hdr": "通俗理解：已投产项目内置的「上行看涨 + 下行看跌」保护",
        "t2_plain_body": (
            "项目建成后，管理层仍拥有宝贵的经营选择权。扩张期权类似美式看涨期权：若市场超预期繁荣，"
            "追加资本开支 I_exp 即可将项目规模放大至 e 倍。放弃期权类似美式看跌期权：若市场低迷，"
            "可按残值 S 清算止损。当两种选择权并存于同一项目时，执行其一会改变另一选择权的未来机会，"
            "从而产生期权交互项。"
        ),
        "t2_tbl_hdr": "管理灵活性估值拆解表",
        "row_base_pv": "基础项目现值（无期权）",
        "note_base_pv": "不含管理灵活性的现金流现值 V0",
        "row_exp_only": "独立扩张期权价值",
        "note_exp_only": "标的为 (e - 1)*V、行权价为 I_exp 的美式看涨期权",
        "row_abn_only": "独立放弃期权价值",
        "note_abn_only": "标的为 V、残值行权价为 S 的美式看跌期权",
        "row_comb_flex": "组合灵活性价值（扩张或放弃）",
        "note_comb_flex": "同一格点上管理层择优选择继续、扩张或放弃的联合价值",
        "row_interact": "期权交互项",
        "note_interact": "组合价值减去（扩张 + 放弃）；互斥选择下小于等于 0",
        "row_flex_pv": "含灵活性项目总现值",
        "note_flex_pv": "基础项目现值 V0 + 组合灵活性价值",
        "row_flex_npv": "含灵活性战略 NPV",
        "note_flex_npv": "静态 NPV + 组合灵活性价值（恒大于等于静态 NPV）",
        "row_exp_trig": "今日扩张触发值 V*_exp(0)",
        "note_exp_trig": "立即扩张战胜继续等待的临界项目价值",
        "row_abn_trig": "今日放弃触发值 V*_abn(0)",
        "note_abn_trig": "立即清算放弃战胜继续经营的临界项目价值",
        "plt_flex_v_title": "含灵活性项目总价值 vs 基础静态项目价值",
        "plt_flex_v_x": "基础项目现值 V（百万美元）",
        "plt_flex_v_y": "项目总价值（百万美元）",
        "plt_flex_v_comb": "项目 + 扩张与放弃",
        "plt_flex_v_exp": "项目 + 仅扩张",
        "plt_flex_v_abn": "项目 + 仅放弃",
        "plt_flex_v_base": "基础静态项目价值 (V)",
        "plt_flex_v_salv": "放弃残值底线 (S = ${s:.0f}M)",
        "plt_bar_title": "战略 NPV 构成拆解（百万美元）",
        "plt_bar_y": "价值（百万美元）",
        "bar_static": "静态 NPV",
        "bar_exp": "扩张期权",
        "bar_abn": "放弃期权",
        "bar_int": "交互项",
        "bar_total": "战略 NPV",
        "plt_reg_title": "(t, V) 格点上的最优经营决策区域图",
        "plt_reg_x": "时间 t（年）",
        "plt_reg_y": "项目价值 V（百万美元）",
        "reg_expand": "扩张",
        "reg_cont": "继续经营",
        "reg_abandon": "放弃清算",
        # Tab 3: Binomial Lattice Explorer
        "t3_hdr": "漂移居中重组二叉树格点浏览器",
        "t3_plain_hdr": "通俗理解：逆向归纳法如何给管理决策定价？",
        "t3_plain_body": (
            "二叉树将时间划分为 N 个细小步长。每一步中，项目价值在风险中性概率 (p, 1 - p) 下"
            "上涨倍数为 u 或下跌倍数为 d。估值从到期日 T 开始逐层倒推至今天，在每个节点上比较"
            "「立即行权价值」与「折现后的继续持有期望价值」，取较大者作为该节点最优价值。"
        ),
        "t3_param_hdr": "二叉树校准参数汇总（N = {n} 步）",
        "col_sym": "参数",
        "col_val": "数值",
        "col_desc": "公式与含义",
        "row_dt": "时间步长 dt",
        "desc_dt": "T / N（每步对应年数）",
        "row_u": "上涨因子 (u)",
        "desc_u": "exp((r - delta - 0.5*sigma^2)*dt + sigma*sqrt(dt))",
        "row_d": "下跌因子 (d)",
        "desc_d": "exp((r - delta - 0.5*sigma^2)*dt - sigma*sqrt(dt))",
        "row_p": "风险中性上涨概率 (p)",
        "desc_p": "(exp((r - delta)*dt) - d) / (u - d)，对任意 sigma >= 0 严格位于 (0, 1)",
        "row_cont0": "延迟期权继续等待价值 C0",
        "desc_cont0": "至少等待一步对应的折现期望期权价值",
        "row_ex0": "立即投资净收益 (V0 - I)",
        "desc_ex0": "在 t = 0 立即投资所获得的静态 NPV",
        "tree_steps_lbl": "预览格点层数（粗步长便于直观观察节点）",
        "plt_tree_title": "延迟期权粗步长二叉树示意（{n_vis} 步：节点展示 V 与期权值）",
        "plt_tree_x": "格点时间步",
        "plt_tree_y": "项目价值 V（百万美元）",
        "plt_tree_wait": "等待节点",
        "plt_tree_ex": "行权节点",
        # Tab 4: Verification Panel
        "t4_hdr": "数值与数学基准验证面板",
        "t4_plain": (
            "本面板独立检验 Lab V 的四项核心数学要求，展示参考值、计算值、误差指标与通过状态。"
        ),
        "ver_pass_banner": "全部验证项目通过（{passed}/{total}）。",
        "ver_warn_banner": "共通过 {passed}/{total} 项验证，请检查下方标记条目。",
        "ver_canon_note": (
            "提示：验证项 2（sigma -> 0 时立即投资最优）需满足 V0 > I 且 delta > r。"
            "因当前输入未同时满足，验证项 2 独立采用标准正 NPV 参数"
            "（V0 = ${v:.1f}M, I = ${i:.1f}M, r = {r:.1f}%, delta = {d:.1f}%）。"
        ),
        "col_check": "验证项目",
        "col_ref": "基准参考值",
        "col_comp": "计算值",
        "col_err": "误差 / 裕度",
        "col_crit": "通过标准",
        "col_status": "状态",
        "status_pass": "通过",
        "status_fail": "未通过",
        "chk1a_name": "1a. 延迟期权价值 >= 静态 NPV 法则 max(V0 - I, 0)",
        "chk1b_name": "1b. 含灵活性战略 NPV >= 静态 NPV（扩张与放弃）",
        "chk1_crit": "期权价值 >= 静态 NPV（裕度 >= 0）",
        "chk2_name": "2. sigma -> 0 时延迟期权收敛于静态 NPV 且立即投资最优",
        "chk2_crit": "|期权 - NPV| <= {tol:.0e} 且立即投资为真",
        "chk3_name": "3. 最优投资触发值 V*(0) 严格高于静态盈亏平衡点 (NPV = 0)",
        "chk3_crit": "V*(0) > I（触发倍数 > 1.0）",
        "chk4a_name": "4a. 延迟期权网格包络收敛：max(Err(400,401)) < max(Err(25,26)) 且 < 容差",
        "chk4b_name": "4b. 扩张/放弃二叉树随步数 N 增加收敛（对照 N=1000）",
        "chk4_crit": "max(Err(400,401)) < max(Err(25,26)) 且 < {tol:.2f}",
        "chk4_caption": "说明：CRR 二叉树网格因节点与投资行权价相对位置变化会产生 O(1/N) 阶奇偶锯齿振荡。因此延迟期权收敛性采用相邻奇偶步数包络误差 max(|V(N)\u2212V_ref|, |V(N+1)\u2212V_ref|) 在 N=25,26 与 N=400,401 之间比较，并保持原有容差不变。",
        "plt_ver_sig_title": "验证：波动率趋近 0 时延迟期权收敛于静态 NPV",
        "plt_ver_sig_x": "项目波动率 sigma（%，对数坐标）",
        "plt_ver_sig_y": "|延迟期权 - 静态 NPV|（百万美元，对数坐标）",
        "plt_ver_sig_lbl": "|Opt(sigma) - 静态 NPV|",
        "plt_ver_conv_title": "验证：二叉树估值误差随步数 N 增加收敛",
        "plt_ver_conv_x": "二叉树步数 N（对数坐标）",
        "plt_ver_conv_y": "|V(N) - V(N_ref=1000)|（百万美元，对数坐标）",
        "plt_ver_conv_d": "延迟期权误差",
        "plt_ver_conv_f": "扩张/放弃灵活性误差",
        "t4_conv_hdr": "二叉树步数收敛验证表（基准 N_ref = 1000）",
        "col_n": "步数 (N)",
        "col_def_val": "延迟期权值 ($M)",
        "col_def_err": "延迟绝对误差 ($M)",
        "col_flx_val": "扩张/放弃值 ($M)",
        "col_flx_err": "灵活性绝对误差 ($M)",
        "t4_sig_hdr": "波动率趋近零收敛验证表（检验收敛至静态 NPV）",
        "col_sig_pct": "波动率 sigma (%)",
        "col_opt_v": "延迟期权值 ($M)",
        "col_npv_ref": "静态 NPV ($M)",
        "col_abs_diff": "|期权 - NPV| ($M)",
        "col_ex_now": "是否立即投资最优？",
        "yes_lbl": "是",
        "no_lbl": "否",
        # Tab 5: Guide
        "t5_hdr": "通俗原理说明与实物期权核心公式",
        "g1_hdr": "1. 静态 NPV 与实物期权对比",
        "g1_body": (
            "传统静态折现现金流假设项目一旦启动便被动锁定；实物期权方法把管理层根据未来信息主动"
            "延迟、扩张或放弃项目的选择权纳入估值，使战略 NPV 始终不低于静态 NPV。"
        ),
        "g2_hdr": "2. 漂移居中重组二叉树格点",
        "g2_body": (
            "以风险中性对数漂移 (r - delta - 0.5*sigma^2)*dt 为中心构造上涨因子 u 与下跌因子 d，"
            "不仅严格匹配风险中性均值与方差，还能保证对任意 sigma -> 0 时上涨概率 p 始终严格位于 (0, 1)。"
        ),
        "g3_hdr": "3. 最优延迟投资与 Dixit-Pindyck 触发值",
        "g3_body": (
            "每个节点上延迟期权取「立即投资 (V - I)」与「继续等待」的较大者。当现金流收益率 delta > 0 时，"
            "存在有限的投资触发阈值 V*(t) > I；当期限 T 趋于无穷大时，V*(0) 收敛至 Dixit-Pindyck 永续触发值。"
        ),
        "g4_hdr": "4. 扩张、放弃期权及其交互作用",
        "g4_body": (
            "从含灵活性项目总价值中减去基础现值 V，即可分离出精确的增量灵活性价值 F。"
            "在每个节点上，管理层在继续经营、扩张净收益 (e - 1)*V - I_exp 与放弃净收益 S - V 三者中取最大。"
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
# 3. Core Real Options Binomial Lattice Engine (Pure NumPy + stdlib math)
# =============================================================================

def lattice_params(
    r: float, delta: float, sigma: float, maturity: float, n_steps: int
) -> tuple[float, float, float, float, float]:
    """Drift-centered recombining binomial lattice parameters (dt, u, d, p, disc).

    Guarantees 0 < p < 1 for all sigma >= 0 (including sigma -> 0) and exact martingale drift.
    """
    dt = maturity / float(n_steps)
    disc = math.exp(-r * dt)
    if sigma <= 1e-12:
        growth = math.exp((r - delta) * dt)
        return dt, growth, growth, 0.5, disc

    drift = (r - delta - 0.5 * sigma * sigma) * dt
    step = sigma * math.sqrt(dt)
    u = math.exp(drift + step)
    d = math.exp(drift - step)
    p = (math.exp((r - delta) * dt) - d) / (u - d)
    p = max(0.0, min(1.0, p))
    return dt, u, d, p, disc


def value_deferral_lattice(
    v0: float,
    capex: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    return_boundary: bool = False,
) -> dict[str, Any]:
    """Value an American deferral (option to invest) via recombining binomial lattice."""
    dt, u, d, p, disc = lattice_params(r, delta, sigma, maturity, n_steps)
    drift = (r - delta - 0.5 * sigma * sigma) * dt
    step = sigma * math.sqrt(dt)

    # Terminal layer i = N
    j_n = np.arange(n_steps + 1, dtype=float)
    v_layer = v0 * np.exp(n_steps * drift + (2.0 * j_n - n_steps) * step)
    opt_vals = np.maximum(v_layer - capex, 0.0)

    boundary_t = np.linspace(0.0, maturity, n_steps + 1) if return_boundary else None
    boundary_v = np.full(n_steps + 1, np.nan, dtype=float) if return_boundary else None
    if return_boundary:
        boundary_v[n_steps] = capex

    cont_0 = 0.0
    for i in range(n_steps - 1, -1, -1):
        j_i = np.arange(i + 1, dtype=float)
        v_i = v0 * np.exp(i * drift + (2.0 * j_i - i) * step)
        cont = disc * (p * opt_vals[1:] + (1.0 - p) * opt_vals[:-1])
        exer = v_i - capex
        opt_vals = np.maximum(cont, exer)

        if i == 0:
            cont_0 = float(cont[0])

        if return_boundary and i > 0:
            diff = exer - cont
            hit = np.where(diff >= -1e-12)[0]
            if len(hit) > 0:
                idx = int(hit[0])
                if idx == 0:
                    boundary_v[i] = float(v_i[0])
                else:
                    # Linear interpolation between last Wait node (idx-1) and first Exercise node (idx)
                    d0 = float(diff[idx - 1])
                    d1 = float(diff[idx])
                    w = (-d0) / max(d1 - d0, 1e-15)
                    boundary_v[i] = float(v_i[idx - 1] + w * (v_i[idx] - v_i[idx - 1]))

    val_0 = float(opt_vals[0])
    exer_0 = v0 - capex
    exercise_now = (exer_0 >= cont_0 - 1e-10) and (exer_0 > 0.0)

    res: dict[str, Any] = {
        "option_value": val_0,
        "continuation_0": cont_0,
        "exercise_0": exer_0,
        "exercise_now": exercise_now,
        "dt": dt,
        "u": u,
        "d": d,
        "p": p,
    }
    if return_boundary:
        res["boundary_t"] = boundary_t
        res["boundary_v"] = boundary_v
    return res


def find_deferral_trigger(
    capex: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
) -> float:
    """Find exact t=0 investment trigger V*(0) where (V - I) == C_0(V) via bisection."""
    if delta <= 1e-12 and sigma > 1e-7:
        return float("inf")

    def gap(v_try: float) -> float:
        res = value_deferral_lattice(v_try, capex, r, delta, sigma, maturity, n_steps)
        return (v_try - capex) - res["continuation_0"]

    # When sigma == 0 and delta > r, immediate exercise beats waiting right at V = I
    if sigma <= 1e-10:
        if delta >= r:
            return capex
        # Deterministic optimal wait threshold: V0*e^(-delta*T) - I*e^(-r*T) == V0 - I
        denom = max(1.0 - math.exp(-delta * maturity), 1e-12)
        return max(capex, capex * (1.0 - math.exp(-r * maturity)) / denom)

    lo = capex
    if gap(lo) >= 0.0:
        return capex

    hi = max(capex * 1.5, capex * (1.0 + 3.0 * sigma * math.sqrt(maturity)))
    for _ in range(30):
        if gap(hi) >= 0.0:
            break
        hi *= 1.6
        if hi > capex * 1e5:
            return float("inf")
    if gap(hi) < 0.0:
        return float("inf")

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if gap(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def dixit_pindyck_perpetual_trigger(capex: float, r: float, delta: float, sigma: float) -> float:
    """Closed-form perpetual (T -> inf) Dixit-Pindyck investment trigger V*_inf."""
    if delta <= 1e-12:
        return float("inf")
    if sigma <= 1e-10:
        return capex * max(1.0, r / delta)
    s2 = sigma * sigma
    a = 0.5 - (r - delta) / s2
    disc = a * a + (2.0 * r) / s2
    beta1 = a + math.sqrt(max(disc, 0.0))
    if beta1 <= 1.0 + 1e-12:
        return float("inf")
    return (beta1 / (beta1 - 1.0)) * capex


def value_flexibility_lattice(
    v0: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    exp_mult: float,
    exp_cost: float,
    salvage: float,
    allow_expand: bool = True,
    allow_abandon: bool = True,
    return_policy_grid: bool = False,
) -> dict[str, Any]:
    """Value incremental managerial flexibility F (Expansion, Abandonment, or Combined).

    Exact identity: Total Flexible Project PV = V0 + F0 for any cash-flow yield delta >= 0.
    """
    dt, u, d, p, disc = lattice_params(r, delta, sigma, maturity, n_steps)
    drift = (r - delta - 0.5 * sigma * sigma) * dt
    step = sigma * math.sqrt(dt)

    j_n = np.arange(n_steps + 1, dtype=float)
    v_n = v0 * np.exp(n_steps * drift + (2.0 * j_n - n_steps) * step)
    f_vals = np.zeros_like(v_n)
    if allow_expand:
        f_vals = np.maximum(f_vals, (exp_mult - 1.0) * v_n - exp_cost)
    if allow_abandon:
        f_vals = np.maximum(f_vals, salvage - v_n)

    policy_t: list[float] = []
    policy_v: list[float] = []
    policy_code: list[int] = []  # -1 = abandon, 0 = continue, +1 = expand

    stride = max(1, n_steps // 35)
    cont_0 = 0.0

    for i in range(n_steps - 1, -1, -1):
        j_i = np.arange(i + 1, dtype=float)
        v_i = v0 * np.exp(i * drift + (2.0 * j_i - i) * step)
        cont = disc * (p * f_vals[1:] + (1.0 - p) * f_vals[:-1])

        best = cont.copy()
        codes = np.zeros(i + 1, dtype=int)

        if allow_expand:
            exp_pay = (exp_mult - 1.0) * v_i - exp_cost
            mask_e = exp_pay > best + 1e-12
            best = np.where(mask_e, exp_pay, best)
            codes = np.where(mask_e, 1, codes)

        if allow_abandon:
            abn_pay = salvage - v_i
            mask_a = abn_pay > best + 1e-12
            best = np.where(mask_a, abn_pay, best)
            codes = np.where(mask_a, -1, codes)

        f_vals = best
        if i == 0:
            cont_0 = float(cont[0])

        if return_policy_grid and (i % stride == 0 or i == 0):
            t_cur = i * dt
            # Subsample node density when N is large so plotting stays crisp and fast
            node_stride = max(1, (i + 1) // 45)
            for idx_n in range(0, i + 1, node_stride):
                policy_t.append(t_cur)
                policy_v.append(float(v_i[idx_n]))
                policy_code.append(int(codes[idx_n]))

    res: dict[str, Any] = {
        "flex_value": float(f_vals[0]),
        "total_pv": v0 + float(f_vals[0]),
        "continuation_0": cont_0,
    }
    if return_policy_grid:
        res["policy_t"] = np.asarray(policy_t, dtype=float)
        res["policy_v"] = np.asarray(policy_v, dtype=float)
        res["policy_code"] = np.asarray(policy_code, dtype=int)
    return res


def find_expansion_trigger(
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    exp_mult: float,
    exp_cost: float,
) -> float:
    """Find t=0 expansion trigger V*_exp(0) where (e - 1)*V - I_exp == C0_exp(V)."""
    eff_strike = exp_cost / max(exp_mult - 1.0, 1e-9)
    return find_deferral_trigger(eff_strike, r, delta, sigma, maturity, n_steps)


def find_abandonment_trigger(
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    salvage: float,
) -> float:
    """Find t=0 abandonment trigger V*_abn(0) where (S - V) == C0_abn(V) via bisection."""
    if salvage <= 0.0:
        return 0.0

    def gap(v_try: float) -> float:
        res = value_flexibility_lattice(
            v_try, r, delta, sigma, maturity, n_steps, 1.5, 1e9, salvage, False, True
        )
        return (salvage - v_try) - res["continuation_0"]

    lo = max(1e-4, salvage * 1e-4)
    hi = salvage
    if gap(lo) < 0.0:
        return 0.0
    if gap(hi) >= 0.0:
        return salvage

    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if gap(mid) >= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_coarse_deferral_tree(
    v0: float,
    capex: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_vis: int,
) -> dict[str, Any]:
    """Build full node arrays for a compact coarse lattice visual (n_vis <= 8)."""
    dt, u, d, p, disc = lattice_params(r, delta, sigma, maturity, n_vis)
    drift = (r - delta - 0.5 * sigma * sigma) * dt
    step = sigma * math.sqrt(dt)

    v_nodes: list[np.ndarray] = []
    for i in range(n_vis + 1):
        j_i = np.arange(i + 1, dtype=float)
        v_nodes.append(v0 * np.exp(i * drift + (2.0 * j_i - i) * step))

    opt_nodes: list[np.ndarray] = [np.zeros(i + 1, dtype=float) for i in range(n_vis + 1)]
    ex_flags: list[np.ndarray] = [np.zeros(i + 1, dtype=bool) for i in range(n_vis + 1)]

    opt_nodes[n_vis] = np.maximum(v_nodes[n_vis] - capex, 0.0)
    ex_flags[n_vis] = (v_nodes[n_vis] - capex) > 0.0

    for i in range(n_vis - 1, -1, -1):
        cont = disc * (p * opt_nodes[i + 1][1:] + (1.0 - p) * opt_nodes[i + 1][:-1])
        exer = v_nodes[i] - capex
        opt_nodes[i] = np.maximum(cont, exer)
        ex_flags[i] = (exer >= cont - 1e-10) & (exer > 0.0)

    return {"v_nodes": v_nodes, "opt_nodes": opt_nodes, "ex_flags": ex_flags}


@st.cache_data(show_spinner=False)
def simulate_project_paths(
    v0: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Seed-fixed risk-neutral GBM project value sample trajectories."""
    rng = np.random.default_rng(int(seed))
    dt = maturity / float(n_steps)
    drift = (r - delta - 0.5 * sigma * sigma) * dt
    vol_s = sigma * math.sqrt(dt)

    z = rng.standard_normal((n_steps, n_paths))
    log_paths = np.zeros((n_steps + 1, n_paths), dtype=float)
    log_paths[1:] = np.cumsum(drift + vol_s * z, axis=0)
    paths = v0 * np.exp(log_paths)
    t_grid = np.linspace(0.0, maturity, n_steps + 1)
    return t_grid, paths


# =============================================================================
# 4. Independent Verification Suite
# =============================================================================

@st.cache_data(show_spinner=False)
def run_verification_suite(
    v0: float,
    capex: float,
    r: float,
    delta: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    exp_mult: float,
    exp_cost: float,
    salvage: float,
) -> dict[str, Any]:
    """Independently run all four required Lab V verification audits."""
    static_npv = v0 - capex
    static_rule = max(static_npv, 0.0)

    # Check 1: Option values >= Static NPV
    def_cur = value_deferral_lattice(v0, capex, r, delta, sigma, maturity, n_steps)
    flx_cur = value_flexibility_lattice(
        v0, r, delta, sigma, maturity, n_steps, exp_mult, exp_cost, salvage, True, True
    )
    flex_npv = static_npv + flx_cur["flex_value"]

    # Check 2: sigma -> 0 converges to Static NPV with immediate exercise optimal
    used_canon_sig = (v0 <= capex) or (delta <= r)
    v_s = max(v0, 1.15 * capex) if used_canon_sig else v0
    d_s = max(delta, r + 0.02) if used_canon_sig else delta
    npv_s = v_s - capex

    sig_ladder = [0.30, 0.15, 0.05, 0.01, 0.001, 1e-5]
    sig_rows: list[dict[str, Any]] = []
    for sg in sig_ladder:
        res_sg = value_deferral_lattice(v_s, capex, r, d_s, sg, maturity, max(120, n_steps))
        sig_rows.append(
            {
                "sigma": sg,
                "opt_val": res_sg["option_value"],
                "npv_ref": npv_s,
                "abs_err": abs(res_sg["option_value"] - npv_s),
                "exercise_now": res_sg["exercise_now"],
            }
        )

    # Check 3: Investment trigger V*(0) > break-even NPV = 0 level (I)
    trig_0 = find_deferral_trigger(capex, r, delta, sigma, maturity, min(n_steps, 160))

    # Check 4: Lattice convergence as steps increase (vs N_ref = 1000)
    n_ref = 1000
    ref_def = value_deferral_lattice(v0, capex, r, delta, sigma, maturity, n_ref)["option_value"]
    ref_flx = value_flexibility_lattice(
        v0, r, delta, sigma, maturity, n_ref, exp_mult, exp_cost, salvage, True, True
    )["flex_value"]

    n_ladder = [25, 26, 50, 100, 200, 400, 401]
    conv_rows: list[dict[str, float]] = []
    for nk in n_ladder:
        dv = value_deferral_lattice(v0, capex, r, delta, sigma, maturity, nk)["option_value"]
        fv = value_flexibility_lattice(
            v0, r, delta, sigma, maturity, nk, exp_mult, exp_cost, salvage, True, True
        )["flex_value"]
        conv_rows.append(
            {
                "n": float(nk),
                "def_val": dv,
                "def_err": abs(dv - ref_def),
                "flx_val": fv,
                "flx_err": abs(fv - ref_flx),
            }
        )

    return {
        "static_npv": static_npv,
        "static_rule": static_rule,
        "def_val": def_cur["option_value"],
        "flex_npv": flex_npv,
        "used_canon_sig": used_canon_sig,
        "v_s": v_s,
        "d_s": d_s,
        "sig_rows": sig_rows,
        "trig_0": trig_0,
        "ref_def": ref_def,
        "ref_flx": ref_flx,
        "conv_rows": conv_rows,
    }


# =============================================================================
# 5. Validation & Formatting Helpers
# =============================================================================

def validate_inputs(
    v0: float,
    capex: float,
    maturity: float,
    sigma: float,
    delta: float,
    exp_mult: float,
    exp_cost: float,
    salvage: float,
    n_steps: int,
    t: dict[str, str],
) -> list[str]:
    """Return localized validation errors (empty if all inputs are valid)."""
    errs: list[str] = []
    if v0 <= 0.0:
        errs.append(t["val_v0_pos"])
    if capex <= 0.0:
        errs.append(t["val_capex_pos"])
    if maturity < 0.1 or maturity > 15.0:
        errs.append(t["val_t_pos"])
    if sigma < 0.0 or sigma > 1.50:
        errs.append(t["val_sigma_nonneg"])
    if delta < 0.0:
        errs.append(t["val_delta_nonneg"])
    if exp_mult <= 1.0:
        errs.append(t["val_exp_mult"])
    if exp_cost <= 0.0:
        errs.append(t["val_exp_cost"])
    if salvage < 0.0:
        errs.append(t["val_salvage"])
    if n_steps < 10:
        errs.append(t["val_steps"])
    return errs


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean Markdown table without pandas."""
    h_line = "| " + " | ".join(headers) + " |"
    s_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    b_lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([h_line, s_line] + b_lines)


def fmt_trigger(val: float) -> str:
    """Format finite or infinite trigger value cleanly."""
    if not math.isfinite(val):
        return "∞"
    return f"${val:.2f}M"


# =============================================================================
# 6. Streamlit Application Layout
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="#26 · Real Options", layout="wide")

    # Language toggle
    lang_choice = st.sidebar.radio(
        TRANSLATIONS["en"]["lang_label"],
        options=["English", "中文"],
        horizontal=True, key="flab::w::lab26::lang",
    )
    lang = "en" if lang_choice == "English" else "zh"
    t = TRANSLATIONS[lang]

    can_plot_zh = configure_matplotlib_fonts(lang)
    pt = t if (lang == "en" or can_plot_zh) else TRANSLATIONS["en"]

    # Sidebar: Project & Market
    st.sidebar.markdown(f"### {t['sb_proj_hdr']}")
    v0 = st.sidebar.number_input(t["inp_v0"], min_value=5.0, max_value=1000.0, step=5.0, key="flab::w::lab26::v0")
    capex = st.sidebar.number_input(t["inp_capex"], min_value=5.0, max_value=1000.0, step=5.0, key="flab::w::lab26::capex")
    r_pct = st.sidebar.slider(t["inp_r"], min_value=0.0, max_value=12.0, step=0.25, key="flab::w::lab26::r_pct")
    delta_pct = st.sidebar.slider(
        t["inp_delta"], min_value=0.0, max_value=15.0, step=0.25, help=t["help_delta"], key="flab::w::lab26::delta_pct"
    )
    sigma_pct = st.sidebar.slider(t["inp_sigma"], min_value=0.0, max_value=90.0, step=1.0, key="flab::w::lab26::sigma_pct")
    maturity = st.sidebar.slider(t["inp_t"], min_value=0.5, max_value=10.0, step=0.5, key="flab::w::lab26::maturity")

    # Sidebar: Expansion & Abandonment
    st.sidebar.markdown(f"### {t['sb_flex_hdr']}")
    exp_mult = st.sidebar.slider(
        t["inp_exp_mult"], min_value=1.10, max_value=2.50, step=0.05, help=t["help_exp_mult"], key="flab::w::lab26::exp_mult"
    )
    exp_cost = st.sidebar.number_input(t["inp_exp_cost"], min_value=1.0, max_value=500.0, step=5.0, key="flab::w::lab26::exp_cost")
    salvage = st.sidebar.number_input(
        t["inp_salvage"], min_value=0.0, max_value=500.0, step=5.0, help=t["help_salvage"], key="flab::w::lab26::salvage"
    )

    # Sidebar: Lattice & Simulation
    st.sidebar.markdown(f"### {t['sb_num_hdr']}")
    n_steps = st.sidebar.slider(t["inp_n_steps"], min_value=25, max_value=400, step=25, key="flab::w::lab26::n_steps")
    seed = st.sidebar.number_input(
        t["inp_seed"], min_value=0, max_value=999999, step=1, help=t["help_seed"], key="flab::w::lab26::seed"
    )

    r = r_pct / 100.0
    delta = delta_pct / 100.0
    sigma = sigma_pct / 100.0

    # Title
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Validation
    val_errs = validate_inputs(
        v0, capex, maturity, sigma, delta, exp_mult, exp_cost, salvage, n_steps, t
    )
    if val_errs:
        st.error(t["val_err_hdr"])
        for msg in val_errs:
            st.markdown(f"- {msg}")
        st.stop()

    # Advisories
    if delta <= 1e-9 and sigma > 1e-6:
        st.warning(t["warn_zero_delta"])
    elif delta <= r:
        st.info(t["warn_low_delta"].format(delta_pct=delta_pct, r_pct=r_pct))

    # Core Computations
    static_npv = v0 - capex
    static_rule = max(static_npv, 0.0)

    defer = value_deferral_lattice(
        v0, capex, r, delta, sigma, maturity, n_steps, return_boundary=True
    )
    trig_0 = find_deferral_trigger(capex, r, delta, sigma, maturity, min(n_steps, 160))
    dp_trig = dixit_pindyck_perpetual_trigger(capex, r, delta, sigma)
    wait_prem = defer["option_value"] - static_rule

    exp_only = value_flexibility_lattice(
        v0, r, delta, sigma, maturity, n_steps, exp_mult, exp_cost, salvage, True, False
    )
    abn_only = value_flexibility_lattice(
        v0, r, delta, sigma, maturity, n_steps, exp_mult, exp_cost, salvage, False, True
    )
    comb_flex = value_flexibility_lattice(
        v0,
        r,
        delta,
        sigma,
        maturity,
        n_steps,
        exp_mult,
        exp_cost,
        salvage,
        True,
        True,
        return_policy_grid=True,
    )
    interaction = comb_flex["flex_value"] - (exp_only["flex_value"] + abn_only["flex_value"])
    flex_npv = static_npv + comb_flex["flex_value"]

    exp_trig = find_expansion_trigger(r, delta, sigma, maturity, min(n_steps, 120), exp_mult, exp_cost)
    abn_trig = find_abandonment_trigger(r, delta, sigma, maturity, min(n_steps, 120), salvage)

    verif = run_verification_suite(
        v0, capex, r, delta, sigma, maturity, n_steps, exp_mult, exp_cost, salvage
    )

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t["kpi_static_npv"],
        f"${static_npv:+.2f}M",
        t["kpi_static_inv"] if static_npv >= 0.0 else t["kpi_static_rej"],
    )
    k2.metric(
        t["kpi_defer_val"],
        f"${defer['option_value']:.2f}M",
        t["kpi_wait_prem"].format(prem=wait_prem),
    )
    if math.isfinite(trig_0):
        trig_mult = trig_0 / capex
        trig_delta = (
            t["kpi_trig_now"].format(mult=trig_mult)
            if v0 >= trig_0 - 1e-6
            else t["kpi_trig_wait"].format(mult=trig_mult)
        )
    else:
        trig_delta = t["kpi_trig_inf"]
    k3.metric(t["kpi_trigger"], fmt_trigger(trig_0), trig_delta)
    k4.metric(
        t["kpi_flex_npv"],
        f"${flex_npv:+.2f}M",
        t["kpi_flex_prem"].format(prem=comb_flex["flex_value"]),
    )

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [t["tab_defer"], t["tab_flex"], t["tab_tree"], t["tab_verify"], t["tab_guide"]]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Deferral Option & Trigger Boundary
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader(t["t1_hdr"])
        with st.expander(t["t1_plain_hdr"], expanded=True):
            st.write(t["t1_plain_body"])
            st.latex(
                r"F_{\mathrm{defer}}(V_0) = \sup_{\tau \in [0, T]} \mathbb{E}^{\mathbb{Q}}\!\left["
                r"e^{-r\tau}\max(V_\tau - I, 0)\right] \ge \max(V_0 - I, 0)"
            )

        st.markdown(f"#### {t['t1_tbl_hdr']}")
        act_str = t["act_invest"] if defer["exercise_now"] else t["act_wait"]
        trig_mult_str = f"{trig_0 / capex:.3f}x" if math.isfinite(trig_0) else "∞"
        t1_rows = [
            [t["row_static_npv"], f"${static_npv:+.2f}M", t["note_static_npv"]],
            [t["row_static_rule"], f"${static_rule:.2f}M", t["note_static_rule"]],
            [t["row_defer_val"], f"**${defer['option_value']:.2f}M**", t["note_defer_val"]],
            [t["row_wait_val"], f"${wait_prem:+.2f}M", t["note_wait_val"]],
            [t["row_action"], f"**{act_str}**", t["note_action"]],
            [t["row_be"], f"${capex:.2f}M", t["note_be"]],
            [t["row_trig0"], f"**{fmt_trigger(trig_0)}**", t["note_trig0"]],
            [t["row_trig_mult"], trig_mult_str, t["note_trig_mult"]],
            [t["row_dp_trig"], fmt_trigger(dp_trig), t["note_dp_trig"]],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_value"], t["col_notes"]], t1_rows))

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            v_hi_plot = max(2.2 * capex, 1.35 * v0, (1.25 * trig_0) if math.isfinite(trig_0) else 2.2 * capex)
            v_grid = np.linspace(0.35 * capex, v_hi_plot, 45)
            opt_curve = [
                value_deferral_lattice(float(vv), capex, r, delta, sigma, maturity, min(n_steps, 120))["option_value"]
                for vv in v_grid
            ]
            npv_curve = v_grid - capex

            fig_d1, ax_d1 = plt.subplots(figsize=(6.2, 4.1))
            ax_d1.plot(v_grid, opt_curve, color="#1f77b4", lw=2.3, label=pt["plt_def_v_opt"])
            ax_d1.plot(v_grid, npv_curve, color="#ff7f0e", ls="--", lw=1.8, label=pt["plt_def_v_npv"])
            ax_d1.axhline(0.0, color="#666666", lw=0.9, ls=":")
            ax_d1.axvline(capex, color="#7f7f7f", ls="-.", lw=1.2, label=pt["plt_def_v_be"].format(i=capex))
            ax_d1.axvline(v0, color="#2ca02c", ls=":", lw=1.5, label=pt["plt_def_v_cur"].format(v0=v0))
            if math.isfinite(trig_0) and trig_0 <= v_hi_plot:
                ax_d1.axvline(
                    trig_0, color="#d62728", ls="--", lw=1.6, label=pt["plt_def_v_trig"].format(vt=trig_0)
                )
                ax_d1.scatter([trig_0], [trig_0 - capex], color="#d62728", s=60, zorder=6)
            ax_d1.scatter([v0], [defer["option_value"]], color="#2ca02c", s=55, zorder=6)
            ax_d1.set_title(pt["plt_def_v_title"])
            ax_d1.set_xlabel(pt["plt_def_v_x"])
            ax_d1.set_ylabel(pt["plt_def_v_y"])
            ax_d1.grid(alpha=0.25)
            ax_d1.legend(fontsize=7.8)
            fig_d1.tight_layout()
            st.pyplot(fig_d1)
            plt.close(fig_d1)

        with col_d2:
            t_sim, paths_sim = simulate_project_paths(
                v0, r, delta, sigma, maturity, n_steps, 8, int(seed)
            )
            bnd_t = defer["boundary_t"]
            bnd_v = defer["boundary_v"].copy()
            if math.isfinite(trig_0):
                bnd_v[0] = trig_0

            fig_d2, ax_d2 = plt.subplots(figsize=(6.2, 4.1))
            valid_b = np.isfinite(bnd_v)
            if np.any(valid_b):
                ax_d2.plot(
                    bnd_t[valid_b],
                    bnd_v[valid_b],
                    color="#d62728",
                    lw=2.4,
                    zorder=5,
                    label=pt["plt_bnd_curve"],
                )
                y_top = max(float(np.nanmax(bnd_v)) * 1.25, float(np.percentile(paths_sim, 96)) * 1.1)
                ax_d2.fill_between(
                    bnd_t[valid_b], bnd_v[valid_b], y_top, color="#2ca02c", alpha=0.08
                )
                ax_d2.fill_between(
                    bnd_t[valid_b], 0.0, bnd_v[valid_b], color="#ff7f0e", alpha=0.06
                )
            else:
                y_top = float(np.percentile(paths_sim, 98)) * 1.15

            ax_d2.axhline(capex, color="#7f7f7f", ls="--", lw=1.2, label=pt["plt_bnd_be"])

            hit_labeled = False
            for p_idx in range(paths_sim.shape[1]):
                p_vals = paths_sim[:, p_idx]
                ax_d2.plot(
                    t_sim,
                    p_vals,
                    color="#4e79a7",
                    lw=1.0,
                    alpha=0.65,
                    label=pt["plt_bnd_path"] if p_idx == 0 else None,
                )
                if np.any(valid_b):
                    cross = np.where(valid_b & (p_vals >= bnd_v))[0]
                    if len(cross) > 0:
                        c0 = int(cross[0])
                        ax_d2.scatter(
                            [t_sim[c0]],
                            [p_vals[c0]],
                            color="#d62728",
                            s=36,
                            zorder=7,
                            label=pt["plt_bnd_hit"] if not hit_labeled else None,
                        )
                        hit_labeled = True

            ax_d2.set_ylim(0.0, y_top)
            ax_d2.set_title(pt["plt_bnd_title"].format(seed=int(seed)))
            ax_d2.set_xlabel(pt["plt_bnd_x"])
            ax_d2.set_ylabel(pt["plt_bnd_y"])
            ax_d2.grid(alpha=0.25)
            ax_d2.legend(fontsize=7.8)
            fig_d2.tight_layout()
            st.pyplot(fig_d2)
            plt.close(fig_d2)

        # Sensitivity to volatility
        sig_sweep = np.linspace(0.02, 0.70, 18)
        opt_sw = [
            value_deferral_lattice(v0, capex, r, delta, float(s_v), maturity, min(n_steps, 120))["option_value"]
            for s_v in sig_sweep
        ]
        trig_sw = [
            find_deferral_trigger(capex, r, delta, float(s_v), maturity, min(n_steps, 100))
            for s_v in sig_sweep
        ]
        fig_s, ax_s1 = plt.subplots(figsize=(9.5, 3.4))
        ax_s1.plot(sig_sweep * 100.0, opt_sw, marker="o", ms=3.5, lw=2.0, color="#1f77b4", label=pt["plt_sig_opt"])
        ax_s1.axhline(static_rule, color="#2ca02c", ls=":", lw=1.6, label=pt["plt_sig_npv"])
        ax_s1.set_xlabel(pt["plt_sig_x"])
        ax_s1.set_ylabel(pt["plt_sig_y1"], color="#1f77b4")
        ax_s1.tick_params(axis="y", labelcolor="#1f77b4")
        ax_s1.grid(alpha=0.25)

        if delta > 1e-9:
            ax_s2 = ax_s1.twinx()
            ax_s2.plot(
                sig_sweep * 100.0, trig_sw, marker="s", ms=3.5, lw=1.8, ls="--", color="#d62728", label=pt["plt_sig_trig"]
            )
            ax_s2.set_ylabel(pt["plt_sig_y2"], color="#d62728")
            ax_s2.tick_params(axis="y", labelcolor="#d62728")
            lines1, lbls1 = ax_s1.get_legend_handles_labels()
            lines2, lbls2 = ax_s2.get_legend_handles_labels()
            ax_s1.legend(lines1 + lines2, lbls1 + lbls2, fontsize=8.2, loc="upper left")
        else:
            ax_s1.legend(fontsize=8.2, loc="upper left")
        ax_s1.set_title(pt["plt_sig_title"])
        fig_s.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

    # -------------------------------------------------------------------------
    # TAB 2: Expansion & Abandonment Options
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader(t["t2_hdr"])
        with st.expander(t["t2_plain_hdr"], expanded=True):
            st.write(t["t2_plain_body"])
            st.latex(
                r"F_{i,j} = \max\!\Big(\underbrace{e^{-r\Delta t}\mathbb{E}^{\mathbb{Q}}[F_{i+1}]}_{\text{Continue}},\; "
                r"\underbrace{(e - 1)V_{i,j} - I_{\mathrm{exp}}}_{\text{Expand}},\; "
                r"\underbrace{S - V_{i,j}}_{\text{Abandon}}\Big), \qquad "
                r"\mathrm{NPV}_{\mathrm{flex}} = (V_0 - I) + F_0"
            )

        st.markdown(f"#### {t['t2_tbl_hdr']}")
        t2_rows = [
            [t["row_base_pv"], f"${v0:.2f}M", t["note_base_pv"]],
            [t["row_static_npv"], f"${static_npv:+.2f}M", t["note_static_npv"]],
            [t["row_exp_only"], f"+${exp_only['flex_value']:.2f}M", t["note_exp_only"]],
            [t["row_abn_only"], f"+${abn_only['flex_value']:.2f}M", t["note_abn_only"]],
            [t["row_comb_flex"], f"**+${comb_flex['flex_value']:.2f}M**", t["note_comb_flex"]],
            [t["row_interact"], f"${interaction:+.2f}M", t["note_interact"]],
            [t["row_flex_pv"], f"${comb_flex['total_pv']:.2f}M", t["note_flex_pv"]],
            [t["row_flex_npv"], f"**${flex_npv:+.2f}M**", t["note_flex_npv"]],
            [t["row_exp_trig"], fmt_trigger(exp_trig), t["note_exp_trig"]],
            [t["row_abn_trig"], fmt_trigger(abn_trig), t["note_abn_trig"]],
        ]
        st.markdown(markdown_table([t["col_metric"], t["col_value"], t["col_notes"]], t2_rows))

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            v_lo_f = max(5.0, min(0.35 * v0, 0.5 * salvage if salvage > 0 else 0.35 * v0))
            v_hi_f = max(2.0 * v0, 1.4 * exp_cost / max(exp_mult - 1.0, 0.05))
            v_fgrid = np.linspace(v_lo_f, v_hi_f, 40)
            pv_comb = []
            pv_exp = []
            pv_abn = []
            n_fast = min(n_steps, 100)
            for vv in v_fgrid:
                pv_comb.append(
                    value_flexibility_lattice(
                        float(vv), r, delta, sigma, maturity, n_fast, exp_mult, exp_cost, salvage, True, True
                    )["total_pv"]
                )
                pv_exp.append(
                    value_flexibility_lattice(
                        float(vv), r, delta, sigma, maturity, n_fast, exp_mult, exp_cost, salvage, True, False
                    )["total_pv"]
                )
                pv_abn.append(
                    value_flexibility_lattice(
                        float(vv), r, delta, sigma, maturity, n_fast, exp_mult, exp_cost, salvage, False, True
                    )["total_pv"]
                )

            fig_f1, ax_f1 = plt.subplots(figsize=(6.2, 4.1))
            ax_f1.plot(v_fgrid, pv_comb, color="#1f77b4", lw=2.3, label=pt["plt_flex_v_comb"])
            ax_f1.plot(v_fgrid, pv_exp, color="#2ca02c", ls="--", lw=1.6, label=pt["plt_flex_v_exp"])
            ax_f1.plot(v_fgrid, pv_abn, color="#ff7f0e", ls="-.", lw=1.6, label=pt["plt_flex_v_abn"])
            ax_f1.plot(v_fgrid, v_fgrid, color="#555555", ls=":", lw=1.4, label=pt["plt_flex_v_base"])
            if salvage > 0.0:
                ax_f1.axhline(
                    salvage, color="#d62728", ls=":", lw=1.2, label=pt["plt_flex_v_salv"].format(s=salvage)
                )
            ax_f1.scatter([v0], [comb_flex["total_pv"]], color="#1f77b4", s=58, zorder=6)
            ax_f1.set_title(pt["plt_flex_v_title"])
            ax_f1.set_xlabel(pt["plt_flex_v_x"])
            ax_f1.set_ylabel(pt["plt_flex_v_y"])
            ax_f1.grid(alpha=0.25)
            ax_f1.legend(fontsize=7.8)
            fig_f1.tight_layout()
            st.pyplot(fig_f1)
            plt.close(fig_f1)

        with col_f2:
            fig_f2, ax_f2 = plt.subplots(figsize=(6.2, 4.1))
            bar_labels = [
                pt["bar_static"],
                pt["bar_exp"],
                pt["bar_abn"],
                pt["bar_int"],
                pt["bar_total"],
            ]
            bar_vals = [
                static_npv,
                exp_only["flex_value"],
                abn_only["flex_value"],
                interaction,
                flex_npv,
            ]
            bar_cols = ["#7f7f7f", "#2ca02c", "#ff7f0e", "#d62728", "#1f77b4"]
            bars = ax_f2.bar(np.arange(len(bar_vals)), bar_vals, color=bar_cols, width=0.58)
            ax_f2.axhline(0.0, color="#333333", lw=1.0)
            for rect, val in zip(bars, bar_vals, strict=True):
                y_pos = val + (1.0 if val >= 0.0 else -1.5)
                ax_f2.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    y_pos,
                    f"{val:+.1f}",
                    ha="center",
                    va="bottom" if val >= 0.0 else "top",
                    fontsize=8.5,
                )
            ax_f2.set_xticks(np.arange(len(bar_labels)))
            ax_f2.set_xticklabels(bar_labels, fontsize=8.5)
            ax_f2.set_title(pt["plt_bar_title"])
            ax_f2.set_ylabel(pt["plt_bar_y"])
            ax_f2.grid(axis="y", alpha=0.25)
            fig_f2.tight_layout()
            st.pyplot(fig_f2)
            plt.close(fig_f2)

        # Operational Policy Map
        fig_reg, ax_reg = plt.subplots(figsize=(9.5, 3.6))
        p_t = comb_flex["policy_t"]
        p_v = comb_flex["policy_v"]
        p_c = comb_flex["policy_code"]
        y_cap = max(2.6 * v0, 1.5 * exp_cost / max(exp_mult - 1.0, 0.05))
        in_view = p_v <= y_cap
        for code, col, lbl in [
            (1, "#2ca02c", pt["reg_expand"]),
            (0, "#4e79a7", pt["reg_cont"]),
            (-1, "#d62728", pt["reg_abandon"]),
        ]:
            m = in_view & (p_c == code)
            if np.any(m):
                ax_reg.scatter(p_t[m], p_v[m], s=14, alpha=0.75, color=col, label=lbl)
        ax_reg.axhline(v0, color="#333333", ls=":", lw=1.0)
        ax_reg.set_ylim(0.0, y_cap)
        ax_reg.set_title(pt["plt_reg_title"])
        ax_reg.set_xlabel(pt["plt_reg_x"])
        ax_reg.set_ylabel(pt["plt_reg_y"])
        ax_reg.grid(alpha=0.25)
        ax_reg.legend(fontsize=8.5, markerscale=1.8)
        fig_reg.tight_layout()
        st.pyplot(fig_reg)
        plt.close(fig_reg)

    # -------------------------------------------------------------------------
    # TAB 3: Binomial Lattice Explorer
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader(t["t3_hdr"])
        with st.expander(t["t3_plain_hdr"], expanded=True):
            st.write(t["t3_plain_body"])

        st.markdown(f"#### {t['t3_param_hdr'].format(n=n_steps)}")
        lat_rows = [
            [t["row_dt"], f"{defer['dt']:.5f}", t["desc_dt"]],
            [t["row_u"], f"{defer['u']:.6f}", t["desc_u"]],
            [t["row_d"], f"{defer['d']:.6f}", t["desc_d"]],
            [t["row_p"], f"{defer['p']:.6f}", t["desc_p"]],
            [t["row_cont0"], f"${defer['continuation_0']:.4f}M", t["desc_cont0"]],
            [t["row_ex0"], f"${defer['exercise_0']:+.4f}M", t["desc_ex0"]],
        ]
        st.markdown(markdown_table([t["col_sym"], t["col_val"], t["col_desc"]], lat_rows))

        n_vis = st.slider(t["tree_steps_lbl"], min_value=3, max_value=6, step=1, key="flab::w::lab26::n_vis")
        tree = build_coarse_deferral_tree(v0, capex, r, delta, sigma, maturity, n_vis)

        fig_tr, ax_tr = plt.subplots(figsize=(9.5, 4.6))
        for i in range(n_vis):
            for j in range(i + 1):
                y_cur = tree["v_nodes"][i][j]
                y_dn = tree["v_nodes"][i + 1][j]
                y_up = tree["v_nodes"][i + 1][j + 1]
                ax_tr.plot([i, i + 1], [y_cur, y_up], color="#aaaaaa", lw=1.0, zorder=1)
                ax_tr.plot([i, i + 1], [y_cur, y_dn], color="#aaaaaa", lw=1.0, zorder=1)

        wait_lbl_done = False
        ex_lbl_done = False
        for i in range(n_vis + 1):
            for j in range(i + 1):
                yv = tree["v_nodes"][i][j]
                ov = tree["opt_nodes"][i][j]
                is_ex = bool(tree["ex_flags"][i][j])
                col = "#d62728" if is_ex else "#1f77b4"
                lbl = None
                if is_ex and not ex_lbl_done:
                    lbl = pt["plt_tree_ex"]
                    ex_lbl_done = True
                elif (not is_ex) and not wait_lbl_done:
                    lbl = pt["plt_tree_wait"]
                    wait_lbl_done = True
                ax_tr.scatter([i], [yv], color=col, s=110, zorder=4, label=lbl)
                ax_tr.annotate(
                    f"V={yv:.0f}\nF={ov:.1f}",
                    (i, yv),
                    textcoords="offset points",
                    xytext=(0, 9),
                    ha="center",
                    fontsize=7.5,
                    color="#222222",
                )

        ax_tr.axhline(capex, color="#7f7f7f", ls="--", lw=1.1, label=pt["plt_bnd_be"])
        ax_tr.set_xticks(range(n_vis + 1))
        ax_tr.set_title(pt["plt_tree_title"].format(n_vis=n_vis))
        ax_tr.set_xlabel(pt["plt_tree_x"])
        ax_tr.set_ylabel(pt["plt_tree_y"])
        ax_tr.grid(axis="y", alpha=0.25)
        ax_tr.legend(fontsize=8.5, loc="upper left")
        fig_tr.tight_layout()
        st.pyplot(fig_tr)
        plt.close(fig_tr)

    # -------------------------------------------------------------------------
    # TAB 4: Verification Panel
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader(t["t4_hdr"])
        st.write(t["t4_plain"])

        # Round 4 uniform summary panel: slot reserved at the top of this tab,
        # filled at the end once every detailed check below has been computed.
        verification_panel_slot = st.empty()

        if verif["used_canon_sig"]:
            st.info(
                t["ver_canon_note"].format(
                    v=verif["v_s"], i=capex, r=r * 100.0, d=verif["d_s"] * 100.0
                )
            )

        tol_sig = 1e-3
        tol_conv = max(0.05, 0.003 * v0)

        chk1a_ok = verif["def_val"] >= verif["static_rule"] - 1e-10
        chk1b_ok = verif["flex_npv"] >= verif["static_npv"] - 1e-10
        last_sig = verif["sig_rows"][-1]
        chk2_ok = (last_sig["abs_err"] <= tol_sig) and bool(last_sig["exercise_now"])
        chk3_ok = (verif["trig_0"] > capex) if (sigma > 1e-6) else (verif["trig_0"] >= capex)
        c_rows = verif["conv_rows"]
        rows_by_n = {int(row["n"]): row for row in c_rows}
        err_coarse_env = max(rows_by_n[25]["def_err"], rows_by_n[26]["def_err"])
        err_fine_env = max(rows_by_n[400]["def_err"], rows_by_n[401]["def_err"])
        chk4a_ok = bool(err_fine_env < err_coarse_env and err_fine_env < tol_conv)
        chk4b_ok = (rows_by_n[400]["flx_err"] <= rows_by_n[25]["flx_err"] + 1e-12) and (rows_by_n[400]["flx_err"] <= tol_conv)

        checks_all = [chk1a_ok, chk1b_ok, chk2_ok, chk3_ok, chk4a_ok, chk4b_ok]
        n_pass = sum(checks_all)
        n_tot = len(checks_all)
        if n_pass == n_tot:
            st.success(t["ver_pass_banner"].format(passed=n_pass, total=n_tot))
        else:
            st.warning(t["ver_warn_banner"].format(passed=n_pass, total=n_tot))

        def badge(ok: bool) -> str:
            return f"**{t['status_pass']}**" if ok else f"**{t['status_fail']}**"

        trig_margin = (
            f"+${verif['trig_0'] - capex:.2f}M ({verif['trig_0'] / capex:.2f}x)"
            if math.isfinite(verif["trig_0"])
            else "+∞ (delta = 0)"
        )
        ver_tbl = [
            [
                t["chk1a_name"],
                f">= ${verif['static_rule']:.4f}M",
                f"${verif['def_val']:.4f}M",
                f"+${verif['def_val'] - verif['static_rule']:.4f}M",
                t["chk1_crit"],
                badge(chk1a_ok),
            ],
            [
                t["chk1b_name"],
                f">= ${verif['static_npv']:+.4f}M",
                f"${verif['flex_npv']:+.4f}M",
                f"+${verif['flex_npv'] - verif['static_npv']:.4f}M",
                t["chk1_crit"],
                badge(chk1b_ok),
            ],
            [
                t["chk2_name"],
                f"${last_sig['npv_ref']:.6f}M",
                f"${last_sig['opt_val']:.6f}M ({t['yes_lbl'] if last_sig['exercise_now'] else t['no_lbl']})",
                f"{last_sig['abs_err']:.2e}",
                t["chk2_crit"].format(tol=tol_sig),
                badge(chk2_ok),
            ],
            [
                t["chk3_name"],
                f"> ${capex:.2f}M",
                fmt_trigger(verif["trig_0"]),
                trig_margin,
                t["chk3_crit"],
                badge(chk3_ok),
            ],
            [
                t["chk4a_name"],
                f"${verif['ref_def']:.5f}M (N=1000)",
                f"${rows_by_n[400]['def_val']:.5f}M (N=400)",
                f"env(25,26)={err_coarse_env:.2e} -> env(400,401)={err_fine_env:.2e}",
                t["chk4_crit"].format(tol=tol_conv),
                badge(chk4a_ok),
            ],
            [
                t["chk4b_name"],
                f"${verif['ref_flx']:.5f}M (N=1000)",
                f"${rows_by_n[400]['flx_val']:.5f}M (N=400)",
                f"N25={rows_by_n[25]['flx_err']:.2e} -> N400={rows_by_n[400]['flx_err']:.2e}",
                t["chk4_crit"].format(tol=tol_conv),
                badge(chk4b_ok),
            ],
        ]
        st.markdown(
            markdown_table(
                [t["col_check"], t["col_ref"], t["col_comp"], t["col_err"], t["col_crit"], t["col_status"]],
                ver_tbl,
            )
        )
        st.caption(t["chk4_caption"])

        # Verification Plots
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig_vs, ax_vs = plt.subplots(figsize=(6.2, 3.8))
            sx = [row["sigma"] * 100.0 for row in verif["sig_rows"]]
            sy = [max(row["abs_err"], 1e-14) for row in verif["sig_rows"]]
            ax_vs.loglog(sx, sy, marker="o", lw=2.1, color="#1f77b4", label=pt["plt_ver_sig_lbl"])
            ax_vs.invert_xaxis()
            ax_vs.set_title(pt["plt_ver_sig_title"])
            ax_vs.set_xlabel(pt["plt_ver_sig_x"])
            ax_vs.set_ylabel(pt["plt_ver_sig_y"])
            ax_vs.grid(True, which="both", alpha=0.25)
            ax_vs.legend(fontsize=8.5)
            fig_vs.tight_layout()
            st.pyplot(fig_vs)
            plt.close(fig_vs)

        with col_v2:
            fig_vc, ax_vc = plt.subplots(figsize=(6.2, 3.8))
            nx = [row["n"] for row in c_rows]
            dy = [max(row["def_err"], 1e-14) for row in c_rows]
            fy = [max(row["flx_err"], 1e-14) for row in c_rows]
            ax_vc.loglog(nx, dy, marker="o", lw=2.1, color="#1f77b4", label=pt["plt_ver_conv_d"])
            ax_vc.loglog(nx, fy, marker="s", lw=2.1, color="#2ca02c", label=pt["plt_ver_conv_f"])
            ax_vc.set_title(pt["plt_ver_conv_title"])
            ax_vc.set_xlabel(pt["plt_ver_conv_x"])
            ax_vc.set_ylabel(pt["plt_ver_conv_y"])
            ax_vc.grid(True, which="both", alpha=0.25)
            ax_vc.legend(fontsize=8.5)
            fig_vc.tight_layout()
            st.pyplot(fig_vc)
            plt.close(fig_vc)

        # Detailed verification tables
        st.markdown(f"#### {t['t4_conv_hdr']}")
        conv_tbl = [
            [
                f"{int(row['n'])}",
                f"${row['def_val']:.5f}M",
                f"{row['def_err']:.2e}",
                f"${row['flx_val']:.5f}M",
                f"{row['flx_err']:.2e}",
            ]
            for row in c_rows
        ]
        st.markdown(
            markdown_table(
                [t["col_n"], t["col_def_val"], t["col_def_err"], t["col_flx_val"], t["col_flx_err"]],
                conv_tbl,
            )
        )

        st.markdown(f"#### {t['t4_sig_hdr']}")
        sig_tbl = [
            [
                f"{row['sigma'] * 100.0:.4f}%",
                f"${row['opt_val']:.6f}M",
                f"${row['npv_ref']:.6f}M",
                f"{row['abs_err']:.2e}",
                t["yes_lbl"] if row["exercise_now"] else t["no_lbl"],
            ]
            for row in verif["sig_rows"]
        ]
        st.markdown(
            markdown_table(
                [t["col_sig_pct"], t["col_opt_v"], t["col_npv_ref"], t["col_abs_diff"], t["col_ex_now"]],
                sig_tbl,
            )
        )

        # --- Round 4 uniform summary panel (rendered in the slot at the top) ---
        with verification_panel_slot.container():
            render_verification_panel(
                [
                    VerificationCheck(
                        name_en="Real option value \u2265 static NPV",
                        name_zh="\u5b9e\u7269\u671f\u6743\u4ef7\u503c\u4e0d\u4f4e\u4e8e\u9759\u6001\u51c0\u73b0\u503c\uff08NPV\uff09",
                        passed=bool(chk1a_ok and chk1b_ok),
                        expected=f">= {verif['static_npv']:.4f}",
                        actual=float(verif["def_val"]),
                        tolerance="margin >= 0 (1e-10)",
                        detail_en=(
                            f"deferral vs max(NPV, 0) = {verif['static_rule']:.4f}; "
                            f"flexible NPV {verif['flex_npv']:+.4f} vs static "
                            f"{verif['static_npv']:+.4f}"
                        ),
                        detail_zh=(
                            f"\u5ef6\u8fdf\u671f\u6743 vs max(NPV, 0) = {verif['static_rule']:.4f}\uff1b"
                            f"\u7075\u6d3b\u6027 NPV {verif['flex_npv']:+.4f} vs \u9759\u6001 "
                            f"{verif['static_npv']:+.4f}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Deferral value \u2192 static NPV as \u03c3 \u2192 0",
                        name_zh="\u6ce2\u52a8\u7387\u8d8b\u96f6\u65f6\u5ef6\u8fdf\u671f\u6743\u4ef7\u503c\u6536\u655b\u81f3\u9759\u6001 NPV",
                        passed=bool(chk2_ok),
                        expected=float(last_sig["npv_ref"]),
                        actual=float(last_sig["opt_val"]),
                        tolerance=tol_sig,
                        detail_en=(
                            f"abs err {last_sig['abs_err']:.2e} at "
                            f"\u03c3 = {last_sig['sigma']:.0e}; immediate exercise "
                            f"{'optimal' if last_sig['exercise_now'] else 'not optimal'}"
                        ),
                        detail_zh=(
                            f"\u03c3 = {last_sig['sigma']:.0e} \u65f6\u7edd\u5bf9\u8bef\u5dee "
                            f"{last_sig['abs_err']:.2e}\uff1b\u7acb\u5373\u6295\u8d44"
                            f"{'最优' if last_sig['exercise_now'] else '非最优'}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Finite-horizon investment trigger above break-even (I)",
                        name_zh="\u6709\u9650\u671f\u9650\u6295\u8d44\u4e34\u754c\u503c\u9ad8\u4e8e\u76c8\u4e8f\u5e73\u8861\u70b9\uff08I\uff09",
                        passed=bool(chk3_ok),
                        expected=f"> {capex:.2f}",
                        actual=fmt_trigger(verif["trig_0"]),
                        tolerance="trigger multiple > 1.0",
                        detail_en=(
                            f"margin {trig_margin}; perpetual Dixit\u2013Pindyck "
                            f"trigger {fmt_trigger(dp_trig)}"
                        ),
                        detail_zh=(
                            f"\u4f59\u91cf {trig_margin}\uff1b\u6c38\u7eed Dixit\u2013Pindyck "
                            f"\u4e34\u754c\u503c {fmt_trigger(dp_trig)}"
                        ),
                    ),
                    VerificationCheck(
                        name_en="Binomial lattice convergence as steps N increase",
                        name_zh="\u4e8c\u53c9\u6811\u6b65\u6570 N \u589e\u52a0\u65f6\u4f30\u503c\u6536\u655b",
                        passed=bool(chk4a_ok and chk4b_ok),
                        expected=f"< {tol_conv:.3f} (env decay)",
                        actual=f"{err_fine_env:.2e} (from {err_coarse_env:.2e})",
                        tolerance=tol_conv,
                        detail_en=(
                            f"deferral envelope err(25,26) {err_coarse_env:.2e} \u2192 "
                            f"err(400,401) {err_fine_env:.2e}; expand/abandon err "
                            f"N25 {rows_by_n[25]['flx_err']:.2e} \u2192 "
                            f"N400 {rows_by_n[400]['flx_err']:.2e} (vs N=1000)"
                        ),
                        detail_zh=(
                            f"\u5ef6\u8fdf\u8bef\u5dee N25 {c_rows[0]['def_err']:.2e} \u2192 "
                            f"N400 {c_rows[-1]['def_err']:.2e}\uff1b\u6269\u5f20/\u653e\u5f03\u8bef\u5dee "
                            f"N25 {c_rows[0]['flx_err']:.2e} \u2192 "
                            f"N400 {c_rows[-1]['flx_err']:.2e}\uff08\u5bf9\u7167 N=1000\uff09"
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
            r"\mathrm{NPV}_{\mathrm{static}} = V_0 - I, \qquad "
            r"\mathrm{NPV}_{\mathrm{strategic}} = \mathrm{NPV}_{\mathrm{static}} + \text{Real Option Value}"
        )

        st.markdown(f"#### {t['g2_hdr']}")
        st.write(t["g2_body"])
        st.latex(
            r"u = \exp\!\left((r - \delta - \tfrac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}\right), \quad "
            r"d = \exp\!\left((r - \delta - \tfrac{1}{2}\sigma^2)\Delta t - \sigma\sqrt{\Delta t}\right), \quad "
            r"p = \frac{e^{(r - \delta)\Delta t} - d}{u - d}"
        )

        st.markdown(f"#### {t['g3_hdr']}")
        st.write(t["g3_body"])
        st.latex(
            r"V^*_\infty = \frac{\beta_1}{\beta_1 - 1}\,I, \qquad "
            r"\beta_1 = \frac{1}{2} - \frac{r - \delta}{\sigma^2} + "
            r"\sqrt{\left(\frac{r - \delta}{\sigma^2} - \frac{1}{2}\right)^2 + \frac{2r}{\sigma^2}}"
        )

        st.markdown(f"#### {t['g4_hdr']}")
        st.write(t["g4_body"])
        st.latex(
            r"\mathrm{Interaction} = F_{\mathrm{combined}} - \left(F_{\mathrm{expand}} + F_{\mathrm{abandon}}\right) \le 0"
        )


if __name__ == "__main__":
    run_with_state_persistence(main, "lab26", PERSISTED_PARAMS)
