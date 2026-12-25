"""Shared UI chrome and single-source-of-truth registry for the 40 Finance Lab pages.

Provides a lightweight, dependency-free (Python standard library + optional
Streamlit) module shared by ``app.py`` and all 40 lab pages:

- Canonical registry of all 40 labs (``#01``–``#40``): filename, canonical
  English/Chinese titles, category key, verifiable EN/ZH guiding question, and
  bilingual search keywords.
- 3-lab guided path metadata (``#01 -> #02 -> #05`` on the same canonical
  contract ``S=K=100, T=1, r=5%, sigma=20%`` recovering ``20%`` IV from ``10.4506``).
- Precision ``search_labs`` supporting exact lab numbers (``#01``, ``1``),
  whole-word acronym matching (``VaR`` never matches ``Variance``), and EN/ZH
  domain keywords (``Delta``, ``YTM``, ``久期``, etc.).
- Standard page header, language toggle, and verification panel renderers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    import streamlit as st
except ModuleNotFoundError:  # Allows dependency-light unit tests without Streamlit
    st = None  # type: ignore[assignment]

EXPECTED_LAB_COUNT = 40

LANGUAGE_TOGGLE_LABEL = "Language / 语言"
LANGUAGE_OPTIONS: tuple[str, str] = ("English", "中文")
LANGUAGE_CODE_BY_OPTION: dict[str, str] = {"English": "en", "中文": "zh"}
LANGUAGE_OPTION_BY_CODE: dict[str, str] = {"en": "English", "zh": "中文"}

VERIFICATION_HEADING_BILINGUAL = "Verification · 验证"
VERIFICATION_HEADING_EN = "Verification"
VERIFICATION_HEADING_ZH = "验证"

BENCHMARK_MC = "10.4205"
BENCHMARK_BS = "10.4506"

GUIDED_PATH_NUMBERS: tuple[int, int, int] = (1, 2, 5)
GUIDED_PATH_CONTRACT: dict[str, float | str] = {
    "spot": 100.0,
    "strike": 100.0,
    "maturity": 1.0,
    "rate": 0.05,
    "sigma": 0.20,
    "option_type": "call",
    "mc_benchmark": 10.4205,
    "bs_benchmark": 10.4506,
    "delta_benchmark": 0.6368,
    "gamma_benchmark": 0.0188,
}

_NUMBER_QUERY_RE = re.compile(r"^#?0*(\d{1,2})$")
_WHOLE_WORD_ACRONYMS: frozenset[str] = frozenset(
    {
        "var",
        "es",
        "bs",
        "bsm",
        "iv",
        "mc",
        "ytm",
        "pde",
        "crr",
        "cdo",
        "cds",
        "evt",
        "pca",
        "cir",
        "lsm",
        "ols",
        "adf",
        "cppi",
        "sabr",
        "garch",
        "dv01",
        "cs01",
        "ff3",
        "qp",
    }
)


@dataclass(frozen=True)
class CategoryMeta:
    """Canonical category metadata shared by ``app.py`` and all 40 pages."""

    key: str
    icon: str
    name_en: str
    name_zh: str


@dataclass(frozen=True)
class LabMeta:
    """Canonical metadata for one of the 40 Finance Lab pages."""

    number: int
    filename: str
    title_en: str
    title_zh: str
    category_key: str
    question_en: str = ""
    question_zh: str = ""
    keywords: tuple[str, ...] = ()

    @property
    def badge(self) -> str:
        return f"#{self.number:02d}"

    @property
    def stem(self) -> str:
        return self.filename[:-3] if self.filename.endswith(".py") else self.filename

    @property
    def rel_path(self) -> str:
        return f"pages/{self.filename}"

    def catalog_title(self, lang: str = "bilingual") -> str:
        """Title matching the Round 1 catalog card style."""
        mode = normalize_lang(lang)
        if mode == "en":
            return self.title_en
        if mode == "zh":
            return self.title_zh
        return f"{self.title_en} · {self.title_zh}"

    def header_title(self, lang: str = "bilingual") -> str:
        """Uniform in-page title using ``#NN · ...`` numbering."""
        mode = normalize_lang(lang)
        if mode == "en":
            return f"{self.badge} · {self.title_en}"
        if mode == "zh":
            return f"{self.badge} · {self.title_zh}"
        return f"{self.badge} · {self.title_en} / {self.title_zh}"

    def card_question(self, lang: str = "bilingual") -> str:
        """Return the verifiable guiding question for the home catalog card."""
        return _pick_bilingual(lang, self.question_en, self.question_zh)


@dataclass(frozen=True)
class VerificationCheck:
    """Single verification assertion displayed in the standard panel."""

    name_en: str
    passed: bool
    detail_en: str = ""
    name_zh: str = ""
    detail_zh: str = ""
    expected: float | int | str | None = None
    actual: float | int | str | None = None
    tolerance: float | int | str | None = None


CATEGORIES: tuple[CategoryMeta, ...] = (
    CategoryMeta(
        key="derivatives",
        icon="📈",
        name_en="Derivatives & Option Pricing",
        name_zh="衍生品与期权定价",
    ),
    CategoryMeta(
        key="fixed_income",
        icon="🏦",
        name_en="Fixed Income & Interest Rates",
        name_zh="固定收益与利率模型",
    ),
    CategoryMeta(
        key="portfolio",
        icon="⚖️",
        name_en="Portfolio Theory & Asset Pricing",
        name_zh="投资组合与资产定价",
    ),
    CategoryMeta(
        key="risk_credit",
        icon="🛡️",
        name_en="Risk Management, Credit & Volatility",
        name_zh="风险管理、信用与波动率",
    ),
    CategoryMeta(
        key="corporate_valuation",
        icon="🏢",
        name_en="Corporate Finance & Valuation",
        name_zh="公司金融与估值分析",
    ),
    CategoryMeta(
        key="quant_markets",
        icon="🧮",
        name_en="Quantitative Methods & Market Analysis",
        name_zh="量化方法与市场分析",
    ),
)

CATEGORY_BY_KEY: dict[str, CategoryMeta] = {c.key: c for c in CATEGORIES}


LAB_REGISTRY: tuple[LabMeta, ...] = (
    LabMeta(
        1,
        "1_Monte_Carlo_Pricing.py",
        "Monte Carlo Pricing",
        "蒙特卡洛期权定价",
        "derivatives",
        "Does 100k-path GBM Monte Carlo converge to Black–Scholes 10.4506 (10.4205, seed 42) and satisfy put–call parity?",
        "10 万条 GBM 路径的蒙特卡洛结果能否收敛至 Black–Scholes 10.4506（种子 42 为 10.4205）并满足看涨–看跌平价？",
        ("MC", "GBM", "Black-Scholes", "BS", "antithetic", "parity", "对偶变量", "平价", "欧式期权"),
    ),
    LabMeta(
        2,
        "2_Greeks_Sensitivity.py",
        "Greeks Sensitivity",
        "希腊字母敏感度分析",
        "derivatives",
        "Do analytic Delta (0.6368), Gamma (0.0188), Vega, Theta, and Rho match central finite differences to ~1e-8?",
        "解析 Delta（0.6368）、Gamma（0.0188）、Vega、Theta、Rho 能否与中心有限差分在 ~1e-8 精度内一致？",
        ("Delta", "Gamma", "Vega", "Theta", "Rho", "Greeks", "Hull", "希腊字母", "敏感度", "有限差分"),
    ),
    LabMeta(
        3,
        "3_Portfolio_Risk.py",
        "Portfolio Risk",
        "投资组合风险与 VaR",
        "risk_credit",
        "Do Euler risk contributions sum exactly to analytic portfolio volatility and match simulated VaR / ES?",
        "欧拉风险贡献加总是否精确等于解析组合波动率，并与模拟 VaR / ES 一致？",
        ("VaR", "ES", "CVaR", "Expected Shortfall", "Euler", "diversification", "在险价值", "期望亏空", "分散化"),
    ),
    LabMeta(
        4,
        "4_Bond_Pricing_Yield.py",
        "Bond Pricing & Yield",
        "债券定价与到期收益率",
        "fixed_income",
        "Does Price → YTM → Price round-trip to ~1e-11 and match duration/convexity approximations?",
        "债券价格 → YTM → 价格的往返误差能否达到 ~1e-11，并与久期/凸性近似一致？",
        ("YTM", "duration", "convexity", "bond", "DCF", "久期", "凸性", "到期收益率", "债券"),
    ),
    LabMeta(
        5,
        "5_Implied_Volatility.py",
        "Implied Volatility",
        "隐含波动率与微笑",
        "derivatives",
        "Do bisection and Newton–Raphson both invert 10.4506 back to σ = 20.0%?",
        "二分法与牛顿–拉夫逊法能否都将基准价 10.4506 精确反推回 σ = 20.0%？",
        ("IV", "smile", "Newton", "bisection", "Vega", "隐含波动率", "波动率微笑", "牛顿法", "二分法"),
    ),
    LabMeta(
        6,
        "6_Binomial_Tree.py",
        "Binomial Tree",
        "二叉树期权定价",
        "derivatives",
        "Does the CRR tree converge to Black–Scholes while keeping American put premium ≥ 0?",
        "CRR 二叉树能否收敛至 Black–Scholes，同时保持美式看跌提前行权溢价非负？",
        ("CRR", "tree", "American", "European", "parity", "二叉树", "美式期权", "提前行权"),
    ),
    LabMeta(
        7,
        "7_Yield_Curve_Fitting.py",
        "Yield Curve Fitting",
        "收益率曲线拟合",
        "fixed_income",
        "Does Nelson–Siegel least-squares recover noiseless parameters to ~1e-14 with monotone discount factors?",
        "Nelson–Siegel 最小二乘能否以 ~1e-14 精度还原无噪声参数，并保证折现因子单调递减？",
        ("Nelson-Siegel", "forward", "discount", "curve", "收益率曲线", "远期利率", "折现因子"),
    ),
    LabMeta(
        8,
        "8_Option_Strategies.py",
        "Option Strategies",
        "多腿期权策略",
        "derivatives",
        "Does a multi-leg strategy value equal the sum of Black–Scholes leg prices and exact expiry payoff?",
        "多腿期权组合价值是否精确等于各腿 Black–Scholes 价格加总，并在到期时与分段线性损益一致？",
        ("straddle", "strangle", "butterfly", "spread", "payoff", "Greeks", "跨式", "蝶式", "价差", "损益"),
    ),
    LabMeta(
        9,
        "9_Efficient_Frontier.py",
        "Efficient Frontier",
        "马科维茨有效前沿",
        "portfolio",
        "Does the analytic Markowitz frontier match the KKT solution to ~1e-16 with weights summing to 1?",
        "解析马科维茨有效前沿能否与 KKT 数值解在 ~1e-16 精度内一致且权重和为 1？",
        ("Markowitz", "Sharpe", "tangency", "CAL", "KKT", "马科维茨", "有效前沿", "夏普比率", "切点组合"),
    ),
    LabMeta(
        10,
        "10_Finite_Difference_PDE.py",
        "Finite Difference PDE",
        "有限差分 PDE 定价",
        "derivatives",
        "Does Crank–Nicolson achieve 2nd-order spatial convergence and < 0.005 error vs 10.4506 at M=320?",
        "Crank–Nicolson 能否展现二阶空间收敛，并在 M=320 时将对 10.4506 的误差控制在 0.005 以内？",
        ("PDE", "Crank-Nicolson", "explicit", "PSOR", "grid", "有限差分", "网格收敛", "美式看跌"),
    ),
    LabMeta(
        11,
        "11_Exotic_Options.py",
        "Exotic Options",
        "奇异期权（亚式与障碍）",
        "derivatives",
        "Does geometric Asian MC match Kemna–Vorst closed form, and do barrier options converge to vanilla as B → ∞?",
        "几何亚式蒙特卡洛能否与 Kemna–Vorst 闭式解一致，且障碍期权在高障碍价下收敛至香草期权？",
        ("Asian", "barrier", "Kemna-Vorst", "control variate", "Brownian bridge", "亚式期权", "障碍期权", "控制变量"),
    ),
    LabMeta(
        12,
        "12_Interest_Rate_Swaps.py",
        "Interest Rate Swaps",
        "利率互换定价",
        "fixed_income",
        "Does a par swap price to zero NPV with floating leg = 1 − DF(Tₙ) and DV01 matching bump repricing?",
        "平价互换净现值是否为零、浮动端等于 1 − DF(Tₙ)，且解析 DV01 与微扰重定价一致？",
        ("swap", "DV01", "FRA", "bootstrap", "par rate", "利率互换", "平价利率", "久期", "拔靴法"),
    ),
    LabMeta(
        13,
        "13_Merton_Credit_Risk.py",
        "Merton Credit Risk",
        "默顿结构化信用风险",
        "risk_credit",
        "Do calibrated asset parameters reproduce input equity value and vol to ~1e-12 with E + D = V?",
        "校准后的资产参数能否以 ~1e-12 精度还原输入股权价值与波动率，并满足股权 + 债权 = 资产？",
        ("Merton", "credit", "default", "spread", "distance to default", "信用风险", "违约距离", "信用利差"),
    ),
    LabMeta(
        14,
        "14_Heston_Stochastic_Vol.py",
        "Heston Stochastic Volatility",
        "Heston 随机波动率模型",
        "derivatives",
        "Do Lewis and Gil-Pelaez agree to ~2e-9 and converge cleanly to Black–Scholes as vol-of-vol → 0?",
        "Lewis 与 Gil-Pelaez 半解析解能否在 ~2e-9 内一致，并在波动率的波动率趋零时收敛至 Black–Scholes？",
        ("Heston", "Feller", "Lewis", "Gil-Pelaez", "smile", "随机波动率", "半解析解", "微笑"),
    ),
    LabMeta(
        15,
        "15_Black_Litterman.py",
        "Black-Litterman",
        "Black-Litterman 资产配置",
        "portfolio",
        "Do equilibrium implied returns recover market weights (~1e-16) and interpolate prior ↔ view by confidence?",
        "均衡隐含收益能否以 ~1e-16 精度还原市场权重，并随信心在先验与主观观点间平滑过渡？",
        ("Black-Litterman", "BL", "views", "prior", "posterior", "资产配置", "主观观点", "先验", "后验"),
    ),
    LabMeta(
        16,
        "16_Longstaff_Schwartz.py",
        "Longstaff-Schwartz",
        "Longstaff-Schwartz 美式期权",
        "derivatives",
        "Does LSM match the 500-step binomial tree on LS2001 (4.481 vs 4.486) within SE with LSM ≥ European?",
        "LSM 能否在 LS2001 基准上与 500 步二叉树（4.481 对比 4.486）在标准误内一致且不低于欧式价？",
        ("LSM", "American", "exercise boundary", "LS2001", "最小二乘蒙特卡洛", "美式期权", "行权边界"),
    ),
    LabMeta(
        17,
        "17_Short_Rate_Models.py",
        "Short-Rate Models",
        "短期利率模型（Vasicek & CIR）",
        "fixed_income",
        "Do Vasicek and exact noncentral-χ² CIR simulations match analytic bond prices while keeping CIR ≥ 0?",
        "Vasicek 与精确非中心卡方 CIR 模拟能否匹配解析债券价，同时严格保证 CIR 利率非负？",
        ("Vasicek", "CIR", "short rate", "ZCB", "bond option", "短期利率", "零息债", "利率模型"),
    ),
    LabMeta(
        18,
        "18_GARCH_Volatility.py",
        "GARCH Volatility",
        "GARCH(1,1) 波动率建模",
        "risk_credit",
        "Does GARCH(1,1) MLE recover parameters within 3-SE Fisher bands with LL(θ̂) ≥ LL(θ_true)?",
        "GARCH(1,1) 极大似然能否在 3 倍 Fisher 标准误内还原参数，且估计点对数似然不低于真实参数点？",
        ("GARCH", "MLE", "volatility", "clustering", "Fisher", "波动率", "波动聚集", "极大似然"),
    ),
    LabMeta(
        19,
        "19_Risk_Neutral_Density.py",
        "Risk-Neutral Density",
        "风险中性密度提取",
        "derivatives",
        "Does Breeden–Litzenberger density integrate to ~1 (0.9986), average to the forward, and reprice calls?",
        "Breeden–Litzenberger 风险中性密度积分是否接近 1（0.9986）、均值接近远期价并还原看涨期权？",
        ("RND", "Breeden-Litzenberger", "SABR", "SVI", "tail", "风险中性密度", "尾部概率"),
    ),
    LabMeta(
        20,
        "20_Merton_Jump_Diffusion.py",
        "Merton Jump-Diffusion",
        "默顿跳跃扩散模型",
        "derivatives",
        "Does the Poisson series collapse exactly to Black–Scholes at λ = 0 and agree with MC within SE?",
        "泊松级数解在 λ = 0 时是否精确退化为 Black–Scholes，并在有跳跃时与蒙特卡洛在标准误内一致？",
        ("jump", "Poisson", "Merton", "smile", "跳跃扩散", "泊松级数", "肥尾"),
    ),
    LabMeta(
        21,
        "21_Gaussian_Copula_CDO.py",
        "Gaussian Copula CDO",
        "高斯 Copula 与 CDO 定价",
        "risk_credit",
        "Do tranche expected losses sum exactly to PD × LGD, with senior EL rising and equity EL falling in ρ?",
        "各分层期望损失之和是否精确等于 PD × LGD，且优先级损失随相关性 ρ 上升、股权层下降？",
        ("Copula", "CDO", "tranche", "correlation", "credit", "高斯", "分层定价", "相关性"),
    ),
    LabMeta(
        22,
        "22_Variance_Swaps.py",
        "Variance Swaps",
        "方差互换与波动率凸性",
        "derivatives",
        "Does flat-vol log-contract replication recover σ² to ~1e-8 and show smile convexity lifting strike?",
        "平波动率下的对数合约静态复制能否以 ~1e-8 精度还原 σ²，并展示微笑凸性如何抬升互换执行价？",
        ("variance swap", "log contract", "convexity", "realized variance", "方差互换", "对数合约", "波动率凸性"),
    ),
    LabMeta(
        23,
        "23_SABR_Model.py",
        "SABR Model",
        "SABR 波动率模型",
        "derivatives",
        "Does SABR smile calibration recover synthetic (α, ρ, ν) to ~1e-17 RMSE and match analytic ATM vol?",
        "SABR 微笑校准能否以 ~1e-17 RMSE 还原合成参数 (α, ρ, ν)，并匹配解析平值波动率？",
        ("SABR", "Hagan", "smile", "calibration", "ATM", "波动率微笑", "参数校准"),
    ),
    LabMeta(
        24,
        "24_Kelly_Criterion.py",
        "Kelly Criterion",
        "凯利准则与资金管理",
        "portfolio",
        "Does numeric optimization match f* = p − q/b and normal Kelly (μ − rf)/σ² with g(full) > g(half) > 0?",
        "数值优化能否精确匹配 f* = p − q/b 与正态凯利 (μ − rf)/σ²，并验证全凯利增长率高于半凯利？",
        ("Kelly", "growth", "bet sizing", "log utility", "凯利公式", "凯利准则", "仓位管理", "对数效用"),
    ),
    LabMeta(
        25,
        "25_Pairs_Trading.py",
        "Pairs Trading",
        "协整配对交易",
        "quant_markets",
        "Does causal out-of-sample OLS + z-score trading preserve past positions under future shocks and accounting identities?",
        "无前视偏差的样本外 OLS 与 z-score 配对交易在未来扰动下能否保持历史仓位不变并满足会计恒等式？",
        ("pairs", "cointegration", "ADF", "OLS", "z-score", "stat arb", "协整", "配对交易", "统计套利"),
    ),
    LabMeta(
        26,
        "26_Real_Options.py",
        "Real Options",
        "实物期权与投资决策",
        "corporate_valuation",
        "Does the perpetual deferral trigger match Dixit–Pindyck (385.08) with finite-horizon triggers strictly below it?",
        "永续延迟投资触发阈值是否精确匹配 Dixit–Pindyck（385.08），且有限期限阈值严格低于永续值？",
        ("Real Options", "Dixit-Pindyck", "NPV", "deferral", "abandonment", "实物期权", "净现值", "延迟投资"),
    ),
    LabMeta(
        27,
        "27_Futures_Hedging.py",
        "Futures Hedging",
        "期货套期保值",
        "quant_markets",
        "Does min-variance hedging satisfy the exact hedged-variance identity (~1e-19) with effectiveness = R²?",
        "最小方差套期保值是否精确满足对冲方差恒等式（~1e-19）且对冲效率等于 R²？",
        ("futures", "hedge ratio", "basis risk", "cross-hedge", "期货", "套期保值", "对冲比率", "基差风险"),
    ),
    LabMeta(
        28,
        "28_Portfolio_Insurance.py",
        "Portfolio Insurance",
        "投资组合保险（CPPI）",
        "portfolio",
        "Does continuous CPPI protect the floor (min 90.79 vs 90) and obey the exact multiplier identity?",
        "CPPI 组合保险能否在 GBM 路径下守住底线（最低 90.79 对比 90）并满足精确乘数恒等式？",
        ("CPPI", "protective put", "floor", "gap risk", "组合保险", "保护性看跌", "保本底线"),
    ),
    LabMeta(
        29,
        "29_Convertible_Bonds.py",
        "Convertible Bonds",
        "可转换债券定价",
        "corporate_valuation",
        "Does the Tsiveriotis–Fernandes tree satisfy price ≥ max(bond floor, conversion value) and → floor as S → 0?",
        "Tsiveriotis–Fernandes 树模型是否满足价格不低于债底与转股价值之大者，并在 S → 0 时精确收敛至债底？",
        ("convertible", "bond floor", "conversion", "callable", "putable", "可转债", "债底", "转股价值"),
    ),
    LabMeta(
        30,
        "30_CDS_Hazard_Rate.py",
        "CDS Hazard Rate",
        "CDS 违约强度与曲线拔靴",
        "risk_credit",
        "Does the bootstrapped piecewise hazard curve reprice every input par CDS spread to ~1e-16?",
        "拔靴法构建的分段违约强度曲线能否以 ~1e-16 精度重定价所有输入平价 CDS 利差？",
        ("CDS", "CS01", "hazard rate", "survival", "credit", "信用违约互换", "违约强度", "生存曲线"),
    ),
    LabMeta(
        31,
        "31_Interest_Rate_Caps.py",
        "Interest Rate Caps & Floors",
        "利率上限与下限期权",
        "fixed_income",
        "Do Black caplets satisfy cap–floor parity to ~1e-18 and calibrate flat vol back to 20%?",
        "Black 利率上限/下限期权是否以 ~1e-18 精度满足平价关系，并将平波动率精确校准回 20%？",
        ("cap", "floor", "caplet", "Black-76", "volatility hump", "利率上限", "利率下限", "平价"),
    ),
    LabMeta(
        32,
        "32_Factor_Attribution.py",
        "Factor Attribution",
        "多因子归因分析",
        "portfolio",
        "Does FF3 OLS recover synthetic factor betas with ~1e-18 R² orthogonality error?",
        "FF3 最小二乘回归能否还原合成因子暴露，并使 R² 正交分解误差达到 ~1e-18？",
        ("FF3", "Fama-French", "alpha", "beta", "OLS", "attribution", "多因子", "归因分析", "因子暴露"),
    ),
    LabMeta(
        33,
        "33_Regime_Switching.py",
        "Regime Switching",
        "马尔可夫区制转换",
        "quant_markets",
        "Does two-state Markov-switching EM recover transition diagonals (0.95/0.98) with ~95.5% state accuracy?",
        "两状态马尔可夫区制转换 EM 算法能否还原转移概率对角元（0.95/0.98）并达到 ~95.5% 状态识别率？",
        ("Markov", "HMM", "EM", "regime", "smoothed", "区制转换", "状态切换", "马尔可夫"),
    ),
    LabMeta(
        34,
        "34_Extreme_Value_Theory.py",
        "Extreme Value Theory",
        "极值理论与尾部风险",
        "risk_credit",
        "Does POT-GPD MLE recover Student-t tail index ξ = 1/ν and match analytic 99%/99.5% VaR and ES?",
        "POT-GPD 极大似然能否还原 Student-t 尾部指数 ξ = 1/ν，并匹配解析 99%/99.5% VaR 与 ES？",
        ("EVT", "GPD", "POT", "VaR", "ES", "tail risk", "Student-t", "极值理论", "尾部风险", "广义帕累托"),
    ),
    LabMeta(
        35,
        "35_VaR_Backtesting.py",
        "VaR Backtesting",
        "VaR 回测与巴塞尔检验",
        "risk_credit",
        "Does Kupiec LR match 12.9555 exactly, enforce Basel 250d zones (4, 10), and reject heavy-tail Normal VaR?",
        "Kupiec LR 能否精确匹配 12.9555、核验巴塞尔 250 日分区（4, 10），并拒绝重尾下的正态 VaR？",
        ("VaR", "Kupiec", "Christoffersen", "Basel", "backtest", "回测", "巴塞尔", "交通灯"),
    ),
    LabMeta(
        36,
        "36_Optimal_Execution.py",
        "Optimal Execution",
        "最优算法执行（Almgren-Chriss）",
        "quant_markets",
        "Does the Almgren–Chriss sinh trajectory match the QP solution to ~2e-9 and beat TWAP in objective?",
        "Almgren–Chriss 双曲正弦轨迹能否与二次规划解在 ~2e-9 内一致，并在目标函数上优于 TWAP？",
        ("Almgren-Chriss", "TWAP", "VWAP", "QP", "impact", "slippage", "最优执行", "算法交易", "冲击成本"),
    ),
    LabMeta(
        37,
        "37_Hull_White.py",
        "Hull–White",
        "Hull-White 利率模型",
        "fixed_income",
        "Does Hull–White reprice the initial Nelson–Siegel curve with zero error and match Jamshidian swaptions to MC?",
        "Hull–White 模型能否零误差重定价初始收益率曲线，并使 Jamshidian 互换期权与蒙特卡洛在 0.6 SE 内一致？",
        ("Hull-White", "Jamshidian", "swaption", "short rate", "利率模型", "互换期权"),
    ),
    LabMeta(
        38,
        "38_PCA_Yield_Curve.py",
        "PCA Yield Curve",
        "收益率曲线主成分分析",
        "fixed_income",
        "Do level/slope/curvature loadings correlate > 0.9998 with truth, sum eigenvalues to trace, and cut hedge variance 98.9%?",
        "水平/斜率/曲率载荷与真实因子相关性是否 > 0.9998、特征值之和等于迹，且对冲降低 98.9% 方差？",
        ("PCA", "yield curve", "level", "slope", "curvature", "duration", "主成分分析", "久期", "收益率曲线"),
    ),
    LabMeta(
        39,
        "39_Portfolio_Credit_Risk.py",
        "Portfolio Credit Risk",
        "投资组合信用风险",
        "risk_credit",
        "Do exact tail-mass ES contributions sum to portfolio ES, recover independent sd at ρ = 0, and preserve EL additivity?",
        "精确尾部质量加权的个券 ES 贡献之和是否精确等于组合 ES、在 ρ = 0 还原独立标准差并保持 EL 可加性？",
        ("CreditMetrics", "VaR", "ES", "Copula", "migration", "credit", "信用风险", "评级迁移", "期望亏空"),
    ),
    LabMeta(
        40,
        "40_Merton_Portfolio_Choice.py",
        "Merton Portfolio Choice",
        "默顿最优消费与投资组合",
        "portfolio",
        "Do numeric policies match closed-form π* and κ* and maximize certainty-equivalent growth over naive allocations?",
        "数值策略能否匹配闭式解 π* 与 κ*，并在确定性等价增长率上优于朴素配置？",
        ("Merton", "CRRA", "consumption", "certainty equivalent", "默顿", "最优消费", "投资组合选择"),
    ),
)

LAB_BY_NUMBER: dict[int, LabMeta] = {lab.number: lab for lab in LAB_REGISTRY}
LAB_BY_FILENAME: dict[str, LabMeta] = {lab.filename: lab for lab in LAB_REGISTRY}
LAB_BY_STEM: dict[str, LabMeta] = {lab.stem: lab for lab in LAB_REGISTRY}


def normalize_lang(lang: str | None) -> str:
    """Normalize language labels to ``'en'``, ``'zh'``, or ``'bilingual'``."""
    if not lang:
        return "bilingual"
    cleaned = lang.strip().lower()
    if cleaned in {"en", "english", "eng"}:
        return "en"
    if cleaned in {"zh", "cn", "chinese", "中文", "简体中文"}:
        return "zh"
    if cleaned in {"bilingual", "both", "dual", "双语", "双语 / bilingual"}:
        return "bilingual"
    raise ValueError(f"Unsupported language code/label: {lang!r}")


def get_lab(identifier: int | str | LabMeta) -> LabMeta:
    """Look up a canonical :class:`LabMeta` by number, filename, stem, or path."""
    if isinstance(identifier, LabMeta):
        return identifier
    if isinstance(identifier, int):
        if identifier in LAB_BY_NUMBER:
            return LAB_BY_NUMBER[identifier]
        raise KeyError(f"Unknown lab number: {identifier}")
    key = identifier.strip()
    if "/" in key or "\\" in key:
        key = key.replace("\\", "/").rsplit("/", 1)[-1]
    if key in LAB_BY_FILENAME:
        return LAB_BY_FILENAME[key]
    if key in LAB_BY_STEM:
        return LAB_BY_STEM[key]
    if key.startswith("#") and key[1:].isdigit():
        num = int(key[1:])
        if num in LAB_BY_NUMBER:
            return LAB_BY_NUMBER[num]
    if key.isdigit():
        num = int(key)
        if num in LAB_BY_NUMBER:
            return LAB_BY_NUMBER[num]
    raise KeyError(f"Unknown lab identifier: {identifier!r}")


def get_category(category_key: str) -> CategoryMeta:
    """Look up canonical category metadata by key."""
    if category_key not in CATEGORY_BY_KEY:
        raise KeyError(f"Unknown category key: {category_key!r}")
    return CATEGORY_BY_KEY[category_key]


def get_guided_path_labs() -> tuple[LabMeta, ...]:
    """Return the canonical 3-lab guided learning path (``#01 -> #02 -> #05``)."""
    return tuple(LAB_BY_NUMBER[num] for num in GUIDED_PATH_NUMBERS)


def _token_matches_haystack(token: str, haystack: str) -> bool:
    """Match a single normalized search token with whole-word acronym precision."""
    if token.isascii() and (token in _WHOLE_WORD_ACRONYMS or (token.isalnum() and len(token) <= 3)):
        return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", haystack) is not None
    return token in haystack


def search_labs(
    query: str = "",
    *,
    labs: Sequence[LabMeta] = LAB_REGISTRY,
    category_key: str | None = None,
) -> list[LabMeta]:
    """Filter labs by optional category and precision EN/ZH keyword search."""
    filtered = [lab for lab in labs if not category_key or lab.category_key == category_key]
    raw = query.strip()
    if not raw:
        return filtered

    num_match = _NUMBER_QUERY_RE.match(raw)
    if num_match:
        target_num = int(num_match.group(1))
        return [lab for lab in filtered if lab.number == target_num]

    tokens = [tok.lower() for tok in re.split(r"\s+", raw) if tok]
    results: list[LabMeta] = []
    for lab in filtered:
        cat = CATEGORY_BY_KEY.get(lab.category_key)
        haystack = " ".join(
            [
                lab.badge,
                lab.filename,
                lab.stem.replace("_", " "),
                lab.title_en,
                lab.title_zh,
                lab.question_en,
                lab.question_zh,
                " ".join(lab.keywords),
                cat.name_en if cat else "",
                cat.name_zh if cat else "",
            ]
        ).lower()
        if all(_token_matches_haystack(tok, haystack) for tok in tokens):
            results.append(lab)
    return results


def format_header_title(identifier: int | str | LabMeta, lang: str = "bilingual") -> str:
    """Format the uniform ``#NN · English / 中文`` (or single-language) header title."""
    return get_lab(identifier).header_title(lang)


def format_category_caption(identifier: int | str | LabMeta, lang: str = "bilingual") -> str:
    """Format the category caption shown under the lab header."""
    lab = get_lab(identifier)
    cat = CATEGORY_BY_KEY[lab.category_key]
    mode = normalize_lang(lang)
    if mode == "en":
        return f"{cat.icon} {cat.name_en}"
    if mode == "zh":
        return f"{cat.icon} {cat.name_zh}"
    return f"{cat.icon} {cat.name_en} · {cat.name_zh}"


def format_verification_heading(lang: str = "bilingual") -> str:
    """Return the standardized verification section heading."""
    mode = normalize_lang(lang)
    if mode == "en":
        return VERIFICATION_HEADING_EN
    if mode == "zh":
        return VERIFICATION_HEADING_ZH
    return VERIFICATION_HEADING_BILINGUAL


def format_check_value(
    value: float | int | str | None,
    *,
    decimals: int = 4,
) -> str | None:
    """Format a check's ``expected`` or ``actual`` value cleanly."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    num = float(value)
    if not math.isfinite(num):
        return str(num)
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if abs_num < 1e-3 or abs_num >= 1e6:
        return f"{num:.2e}"
    return f"{num:.{decimals}f}"


def format_tolerance(tolerance: float | int | str | None) -> str | None:
    """Format a verification check tolerance cleanly."""
    if tolerance is None:
        return None
    if isinstance(tolerance, str):
        cleaned = tolerance.strip()
        return cleaned or None
    if isinstance(tolerance, bool):
        return str(tolerance)
    if isinstance(tolerance, int):
        return f"±{tolerance}"
    num = float(tolerance)
    if not math.isfinite(num):
        return str(num)
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if abs_num < 1e-3 or abs_num >= 1e6:
        return f"±{abs_num:.2g}"
    return f"±{abs_num:g}"


def format_verification_summary(
    passed_count: int,
    total_count: int,
    lang: str = "bilingual",
) -> str:
    """Format the uniform pass-count summary line for EN, ZH, or bilingual mode."""
    mode = normalize_lang(lang)
    if total_count <= 0:
        return _pick_bilingual(
            mode,
            "No verification checks registered.",
            "当前视图尚未注册验证项。",
        )

    if passed_count == total_count:
        return _pick_bilingual(
            mode,
            f"{passed_count}/{total_count} checks passed",
            f"{passed_count}/{total_count} 项验证通过",
        )

    failed_count = total_count - passed_count
    return _pick_bilingual(
        mode,
        f"{passed_count}/{total_count} checks passed ({failed_count} failed)",
        f"{passed_count}/{total_count} 项验证通过（{failed_count} 项未通过）",
    )


def format_check_metrics(check: VerificationCheck, lang: str = "bilingual") -> str:
    """Format ``expected`` / ``actual`` / ``tolerance`` metadata for one check."""
    mode = normalize_lang(lang)
    exp_str = format_check_value(check.expected)
    act_str = format_check_value(check.actual)
    tol_str = format_tolerance(check.tolerance)

    labels = {
        "en": ("expected", "actual", "tol"),
        "zh": ("预期", "实际", "容差"),
        "bilingual": ("expected/预期", "actual/实际", "tol/容差"),
    }[mode]

    parts: list[str] = []
    if exp_str is not None:
        parts.append(f"{labels[0]}={exp_str}")
    if act_str is not None:
        parts.append(f"{labels[1]}={act_str}")
    if tol_str is not None:
        parts.append(f"{labels[2]}={tol_str}")
    return ", ".join(parts)


def format_check_line(check: VerificationCheck, lang: str = "bilingual") -> str:
    """Format a single Markdown bullet row for a :class:`VerificationCheck`."""
    mode = normalize_lang(lang)
    status_tag = (
        _pick_bilingual(mode, "PASS", "通过")
        if check.passed
        else _pick_bilingual(mode, "FAIL", "未通过")
    )
    icon = "✅" if check.passed else "❌"
    label = _pick_bilingual(mode, check.name_en, check.name_zh)
    detail = _pick_bilingual(mode, check.detail_en, check.detail_zh)
    metrics = format_check_metrics(check, mode)

    line = f"- {icon} **[{status_tag}] {label}**"
    if detail:
        line += f" — {detail}"
    if metrics:
        line += f" ({metrics})"
    return line


def _coerce_check(item: VerificationCheck | Mapping[str, Any]) -> VerificationCheck:
    if isinstance(item, VerificationCheck):
        return item
    if isinstance(item, Mapping):
        name_en = str(item.get("name_en") or item.get("name") or item.get("label") or "")
        name_zh = str(item.get("name_zh") or "")
        detail_en = str(item.get("detail_en") or item.get("detail") or "")
        detail_zh = str(item.get("detail_zh") or "")
        return VerificationCheck(
            name_en=name_en,
            passed=bool(item.get("passed", False)),
            detail_en=detail_en,
            name_zh=name_zh,
            detail_zh=detail_zh,
            expected=item.get("expected"),
            actual=item.get("actual"),
            tolerance=item.get("tolerance"),
        )
    raise TypeError(f"Unsupported verification check item: {type(item).__name__}")


def summarize_verification(
    checks: Sequence[VerificationCheck | Mapping[str, Any]],
) -> tuple[int, int, bool]:
    """Return ``(passed_count, total_count, all_passed)`` for a sequence of checks."""
    coerced = [_coerce_check(item) for item in checks]
    total = len(coerced)
    passed = sum(1 for c in coerced if c.passed)
    return passed, total, (total > 0 and passed == total)


def _pick_bilingual(lang: str, en: str, zh: str) -> str:
    mode = normalize_lang(lang)
    if mode == "en":
        return en or zh
    if mode == "zh":
        return zh or en
    if en and zh and en != zh:
        return f"{en} · {zh}"
    return en or zh


def _require_streamlit(st_mod: Any | None) -> Any:
    mod = st if st_mod is None else st_mod
    if mod is None:
        raise RuntimeError("Streamlit is required to render lab chrome components.")
    return mod


def render_language_toggle(
    default: str = "English",
    *,
    location: str = "sidebar",
    key: str = "lab_language",
    horizontal: bool = True,
    st_mod: Any | None = None,
) -> str:
    """Render the standardized language toggle and return ``'en'`` or ``'zh'``."""
    mod = _require_streamlit(st_mod)
    default_code = normalize_lang(default)
    default_option = LANGUAGE_OPTION_BY_CODE.get(default_code, LANGUAGE_OPTIONS[0])
    default_index = LANGUAGE_OPTIONS.index(default_option)

    target = mod.sidebar if location == "sidebar" else mod
    selected = target.radio(
        LANGUAGE_TOGGLE_LABEL,
        options=LANGUAGE_OPTIONS,
        index=default_index,
        horizontal=horizontal,
        key=key,
    )
    return LANGUAGE_CODE_BY_OPTION.get(selected, "en")


def render_lab_header(
    identifier: int | str | LabMeta,
    lang: str = "bilingual",
    subtitle: str | None = None,
    *,
    show_divider: bool = False,
    st_mod: Any | None = None,
) -> LabMeta:
    """Render the uniform lab page header (``#NN · Title`` + category caption)."""
    mod = _require_streamlit(st_mod)
    lab = get_lab(identifier)
    mod.title(lab.header_title(lang))
    mod.caption(format_category_caption(lab, lang))
    if subtitle:
        mod.caption(subtitle)
    if show_divider:
        mod.divider()
    return lab


def render_verification_panel(
    checks: Sequence[VerificationCheck | Mapping[str, Any]],
    *,
    lang: str = "bilingual",
    heading: str | None = None,
    expanded: bool = True,
    note: str | None = None,
    use_expander: bool = False,
    show_heading: bool = True,
    show_details: bool = True,
    container: Any | None = None,
    st_mod: Any | None = None,
) -> bool:
    """Render a uniform ``Verification · 验证`` summary panel and return ``all_passed``."""
    mod = container if container is not None else _require_streamlit(st_mod)
    coerced = [_coerce_check(item) for item in checks]
    passed_count, total_count, all_passed = summarize_verification(coerced)
    section_heading = heading or format_verification_heading(lang)
    summary_line = format_verification_summary(passed_count, total_count, lang)

    def _body(target: Any) -> None:
        if total_count == 0:
            target.info(summary_line)
            return

        if all_passed:
            target.success(summary_line)
        else:
            target.error(summary_line)

        if show_details:
            for check in coerced:
                target.markdown(format_check_line(check, lang))

        if note:
            target.caption(note)

    if use_expander:
        with mod.expander(section_heading, expanded=expanded) as exp_ctx:
            inner = (
                exp_ctx
                if hasattr(exp_ctx, "markdown") and hasattr(exp_ctx, "success")
                else mod
            )
            _body(inner)
    else:
        if show_heading:
            mod.subheader(section_heading)
        _body(mod)

    return all_passed
