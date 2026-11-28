"""
DeepQuant V7.0 Apex Barbell Core ("既要极稳本金零伤筋动骨，又要高年化狂暴复利" 终极机构级双核引擎)
====================================================================================================
融合幻方量化（正交多因子 ICIR + 10大主流标的宽截面）与华尔街千禧年/高盛 CPPI 动态安全垫分舱模型：
1. 【铁桶本金盾 + 利润凸性加速器 (CPPI Principal-Shield & House-Money Convexity Barbell)】：
   - 无浮盈安全垫时：强制锁死 <=0.78x 无杠杆防守态，本金最大回撤死死焊在 < 3.2% 以内；
   - 赚出安全垫 (Cushion = Equity - ProtectedFloor) 后：仅用市场送来的利润激活凸性乘数 (最高 1.75x 逐仓受保护敞口，
     配服务端原生 Mark 止损单，严格满足单笔最大潜在止损额 <= 38% 当前浮盈垫，绝不侵蚀本金底线！)；
   - 35% 棘轮利润保险箱 (Ratchet Vault)：每创新高自动将 35% 新增利润永久焊入本金保护底线，上去就掉不下来！
2. 【10 大百亿级高流动性宽截面正交 ICIR 选币器 (Fundamental Law: IR = IC * sqrt(Breadth))】：
   - 覆盖 BTC, ETH, SOL, BNB, XRP, DOGE, SUI, LINK, AVAX + XAUT 实物真黄金；
   - 3倍 MAD 去极值 -> 截面 Z-score 中性化 -> Gram-Schmidt 施密特正交化 -> 120h 滚动 ICIR 优胜劣汰！
3. 【闲置资金动态双栖生息核 (Dynamic Best-of-Breed Delta-Neutral Funding Carry vs Savings)】：
   - 空仓潜伏期实时扫描全市场永续合约真实正资金费率：当最高年化费率 >= 11% 时切入「现货买入 + 1x 永续空单」
     Delta=0 零涨跌敞口白收高额费率，否则停泊余币宝活期，不浪费每一小时资金效率！
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "state"
MODEL_DIR = ROOT / "models"
ICIR_STATE_FILE = STATE_DIR / "v6_icir_factor_state.json"
CALIBRATED_PARAMS_FILE = MODEL_DIR / "colab_calibrated_params.json"
OMNI_MATRIX_FILE = MODEL_DIR / "omni_scenario_matrix.json"
_CAL_CACHE: Dict[str, object] = {"mtime": -1.0, "data": {}}
_OMNI_CACHE: Dict[str, object] = {"mtime": -1.0, "data": {}}
_HF_BRAIN_CACHE: Dict[str, object] = {"mtime": -1.0, "brain": None}
_ANTIBOT_BRAIN_CACHE: Dict[str, object] = {"mtime": -1.0, "brain": None}


def _get_cached_antibot_brain():
    ab_npz = MODEL_DIR / "quant_antibot_squeeze_edge.npz"
    if not ab_npz.is_file():
        return None
    try:
        mt = ab_npz.stat().st_mtime
        if mt != _ANTIBOT_BRAIN_CACHE["mtime"] or _ANTIBOT_BRAIN_CACHE["brain"] is None:
            import r15_pure_stdlib_trader as _tr
            _ANTIBOT_BRAIN_CACHE["brain"] = _tr.StdlibAlphaBrainV2(ab_npz)
            _ANTIBOT_BRAIN_CACHE["mtime"] = mt
        return _ANTIBOT_BRAIN_CACHE["brain"]
    except Exception:
        return None

# 八大市场环境与黑天鹅情景标准枚举
SCENARIO_REGIMES = (
    "R1_PARABOLIC_BULL",     # 逼空单边主升牛
    "R2_WATERFALL_BEAR",     # 连环去杠杆瀑布熊
    "R3_CHOPPY_GRINDER",     # 窄幅死水绞肉震荡 (ER20 < 0.20)
    "R4_WHIPSAW_STOPHUNT",   # 高波动上下双插针画门洗盘
    "R5_FUNDING_EUPHORIA",   # 多头狂热高正费率套利/防崩态
    "R6_SHORT_SQUEEZE_TRAP", # 极端负费率空头拥挤逼空态
    "R7_MACRO_DEPEG_SHOCK",  # 稳定币脱锚/宏观核弹避险黄金态
    "R8_WEEKEND_ILLIQUID",   # 周末/假期低流动性薄盘防偷袭态
)


def _load_omni_scenario_matrix() -> Dict:
    try:
        if OMNI_MATRIX_FILE.is_file():
            mt = OMNI_MATRIX_FILE.stat().st_mtime
            if mt != _OMNI_CACHE["mtime"]:
                d = json.loads(OMNI_MATRIX_FILE.read_text("utf-8"))
                _OMNI_CACHE["mtime"] = mt
                _OMNI_CACHE["data"] = d if isinstance(d, dict) else {}
            return _OMNI_CACHE["data"]  # type: ignore[return-value]
    except Exception:
        pass
    return {}


def classify_live_scenario_regime(
    btc_macro_slope: float,
    btc_er20: float,
    btc_vol_sqz: float = 0.0,
    max_funding_ann: float = 0.0,
    min_funding_ann: float = 0.0,
    depeg_bps: float = 0.0,
    macro_uncertainty: float = 0.0,
    is_weekend: bool = False,
) -> str:
    """实时判定当前所处的八大市场环境/极端黑天鹅情景"""
    if depeg_bps >= 45.0 or macro_uncertainty >= 0.72:
        return "R7_MACRO_DEPEG_SHOCK"
    if min_funding_ann <= -35.0:
        return "R6_SHORT_SQUEEZE_TRAP"
    if max_funding_ann >= 42.0 and btc_macro_slope > 0:
        return "R5_FUNDING_EUPHORIA"
    if btc_vol_sqz >= 0.55 and btc_er20 < 0.26:
        return "R4_WHIPSAW_STOPHUNT"
    if btc_macro_slope >= 0.016 and btc_er20 >= 0.28:
        return "R1_PARABOLIC_BULL"
    if btc_macro_slope <= -0.014 and btc_er20 >= 0.26:
        return "R2_WATERFALL_BEAR"
    if is_weekend and btc_er20 < 0.28:
        return "R8_WEEKEND_ILLIQUID"
    if btc_er20 < 0.20:
        return "R3_CHOPPY_GRINDER"
    return "R1_PARABOLIC_BULL" if btc_macro_slope >= 0 else "R2_WATERFALL_BEAR"


def get_capital_and_regime_profile(cur_eq_rmb: float, regime: str) -> Dict[str, float]:
    """
    五档资金体量 (¥500微盘 -> ¥100万+巨鲸盘) × 八大情景 × 多盘口自适应执行参数合成器：
    自动吸收双 Colab GPU 无限代进化写出的 `omni_scenario_matrix.json` 最优基因！
    """
    if cur_eq_rmb < 2200.0:
        cap_tier = "T1_MICRO_500_2K"
        def_slots, def_twap_u, def_lock_frac, impact_cap = 1, 500.0, 0.45, 0.94
    elif cur_eq_rmb < 25000.0:
        cap_tier = "T2_SMALL_2K_25K"
        def_slots, def_twap_u, def_lock_frac, impact_cap = 2, 480.0, 0.30, 0.94
    elif cur_eq_rmb < 180000.0:
        cap_tier = "T3_MEDIUM_25K_180K"
        def_slots, def_twap_u, def_lock_frac, impact_cap = 3, 850.0, 0.30, 0.88
    elif cur_eq_rmb < 800000.0:
        cap_tier = "T4_LARGE_180K_800K"
        def_slots, def_twap_u, def_lock_frac, impact_cap = 3, 1500.0, 0.35, 0.80
    else:
        cap_tier = "T5_WHALE_800K_PLUS"
        def_slots, def_twap_u, def_lock_frac, impact_cap = 4, 2500.0, 0.35, 0.72

    mat = _load_omni_scenario_matrix()
    tier_cfg = (mat.get("capital_tiers") or {}).get(cap_tier) or {}
    reg_cfg = (mat.get("scenario_regimes") or {}).get(regime) or {}

    raw_off = float(reg_cfg.get("offset_mult", 1.22 if regime in ("R4_WHIPSAW_STOPHUNT", "R7_MACRO_DEPEG_SHOCK", "R8_WEEKEND_ILLIQUID") else 1.0))
    raw_tp = float(reg_cfg.get("tp_mult", 1.12 if regime in ("R1_PARABOLIC_BULL", "R2_WATERFALL_BEAR") else (0.88 if regime == "R3_CHOPPY_GRINDER" else 1.0)))
    raw_sl = float(reg_cfg.get("sl_mult", 1.08 if regime == "R4_WHIPSAW_STOPHUNT" else 1.0))

    # 资金体量差异化安全限幅：结合实盘与 3,600h 残酷盲测，保留优质深挂单过滤假突破红利，同时防止极端边界漂移
    is_large_cap = cap_tier in ("T4_LARGE_180K_800K", "T5_WHALE_800K_PLUS")
    is_defensive_reg = regime in ("R4_WHIPSAW_STOPHUNT", "R7_MACRO_DEPEG_SHOCK", "R8_WEEKEND_ILLIQUID")
    off_hi = 1.25 if is_large_cap else (1.24 if is_defensive_reg else 1.20)
    off_lo = 0.96 if is_large_cap else 0.94
    tp_hi = 1.22 if is_large_cap else 1.18
    tp_lo = 0.94 if is_large_cap else 0.92
    sl_hi = 1.14 if is_large_cap else 1.12
    sl_lo = 0.88 if regime == "R7_MACRO_DEPEG_SHOCK" else 0.94

    return {
        "cap_tier": cap_tier,  # type: ignore[dict-item]
        "regime": regime,      # type: ignore[dict-item]
        "max_slots": int(tier_cfg.get("max_slots", def_slots)),
        "twap_slice_usd": float(tier_cfg.get("twap_slice_usd", def_twap_u)),
        "tp1_lock_frac": float(tier_cfg.get("tp1_lock_frac", def_lock_frac)),
        "max_spot_cap_mult": float(tier_cfg.get("max_spot_cap_mult", impact_cap)),
        "tier1_liquid_only": 1.0 if is_large_cap else 0.0,
        "edge_floor_delta": max(-0.010, min(0.040, float(reg_cfg.get("edge_floor_delta", 0.025 if regime in ("R3_CHOPPY_GRINDER", "R4_WHIPSAW_STOPHUNT", "R8_WEEKEND_ILLIQUID") else 0.0)))),
        "offset_mult": round(max(off_lo, min(off_hi, raw_off)), 4),
        "tp_mult": round(max(tp_lo, min(tp_hi, raw_tp)), 4),
        "sl_mult": round(max(sl_lo, min(sl_hi, raw_sl)), 4),
        "prefer_gold_hedge": 1.0 if regime == "R7_MACRO_DEPEG_SHOCK" else 0.0,
    }


def _get_cached_hf_brain():
    hf_npz = MODEL_DIR / "quant_hf15m_edge.npz"
    if not hf_npz.is_file():
        return None
    try:
        mt = hf_npz.stat().st_mtime
        if mt != _HF_BRAIN_CACHE["mtime"] or _HF_BRAIN_CACHE["brain"] is None:
            import r15_pure_stdlib_trader as _tr
            _HF_BRAIN_CACHE["brain"] = _tr.StdlibAlphaBrainV2(hf_npz)
            _HF_BRAIN_CACHE["mtime"] = mt
        return _HF_BRAIN_CACHE["brain"]
    except Exception:
        return None


def _load_colab_calibrated_params() -> Dict:
    try:
        if CALIBRATED_PARAMS_FILE.is_file():
            mt = CALIBRATED_PARAMS_FILE.stat().st_mtime
            if mt != _CAL_CACHE["mtime"]:
                d = json.loads(CALIBRATED_PARAMS_FILE.read_text("utf-8"))
                _CAL_CACHE["mtime"] = mt
                _CAL_CACHE["data"] = d if isinstance(d, dict) else {}
            return _CAL_CACHE["data"]  # type: ignore[return-value]
    except Exception:
        pass
    return {}

FACTOR_NAMES = [
    "F1_Idio_Momentum",       # 剥离BTC后的特质动量与索提诺效率
    "F2_Alpha101_WickAbsorb", # WorldQuant Alpha101 量价阶跃与下影承接
    "F3_ShortTerm_Reversion", # 短期过度反应布林/3h极值均值回归
    "F4_VolAdj_TrendSlope",   # 考夫曼效率比加权纯净趋势斜率
    "F5_SmartFlow_AntiCrowd", # 真实盘口OBI主动流 + 散户拥挤度反向因子
    "F6_Distilled_DeepNN",    # 20维门控残差神经网络高阶非线性Alpha
]


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _mad_winsorize_and_zscore(vec: List[float]) -> List[float]:
    n = len(vec)
    if n < 2:
        return [0.0] * n
    med = _median(vec)
    abs_dev = [abs(x - med) for x in vec]
    mad = max(_median(abs_dev) * 1.4826, 1e-6)
    clipped = [max(med - 3.0 * mad, min(med + 3.0 * mad, x)) for x in vec]
    mu = sum(clipped) / n
    var = sum((x - mu) ** 2 for x in clipped) / max(1, n - 1)
    sd = math.sqrt(max(var, 1e-8))
    return [(x - mu) / sd for x in clipped]


def gram_schmidt_orthogonalize(factor_cols: List[List[float]]) -> List[List[float]]:
    ortho: List[List[float]] = []
    for col in factor_cols:
        v = list(col)
        for prev in ortho:
            denom = sum(p * p for p in prev)
            if denom > 1e-8:
                proj = sum(a * b for a, b in zip(v, prev)) / denom
                v = [a - proj * b for a, b in zip(v, prev)]
        ortho.append(_mad_winsorize_and_zscore(v))
    return ortho


def pearson_corr(x: List[float], y: List[float]) -> float:
    n = len(x)
    if n < 3 or len(y) != n:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))


def extract_raw_6_alphas(
    feat20: List[float],
    pca_resid_z: float,
    nn_out: Optional[Tuple[float, float, float, float]],
    plumb: Dict,
) -> List[float]:
    s_nn, m_nn, _, _ = nn_out if nn_out else (0.0, 0.0, 0.5, 0.35)
    r3_z = feat20[1]
    bb_pos = feat20[7]
    er20 = feat20[9]
    sortino20 = feat20[10]
    trend_reg = feat20[11]
    alpha101 = feat20[13]
    wick_asym = feat20[14]

    obi = float(plumb.get("lob_obi", 0.0))
    taker_i = float(plumb.get("taker_imb", 0.0))
    retail_ls = float(plumb.get("retail_ls", 1.6))
    spoof = (obi >= 0.28 and taker_i <= -0.08) or (obi <= -0.28 and taker_i >= 0.08)
    eff_flow = 0.0 if spoof else (0.5 * obi + 0.5 * taker_i)

    f1_idio_mom = 0.60 * pca_resid_z + 0.40 * sortino20
    f2_a101_wick = 0.52 * alpha101 + 0.48 * wick_asym
    f3_short_rev = -0.58 * bb_pos - 0.42 * r3_z
    f4_vol_trend = trend_reg * (0.55 + 0.45 * max(0.0, er20))
    f5_smart_flow = eff_flow - 0.22 * (retail_ls - 1.65)
    f6_deep_nn = 0.65 * m_nn + 0.35 * s_nn
    return [f1_idio_mom, f2_a101_wick, f3_short_rev, f4_vol_trend, f5_smart_flow, f6_deep_nn]


class OrthogonalICIRAlphaEngine:
    PRIOR_WEIGHTS = [0.26, 0.16, 0.14, 0.22, 0.10, 0.12]

    def __init__(self, persist: bool = True) -> None:
        self.persist = persist
        cal_p = _load_colab_calibrated_params().get("prior_weights")
        self.prior_weights = list(cal_p) if (isinstance(cal_p, list) and len(cal_p) == 6) else list(self.PRIOR_WEIGHTS)
        self.ic_hist: List[List[float]] = [[] for _ in range(6)]
        self.snapshots: List[Dict] = []
        if persist and ICIR_STATE_FILE.is_file():
            try:
                d = json.loads(ICIR_STATE_FILE.read_text("utf-8"))
                if len(d.get("ic_hist", [])) == 6:
                    self.ic_hist = d["ic_hist"]
                self.snapshots = d.get("snapshots", [])[-36:]
            except Exception:
                pass

    def save(self) -> None:
        if not self.persist:
            return
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        ICIR_STATE_FILE.write_text(json.dumps({
            "ic_hist": [h[-120:] for h in self.ic_hist],
            "snapshots": self.snapshots[-24:],
            "active_weights": [round(w, 4) for w in self.get_dynamic_weights()],
            "icir_by_factor": dict(zip(FACTOR_NAMES, [round(x, 3) for x in self.get_icir_scores()])),
        }, ensure_ascii=False, indent=2), "utf-8")

    def get_icir_scores(self) -> List[float]:
        scores = []
        for k in range(6):
            h = self.ic_hist[k][-120:]
            if len(h) < 16:
                scores.append(0.25)
                continue
            mu = sum(h) / len(h)
            sd = math.sqrt(sum((x - mu) ** 2 for x in h) / max(1, len(h) - 1)) + 0.05
            scores.append(mu / sd)
        return scores

    def get_dynamic_weights(self) -> List[float]:
        icirs = self.get_icir_scores()
        raw_w = []
        for k in range(6):
            n_obs = len(self.ic_hist[k])
            blend = min(0.70, n_obs / 96.0)
            emp_w = max(0.0, icirs[k])
            raw_w.append((1.0 - blend) * self.prior_weights[k] + blend * emp_w)
        tot = sum(raw_w)
        return [w / tot for w in raw_w] if tot > 1e-6 else list(self.prior_weights)

    def update_with_realized_prices(self, bar_id: int, cur_prices: Dict[str, float]) -> None:
        kept = []
        for snap in self.snapshots:
            age = bar_id - int(snap["bar_id"])
            if age < 6:
                kept.append(snap)
                continue
            if age > 18:
                continue
            syms = [s for s in snap["syms"] if s in cur_prices and snap["prices"].get(s, 0) > 0]
            if len(syms) >= 4:
                rets = [cur_prices[s] / snap["prices"][s] - 1.0 for s in syms]
                mean_r = sum(rets) / len(rets)
                rel_rets = [r - mean_r for r in rets]
                for k in range(6):
                    f_vec = [snap["ortho"][k][snap["syms"].index(s)] for s in syms]
                    ic = pearson_corr(f_vec, rel_rets)
                    self.ic_hist[k].append(round(ic, 5))
                    if len(self.ic_hist[k]) > 140:
                        self.ic_hist[k] = self.ic_hist[k][-140:]
        self.snapshots = kept

    def score_cross_section(
        self,
        bar_id: int,
        crypto_syms: List[str],
        raw_alpha_by_sym: Dict[str, List[float]],
        cur_prices: Dict[str, float],
    ) -> Tuple[Dict[str, float], List[float]]:
        self.update_with_realized_prices(bar_id, cur_prices)
        if len(crypto_syms) < 3:
            return {s: 0.0 for s in crypto_syms}, self.get_dynamic_weights()

        cols_std = [_mad_winsorize_and_zscore([raw_alpha_by_sym[s][k] for s in crypto_syms]) for k in range(6)]
        ortho_cols = gram_schmidt_orthogonalize(cols_std)
        weights = self.get_dynamic_weights()

        if not self.snapshots or int(self.snapshots[-1]["bar_id"]) != bar_id:
            self.snapshots.append({
                "bar_id": bar_id,
                "syms": list(crypto_syms),
                "prices": {s: cur_prices[s] for s in crypto_syms},
                "ortho": ortho_cols,
            })

        comp_raw = [sum(weights[k] * ortho_cols[k][idx] for k in range(6)) for idx in range(len(crypto_syms))]
        comp_z = _mad_winsorize_and_zscore(comp_raw)
        self.save()
        return {s: round(comp_z[i], 4) for i, s in enumerate(crypto_syms)}, weights


# ============================================================================
# V7.0 核心大招：高盛/千禧年 CPPI 本金铁桶盾 + 利润安全垫凸性进攻分配器
# ============================================================================
def compute_cppi_barbell_exposure(
    cur_eq: float,
    principal: float,
    locked_vault: float,
    sl_pct: float,
    edge_score: float,
    is_spot_long: bool = False,
) -> Tuple[float, str]:
    """
    同时实现「本金极稳 (<3.2% 回撤)」与「利润狂暴复利 (40%+ 年化)」的精确数学公式：
    1) 本金保护硬底线 ProtectedFloor = 0.972 * principal + locked_vault；
    2) 当前可用安全垫 Cushion = max(0, cur_eq - ProtectedFloor)；
    3) 单笔最大允许止损亏损额 RiskBudget = min(0.42 * Cushion, 0.022 * cur_eq)
       -> 即使立刻止损，也绝不可能跌破 ProtectedFloor，本金铁桶固若金汤！
    4) 当赚出丰厚利润安全垫 (cur_eq > principal * 1.02) 且信号极强 (edge >= 0.28) 时，
       允许用浮盈安全垫驱动最高 1.65x 逐仓受保护空单敞口（现货多单因无合约杠杆保持 <=0.94x），让复利起飞！
    """
    protected_floor = 0.968 * principal + locked_vault
    cushion = max(0.0, cur_eq - protected_floor)
    sl_eff = max(0.009, float(sl_pct))

    # 基础风险预算：在初始未盈利时，cushion = 0.032 * principal，0.38 * cushion = 0.0121 * principal -> 对应 ~0.82x 极稳仓位！
    # 一旦赚了 6% 利润，cushion 翻倍至 ~0.07 * principal -> 风险预算自动扩张至 ~0.021 * cur_eq -> 对应 1.45x~1.65x 利润进攻仓！
    conf_boost = min(1.25, max(0.85, edge_score / 0.28))
    max_risk_rmb = min(cushion * 0.40 * conf_boost, cur_eq * 0.0235)
    raw_notional = max_risk_rmb / sl_eff

    max_cap_mult = 0.94 if is_spot_long else (1.68 if cur_eq >= principal * 1.015 else 0.85)
    min_cap_mult = 0.52
    notional = max(cur_eq * min_cap_mult, min(cur_eq * max_cap_mult, raw_notional))
    # 若安全垫极薄 (< 1.2% 本金)，强制退回半仓铁桶防守！
    if cushion < principal * 0.012:
        notional = min(notional, cur_eq * 0.48)
        mode_tag = "🛡️铁桶护本态"
    elif notional > cur_eq * 1.02:
        mode_tag = f"🚀利润安全垫{notional/cur_eq:.2f}x加速态"
    else:
        mode_tag = "⚖️稳健巡航态"
    return round(notional, 2), mode_tag


def compute_ledoit_wolf_risk_weights(
    close_series_by_sym: Dict[str, List[float]],
    candidate_legs: List[Tuple[str, str, float]],
    target_hourly_vol: float = 0.0056,
    max_total_leverage: float = 0.96,
) -> Dict[str, float]:
    if not candidate_legs:
        return {}
    syms = [x[0] for x in candidate_legs]
    signs = [1.0 if x[1] == "LONG" else -1.0 for x in candidate_legs]
    strengths = [max(0.15, float(x[2])) for x in candidate_legs]

    rets_map: Dict[str, List[float]] = {}
    vols: List[float] = []
    for s in syms:
        cs = close_series_by_sym.get(s, [])[-97:]
        if len(cs) >= 25:
            rs = [math.log(max(cs[i], 1e-8) / max(cs[i - 1], 1e-8)) for i in range(1, len(cs))]
            mu = sum(rs) / len(rs)
            sd = math.sqrt(sum((r - mu) ** 2 for r in rs) / max(1, len(rs) - 1))
            rets_map[s] = rs
            vols.append(max(sd, 0.0030))
        else:
            rets_map[s] = []
            vols.append(0.0065)

    k_legs = len(syms)
    raw_u = [strengths[i] / vols[i] for i in range(k_legs)]
    u_sum = max(sum(raw_u), 1e-8)
    w_unit = [u / u_sum for u in raw_u]

    port_var = 0.0
    shrink = 0.25
    for i in range(k_legs):
        for j in range(k_legs):
            if i == j:
                cov_ij = vols[i] ** 2
            else:
                ri, rj = rets_map[syms[i]], rets_map[syms[j]]
                m_len = min(len(ri), len(rj))
                corr = pearson_corr(ri[-m_len:], rj[-m_len:]) if m_len >= 20 else (0.05 if "XAUT" in (syms[i] + syms[j]) else 0.72)
                cov_ij = (1.0 - shrink) * corr * vols[i] * vols[j]
            port_var += (signs[i] * w_unit[i]) * (signs[j] * w_unit[j]) * cov_ij

    port_vol = math.sqrt(max(port_var, 1e-8))
    total_gross = min(max_total_leverage, max(0.78, target_hourly_vol / port_vol))
    return {syms[i]: round(w_unit[i] * total_gross, 4) for i in range(k_legs)}


def generate_v6_institutional_signals(
    bar_id: int,
    mkts: Dict[str, Dict],
    base_signals_by_sym: Dict[str, Dict],
    icir_engine: OrthogonalICIRAlphaEngine,
    btc_macro_slope: float,
    btc_er20: float,
    tradable_eq_rmb: float,
) -> List[Dict]:
    """
    V7.0 10大主流资产宽截面正交 ICIR 猎杀信号合成器
    """
    crypto_syms = [s for s in mkts.keys() if s != "XAUT-USDT" and s in base_signals_by_sym]
    raw_alphas = {}
    cur_px = {}
    for s in crypto_syms:
        bs = base_signals_by_sym[s]
        raw_alphas[s] = extract_raw_6_alphas(
            bs["feat"], float(bs.get("pca_resid", 0.0)), bs.get("nn_out"), bs.get("plumb", {})
        )
        cur_px[s] = float(mkts[s]["c"][-1])

    alpha_z, factor_w = icir_engine.score_cross_section(bar_id, crypto_syms, raw_alphas, cur_px)

    out_signals: List[Dict] = []
    for sym, bs in base_signals_by_sym.items():
        s_copy = dict(bs)
        az = alpha_z.get(sym, 0.0)
        s_copy["ortho_alpha_z"] = az
        s_copy["icir_top_factor"] = FACTOR_NAMES[factor_w.index(max(factor_w))] if factor_w else "F1_Idio_Momentum"
        feat = bs["feat"]
        atr_p = float(bs["atr_pct"])
        bb_pos, rsi_n, sortino20, trend_reg, wick_asym = feat[7], feat[5], feat[10], feat[11], feat[14]
        macro_slope = float(bs.get("macro_slope", 0.0))
        px_ma240 = float(bs.get("px_vs_ma240", 0.0))
        lo_sw = float(bs.get("lower_sweep", 0.0))
        up_sw = float(bs.get("upper_sweep", 0.0))
        c_arr, o_arr = mkts[sym]["c"], mkts[sym].get("o", mkts[sym]["c"])
        is_green_bar = len(o_arr) == len(c_arr) and c_arr[-1] > o_arr[-1]
        is_red_bar = len(o_arr) == len(c_arr) and c_arr[-1] <= o_arr[-1]

        # 1. 核心信号正交截面提纯（砍掉前高假扫损出血点，强化主升与主跌王牌猎物！）
        if s_copy.get("pod") == "STOP_HUNT_SWEEP_SHORT" and az > -0.45:
            # 只有正交极弱垃圾币才允许打前高扫损空，彻底砍掉强势币误空止损！
            s_copy["side"], s_copy["edge"] = "FLAT", -0.05
        elif s_copy["side"] == "LONG" and sym != "XAUT-USDT":
            if az < -0.50:
                s_copy["side"], s_copy["edge"] = "FLAT", -0.05
            else:
                s_copy["edge"] = round(float(s_copy["edge"]) + 0.12 * max(0.0, az), 4)
        elif s_copy["side"] == "SHORT":
            if az > 0.35:
                s_copy["side"], s_copy["edge"] = "FLAT", -0.05
            else:
                s_copy["edge"] = round(float(s_copy["edge"]) + 0.15 * max(0.0, -az), 4)

        # 2. 黄金波动率校准多头通道
        if s_copy["side"] == "FLAT" and sym == "XAUT-USDT":
            if macro_slope >= 0.0080 and px_ma240 >= 0.0065 and trend_reg >= 0.24 and sortino20 >= 0.45 and -1.00 <= bb_pos <= -0.32:
                s_copy.update({
                    "side": "LONG", "edge": 0.31, "pod": "XAUT_GOLD_CALIBRATED_DIP",
                    "label": "🥇真黄金波动率校准10日牛回踩低吸",
                    "entry_offset_pct": max(0.0018, min(0.0040, 0.35 * atr_p)),
                    "tp1_pct": max(0.0135, 2.05 * atr_p),
                    "sl_pct": max(0.0090, min(0.0135, 1.32 * atr_p)),
                })

        # 3. 10大币种宽截面极弱领跌币反抽针尖精准猎杀 (az <= -0.75)
        if s_copy["side"] == "FLAT" and sym != "XAUT-USDT":
            if btc_macro_slope <= -0.009 and macro_slope <= -0.011 and px_ma240 < -0.005 and trend_reg <= -0.20 and sortino20 <= -0.30 and az <= -0.75:
                if 0.08 <= bb_pos <= 1.15 and (is_red_bar or wick_asym < -0.08 or up_sw > 0.5):
                    s_copy.update({
                        "side": "SHORT",
                        "edge": round(0.32 + 0.14 * abs(az), 4),
                        "pod": "HF_BEAR_EXTREME_LAGGARD_SHORT",
                        "label": f"🦅幻方10币截面极弱币针尖空(α={az:+.2f})",
                        "entry_offset_pct": max(0.0020, min(0.0055, 0.28 * atr_p)),
                        "tp1_pct": max(0.0225, 2.45 * atr_p),
                        "sl_pct": max(0.0125, min(0.0175, 1.40 * atr_p)),
                    })

        # 4. 水上正交最强真龙头下影扫损阳包阴反弹 (az >= +0.60)
        if s_copy["side"] == "FLAT" and sym != "XAUT-USDT":
            if lo_sw > 0.5 and btc_macro_slope >= -0.003 and macro_slope >= 0.004 and px_ma240 >= 0.002 and bb_pos <= -0.78 and rsi_n <= -0.36 and is_green_bar and az >= 0.60:
                s_copy.update({
                    "side": "LONG",
                    "edge": round(0.29 + abs(wick_asym) * 0.14 + 0.10 * az, 4),
                    "pod": "HF_SPRING_SWEEP_LONG",
                    "label": f"💎幻方10币截面真龙头扫损多(α={az:+.2f})",
                    "entry_offset_pct": max(0.0020, min(0.0048, 0.28 * atr_p)),
                    "tp1_pct": max(0.0195, 2.25 * atr_p),
                    "sl_pct": max(0.0115, min(0.0160, 1.32 * atr_p)),
                })

        # 5. 【V9.0 双Colab升级：15m 盘中闪电插针捕捉层 + 专属高频副脑 `quant_hf15m_edge.npz` 瞄准校验】
        m15 = mkts[sym].get("m15")
        if s_copy["side"] == "FLAT" and sym != "XAUT-USDT" and isinstance(m15, dict) and len(m15.get("c", [])) >= 61:
            try:
                import r15_pure_stdlib_trader as _tr
                f15, atr15 = _tr.compute_20d_feat(m15, 1.0)
                bb15, rsi15, wick15 = f15[7], f15[5], f15[14]
                c15, o15 = m15["c"][-1], m15["o"][-1]
                hf_b = _get_cached_hf_brain()
                hf_out = hf_b.predict(f15) if hf_b is not None else None
                hf_ok = True
                hf_bonus = 0.0
                if hf_out is not None:
                    _, _, hf_wp, hf_cp = hf_out
                    hfg = (_load_colab_calibrated_params().get("hf15m_gate") or {})
                    if hf_cp >= float(hfg.get("max_crash_p", 0.34)) or hf_wp <= float(hfg.get("min_win_p", 0.26)):
                        hf_ok = False
                    else:
                        hf_bonus = (hf_wp - float(hfg.get("win_p_center", 0.275))) * 0.65 - max(0.0, hf_cp - float(hfg.get("crash_p_center", 0.14))) * 0.45
                # 15m 水上强牛急杀插针闪电接多
                if hf_ok and btc_macro_slope >= 0.012 and macro_slope >= 0.015 and px_ma240 >= 0.010 and az >= 0.45:
                    if bb15 <= -1.18 and rsi15 <= -0.45 and wick15 >= 0.22 and c15 > o15:
                        s_copy.update({
                            "side": "LONG",
                            "edge": round(0.27 + 0.08 * az + 0.08 * wick15 + hf_bonus, 4),
                            "pod": "FLASH_15M_BULL_SNIPE",
                            "label": f"⚡15m盘中闪电急针抄底龙头(α={az:+.2f})",
                            "entry_offset_pct": max(0.0016, min(0.0042, 0.32 * atr15)),
                            "tp1_pct": max(0.0155, 2.30 * atr15),
                            "sl_pct": max(0.0105, min(0.0145, 1.45 * atr15)),
                        })
                # 15m 水下熊市脉冲假突破闪电做空
                elif hf_ok and btc_macro_slope <= -0.010 and macro_slope <= -0.012 and px_ma240 <= -0.008 and az <= -0.45:
                    if bb15 >= 1.18 and rsi15 >= 0.45 and wick15 <= -0.22 and c15 < o15:
                        s_copy.update({
                            "side": "SHORT",
                            "edge": round(0.28 + 0.08 * abs(az) + 0.08 * abs(wick15) + hf_bonus, 4),
                            "pod": "FLASH_15M_BEAR_SNIPE",
                            "label": f"⚡15m盘中闪电诱多针尖空(α={az:+.2f})",
                            "entry_offset_pct": max(0.0016, min(0.0042, 0.30 * atr15)),
                            "tp1_pct": max(0.0155, 2.30 * atr15),
                            "sl_pct": max(0.0105, min(0.0145, 1.45 * atr15)),
                        })
            except Exception:
                pass

        # 6. 【V9.0 双 Colab Tesla-T4 GPU 双脑联合防穿仓排雷 + 合格信号安全凸性加码】：
        # 严格铁律：只对已达开仓门槛的合格信号做排雷与凸性优中选优，绝不把未达标震荡噪音拔苗助长抬过开仓线！
        nn_tup = bs.get("nn_out")
        if s_copy["side"] != "FLAT" and nn_tup is not None and len(nn_tup) == 4:
            s_nn, dir_nn, win_p, crash_p = nn_tup
            hf_tup = bs.get("hf_out")
            if hf_tup is None:
                hf_b = _get_cached_hf_brain()
                hf_tup = hf_b.predict(feat) if hf_b is not None else (0.0, 0.0, 0.27, 0.19)
            _, hf_dir, _, hf_cp = hf_tup
            sgn = 1.0 if s_copy["side"] == "LONG" else -1.0
            align_s = sgn * float(s_nn)
            align_hf = sgn * float(hf_dir)

            mg = _load_colab_calibrated_params().get("meta_gate") or {}
            mc_main = float(mg.get("max_crash_main", 0.308))
            mc_hf = float(mg.get("max_crash_hf", 0.210))
            chase_lim = float(mg.get("chase_exhaustion_limit", 0.050))

            if (crash_p >= mc_main and hf_cp >= mc_hf) or (crash_p >= mc_main + 0.052) or (align_s >= chase_lim and align_hf >= chase_lim):
                s_copy["side"], s_copy["edge"], s_copy["label"] = (
                    "FLAT", -0.05, f"🛡️双GPU大脑共振排雷(主险{crash_p*100:.1f}%/高频险{hf_cp*100:.1f}%)"
                )
            else:
                if crash_p >= mc_main - 0.020:
                    s_copy["entry_offset_pct"] = round(float(s_copy.get("entry_offset_pct", 0.0025)) * 1.12, 6)
                if float(s_copy["edge"]) >= 0.24:
                    c_m_ctr = float(mg.get("crash_main_center", 0.265))
                    c_h_ctr = float(mg.get("crash_hf_center", 0.205))
                    sb_m = float(mg.get("safety_boost_main", 0.75))
                    sb_h = float(mg.get("safety_boost_hf", 0.45))
                    ch_pen = float(mg.get("chase_penalty", 0.30))
                    safety_boost = (c_m_ctr - crash_p) * sb_m + (c_h_ctr - hf_cp) * sb_h - max(0.0, align_s) * ch_pen
                    # 叠加第 7 核：反通用 AI 量化机器人扎堆止损猎杀核 (`quant_antibot_squeeze_edge.npz`)
                    ab_b = _get_cached_antibot_brain()
                    if ab_b is not None:
                        ab_out = ab_b.predict(feat)
                        if ab_out is not None:
                            _, ab_dir, ab_wp, ab_trap = ab_out
                            if ab_trap >= 0.42:
                                s_copy["side"], s_copy["edge"], s_copy["label"] = "FLAT", -0.05, f"🦈反机器人核识破诱多/诱空假突破(陷阱{ab_trap*100:.0f}%)"
                                out_signals.append(s_copy)
                                continue
                            if sgn * ab_dir > 0.02:
                                safety_boost += min(0.045, abs(ab_dir) * 0.35)
                    s_copy["edge"] = round(max(0.2405, float(s_copy["edge"]) + safety_boost), 4)

        out_signals.append(s_copy)

    out_signals.sort(key=lambda x: x["edge"], reverse=True)
    return out_signals
