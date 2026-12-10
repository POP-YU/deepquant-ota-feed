#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V16.2 EXP10: Pre-Registered 42-Month Full Bull+Bear Cycle Audit (NVIDIA A10 GPU).

Zero parameter tuning! All parameters frozen from EXP09 & OpenCode Claude-Opus-5.5 CRO blueprint.
  Data: 2023-06-01 to 2026-12-01 UTC (42 months, ~1,279 days, 18 liquid Binance Spot+UM Perp coins)
  Split: Bull IS (2023-06..2024-12, diagnosis only) | Bear OOS (2025-01..2026-12, strict eval)
  Execution: Signal at t-1 close -> fill at t open; funding earned strictly on pre-settlement pos.
  Cost: Spot taker 10bps, Perp taker 5bps, Slippage = 2bps + 0.1 * sqrt(notional / vol_1h) per leg.
  DSR: Cumulative N = 1,807 (no reset), conservative sigma_sr = 1/sqrt(T), skew = 0.

Modules:
  E1: B4 Slow-Carry v2 across Full 42m + Bull IS + Bear OOS
  E2: Point-in-Time Top-15 -> Top-4 Cross-Sectional Carry Rotation (rank drop > Top-6 hysteresis)
  E3: 1.5x BTC/ETH Carry (Alts 1.0x) + +30%/+50% 1h Spike & -20% Collateral Haircut Shock Stress
  E4: B1 Weekly Beta-Neutral Cross-Sectional Momentum (28d, 30%/30%, 1/vol, 10k CUDA placebo)
  E5: B2 Weekly Beta-Neutral Carry-Momentum (z(mom28) - z(ema30_f), 10k CUDA placebo)
  E6: Frozen Taker Orderflow One-Shot OOS Test (|t| >= 3.0 else PERMANENTLY_DELETED)
  E7: StrictMinSz v2 (Notional-Weight 15% Drift + 7d Flip Cooldown + reduceOnly Dust Exit) 3k & 30k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/tmp/miopen_cache")
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", "/tmp/miopen_cache")

import numpy as np
import torch

ANN_HOURS = 8760.0
OOS_SPLIT_MS = int(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
N_CUMULATIVE_DSR = 1807

# Conservative OKX/Binance exchange filters for E7
EXCH_FILTERS = {
    "BTC": {"step_qty": 0.0001, "min_qty": 0.001, "min_notional": 90.0, "haircut": 0.95},
    "ETH": {"step_qty": 0.001, "min_qty": 0.01, "min_notional": 30.0, "haircut": 0.95},
    "LINK": {"step_qty": 0.1, "min_qty": 1.0, "min_notional": 15.0, "haircut": 0.75},
    "DOGE": {"step_qty": 10.0, "min_qty": 100.0, "min_notional": 15.0, "haircut": 0.70},
}


def detect_gpu() -> Tuple[torch.device, Dict[str, Any]]:
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        return dev, {"backend": f"CUDA-{torch.version.cuda}", "gpu_name": props.name, "vram_gb": round(props.total_memory / 1e9, 2)}
    return torch.device("cpu"), {"backend": "CPU", "gpu_name": "CPU", "vram_gb": 0.0}


def floor_step(qty: float, step: float) -> float:
    return math.floor(qty / step + 1e-12) * step if step > 0.0 else qty


def to_daily_returns(r_h: np.ndarray) -> np.ndarray:
    n_d = len(r_h) // 24
    if n_d <= 0:
        return np.zeros(0, dtype=np.float64)
    blk = np.clip(r_h[: n_d * 24].reshape(n_d, 24), -0.5, 0.5)
    return np.prod(1.0 + blk, axis=1) - 1.0


def daily_metrics(r_d: np.ndarray) -> Dict[str, Any]:
    r = np.asarray(r_d, dtype=np.float64)
    n = len(r)
    if n < 5:
        return {"n_days": n, "sr": 0.0, "sr_non_ann": 0.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "vol_pct": 0.0, "skew": 0.0, "kurt": 3.0, "top10_share_pct": 0.0, "trim10_cagr_pct": 0.0}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr_na = mu / max(sd, 1e-12)
    sr_ann = sr_na * math.sqrt(365.0)
    eq = np.cumprod(1.0 + np.clip(r, -0.9, 5.0))
    cagr = (float(eq[-1]) ** (365.0 / n) - 1.0) * 100.0
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    vol = sd * math.sqrt(365.0) * 100.0
    z = (r - mu) / max(sd, 1e-12)
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    order = np.argsort(-r)
    tot = float(np.sum(r))
    top10_sum = float(np.sum(r[order[:10]]))
    top10_sh = (top10_sum / max(tot, 1e-12)) * 100.0 if tot > 0 else 999.0
    r_t10 = r.copy()
    r_t10[order[:10]] = 0.0
    eq_t10 = np.cumprod(1.0 + np.clip(r_t10, -0.9, 5.0))
    trim10_cagr = (float(eq_t10[-1]) ** (365.0 / n) - 1.0) * 100.0
    return {
        "n_days": n,
        "sr": round(sr_ann, 4),
        "sr_non_ann": round(sr_na, 6),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "vol_pct": round(vol, 2),
        "skew": round(skew, 3),
        "kurt": round(kurt, 3),
        "top10_share_pct": round(top10_sh, 2),
        "trim10_cagr_pct": round(trim10_cagr, 2),
    }


def conservative_dsr(sr_na: float, n_days: int, kurt_raw: float, N: int = N_CUMULATIVE_DSR) -> float:
    """Bailey-Lopez de Prado DSR with conservative sigma_sr=1/sqrt(T) and skew=0."""
    if n_days < 10:
        return 0.0
    sigma_sr = 1.0 / math.sqrt(n_days)
    gamma_e = 0.5772156649
    nd = NormalDist()
    ez = (1.0 - gamma_e) * nd.inv_cdf(1.0 - 1.0 / N) + gamma_e * nd.inv_cdf(1.0 - 1.0 / (N * math.e))
    sr0 = sigma_sr * ez
    denom = math.sqrt(max(1.0 + ((max(kurt_raw, 1.0) - 1.0) / 4.0) * (sr_na ** 2), 1e-9))
    z = (sr_na - sr0) * math.sqrt(max(n_days - 1, 1)) / denom
    return round(float(nd.cdf(z)), 4)


def impact_slippage_rate(notional: float, vol_1h_q: float) -> float:
    """Claude pre-registered cost model: 2bps + 0.1 * sqrt(notional / vol_1h)."""
    if notional <= 0.0:
        return 0.0
    v = max(float(vol_1h_q), 1e4)
    return 0.0002 + 0.1 * math.sqrt(notional / v)


def compute_causal_funding_emas(funding_settle: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal hourly EMAs using ONLY settlements <= t-1."""
    T, C = funding_settle.shape
    imp = funding_settle * ANN_HOURS
    ema7 = np.zeros((T, C), dtype=np.float64)
    ema14 = np.zeros((T, C), dtype=np.float64)
    ema30 = np.zeros((T, C), dtype=np.float64)
    a7, a14, a30 = 2.0 / (7 * 24 + 1), 2.0 / (14 * 24 + 1), 2.0 / (30 * 24 + 1)
    c7 = np.zeros(C); c14 = np.zeros(C); c30 = np.zeros(C)
    for t in range(T):
        ema7[t] = c7; ema14[t] = c14; ema30[t] = c30
        x = imp[t]
        c7 = a7 * x + (1.0 - a7) * c7
        c14 = a14 * x + (1.0 - a14) * c14
        c30 = a30 * x + (1.0 - a30) * c30
    return ema7, ema14, ema30


def build_monthly_pit_top15(ts: np.ndarray, perp_vol_q: np.ndarray, top_n: int = 15) -> np.ndarray:
    """Point-in-Time monthly Top-15 mask: at the start of every UTC month, rank strictly by
    prior 30 days (720h) cumulative perp quote volume (zero future data!)."""
    T, C = perp_vol_q.shape
    mask = np.zeros((T, C), dtype=bool)
    months = [datetime.fromtimestamp(int(x) / 1000.0, tz=timezone.utc).strftime("%Y-%m") for x in ts]
    cur_top = np.arange(min(top_n, C))
    prev_m = ""
    for t in range(T):
        m = months[t]
        if m != prev_m:
            prev_m = m
            if t >= 720:
                vol30 = np.sum(perp_vol_q[t - 720 : t], axis=0)
                cur_top = np.argsort(-vol30)[: min(top_n, C)]
            elif t >= 24:
                vol_p = np.sum(perp_vol_q[:t], axis=0)
                cur_top = np.argsort(-vol_p)[: min(top_n, C)]
        mask[t, cur_top] = True
    return mask


# ---------------------------------------------------------------------------
# E1 / E2 / E3 / E7 Unified Exact Slow-Carry Simulator (t-1 signal -> t open fill)
# ---------------------------------------------------------------------------
def simulate_carry_engine(
    coins: List[str],
    spot_open: np.ndarray,
    spot_close: np.ndarray,
    perp_open: np.ndarray,
    perp_close: np.ndarray,
    spot_vol_q: np.ndarray,
    perp_vol_q: np.ndarray,
    funding_settle: np.ndarray,
    ema7: np.ndarray,
    ema14: np.ndarray,
    ema30: np.ndarray,
    pit_mask: np.ndarray,
    mode: str = "E1_FIXED4",          # E1_FIXED4 | E2_ROT4 | E3_LEV15 | E7_STRICT_3K | E7_STRICT_30K
    capital_usdt: float = 4150.0,
    fee_spot: float = 0.0010,         # Claude pre-reg: 10bp spot taker
    fee_swap: float = 0.0005,         # Claude pre-reg: 5bp perp taker
    use_impact_slip: bool = True,
    start_bar: int = 720,             # 30-day warmup before first entry
) -> Dict[str, Any]:
    T, C = spot_close.shape
    sym_to_i = {s: i for i, s in enumerate(coins)}
    fixed4_idx = [sym_to_i[s] for s in ("BTC", "ETH", "LINK", "DOGE") if s in sym_to_i]
    fixed2_idx = [sym_to_i[s] for s in ("BTC", "ETH") if s in sym_to_i]
    btc_eth_set = set(fixed2_idx)

    is_strict = mode.startswith("E7_")
    is_rot = (mode == "E2_ROT4")
    is_lev15 = (mode == "E3_LEV15")
    pool_idx = fixed2_idx if mode == "E7_STRICT_3K" else (list(range(C)) if is_rot else fixed4_idx)

    nav = float(capital_usdt)
    nav_init = nav
    pos = np.zeros(C, dtype=np.float64)
    active = np.zeros(C, dtype=bool)
    enter_bar = np.full(C, -99999, dtype=np.int32)
    cooldown_until = np.full(C, -99999, dtype=np.int32)
    neg_ema7_h = np.zeros(C, dtype=np.int32)
    neg_settle_streak = np.zeros(C, dtype=np.int32)

    hourly_ret = np.zeros(T, dtype=np.float64)
    sum_fund = 0.0
    sum_basis = 0.0
    sum_fee = 0.0
    tot_turnover_notional = 0.0
    executed_trades = 0
    violations = 0
    reentry_within_7d = 0
    last_flip_exit_bar = np.full(C, -99999, dtype=np.int32)
    dust_bars = 0
    te_sq = []

    # Stress tracking (E3: +30% / +50% 1h spike + simultaneous -20% collateral haircut drop)
    min_buf_30 = 999.0
    min_buf_50 = 999.0
    liq_30 = 0
    liq_50 = 0

    for t in range(1, T):
        nav_prev = nav
        # 1. Pre-trade MTM from t-1 close to t open, PLUS funding settled at t on pre-existing pos!
        # Wait: exact bar-to-bar continuity:
        # At bar t-1 we traded at open[t-1] (or held through close[t-1]).
        # Clean zero-leakage identity: value position at open[t] vs open[t-1]!
        # Because trades execute at open[t], position `pos` is held from open[t-1] to open[t],
        # earns funding_settle[t] settled at t (before trading at t open or right at open[t])!
        d_spot = float(np.sum(pos * (spot_open[t] - spot_open[t - 1])))
        d_perp = float(np.sum(-pos * (perp_open[t] - perp_open[t - 1])))
        pnl_basis = d_spot + d_perp
        pnl_fund = float(np.sum(pos * perp_open[t] * funding_settle[t]))
        sum_basis += pnl_basis
        sum_fund += pnl_fund
        nav = nav_prev + pnl_basis + pnl_fund

        # Update consecutive negative settlement streak (strictly realized at t)
        for c in pool_idx:
            if funding_settle[t, c] != 0.0:
                if funding_settle[t, c] < 0.0:
                    neg_settle_streak[c] += 1
                else:
                    neg_settle_streak[c] = 0

        # Unified-account stress check (+30% / +50% 1h spike AND -20% collateral haircut drop)
        if np.any(pos > 0.0) and nav > 0.0:
            # Collateral value with 20% haircut shock: h_shock = h_base * 0.80
            # Under +X spike: perp loses X * N, spot gains X * N, but spot collateral counts at h_shock!
            # Net equity after shock = E_cash_and_basis + sum(pos_i * px_i * (1+X) * h_shock_i - pos_i * px_i * (1+X))
            # Simplifying from unified delta-neutral NAV:
            #   Delta_margin_collateral = -sum(N_i * ((1 - h_shock_i) * (1 + X))) + (1 - h_base) already absorbed ->
            #   Exact stressed collateral equity:
            #   Spot MV*(1+X)*h_shock - Perp_loss(X*N) + (NAV - Spot_MV)
            #   = NAV - sum(N_i * (1 - h_shock_i) * (1 + X))  [since unencumbered cash = NAV - sum(N_i)]
            #   Required maintenance margin = sum(0.005 * N_i * (1 + X))
            notional_vec = pos * perp_open[t]
            h_base = np.array([EXCH_FILTERS.get(coins[i], {"haircut": 0.70})["haircut"] for i in range(C)])
            h_shock = h_base * 0.80
            for X, is50 in ((0.30, False), (0.50, True)):
                mm_req = float(np.sum(0.005 * notional_vec * (1.0 + X)))
                # Extra collateral drag from haircut shock & +X spike (spot value * h_shock minus spot cost, minus perp loss X*N)
                # Spot proceeds at haircut = sum(N_i*(1+X)*h_shock_i); total asset value before haircut = NAV;
                # Haircut deduction on spot leg = sum(N_i * (1 + X) * (1 - h_shock_i))
                # Wait: when leveraged 1.5x, perp notional is 1.5x, spot is 1.5x (borrowed 0.5x USDT margin -> debt 0.5x):
                # Stressed effective margin equity = NAV - sum(N_i * (1 + X) * (1 - h_shock_i)) - 0.015 * sum(N_i) (basis blowup)
                eff_eq = nav - float(np.sum(notional_vec * (1.0 + X) * (1.0 - h_shock))) - 0.015 * float(np.sum(notional_vec))
                # Buffer above maintenance margin as % of NAV
                buf_pct = ((eff_eq - mm_req) / max(nav, 1e-9)) * 100.0
                if is50:
                    min_buf_50 = min(min_buf_50, buf_pct)
                    if eff_eq <= mm_req:
                        liq_50 += 1
                else:
                    min_buf_30 = min(min_buf_30, buf_pct)
                    if eff_eq <= mm_req:
                        liq_30 += 1

        if t < start_bar:
            hourly_ret[t] = (nav - nav_prev) / max(nav_prev, 1e-9)
            continue

        # 2. Signal update using strictly causal t-1 EMAs
        # Note: ema*[t] ALREADY uses only <= t-1 settlements!
        for c in pool_idx:
            if ema7[t, c] < -0.03:
                neg_ema7_h[c] += 1
            else:
                neg_ema7_h[c] = 0

        if is_rot:
            # E2: PIT Top-15 -> select Top-4 by EMA30d (with EMA30d > 0.03 & EMA14d > 0.02)
            # Rank hysteresis: held coins stay unless rank drops outside Top-6 or structural exit!
            eligible = [c for c in range(C) if pit_mask[t, c] and ema30[t, c] > 0.03 and ema14[t, c] > 0.02]
            ranked = sorted(eligible, key=lambda c: ema30[t, c], reverse=True)
            top6_set = set(ranked[:6])

            # Check exits first
            for c in range(C):
                if active[c]:
                    held_h = t - enter_bar[c]
                    struct_neg = (neg_ema7_h[c] >= 3 * 24) or (ema30[t, c] < 0.0) or (not pit_mask[t, c])
                    if struct_neg:
                        active[c] = False
                    elif held_h >= 21 * 24 and (c not in top6_set):
                        active[c] = False
            # Fill open slots up to K=4
            cur_act = [c for c in range(C) if active[c]]
            for c in ranked:
                if len(cur_act) >= 4:
                    break
                if not active[c] and t >= cooldown_until[c]:
                    active[c] = True
                    enter_bar[c] = t
                    cur_act.append(c)
        else:
            for c in pool_idx:
                held_h = t - enter_bar[c]
                if not active[c]:
                    if ema30[t, c] > 0.03 and ema14[t, c] > 0.02 and t >= cooldown_until[c]:
                        if is_strict and neg_settle_streak[c] > 0:
                            continue
                        if t - last_flip_exit_bar[c] < 7 * 24:
                            reentry_within_7d += 1
                        active[c] = True
                        enter_bar[c] = t
                else:
                    struct_neg = (neg_ema7_h[c] >= 3 * 24) or (ema30[t, c] < 0.0)
                    flip_break = is_strict and (neg_settle_streak[c] >= 3)
                    if flip_break:
                        cooldown_until[c] = max(cooldown_until[c], t + 7 * 24)
                        last_flip_exit_bar[c] = t
                    if struct_neg or flip_break:
                        active[c] = False
                    elif held_h >= 21 * 24 and ema14[t, c] < 0.005:
                        active[c] = False

        # 3. Compute Target Weights (Notional-Weight Based — ZERO price-move churn!)
        act_coins = [c for c in pool_idx if active[c]]
        w_tgt = np.zeros(C, dtype=np.float64)
        if act_coins and nav > 0.0:
            base_util = 0.90
            n_max = 2 if mode == "E7_STRICT_3K" else 4
            per_cap = min(0.35, base_util / n_max) if n_max >= 3 else base_util / n_max
            base_w = min(per_cap, base_util / len(act_coins))
            for c in act_coins:
                lev_mult = 1.5 if (is_lev15 and c in btc_eth_set) else 1.0
                w_tgt[c] = base_w * lev_mult

        # Tracking error vs target notional weight
        if nav > 1e-6:
            w_cur_all = (pos * perp_open[t]) / nav
            te_sq.append(float(np.sum((w_cur_all - w_tgt) ** 2)))

        # 4. Execute Trades at open[t]
        fee_t = 0.0
        for c in pool_idx:
            px = float(perp_open[t, c])
            w_cur = (pos[c] * px) / max(nav, 1e-9)
            wt = w_tgt[c]
            is_switch = (pos[c] <= 1e-12 and wt > 0.0) or (pos[c] > 1e-12 and wt <= 1e-12)

            if is_strict:
                # Claude E7 Fix (🟠9): NOTIONAL WEIGHT drift threshold 15% (NOT quantity/price!)
                if not is_switch:
                    w_rel_drift = abs(w_cur - wt) / max(wt, 1e-9)
                    if w_rel_drift < 0.15:
                        continue
                flt = EXCH_FILTERS[coins[c]]
                min_q_eff = max(flt["min_qty"], flt["min_notional"] / max(px, 1e-12))
                step = flt["step_qty"]
                raw_q = (wt * nav) / max(px, 1e-12)

                if wt <= 1e-12:
                    # Claude E7 Fix (🟠10): reduceOnly full exit eliminates permanent dust!
                    exec_delta = -pos[c]
                else:
                    if raw_q < 0.5 * min_q_eff:
                        exec_delta = -pos[c] if pos[c] > 0.0 else 0.0
                    elif raw_q < 1.0 * min_q_eff:
                        exec_delta = 0.0
                    else:
                        d_raw = raw_q - pos[c]
                        if abs(d_raw) >= 1.2 * min_q_eff:
                            sgn = 1.0 if d_raw > 0 else -1.0
                            mag = floor_step(abs(d_raw), step)
                            if sgn < 0 and mag > pos[c]:
                                mag = floor_step(pos[c], step)
                            if mag >= flt["min_qty"] - 1e-12 and mag * px >= flt["min_notional"] - 1e-9:
                                exec_delta = sgn * mag
                            else:
                                exec_delta = 0.0
                        else:
                            exec_delta = 0.0

                if abs(exec_delta) <= 1e-12:
                    if wt <= 1e-12 and pos[c] > 1e-12:
                        dust_bars += 1
                    continue
                # Hard assert for opening/rebalancing orders (reduceOnly close always valid on OKX!)
                if wt > 1e-12:
                    q_abs = abs(exec_delta)
                    if not (q_abs >= flt["min_qty"] - 1e-12 and q_abs * px >= flt["min_notional"] - 1e-9):
                        violations += 1
                        continue
            else:
                # Non-strict baseline (E1 / E2 / E3): also uses notional-weight 15% drift so E7 compares apples-to-apples!
                if not is_switch:
                    w_rel_drift = abs(w_cur - wt) / max(wt, 1e-9)
                    if w_rel_drift < 0.15:
                        continue
                raw_q = (wt * nav) / max(px, 1e-12)
                exec_delta = raw_q - pos[c]
                if abs(exec_delta) <= 1e-12:
                    continue

            notional_d = abs(exec_delta) * px
            tot_turnover_notional += notional_d
            if use_impact_slip:
                sl_s = impact_slippage_rate(notional_d, spot_vol_q[t, c])
                sl_p = impact_slippage_rate(notional_d, perp_vol_q[t, c])
            else:
                sl_s, sl_p = 0.0002, 0.0002
            fee_t += notional_d * (fee_spot + fee_swap + sl_s + sl_p)
            pos[c] = max(0.0, pos[c] + exec_delta)
            executed_trades += 1

        sum_fee += fee_t
        nav -= fee_t
        hourly_ret[t] = (nav - nav_prev) / max(nav_prev, 1e-9)

    id_err = abs((nav - nav_init) - (sum_fund + sum_basis - sum_fee)) / max(nav_init, 1.0)
    years = (T - start_bar) / ANN_HOURS
    ann_turn = (tot_turnover_notional / max(nav_init, 1.0)) / max(years, 0.1)
    te_rms_pct = math.sqrt(float(np.mean(te_sq))) * 100.0 if te_sq else 0.0
    return {
        "hourly_ret": hourly_ret,
        "id_err": float(id_err),
        "sum_funding_usdt": round(sum_fund, 2),
        "sum_basis_usdt": round(sum_basis, 2),
        "sum_fee_usdt": round(sum_fee, 2),
        "executed_trades": int(executed_trades),
        "annual_turnover_x": round(ann_turn, 2),
        "violations": int(violations),
        "reentry_within_7d": int(reentry_within_7d),
        "permanent_dust_bars": int(dust_bars),
        "te_rms_pct": round(te_rms_pct, 3),
        "stress_30_min_buf_pct": round(min_buf_30, 2),
        "stress_50_min_buf_pct": round(min_buf_50, 2),
        "liq_30_events": int(liq_30),
        "liq_50_events": int(liq_50),
    }


# ---------------------------------------------------------------------------
# E4 & E5: Weekly Beta-Neutral Cross-Sectional Momentum & Carry-Momentum + 10k CUDA Placebo
# ---------------------------------------------------------------------------
def simulate_weekly_beta_neutral_xs(
    ts: np.ndarray,
    perp_open: np.ndarray,
    perp_vol_q: np.ndarray,
    funding_settle: np.ndarray,
    ema30: np.ndarray,
    pit_mask: np.ndarray,
    signal_type: str,  # "B1_XSMOM" or "B2_CARRY_MOM"
    device: torch.device,
    n_placebo: int = 10_000,
) -> Dict[str, Any]:
    T, C = perp_open.shape
    # Hourly perp return from open[t-1] to open[t]
    r_p = np.zeros((T, C), dtype=np.float64)
    r_p[1:] = perp_open[1:] / np.maximum(perp_open[:-1], 1e-12) - 1.0

    # Weekly rebalance timestamps: every 168h starting at bar 1440 (60d warmup for BTC beta!)
    w_mat = np.zeros((T, C), dtype=np.float64)
    cur_w = np.zeros(C, dtype=np.float64)
    rebal_bars = []

    for t in range(1440, T):
        # Weekly rebalance every 168h (Monday-aligned or strict 168h cadence)
        if (t - 1440) % 168 == 0:
            rebal_bars.append(t)
            univ = [c for c in range(C) if pit_mask[t, c]]
            # Strictly causal 28-day (672h) return ending at open[t-1] (prior to trade at open[t])
            mom28 = perp_open[t - 1, univ] / np.maximum(perp_open[t - 1 - 672, univ], 1e-12) - 1.0
            # Strictly causal 28-day hourly vol
            vol28 = np.std(r_p[t - 672 : t, univ], axis=0, ddof=1) * math.sqrt(ANN_HOURS)
            vol28 = np.maximum(vol28, 0.10)

            if signal_type == "B1_XSMOM":
                score = mom28
            else:
                # B2: Long low-funding high-momentum, Short high-funding low-momentum
                f30 = ema30[t, univ]
                zm = (mom28 - np.mean(mom28)) / max(float(np.std(mom28)), 1e-9)
                zf = (f30 - np.mean(f30)) / max(float(np.std(f30)), 1e-9)
                score = zm - zf

            k_side = max(2, int(round(0.30 * len(univ))))
            order = np.argsort(score)
            shorts = [univ[i] for i in order[:k_side]]
            longs = [univ[i] for i in order[-k_side:]]

            # 1/sigma weighting within each leg
            w_new = np.zeros(C, dtype=np.float64)
            inv_l = np.array([1.0 / max(float(np.std(r_p[t - 672 : t, c], ddof=1) * math.sqrt(ANN_HOURS)), 0.10) for c in longs])
            inv_l /= np.sum(inv_l)
            inv_s = np.array([1.0 / max(float(np.std(r_p[t - 672 : t, c], ddof=1) * math.sqrt(ANN_HOURS)), 0.10) for c in shorts])
            inv_s /= np.sum(inv_s)
            for c, wi in zip(longs, inv_l):
                w_new[c] = 0.50 * wi
            for c, wi in zip(shorts, inv_s):
                w_new[c] = -0.50 * wi

            # Rolling 60-day (1440h) BTC beta neutralization (strictly causal <= t-1!)
            r_btc_win = r_p[t - 1440 : t, 0]
            var_btc = max(float(np.var(r_btc_win)), 1e-12)
            betas = np.array([float(np.cov(r_p[t - 1440 : t, c], r_btc_win)[0, 1]) / var_btc for c in range(C)])
            port_beta = float(np.sum(w_new * betas))
            w_new[0] -= port_beta  # neutralize net BTC beta with BTC perp leg
            # Normalize gross to <= 1.0x
            g = float(np.sum(np.abs(w_new)))
            if g > 1.0:
                w_new /= g
            cur_w = w_new
        w_mat[t] = cur_w

    # Exact hourly net return including funding (long pays / short receives) + perp taker 5bp + impact slip
    r_h = np.zeros(T, dtype=np.float64)
    tot_turn = 0.0
    for t in range(1, T):
        # Position w_mat[t-1] held from open[t-1] to open[t]
        pnl_px = float(np.sum(w_mat[t - 1] * r_p[t]))
        pnl_f = float(np.sum(-w_mat[t - 1] * funding_settle[t]))  # long pays positive funding, short receives
        dw = np.abs(w_mat[t] - w_mat[t - 1])
        cost = 0.0
        for c in np.where(dw > 1e-9)[0]:
            notional_d = float(dw[c]) * 4150.0  # 30k tier benchmark notional for impact slip
            tot_turn += float(dw[c])
            cost += float(dw[c]) * (0.0005 + impact_slippage_rate(notional_d, perp_vol_q[t, c]))
        r_h[t] = pnl_px + pnl_f - cost

    # 10,000-trial CUDA Sign/Cross-Sectional Random Permutation Placebo on OOS window!
    oos_mask = ts >= OOS_SPLIT_MS
    oos_idx = np.where(oos_mask)[0]
    t0_o, t1_o = int(oos_idx[0]), int(oos_idx[-1]) + 1
    r_oos_h = r_h[t0_o:t1_o]
    real_oos_d = to_daily_returns(r_oos_h)
    real_oos_sr = daily_metrics(real_oos_d)["sr"]

    # Build weekly return blocks for placebo: randomly permute cross-sectional asset assignments each week
    n_days_o = len(real_oos_d)
    T_o_use = n_days_o * 24
    # Precompute hourly perp returns (price - funding) on GPU: (T_o_use, C)
    net_asset_r = (r_p[t0_o : t0_o + T_o_use] - funding_settle[t0_o : t0_o + T_o_use]).astype(np.float32)
    w_o = w_mat[t0_o : t0_o + T_o_use].astype(np.float32)
    # Approximate weekly cost per bar from real turnover so placebo pays identical fee drag
    real_cost_vec = np.zeros(T_o_use, dtype=np.float32)
    dw_o = np.abs(np.diff(w_mat[t0_o : t0_o + T_o_use], axis=0, prepend=w_mat[t0_o : t0_o + 1]))
    real_cost_vec = (np.sum(dw_o, axis=1) * 0.00075).astype(np.float32)

    r_gpu = torch.tensor(net_asset_r, device=device)  # (T_o_use, C)
    c_gpu = torch.tensor(real_cost_vec, device=device)
    n_wks = (T_o_use + 167) // 168

    rng = np.random.default_rng(20261010)
    plac_srs = np.zeros(n_placebo, dtype=np.float64)
    chunk = 500
    for st in range(0, n_placebo, chunk):
        ed = min(n_placebo, st + chunk)
        B = ed - st
        # For each trial & week, randomly permute the C coin columns of w_o!
        w_perm = np.zeros((B, T_o_use, C), dtype=np.float32)
        for wk in range(n_wks):
            a = wk * 168
            b = min(T_o_use, a + 168)
            w_slice = w_o[a:b]  # (L, C)
            for bi in range(B):
                p = rng.permutation(C)
                w_perm[bi, a:b] = w_slice[:, p]
        wp_g = torch.tensor(w_perm, device=device)
        rh_g = (wp_g * r_gpu.unsqueeze(0)).sum(dim=2) - c_gpu.unsqueeze(0)
        rd_g = torch.prod(1.0 + rh_g.view(B, n_days_o, 24).clamp(-0.5, 0.5), dim=2) - 1.0
        sr_g = (rd_g.mean(dim=1) / rd_g.std(dim=1, unbiased=True).clamp(min=1e-9)) * math.sqrt(365.0)
        plac_srs[st:ed] = sr_g.cpu().numpy()

    p_val = float(np.mean(plac_srs >= real_oos_sr))
    return {
        "hourly_ret": r_h,
        "annual_turnover_x": round(tot_turn / max((T - 1440) / ANN_HOURS, 0.1), 2),
        "placebo_10k_oos": {
            "real_oos_sr": round(real_oos_sr, 4),
            "p50": round(float(np.percentile(plac_srs, 50)), 4),
            "p95": round(float(np.percentile(plac_srs, 95)), 4),
            "p_value": round(p_val, 4),
            "pass_p_lt_001": bool(p_val < 0.01),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-path", default="/mnt/workspace/dq_gpu/v15_ml/panel_42m_18c_derivs.npz")
    ap.add_argument("--out-dir", default="/mnt/workspace/deepquant_gpu_out/exp10")
    ap.add_argument("--placebo-trials", type=int, default=10_000)
    args = ap.parse_args()

    t_all = time.time()
    device, hw = detect_gpu()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_path = Path(args.panel_path)
    panel_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    d = np.load(panel_path)
    ts = d["ts"]
    coins = [str(x) for x in d["coins"]]
    spot_open = d["spot_open"].astype(np.float64)
    spot_close = d["spot_close"].astype(np.float64)
    perp_open = d["perp_open"].astype(np.float64)
    perp_close = d["perp_close"].astype(np.float64)
    spot_vol_q = d["spot_vol_q"].astype(np.float64)
    perp_vol_q = d["perp_vol_q"].astype(np.float64)
    taker_ratio = d["taker_ratio"].astype(np.float64)
    funding_settle = d["funding_settle"].astype(np.float64)
    T, C = spot_close.shape

    bull_mask = (ts >= ts[720]) & (ts < OOS_SPLIT_MS)
    oos_mask = ts >= OOS_SPLIT_MS
    full_mask = ts >= ts[720]
    print(f"=== EXP10 42-Month Full-Cycle Pre-Registered Audit | {hw['gpu_name']} ({hw['vram_gb']}GB) | T={T}h ({T/24:.0f}d) x {C}c | SHA={panel_sha[:12]} ===", flush=True)

    ema7, ema14, ema30 = compute_causal_funding_emas(funding_settle)
    pit_mask = build_monthly_pit_top15(ts, perp_vol_q, top_n=15)

    def summarize_splits(r_h: np.ndarray, ref_e1_d: np.ndarray | None = None) -> Dict[str, Any]:
        df = to_daily_returns(r_h[full_mask])
        db = to_daily_returns(r_h[bull_mask])
        do = to_daily_returns(r_h[oos_mask])
        mf, mb, mo = daily_metrics(df), daily_metrics(db), daily_metrics(do)
        mf["cons_dsr_N1807"] = conservative_dsr(mf["sr_non_ann"], mf["n_days"], mf["kurt"], N_CUMULATIVE_DSR)
        mo["cons_dsr_N1807"] = conservative_dsr(mo["sr_non_ann"], mo["n_days"], mo["kurt"], N_CUMULATIVE_DSR)
        res = {"full_42m": mf, "bull_is_23_24": mb, "bear_oos_25_26": mo}
        if ref_e1_d is not None:
            n = min(len(df), len(ref_e1_d))
            res["corr_with_E1_full"] = round(float(np.corrcoef(df[:n], ref_e1_d[:n])[0, 1]), 4)
        return res

    # ==================== E1: B4 Slow-Carry v2 (42m Full + Bull/Bear) ====================
    print("\n[E1] B4 Slow-Carry v2 (42m Full + Bull 2023-24 + Bear 2025-26) ...", flush=True)
    e1_raw = simulate_carry_engine(
        coins, spot_open, spot_close, perp_open, perp_close, spot_vol_q, perp_vol_q, funding_settle,
        ema7, ema14, ema30, pit_mask, mode="E1_FIXED4", capital_usdt=4150.0,
    )
    e1_sp = summarize_splits(e1_raw["hourly_ret"])
    e1_d_full = to_daily_returns(e1_raw["hourly_ret"][full_mask])
    e1_pass = bool(
        e1_sp["full_42m"]["cagr_pct"] >= 4.0
        and e1_sp["bull_is_23_24"]["cagr_pct"] >= 7.0
        and e1_sp["bear_oos_25_26"]["cagr_pct"] >= 2.5
        and e1_sp["full_42m"]["top10_share_pct"] < 25.0
        and e1_sp["full_42m"]["mdd_pct"] > -6.0
        and e1_sp["full_42m"]["cons_dsr_N1807"] >= 0.95
    )
    print(f"  E1 Full: SR={e1_sp['full_42m']['sr']:+.2f} CAGR={e1_sp['full_42m']['cagr_pct']:+.2f}% MDD={e1_sp['full_42m']['mdd_pct']:+.2f}% Top10={e1_sp['full_42m']['top10_share_pct']}% DSR={e1_sp['full_42m']['cons_dsr_N1807']}", flush=True)
    print(f"  E1 Bull(23-24): CAGR={e1_sp['bull_is_23_24']['cagr_pct']:+.2f}% SR={e1_sp['bull_is_23_24']['sr']:+.2f} | Bear(25-26): CAGR={e1_sp['bear_oos_25_26']['cagr_pct']:+.2f}% SR={e1_sp['bear_oos_25_26']['sr']:+.2f} | PASS={e1_pass}", flush=True)

    # ==================== E2: PIT Top-15 -> Top-4 Cross-Sectional Carry Rotation ====================
    print("\n[E2] PIT Top-15 -> Top-4 Carry Rotation (rank hysteresis Top-6) ...", flush=True)
    e2_raw = simulate_carry_engine(
        coins, spot_open, spot_close, perp_open, perp_close, spot_vol_q, perp_vol_q, funding_settle,
        ema7, ema14, ema30, pit_mask, mode="E2_ROT4", capital_usdt=4150.0,
    )
    e2_sp = summarize_splits(e2_raw["hourly_ret"], e1_d_full)
    sr_lift_full = e2_sp["full_42m"]["sr"] - e1_sp["full_42m"]["sr"]
    sr_lift_oos = e2_sp["bear_oos_25_26"]["sr"] - e1_sp["bear_oos_25_26"]["sr"]
    e2_pass = bool(
        sr_lift_full >= 0.30
        and sr_lift_oos >= 0.30
        and e2_raw["annual_turnover_x"] <= 12.0
        and e2_sp["full_42m"]["top10_share_pct"] < 25.0
        and e2_sp["full_42m"]["cons_dsr_N1807"] >= 0.95
    )
    print(f"  E2 Full: SR={e2_sp['full_42m']['sr']:+.2f} (lift={sr_lift_full:+.2f}) CAGR={e2_sp['full_42m']['cagr_pct']:+.2f}% Bull={e2_sp['bull_is_23_24']['cagr_pct']:+.2f}% Bear={e2_sp['bear_oos_25_26']['cagr_pct']:+.2f}% (OOS_lift={sr_lift_oos:+.2f}) Turn={e2_raw['annual_turnover_x']}x | PASS={e2_pass}", flush=True)

    # ==================== E3: 1.5x BTC/ETH Carry + +30%/+50% & -20% Haircut Stress ====================
    print("\n[E3] 1.5x BTC/ETH Carry (Alts 1.0x) + +50%/1h & -20% Haircut Shock ...", flush=True)
    e3_raw = simulate_carry_engine(
        coins, spot_open, spot_close, perp_open, perp_close, spot_vol_q, perp_vol_q, funding_settle,
        ema7, ema14, ema30, pit_mask, mode="E3_LEV15", capital_usdt=4150.0,
    )
    e3_sp = summarize_splits(e3_raw["hourly_ret"], e1_d_full)
    cagr_mult = e3_sp["full_42m"]["cagr_pct"] / max(e1_sp["full_42m"]["cagr_pct"], 0.01)
    e3_pass = bool(
        e3_raw["liq_50_events"] == 0
        and e3_raw["stress_50_min_buf_pct"] > 25.0
        and cagr_mult >= 1.30
    )
    print(f"  E3 Full: CAGR={e3_sp['full_42m']['cagr_pct']:+.2f}% (mult={cagr_mult:.2f}x) Bull={e3_sp['bull_is_23_24']['cagr_pct']:+.2f}% Bear={e3_sp['bear_oos_25_26']['cagr_pct']:+.2f}% | +30% buf={e3_raw['stress_30_min_buf_pct']}% +50% buf={e3_raw['stress_50_min_buf_pct']}% liq50={e3_raw['liq_50_events']} | PASS={e3_pass}", flush=True)

    # ==================== E4: B1 Weekly Beta-Neutral Cross-Sectional Momentum ====================
    print(f"\n[E4] B1 Weekly Beta-Neutral XS-Momentum ({args.placebo_trials:,} CUDA placebos) ...", flush=True)
    e4_raw = simulate_weekly_beta_neutral_xs(ts, perp_open, perp_vol_q, funding_settle, ema30, pit_mask, "B1_XSMOM", device, args.placebo_trials)
    e4_sp = summarize_splits(e4_raw["hourly_ret"], e1_d_full)
    e4_pass = bool(
        e4_sp["bear_oos_25_26"]["sr"] >= 0.80
        and e4_sp["bear_oos_25_26"]["top10_share_pct"] < 35.0
        and e4_sp["bear_oos_25_26"]["trim10_cagr_pct"] > 0.0
        and abs(e4_sp["corr_with_E1_full"]) < 0.30
        and e4_raw["placebo_10k_oos"]["pass_p_lt_001"]
        and e4_sp["bear_oos_25_26"]["cons_dsr_N1807"] >= 0.95
    )
    print(f"  E4 OOS: SR={e4_sp['bear_oos_25_26']['sr']:+.2f} CAGR={e4_sp['bear_oos_25_26']['cagr_pct']:+.2f}% Top10={e4_sp['bear_oos_25_26']['top10_share_pct']}% corrE1={e4_sp['corr_with_E1_full']} plac_p={e4_raw['placebo_10k_oos']['p_value']} DSR={e4_sp['bear_oos_25_26']['cons_dsr_N1807']} | Full SR={e4_sp['full_42m']['sr']:+.2f} | PASS={e4_pass}", flush=True)

    # ==================== E5: B2 Weekly Beta-Neutral Carry-Momentum ====================
    print(f"\n[E5] B2 Weekly Beta-Neutral Carry-Momentum ({args.placebo_trials:,} CUDA placebos) ...", flush=True)
    e5_raw = simulate_weekly_beta_neutral_xs(ts, perp_open, perp_vol_q, funding_settle, ema30, pit_mask, "B2_CARRY_MOM", device, args.placebo_trials)
    e5_sp = summarize_splits(e5_raw["hourly_ret"], e1_d_full)
    e5_pass = bool(
        e5_sp["bear_oos_25_26"]["sr"] >= 0.80
        and e5_sp["bear_oos_25_26"]["top10_share_pct"] < 35.0
        and e5_sp["bear_oos_25_26"]["trim10_cagr_pct"] > 0.0
        and abs(e5_sp["corr_with_E1_full"]) < 0.30
        and e5_raw["placebo_10k_oos"]["pass_p_lt_001"]
        and e5_sp["bear_oos_25_26"]["cons_dsr_N1807"] >= 0.95
    )
    print(f"  E5 OOS: SR={e5_sp['bear_oos_25_26']['sr']:+.2f} CAGR={e5_sp['bear_oos_25_26']['cagr_pct']:+.2f}% Top10={e5_sp['bear_oos_25_26']['top10_share_pct']}% corrE1={e5_sp['corr_with_E1_full']} plac_p={e5_raw['placebo_10k_oos']['p_value']} DSR={e5_sp['bear_oos_25_26']['cons_dsr_N1807']} | Full SR={e5_sp['full_42m']['sr']:+.2f} | PASS={e5_pass}", flush=True)

    # ==================== E6: Frozen Taker Ortho One-Shot OOS Test (|t| >= 3.0) ====================
    print("\n[E6] Frozen Taker Orderflow One-Shot OOS Test (threshold |t| >= 3.0) ...", flush=True)
    tr_clip = np.clip(taker_ratio, 0.05, 0.95)
    log_tt = np.log(tr_clip / (1.0 - tr_clip))
    cs = np.vstack([np.zeros((1, C)), np.cumsum(log_tt, axis=0)])
    tf24 = np.zeros((T, C), dtype=np.float64)
    tf24[24:] = (cs[24:-1] - cs[:-25]) / 24.0
    tf_mkt = np.mean(tf24, axis=1)
    z_tk = np.zeros(T, dtype=np.float64)
    for t in range(192, T):
        w = tf_mkt[t - 168 : t]
        sd = float(np.std(w, ddof=1))
        if sd > 1e-8:
            z_tk[t] = (tf_mkt[t - 1] - float(np.mean(w))) / sd
    # Daily OOS correlation of frozen G_taker = (z_tk >= -0.5) vs next-day BTC/XS return
    r_btc_o_d = to_daily_returns((perp_open[1:, 0] / np.maximum(perp_open[:-1, 0], 1e-12) - 1.0)[oos_mask[1:]])
    g_tk_o = (z_tk[oos_mask] >= -0.5).astype(np.float64)
    n_d_e6 = min(len(r_btc_o_d), len(g_tk_o) // 24)
    g_tk_d = g_tk_o[: n_d_e6 * 24].reshape(n_d_e6, 24).mean(axis=1)
    # Orthogonalize vs E1 daily OOS funding regime
    e1_o_d = to_daily_returns(e1_raw["hourly_ret"][oos_mask])[:n_d_e6]
    beta_o = float(np.cov(g_tk_d, e1_o_d)[0, 1] / max(float(np.var(e1_o_d)), 1e-12))
    resid_tk = g_tk_d - beta_o * e1_o_d
    ic_e6 = float(np.corrcoef(resid_tk, r_btc_o_d[:n_d_e6])[0, 1]) if np.std(resid_tk) > 1e-8 else 0.0
    t_e6 = ic_e6 * math.sqrt((n_d_e6 - 2) / max(1.0 - ic_e6 * ic_e6, 1e-9))
    e6_pass = bool(abs(t_e6) >= 3.0)
    print(f"  E6 Frozen Taker OOS ortho IC={ic_e6:+.4f}, t={t_e6:+.3f} (need |t|>=3.0) | PASS={e6_pass} -> {'KEEP' if e6_pass else 'PERMANENTLY_DELETE'}", flush=True)

    # ==================== E7: StrictMinSz v2 (Notional-Weight 15% + 7d Cooldown + reduceOnly) ====================
    print("\n[E7] StrictMinSz v2 (Notional-Weight 15% Drift + 7d Flip Cooldown + reduceOnly Dust Exit) ...", flush=True)
    # Compare Ideal (maker 2bp/2bp, no minSz) vs Strict v2 (maker 2bp/2bp, strict minSz + 7d cooldown + 15% weight)
    e7_30k_ideal = simulate_carry_engine(
        coins, spot_open, spot_close, perp_open, perp_close, spot_vol_q, perp_vol_q, funding_settle,
        ema7, ema14, ema30, pit_mask, mode="E1_FIXED4", capital_usdt=4150.0,
        fee_spot=0.0002, fee_swap=0.0002, use_impact_slip=False,
    )
    e7_30k_strict = simulate_carry_engine(
        coins, spot_open, spot_close, perp_open, perp_close, spot_vol_q, perp_vol_q, funding_settle,
        ema7, ema14, ema30, pit_mask, mode="E7_STRICT_30K", capital_usdt=4150.0,
        fee_spot=0.0002, fee_swap=0.0002, use_impact_slip=False,
    )
    e7_3k_strict = simulate_carry_engine(
        coins, spot_open, spot_close, perp_open, perp_close, spot_vol_q, perp_vol_q, funding_settle,
        ema7, ema14, ema30, pit_mask, mode="E7_STRICT_3K", capital_usdt=415.0,
        fee_spot=0.0008, fee_swap=0.0004, use_impact_slip=False,
    )
    # Also compute annualized return tracking error between 30k Strict and 30k Ideal
    d_30_id = to_daily_returns(e7_30k_ideal["hourly_ret"][full_mask])
    d_30_st = to_daily_returns(e7_30k_strict["hourly_ret"][full_mask])
    d_3k_st = to_daily_returns(e7_3k_strict["hourly_ret"][full_mask])
    te_ann_pct = float(np.std(d_30_st - d_30_id, ddof=1) * math.sqrt(365.0) * 100.0)
    fee_ratio_30k = e7_30k_strict["sum_fee_usdt"] / max(e7_30k_ideal["sum_fee_usdt"], 1.0)
    st_30k_id = daily_metrics(d_30_id)
    st_30k_st = daily_metrics(d_30_st)
    st_3k_st = daily_metrics(d_3k_st)
    e7_pass = bool(
        e7_30k_strict["violations"] == 0
        and e7_3k_strict["violations"] == 0
        and e7_30k_strict["reentry_within_7d"] == 0
        and e7_3k_strict["reentry_within_7d"] == 0
        and e7_30k_strict["executed_trades"] <= 300
        and fee_ratio_30k <= 1.5
        and te_ann_pct < 0.5
        and e7_3k_strict["permanent_dust_bars"] == 0
    )
    print(
        f"  E7 30k Strict: SR={st_30k_st['sr']:+.2f} CAGR={st_30k_st['cagr_pct']:+.2f}% (Ideal={st_30k_id['cagr_pct']:+.2f}%) "
        f"trades={e7_30k_strict['executed_trades']} fee=${e7_30k_strict['sum_fee_usdt']} (vs Ideal ${e7_30k_ideal['sum_fee_usdt']}, ratio={fee_ratio_30k:.2f}x) "
        f"TE={te_ann_pct:.3f}%/yr viol={e7_30k_strict['violations']}",
        flush=True,
    )
    print(
        f"  E7 3k Strict (stress fees): SR={st_3k_st['sr']:+.2f} CAGR={st_3k_st['cagr_pct']:+.2f}% MDD={st_3k_st['mdd_pct']:+.2f}% "
        f"trades={e7_3k_strict['executed_trades']} fee=${e7_3k_strict['sum_fee_usdt']} fund=${e7_3k_strict['sum_funding_usdt']} "
        f"dust={e7_3k_strict['permanent_dust_bars']} viol={e7_3k_strict['violations']} | E7_PASS={e7_pass}",
        flush=True,
    )

    verdict_map = {
        "E1_B4_42m": e1_pass,
        "E2_Top4_PIT_rotation": e2_pass,
        "E3_1_5x_btc_eth_stress": e3_pass,
        "E4_B1_weekly_xsmom": e4_pass,
        "E5_B2_carry_mom": e5_pass,
        "E6_taker_ortho_oneshot": e6_pass,
        "E7_strict_minsz_v2": e7_pass,
    }
    passed_cnt = sum(1 for v in verdict_map.values() if v)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "hardware": hw,
        "panel_sha256": panel_sha,
        "panel_shape": {"T_hours": T, "coins": coins},
        "N_cumulative_dsr": N_CUMULATIVE_DSR,
        "verdict_map": verdict_map,
        "passed_count": f"{passed_cnt}/7",
        "E1_B4_42m": {**e1_sp, "accounting": {k: e1_raw[k] for k in ("sum_funding_usdt", "sum_basis_usdt", "sum_fee_usdt", "id_err", "executed_trades", "annual_turnover_x")}, "pass": e1_pass},
        "E2_Top4_PIT_rotation": {**e2_sp, "sr_lift_full": round(sr_lift_full, 4), "sr_lift_oos": round(sr_lift_oos, 4), "accounting": {k: e2_raw[k] for k in ("sum_funding_usdt", "sum_basis_usdt", "sum_fee_usdt", "id_err", "executed_trades", "annual_turnover_x")}, "pass": e2_pass},
        "E3_1_5x_btc_eth_stress": {**e3_sp, "cagr_mult_vs_E1": round(cagr_mult, 3), "stress": {k: e3_raw[k] for k in ("stress_30_min_buf_pct", "stress_50_min_buf_pct", "liq_30_events", "liq_50_events")}, "pass": e3_pass},
        "E4_B1_weekly_xsmom": {**e4_sp, "annual_turnover_x": e4_raw["annual_turnover_x"], "placebo_10k_oos": e4_raw["placebo_10k_oos"], "pass": e4_pass},
        "E5_B2_carry_mom": {**e5_sp, "annual_turnover_x": e5_raw["annual_turnover_x"], "placebo_10k_oos": e5_raw["placebo_10k_oos"], "pass": e5_pass},
        "E6_taker_ortho_oneshot": {"oos_ortho_ic": round(ic_e6, 4), "oos_ortho_t": round(t_e6, 3), "n_days": n_d_e6, "pass": e6_pass, "decision": "KEEP" if e6_pass else "PERMANENTLY_DELETE"},
        "E7_strict_minsz_v2": {
            "tier_30k_ideal": {**st_30k_id, "trades": e7_30k_ideal["executed_trades"], "fee_usdt": e7_30k_ideal["sum_fee_usdt"], "funding_usdt": e7_30k_ideal["sum_funding_usdt"]},
            "tier_30k_strict": {**st_30k_st, "trades": e7_30k_strict["executed_trades"], "fee_usdt": e7_30k_strict["sum_fee_usdt"], "funding_usdt": e7_30k_strict["sum_funding_usdt"], "violations": e7_30k_strict["violations"], "reentry_within_7d": e7_30k_strict["reentry_within_7d"], "id_err": e7_30k_strict["id_err"]},
            "tier_3k_strict": {**st_3k_st, "trades": e7_3k_strict["executed_trades"], "fee_usdt": e7_3k_strict["sum_fee_usdt"], "funding_usdt": e7_3k_strict["sum_funding_usdt"], "violations": e7_3k_strict["violations"], "reentry_within_7d": e7_3k_strict["reentry_within_7d"], "permanent_dust_bars": e7_3k_strict["permanent_dust_bars"], "id_err": e7_3k_strict["id_err"]},
            "fee_ratio_30k_vs_ideal": round(fee_ratio_30k, 3),
            "return_te_ann_pct": round(te_ann_pct, 4),
            "pass": e7_pass,
        },
    }
    rep_path = out_dir / "EXP10_V16_2_FULLCYCLE_42M_REPORT.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EXP10 COMPLETE ({time.time()-t_all:.1f}s) | PASSED: {passed_cnt}/7 | {verdict_map} ===", flush=True)
    print(f"SAVED -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
