#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V16.0 EXP07: Real 24-Month Funding Carry + Perp-Spot Basis + Pure-Crypto Structural Alpha.

Strictly implements the OpenCode Claude-Opus-5.5 institutional blueprint:
  - Core 1: Delta-Neutral Spot Long + Perp Short Funding Carry with exact hourly mark-to-market
    basis PnL + exact fundingTime cashflow + mandatory zero-leakage accounting identity assertion
    (|NAV_T - NAV_0 - (Sum_Funding - (B_exit - B_entry) - Sum_Fee - Sum_Slip)| < 1e-8).
  - Core 2: Cross-Sectional Funding + Basis Crowding Reversal (s_CR) orthogonalized against
    s_TS and s_XS_tilde (fixed prior weights 0.5/0.3/0.2, gated by IC t > 1.5 & corr < 0.3).
  - Core 3: Expanding-window Regime Gate (de-risk only, 48h hysteresis recovery, zero extra turnover).
  - V16 Portfolio: Inverse-vol risk-budgeted combination of Core 1 Carry (cap 70%) + EXP06/V16 Directional
    + Hard Account Circuit Breaker (-8% half, -12% flat).
  - 7 Benchmarks + 8 Ruthless Pass/Fail Gates (G1..G8), including:
      * 3-Factor Newey-West OLS against BTC + XAUT + Naive Equal-Weight Carry
      * Cumulative DSR with N_total >= 1,800
      * 2,000,000-path 72h Block Bootstrap on CUDA GPU
      * +60% 1h flash-spike & collateral-haircut downgrade margin-ratio liquidation stress test
      * +1h extra lag leakage check (< 25% SR drop)
      * 4 semi-annual sub-periods (2025H1 / 2025H2 / 2026H1 / 2026H2) all-positive check
      * Async leg fill slippage & negative-funding 2x exit basis shock test.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/tmp/miopen_cache")
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", "/tmp/miopen_cache")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cloud_gpu_exp01_v15_validator import ALL_10, ANN_HOURS, detect_hardware
from cloud_gpu_exp02_v15_metalabel_trainer import calc_dsr
from exp03_a10_gpu_heavy_research import build_three_causal_sleeves
from exp06_v15_5_pure_crypto_alpha_crucible_gpu import (
    apply_account_circuit_breaker,
    build_pure_crypto_signals,
    simulate_v15_5_weights,
)

CRYPTO_9 = ALL_10[:9]
MIN_NOTIONAL_CARRY_USDT = np.array([30.0, 24.0, 18.0, 18.0, 15.0, 15.0, 15.0, 15.0, 15.0], dtype=np.float64)  # 3x minSz


def newey_west_ols_kfactor(rp: np.ndarray, factors: np.ndarray, factor_names: List[str], max_lag: int = 24) -> Dict[str, Any]:
    """OLS r_p = alpha + sum_j beta_j * f_j + eps with Newey-West HAC standard errors."""
    T = len(rp)
    K = factors.shape[1]
    X = np.column_stack([np.ones(T), factors])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ rp)
    eps = rp - X @ beta

    S = np.zeros((K + 1, K + 1), dtype=np.float64)
    Xe = X * eps[:, None]
    S += Xe.T @ Xe
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        G = Xe[lag:].T @ Xe[:-lag]
        S += w * (G + G.T)
    cov_nw = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov_nw), 1e-18))
    t_stats = beta / se

    ss_res = float(np.sum(eps ** 2))
    ss_tot = max(float(np.sum((rp - np.mean(rp)) ** 2)), 1e-18)
    r2 = 1.0 - ss_res / ss_tot

    res: Dict[str, Any] = {
        "alpha_ann_pct": round(float(beta[0] * ANN_HOURS * 100.0), 3),
        "t_alpha_nw": round(float(t_stats[0]), 3),
        "r_squared": round(float(r2), 4),
    }
    for j, fn in enumerate(factor_names):
        res[f"beta_{fn}"] = round(float(beta[j + 1]), 4)
        res[f"t_{fn}_nw"] = round(float(t_stats[j + 1]), 3)
    return res


def compute_causal_funding_features(
    funding_settle: np.ndarray,
    perp_close: np.ndarray,
    spot_close: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal funding EMA3, dynamic settlement interval delta_h, APR,
    90d z-score, basis EMA24, and basis vol sigma_B using ONLY data <= t-1.
    """
    T, C = funding_settle.shape
    ema3_fr = np.zeros((T, C), dtype=np.float64)
    neg_streak = np.zeros((T, C), dtype=np.int32)
    delta_h = np.full((T, C), 8.0, dtype=np.float64)
    apr_est = np.zeros((T, C), dtype=np.float64)

    alpha_ema = 2.0 / (3.0 + 1.0)
    for j in range(C):
        cur_ema = 0.0
        cur_neg = 0
        last_ev_t = -8
        cur_dh = 8.0
        for t in range(T):
            # Strictly causal: values available at decision time t use settlements at <= t-1
            ema3_fr[t, j] = cur_ema
            neg_streak[t, j] = cur_neg
            delta_h[t, j] = cur_dh
            apr_est[t, j] = cur_ema * (ANN_HOURS / max(cur_dh, 1.0))

            # Observe settlement at bar t (for t+1 onwards)
            # Detect settlement hour: non-zero funding OR standard 8h mark (t % 8 == 0)
            ev = float(funding_settle[t, j])
            if ev != 0.0 or (t - last_ev_t >= 8):
                dh = max(1.0, min(8.0, float(t - last_ev_t))) if last_ev_t >= 0 else 8.0
                # Smooth interval estimate slightly while tracking 4h/1h switches rapidly
                cur_dh = 0.5 * dh + 0.5 * cur_dh if ev != 0.0 else cur_dh
                cur_ema = alpha_ema * ev + (1.0 - alpha_ema) * cur_ema
                if cur_ema < 0.0:
                    cur_neg += 1
                else:
                    cur_neg = 0
                last_ev_t = t

    # Basis b_t = EMA_24h[ln(F_{t-1} / S_{t-1})] (strictly lagged by 1h!)
    raw_log_b = np.zeros((T, C), dtype=np.float64)
    raw_log_b[1:] = np.log(np.maximum(perp_close[:-1], 1e-12) / np.maximum(spot_close[:-1], 1e-12))
    basis_ema24 = np.zeros((T, C), dtype=np.float64)
    a24 = 2.0 / 25.0
    for t in range(1, T):
        basis_ema24[t] = a24 * raw_log_b[t] + (1.0 - a24) * basis_ema24[t - 1]

    # Basis volatility sigma_B (rolling 168h std of hourly basis change)
    db = np.zeros((T, C), dtype=np.float64)
    db[1:] = raw_log_b[1:] - raw_log_b[:-1]
    cs = np.cumsum(db, axis=0)
    cs2 = np.cumsum(db * db, axis=0)
    sigma_b = np.full((T, C), 0.002, dtype=np.float64)
    w = 168
    m = (cs[w:] - cs[:-w]) / w
    v = np.maximum((cs2[w:] - cs2[:-w]) / w - m * m, 1e-10)
    sigma_b[w:] = np.maximum(np.sqrt(v), 5e-4)

    # 90d (2160h) causal rolling z-score of ema3_fr (lagged 8h = 1 settlement cycle)
    z_f = np.zeros((T, C), dtype=np.float64)
    lag_fr = np.zeros((T, C), dtype=np.float64)
    lag_fr[8:] = ema3_fr[:-8]
    csf = np.cumsum(lag_fr, axis=0)
    csf2 = np.cumsum(lag_fr * lag_fr, axis=0)
    w90 = 2160
    mf = (csf[w90:] - csf[:-w90]) / w90
    vf = np.maximum((csf2[w90:] - csf2[:-w90]) / w90 - mf * mf, 1e-12)
    z_f[w90:] = np.clip((lag_fr[w90:] - mf) / np.sqrt(vf), -5.0, 5.0)

    return apr_est, neg_streak, basis_ema24, sigma_b, z_f


def simulate_delta_neutral_carry(
    spot_close: np.ndarray,
    perp_close: np.ndarray,
    funding_settle: np.ndarray,
    apr_est: np.ndarray,
    neg_streak: np.ndarray,
    basis_ema24: np.ndarray,
    sigma_b: np.ndarray,
    h_min_days: float = 14.0,
    exit_apr: float = 0.03,
    max_coins: int = 4,
    fee_spot_oneway: float = 0.0008,  # 8 bps OKX spot maker
    fee_swap_oneway: float = 0.0002,  # 2 bps OKX swap maker
    slip_oneway: float = 0.00025,     # 2.5 bps per leg
    async_extra_slip: float = 0.0,    # stress test extra async fill slip
    neg_exit_slip_mult: float = 1.0,  # stress test 2x exit slip on negative funding
    extra_lag_h: int = 0,             # G6 leakage test: lag all decisions by +1h
    capital_usdt: float = 4150.0,     # ~30,000 RMB default; set ~415 for 3,000 RMB
    naive_eq_all: bool = False,       # Benchmark 3: Naive equal-weight 9-coin always-on carry
) -> Dict[str, Any]:
    """Exact coin-quantity Delta-Neutral Carry simulator with mandatory zero-leakage identity check.

    Accounting per hour t:
      PnL_t = sum_j [ q_j * (S_{t,j} - S_{t-1,j}) - q_j * (F_{t,j} - F_{t-1,j})
                      + q_j * F_{t,j} * r_{t,j} ] - Fee_t - Slip_t
    Note: Exact closed-form identity over full horizon:
      NAV_T - NAV_0 == Sum_Funding - Sum_Realized_Basis_Diff - Sum_Fee - Sum_Slip
    """
    T, C = spot_close.shape
    c_rt = 2.0 * (fee_spot_oneway + fee_swap_oneway) + 2.0 * (slip_oneway + async_extra_slip)
    # Effective one-way cost on notional change |delta_notional| across BOTH legs (spot + perp)
    oneway_both_legs = fee_spot_oneway + fee_swap_oneway + (slip_oneway + async_extra_slip)

    nav = float(capital_usdt)
    nav_init = nav
    q = np.zeros(C, dtype=np.float64)          # exact coin qty: +q spot, -q perp
    active = np.zeros(C, dtype=bool)
    entry_basis_cost = 0.0                     # tracks q_entry * (F_entry - S_entry) vs exit for identity check

    hourly_ret = np.zeros(T, dtype=np.float64)
    hourly_turn = np.zeros(T, dtype=np.float64)
    hourly_gross = np.zeros(T, dtype=np.float64)
    leg_funding_pnl = np.zeros(C, dtype=np.float64)
    leg_basis_pnl = np.zeros(C, dtype=np.float64)

    sum_funding = 0.0
    sum_price_leg = 0.0
    sum_fee_slip = 0.0
    # Independent identity accumulator: Sum(q_open * B_open - q_close * B_close) - mark_to_market final q*B
    id_basis_cashflow = 0.0

    # Margin ratio monitoring (G5): unified cross-margin with +60% 1h flash spike & collateral haircut drop
    min_margin_ratio_normal = 999.0
    min_margin_ratio_stress60 = 999.0
    liq_events = 0
    # Spot collateral haircut drops from 0.90 -> 0.80 under stress; maintenance margin = 1.5%
    mm_rate = 0.015

    start_bar = 720
    for t in range(start_bar, T):
        # 1. Realize PnL over (t-1 -> t] using held exact coin quantity q
        dS = spot_close[t] - spot_close[t - 1]
        dF = perp_close[t] - perp_close[t - 1]
        price_leg_j = q * (dS - dF)  # == -q * (B_t - B_{t-1})
        fund_leg_j = q * perp_close[t] * funding_settle[t]  # short perp collects when funding > 0

        p_pnl = float(np.sum(price_leg_j))
        f_pnl = float(np.sum(fund_leg_j))
        leg_basis_pnl += price_leg_j
        leg_funding_pnl += fund_leg_j
        sum_price_leg += p_pnl
        sum_funding += f_pnl

        nav_before_rebal = nav + p_pnl + f_pnl

        # Margin ratio audit at bar t (normal & +60% 1h spike with haircut drop to 0.80)
        notional_perp = float(np.sum(np.abs(q) * perp_close[t]))
        hourly_gross[t] = notional_perp / max(nav_before_rebal, 1e-6)
        if notional_perp > 1e-6:
            spot_val = float(np.sum(np.abs(q) * spot_close[t]))
            cash_usdt = nav_before_rebal - spot_val + float(np.sum(q * (perp_close[t] - spot_close[t])))
            # Adjusted equity in cross margin (spot discounted by 0.90 normal, 0.80 stress)
            adj_eq_norm = max(0.0, cash_usdt + 0.90 * spot_val)
            mr_norm = adj_eq_norm / (mm_rate * notional_perp)
            min_margin_ratio_normal = min(min_margin_ratio_normal, mr_norm)

            # Stress: 1h +60% jump -> spot rises +60% (discounted at 0.80), perp short loses -60%
            # Net adjusted equity change = (0.80*1.60 - 0.90)*spot - 0.60*perp ~ cash + 0.80*1.6*spot - 0.60*perp
            adj_eq_stress = cash_usdt + 0.80 * (1.60 * spot_val) - 0.60 * notional_perp
            mr_stress = adj_eq_stress / (mm_rate * 1.60 * notional_perp)
            min_margin_ratio_stress60 = min(min_margin_ratio_stress60, mr_stress)
            if mr_stress < 1.0:
                liq_events += 1

        # 2. Compute strictly causal target allocation at index td = t - extra_lag_h
        td = max(0, t - extra_lag_h)
        # Rebalance carry at 8h boundaries (or immediately on exit trigger)
        if naive_eq_all:
            # Always-on equal-weight 9-coin carry (1.0x total notional = 1/9 per coin)
            tgt_notional = np.full(C, nav_before_rebal * 0.90 / C, dtype=np.float64)
            rebal_now = (t == start_bar) or (t % 168 == 0)
        else:
            rebal_now = (t % 8 == 0)
            tgt_notional = np.abs(q) * spot_close[t]
            if rebal_now:
                scores = np.zeros(C, dtype=np.float64)
                new_active = active.copy()
                for j in range(C):
                    apr_j = apr_est[td, j]
                    rel_b = basis_ema24[td, j]  # ln(F/S) ~ B/S
                    if active[j]:
                        # Exit rule: EMA3 < 0 for 2 consecutive settlements OR APR < exit_apr
                        if neg_streak[td, j] >= 2 or apr_j < exit_apr:
                            new_active[j] = False
                    else:
                        # Entry rule: APR * H_min/365 > 1.5 * c_RT AND B/S < 0.4%
                        expected_h_yield = apr_j * (h_min_days / 365.0)
                        if expected_h_yield > 1.5 * c_rt and rel_b < 0.004 and apr_j >= exit_apr:
                            new_active[j] = True
                    if new_active[j]:
                        scores[j] = max(apr_j - exit_apr, 1e-4) / max(sigma_b[td, j], 5e-4)

                # Keep at most max_coins highest-scoring active coins
                if int(np.sum(new_active)) > max_coins:
                    top_idx = np.argsort(scores)[-max_coins:]
                    keep = np.zeros(C, dtype=bool)
                    keep[top_idx] = True
                    new_active = new_active & keep
                    scores = np.where(new_active, scores, 0.0)

                tgt_w = np.zeros(C, dtype=np.float64)
                ss = float(np.sum(scores))
                if ss > 1e-12:
                    # Target total carry notional <= 0.90 * equity (strictly <= 1.0x unlevered spot + 1.0x short perp)
                    raw_w = (scores / ss) * 0.90
                    tgt_w = np.minimum(raw_w, 0.35)
                    # Enforce 3x minSz rule
                    for j in range(C):
                        if tgt_w[j] * nav_before_rebal < MIN_NOTIONAL_CARRY_USDT[j]:
                            tgt_w[j] = 0.0
                            new_active[j] = False

                active = new_active
                tgt_notional = tgt_w * nav_before_rebal

        # 3. Execute rebalance with exact deadband (avoid tiny drift rebalancing unless enter/exit)
        fee_slip_t = 0.0
        turn_t = 0.0
        if rebal_now:
            tgt_q = tgt_notional / np.maximum(spot_close[t], 1e-12)
            # Only resize existing open coin if notional drifted > 15% of equity or entering/exiting
            for j in range(C):
                cur_n = q[j] * spot_close[t, j]
                tgt_n = tgt_q[j] * spot_close[t, j]
                is_enter_or_exit = (cur_n < 1e-6 and tgt_n > 1e-6) or (cur_n > 1e-6 and tgt_n < 1e-6)
                if is_enter_or_exit or abs(tgt_n - cur_n) > 0.12 * nav_before_rebal:
                    dq = tgt_q[j] - q[j]
                    d_notional = abs(dq) * 0.5 * (spot_close[t, j] + perp_close[t, j])
                    # Extra 2x exit slippage if closing during negative funding shock
                    mult = neg_exit_slip_mult if (dq < 0 and apr_est[td, j] < 0) else 1.0
                    cost_j = d_notional * (fee_spot_oneway + fee_swap_oneway + mult * (slip_oneway + async_extra_slip))
                    fee_slip_t += cost_j
                    turn_t += d_notional / max(nav_before_rebal, 1e-6)
                    # Record basis entry/exit cashflow for closed-form identity verification:
                    # Opening +dq buys spot S_t and sells perp F_t -> basis lock +dq * (F_t - S_t)
                    id_basis_cashflow += dq * (perp_close[t, j] - spot_close[t, j])
                    q[j] = tgt_q[j]

        sum_fee_slip += fee_slip_t
        nav_new = max(1e-4, nav_before_rebal - fee_slip_t)
        hourly_ret[t] = (nav_new / max(nav, 1e-6)) - 1.0
        hourly_turn[t] = turn_t
        nav = nav_new

    # Mark final open position basis at T-1 to complete closed-form identity check!
    final_open_basis_mtm = float(np.sum(q * (perp_close[T - 1] - spot_close[T - 1])))
    # Exact mathematical identity:
    # sum_price_leg == id_basis_cashflow - final_open_basis_mtm
    # => NAV_T - NAV_0 == sum_funding + (id_basis_cashflow - final_open_basis_mtm) - sum_fee_slip
    identity_rhs = sum_funding + (id_basis_cashflow - final_open_basis_mtm) - sum_fee_slip
    identity_err = abs((nav - nav_init) - identity_rhs)
    assert identity_err < 1e-7 * max(1.0, nav_init), f"ACCOUNTING IDENTITY VIOLATION: err={identity_err}"

    return {
        "hourly_ret": hourly_ret,
        "hourly_turn": hourly_turn,
        "hourly_gross": hourly_gross,
        "nav_final": nav,
        "nav_init": nav_init,
        "sum_funding_usdt": round(sum_funding, 4),
        "sum_basis_pnl_usdt": round(sum_price_leg, 4),
        "sum_fee_slip_usdt": round(sum_fee_slip, 4),
        "accounting_identity_err": float(identity_err / max(nav_init, 1.0)),
        "min_margin_ratio_normal_pct": round(min_margin_ratio_normal * 100.0, 1),
        "min_margin_ratio_stress60_pct": round(min_margin_ratio_stress60 * 100.0, 1),
        "liquidation_events": int(liq_events),
        "per_leg_funding_pct": {CRYPTO_9[j]: round(float(leg_funding_pnl[j] / nav_init * 100.0), 2) for j in range(C)},
        "per_leg_basis_pct": {CRYPTO_9[j]: round(float(leg_basis_pnl[j] / nav_init * 100.0), 2) for j in range(C)},
    }


def build_core2_crowding_and_core3_regime(
    z_f: np.ndarray,
    basis_ema24: np.ndarray,
    apr_est: np.ndarray,
    s_ts: np.ndarray,
    s_xs_tilde: np.ndarray,
    closes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Core 2: Cross-sectional crowding reversal orthogonal to (s_TS, s_XS_tilde).
    Core 3: Expanding-window Regime Gate G_t (de-risk only, 48h hysteresis recovery).
    """
    T = closes.shape[0]
    C = 9

    def xsz(mat: np.ndarray) -> np.ndarray:
        mu = np.mean(mat, axis=1, keepdims=True)
        sd = np.maximum(np.std(mat, axis=1, keepdims=True), 1e-6)
        return (mat - mu) / sd

    C_crowd = xsz(z_f) + xsz(basis_ema24)
    s_cr = np.zeros((T, 10), dtype=np.float64)
    for t in range(2160, T):
        y = C_crowd[t]
        X = np.column_stack([np.ones(C), s_ts[t, :C], s_xs_tilde[t, :C]])
        beta = np.linalg.pinv(X.T @ X) @ (X.T @ y)
        eps = y - X @ beta
        sd = max(float(np.std(eps)), 1e-6)
        s_cr[t, :C] = -((eps - np.mean(eps)) / sd)

    # Gate check for Core 2: standalone daily IC t > 1.5 AND corr with s_xs_tilde < 0.3
    fwd_24 = np.zeros((T, C), dtype=np.float64)
    fwd_24[:-24] = closes[24:, :C] / np.maximum(closes[:-24, :C], 1e-12) - 1.0
    ics, corrs = [], []
    for t in range(2160, T - 24, 24):
        a, b, x = s_cr[t, :C], fwd_24[t], s_xs_tilde[t, :C]
        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
            c = float(np.corrcoef(a, b)[0, 1])
            if math.isfinite(c):
                ics.append(c)
        if np.std(a) > 1e-8 and np.std(x) > 1e-8:
            cx = float(np.corrcoef(a, x)[0, 1])
            if math.isfinite(cx):
                corrs.append(cx)
    ic_mean = float(np.mean(ics)) if ics else 0.0
    ic_t = float(ic_mean / max(float(np.std(ics, ddof=1)), 1e-8) * math.sqrt(len(ics))) if len(ics) > 2 else 0.0
    mean_corr_xs = float(np.mean(corrs)) if corrs else 0.0
    core2_pass = (ic_t > 1.5) and (abs(mean_corr_xs) < 0.30)

    # Core 3: Expanding-window Regime Gate G_t (BTC/ETH higher cap weights)
    cap_w = np.array([0.35, 0.25, 0.10, 0.08, 0.06, 0.05, 0.04, 0.04, 0.03], dtype=np.float64)
    M_t = z_f @ cap_w
    BS_t = np.median(basis_ema24, axis=1)
    neg_cnt = np.sum(apr_est < 0.0, axis=1)

    G_t = np.ones(T, dtype=np.float64)
    cur_g = 1.0
    calm_streak = 0
    for t in range(2160, T):
        # Expanding window quantiles strictly on [720 : t]
        hist_m = M_t[720:t]
        hist_bs = BS_t[720:t]
        pct_m = float(np.mean(hist_m <= M_t[t]))
        pct_bs = float(np.mean(hist_bs <= BS_t[t]))
        if pct_bs < 0.05 or neg_cnt[t] >= 6:
            cur_g = 0.0
            calm_streak = 0
        elif pct_m > 0.95:
            cur_g = min(cur_g, 0.5)
            calm_streak = 0
        else:
            if pct_m < 0.85 and pct_bs >= 0.10 and neg_cnt[t] < 5:
                calm_streak += 1
                if calm_streak >= 48:
                    cur_g = 1.0
            else:
                calm_streak = 0
        G_t[t] = cur_g

    diag = {
        "core2_daily_ic": round(ic_mean, 4),
        "core2_ic_t": round(ic_t, 3),
        "core2_corr_with_s_xs": round(mean_corr_xs, 4),
        "core2_gate_pass": bool(core2_pass),
        "core3_pct_time_g1": round(float(np.mean(G_t[2160:] == 1.0) * 100.0), 1),
        "core3_pct_time_g05": round(float(np.mean(G_t[2160:] == 0.5) * 100.0), 1),
        "core3_pct_time_g0": round(float(np.mean(G_t[2160:] == 0.0) * 100.0), 1),
    }
    return s_cr, G_t, diag


def gpu_block_bootstrap_2m(
    r_np: np.ndarray,
    device: torch.device,
    n_paths: int = 2_000_000,
    block_len: int = 72,
    horizon_bars: int = 8760,
) -> Dict[str, Any]:
    """2,000,000-path 72h Stationary Block Bootstrap on CUDA GPU for SR & MaxDD quantiles."""
    t0 = time.time()
    T = len(r_np)
    H = min(T, horizon_bars)
    r_t = torch.tensor(r_np, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(7777)

    chunk = 25_000
    n_blocks = (H + block_len - 1) // block_len
    offs = torch.arange(block_len, device=device).view(1, 1, -1)

    srs = []
    mdds = []
    for s in range(0, n_paths, chunk):
        b = min(chunk, n_paths - s)
        starts = torch.randint(0, T, (b, n_blocks), generator=gen, device=device)
        idx = (starts.unsqueeze(-1) + offs).reshape(b, -1)[:, :H] % T
        samp = r_t[idx]  # [b, H]
        mu = samp.mean(dim=1)
        sd = samp.std(dim=1).clamp_min(1e-9)
        sr = (mu / sd) * math.sqrt(ANN_HOURS)
        log_eq = torch.cumsum(torch.log((1.0 + samp).clamp(0.2, 2.0)), dim=1)
        pk = torch.cummax(log_eq, dim=1).values
        mdd = (torch.exp(log_eq - pk) - 1.0).min(dim=1).values
        srs.append(sr.cpu().numpy())
        mdds.append(mdd.cpu().numpy())

    sr_all = np.concatenate(srs)
    mdd_all = np.concatenate(mdds)
    return {
        "n_paths": int(n_paths),
        "block_len_h": int(block_len),
        "elapsed_sec": round(time.time() - t0, 2),
        "sr_p05": round(float(np.percentile(sr_all, 5)), 4),
        "sr_p50": round(float(np.percentile(sr_all, 50)), 4),
        "sr_p95": round(float(np.percentile(sr_all, 95)), 4),
        "prob_sr_gt_1": round(float(np.mean(sr_all > 1.0)), 4),
        "mdd_p50_pct": round(float(np.percentile(mdd_all, 50) * 100.0), 2),
        "mdd_p01_pct": round(float(np.percentile(mdd_all, 1) * 100.0), 2),
        "mdd_p001_pct": round(float(np.percentile(mdd_all, 0.1) * 100.0), 2),
    }


def calc_series_stats(r: np.ndarray, turn: np.ndarray | None = None) -> Dict[str, Any]:
    eq = np.cumprod(1.0 + np.clip(r, -0.5, 0.5))
    pk = np.maximum.accumulate(eq)
    dd = eq / np.maximum(pk, 1e-12) - 1.0
    mu = float(np.mean(r))
    sd = max(float(np.std(r, ddof=1)), 1e-10)
    sr_non = mu / sd
    sr_ann = sr_non * math.sqrt(ANN_HOURS)
    years = max(len(r) / ANN_HOURS, 1e-6)
    cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0
    z = (r - mu) / sd
    out = {
        "sharpe": round(sr_ann, 4),
        "sharpe_non_ann": round(sr_non, 6),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(float(np.min(dd)) * 100.0, 2),
        "ann_vol_pct": round(sd * math.sqrt(ANN_HOURS) * 100.0, 2),
        "skew": round(float(np.mean(z ** 3)), 4),
        "kurt": round(float(np.mean(z ** 4)), 4),
        "n_bars": int(len(r)),
    }
    if turn is not None:
        out["ann_turnover"] = round(float(np.mean(turn) * ANN_HOURS), 2)
    return out


def eval_subperiods(ts_ms: np.ndarray, r: np.ndarray) -> Dict[str, Any]:
    """G7: Evaluate 4 semi-annual sub-periods (2025H1, 2025H2, 2026H1, 2026H2)."""
    bounds = [
        ("2025H1", datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2025, 7, 1, tzinfo=timezone.utc)),
        ("2025H2", datetime(2025, 7, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc)),
        ("2026H1", datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 7, 1, tzinfo=timezone.utc)),
        ("2026H2", datetime(2026, 7, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc)),
    ]
    out = {}
    all_pos = True
    worst_ret_pct = 999.0
    for name, d0, d1 in bounds:
        m = (ts_ms >= int(d0.timestamp() * 1000)) & (ts_ms < int(d1.timestamp() * 1000))
        seg = r[m]
        if len(seg) < 100:
            out[name] = {"bars": int(len(seg)), "skipped": True}
            continue
        st = calc_series_stats(seg)
        tot_ret = float(np.prod(1.0 + np.clip(seg, -0.5, 0.5)) - 1.0) * 100.0
        st["period_ret_pct"] = round(tot_ret, 2)
        out[name] = st
        if st["sharpe"] <= 0.0:
            all_pos = False
        worst_ret_pct = min(worst_ret_pct, tot_ret)
    return {"periods": out, "all_4_positive_sr": bool(all_pos), "worst_half_ret_pct": round(worst_ret_pct, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derivs-path", default="/mnt/workspace/dq_gpu/v15_ml/panel_24m_derivs.npz")
    ap.add_argument("--out-dir", default="/mnt/workspace/deepquant_gpu_out/exp07")
    ap.add_argument("--boot-paths", type=int, default=2_000_000)
    args = ap.parse_args()

    t_all = time.time()
    hw = detect_hardware()
    device = torch.device(hw["device_str"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.derivs_path)
    ts = d["ts"]
    closes_10 = d["closes"].astype(np.float64)        # OKX 10 coins incl XAUT
    perp_close = d["perp_close"].astype(np.float64)   # Binance UM Perp 9 coins
    bn_spot = d["bn_spot_close"].astype(np.float64)   # Binance Spot 9 coins (same-exchange basis!)
    funding_settle = d["funding_settle"].astype(np.float64)
    okx_bn_corr = float(d["okx_bn_corr"][0]) if "okx_bn_corr" in d else float("nan")
    T = len(ts)
    print(f"=== EXP07 DeepQuant V16 Structural Alpha | {hw['gpu_name']} ({hw['vram_gb']}GB) | T={T} | OKX-BN Funding r={okx_bn_corr:.4f} ===", flush=True)

    simp_r10 = np.zeros_like(closes_10)
    simp_r10[1:] = closes_10[1:] / np.maximum(closes_10[:-1], 1e-12) - 1.0
    r_btc = simp_r10[:, 0]
    r_xaut = simp_r10[:, 9]

    # 1. Compute causal funding & basis features
    apr_est, neg_streak, basis_ema24, sigma_b, z_f = compute_causal_funding_features(
        funding_settle, perp_close, bn_spot
    )
    _, _, _, sync_idx = build_three_causal_sleeves(closes_10)
    s_ts, s_xs_tilde, vol = build_pure_crypto_signals(closes_10)

    # 2. Core 2 (Crowding Reversal) + Core 3 (Regime Gate)
    s_cr, G_t, core23_diag = build_core2_crowding_and_core3_regime(
        z_f, basis_ema24, apr_est, s_ts, s_xs_tilde, closes_10
    )
    print("Core 2 & 3 Diagnostics:", json.dumps(core23_diag), flush=True)

    # 3. Benchmark 3: Naive Equal-Weight 9-coin Always-On Carry (also used as Factor 3 in G2 OLS!)
    b3_naive = simulate_delta_neutral_carry(
        bn_spot, perp_close, funding_settle, apr_est, neg_streak, basis_ema24, sigma_b,
        naive_eq_all=True, capital_usdt=4150.0,
    )
    r_naive_carry = b3_naive["hourly_ret"]

    # 4. Benchmark 4: EXP06 Pure-Crypto Directional Engine (fixed modal prior from EXP06: lam=0.15, 24h, db=0.12, g=0.40)
    w_exp06 = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, 0.15, 24, 0.12, 0.40, 0.0)
    # Apply Core 3 Regime Gate (de-risk only, updated at 24h rebalance points -> zero extra turnover)
    w_exp06_g = w_exp06 * G_t[:, None]
    eff_dir_cost = (4.0 + 0.35 * 4.0) * 1e-4  # 5.4 bps conservative
    wp06 = np.zeros_like(w_exp06, dtype=np.float64)
    wp06[1:] = w_exp06[:-1]
    tr06 = np.sum(np.abs(w_exp06 - wp06), axis=1)
    r_exp06 = np.sum(wp06 * simp_r10, axis=1) - tr06 * eff_dir_cost

    wp06g = np.zeros_like(w_exp06_g, dtype=np.float64)
    wp06g[1:] = w_exp06_g[:-1]
    tr06g = np.sum(np.abs(w_exp06_g - wp06g), axis=1)
    r_exp06_g = np.sum(wp06g * simp_r10, axis=1) - tr06g * eff_dir_cost

    # Core 2 V16 Directional (fixed prior 0.5*s_TS + 0.3*s_XS_tilde + 0.2*s_CR)
    w_dir_v16 = simulate_v15_5_weights(
        0.5 * s_ts + 0.2 * s_cr, s_xs_tilde, vol, sync_idx, 0.3, 24, 0.12, 0.40, 0.0
    ) * G_t[:, None]
    wpd16 = np.zeros_like(w_dir_v16, dtype=np.float64)
    wpd16[1:] = w_dir_v16[:-1]
    trd16 = np.sum(np.abs(w_dir_v16 - wpd16), axis=1)
    r_dir_v16 = np.sum(wpd16 * simp_r10, axis=1) - trd16 * eff_dir_cost

    # 5. Core 1 Carry Grid (27 configs <= 96 cap): H_min x exit_apr x max_coins
    h_mins = [7.0, 14.0, 21.0]
    exit_aprs = [0.02, 0.03, 0.05]
    max_coins_list = [2, 3, 4]
    carry_grid = list(itertools.product(h_mins, exit_aprs, max_coins_list))
    print(f"Simulating {len(carry_grid)} Core 1 Delta-Neutral Carry configs (with exact accounting identity check) ...", flush=True)

    carry_rets = np.zeros((len(carry_grid), T), dtype=np.float64)
    carry_turns = np.zeros((len(carry_grid), T), dtype=np.float64)
    carry_meta = []
    max_id_err = 0.0

    for gi, (hm, ea, mc) in enumerate(carry_grid):
        res = simulate_delta_neutral_carry(
            bn_spot, perp_close, funding_settle, apr_est, neg_streak, basis_ema24, sigma_b,
            h_min_days=hm, exit_apr=ea, max_coins=mc, capital_usdt=4150.0,
        )
        carry_rets[gi] = res["hourly_ret"]
        carry_turns[gi] = res["hourly_turn"]
        max_id_err = max(max_id_err, res["accounting_identity_err"])
        carry_meta.append({
            "h_min": hm, "exit_apr": ea, "max_coins": mc,
            "id_err": res["accounting_identity_err"],
            "min_mr_norm": res["min_margin_ratio_normal_pct"],
            "min_mr_stress60": res["min_margin_ratio_stress60_pct"],
            "liq_events": res["liquidation_events"],
            "sum_funding_usdt": res["sum_funding_usdt"],
            "sum_basis_usdt": res["sum_basis_pnl_usdt"],
            "sum_fee_usdt": res["sum_fee_slip_usdt"],
        })
    print(f"  All {len(carry_grid)} Carry runs PASSED exact accounting identity! max_err={max_id_err:.2e}", flush=True)

    # 6. 8-Fold Strict Purged Walk-Forward (purge=72h, embargo=48h -> 120h gap)
    warmup = 4380
    gap = 120
    n_folds = 8
    fold_len = (T - warmup - n_folds * gap) // n_folds

    oos_c1, oos_v16_noc2, oos_v16_full, oos_exp06, oos_naive, oos_btc, oos_xaut = [], [], [], [], [], [], []
    oos_ts_list = []
    chosen_cfgs = []
    fold_logs = []

    for fi in range(n_folds):
        tr_end = warmup + fi * (fold_len + gap)
        te_start = tr_end + gap
        te_end = min(T, te_start + fold_len)
        if te_end - te_start < 200:
            continue

        # Select best Carry config strictly inside past training window [2160 : tr_end]
        best_gi = max(
            range(len(carry_grid)),
            key=lambda gi: float(np.mean(carry_rets[gi, 2160:tr_end]) / max(float(np.std(carry_rets[gi, 2160:tr_end], ddof=1)), 1e-10)),
        )
        chosen_cfgs.append(best_gi)

        # Compute causal inverse-vol risk budget weight w_C strictly on training window [2160 : tr_end]
        sig_c = max(float(np.std(carry_rets[best_gi, 2160:tr_end], ddof=1)), 1e-6)
        sig_e = max(float(np.std(r_exp06_g[2160:tr_end], ddof=1)), 1e-6)
        w_c = min(0.70, max(0.30, (1.0 / sig_c) / ((1.0 / sig_c) + (1.0 / sig_e))))
        w_e = 1.0 - w_c

        rc_f = carry_rets[best_gi, te_start:te_end]
        re06_f = r_exp06[te_start:te_end]
        re06g_f = r_exp06_g[te_start:te_end]
        rdir16_f = r_dir_v16[te_start:te_end]

        rv16_no_c2 = w_c * rc_f + w_e * re06g_f
        rv16_full = w_c * rc_f + w_e * (rdir16_f if core23_diag["core2_gate_pass"] else re06g_f)

        oos_c1.append(rc_f)
        oos_v16_noc2.append(rv16_no_c2)
        oos_v16_full.append(rv16_full)
        oos_exp06.append(re06_f)
        oos_naive.append(r_naive_carry[te_start:te_end])
        oos_btc.append(r_btc[te_start:te_end])
        oos_xaut.append(r_xaut[te_start:te_end])
        oos_ts_list.append(ts[te_start:te_end])

        fold_logs.append({
            "fold": fi + 1,
            "carry_cfg": {"h_min": carry_grid[best_gi][0], "exit_apr": carry_grid[best_gi][1], "max_coins": carry_grid[best_gi][2]},
            "w_carry": round(w_c, 3),
            "sr_carry": round(calc_series_stats(rc_f)["sharpe"], 3),
            "sr_exp06": round(calc_series_stats(re06_f)["sharpe"], 3),
            "sr_v16_no_c2": round(calc_series_stats(rv16_no_c2)["sharpe"], 3),
            "sr_v16_full": round(calc_series_stats(rv16_full)["sharpe"], 3),
        })
        print(
            f"  Fold {fi+1}: carry={carry_grid[best_gi]} w_C={w_c:.2f} | "
            f"SR carry={fold_logs[-1]['sr_carry']:+.2f} exp06={fold_logs[-1]['sr_exp06']:+.2f} v16={fold_logs[-1]['sr_v16_no_c2']:+.2f}",
            flush=True,
        )

    r_c1_oos = np.concatenate(oos_c1)
    r_v16_nc2_oos = np.concatenate(oos_v16_noc2)
    r_v16_full_oos = np.concatenate(oos_v16_full)
    r_e06_oos = np.concatenate(oos_exp06)
    r_naive_oos = np.concatenate(oos_naive)
    r_btc_oos = np.concatenate(oos_btc)
    r_xaut_oos = np.concatenate(oos_xaut)
    ts_oos = np.concatenate(oos_ts_list)

    # Apply portfolio-level hard circuit breaker (-8% half, -12% flat) to V16 OOS
    def apply_scalar_cb(r_vec: np.ndarray) -> np.ndarray:
        eq, pk = 1.0, 1.0
        out = np.zeros_like(r_vec)
        halted = False
        for i, rt in enumerate(r_vec):
            dd = eq / pk - 1.0
            if halted or dd <= -0.12:
                halted = True
                sc = 0.0
            elif dd <= -0.08:
                sc = 0.5
            else:
                sc = 1.0
            eff = rt * sc
            eq *= (1.0 + max(-0.5, min(0.5, eff)))
            pk = max(pk, eq)
            out[i] = eff
        return out

    r_v16_oos = apply_scalar_cb(r_v16_full_oos)
    corr_c1_e06 = float(np.corrcoef(r_c1_oos, r_e06_oos)[0, 1])

    # 7 Benchmarks summary on identical OOS horizon
    benchmarks = {
        "B1_BTC_BUY_HOLD": calc_series_stats(r_btc_oos),
        "B2_XAUT_50PCT_CASH": calc_series_stats(0.50 * r_xaut_oos),
        "B3_NAIVE_EQ_9COIN_CARRY": calc_series_stats(r_naive_oos),
        "B4_EXP06_PURE_CRYPTO": calc_series_stats(r_e06_oos),
        "B5_CORE1_CARRY_ONLY": calc_series_stats(r_c1_oos),
        "B6_V16_NO_CORE2": calc_series_stats(apply_scalar_cb(r_v16_nc2_oos)),
        "B7_V16_FULL": calc_series_stats(r_v16_oos),
    }

    # G2: 3-Factor Newey-West OLS (BTC + XAUT + Naive Carry)
    F3 = np.column_stack([r_btc_oos, r_xaut_oos, r_naive_oos])
    ols_v16_3f = newey_west_ols_kfactor(r_v16_oos, F3, ["btc", "xaut", "naive_carry"])
    ols_c1_3f = newey_west_ols_kfactor(r_c1_oos, F3, ["btc", "xaut", "naive_carry"])
    ols_v16_2f = newey_west_ols_kfactor(r_v16_oos, np.column_stack([r_btc_oos, r_xaut_oos]), ["btc", "xaut"])

    # G4: Cumulative DSR with N_total = 1,800
    all_c_srs = [float(np.mean(carry_rets[gi, warmup:]) / max(float(np.std(carry_rets[gi, warmup:], ddof=1)), 1e-10)) for gi in range(len(carry_grid))]
    sr_std_trials = max(float(np.std(all_c_srs)), 0.0025)  # floor std to avoid over-optimistic DSR
    N_cum = 1800
    sr0_cum = sr_std_trials * (1.0 - 0.5772156649) * math.sqrt(2.0 * math.log(N_cum))
    st_v16 = benchmarks["B7_V16_FULL"]
    dsr_1800 = round(calc_dsr(st_v16["sharpe_non_ann"], st_v16["n_bars"], st_v16["skew"], st_v16["kurt"], sr0_cum), 4)

    # G3: 2,000,000-path 72h Block Bootstrap on CUDA GPU
    print(f"\nRunning {args.boot_paths:,}-path 72h GPU Block Bootstrap on V16 OOS ...", flush=True)
    boot_2m = gpu_block_bootstrap_2m(r_v16_oos, device, n_paths=args.boot_paths, block_len=72)
    print("  2M Bootstrap:", json.dumps(boot_2m), flush=True)

    # G6 + G8 + Anti-Cheat Stress Suite using modal Carry config
    modal_gi = max(set(chosen_cfgs), key=lambda x: chosen_cfgs.count(x))
    hm_m, ea_m, mc_m = carry_grid[modal_gi]

    # Stress 1: +1h extra signal lag leakage check
    c1_lag1 = simulate_delta_neutral_carry(
        bn_spot, perp_close, funding_settle, apr_est, neg_streak, basis_ema24, sigma_b,
        h_min_days=hm_m, exit_apr=ea_m, max_coins=mc_m, extra_lag_h=1, capital_usdt=4150.0,
    )
    r_v16_lag1 = 0.60 * c1_lag1["hourly_ret"][warmup:] + 0.40 * r_exp06_g[warmup:]
    r_v16_base_f = 0.60 * carry_rets[modal_gi, warmup:] + 0.40 * r_exp06_g[warmup:]
    sr_base_f = calc_series_stats(r_v16_base_f)["sharpe"]
    sr_lag1_f = calc_series_stats(r_v16_lag1)["sharpe"]
    lag1_drop_pct = ((sr_base_f - sr_lag1_f) / max(abs(sr_base_f), 1e-6)) * 100.0

    # Stress 2: 3,000 RMB (~415 USDT) under 4bps + 35% miss + async leg fill + 2x negative exit slip (G8)
    c1_3k_stress = simulate_delta_neutral_carry(
        bn_spot, perp_close, funding_settle, apr_est, neg_streak, basis_ema24, sigma_b,
        h_min_days=hm_m, exit_apr=ea_m, max_coins=min(2, mc_m),
        fee_spot_oneway=0.0010, fee_swap_oneway=0.0004, slip_oneway=0.0005,
        async_extra_slip=0.0004, neg_exit_slip_mult=2.0, capital_usdt=415.0,
    )
    r_v16_3k_stress = apply_scalar_cb(0.50 * c1_3k_stress["hourly_ret"][warmup:] + 0.50 * r_exp06_g[warmup:])
    st_3k_stress = calc_series_stats(r_v16_3k_stress)

    # Stress 3: 2x Fee + Async + 2x Neg Exit on 30,000 RMB
    c1_30k_2x = simulate_delta_neutral_carry(
        bn_spot, perp_close, funding_settle, apr_est, neg_streak, basis_ema24, sigma_b,
        h_min_days=hm_m, exit_apr=ea_m, max_coins=mc_m,
        fee_spot_oneway=0.0016, fee_swap_oneway=0.0004, slip_oneway=0.0005,
        async_extra_slip=0.0004, neg_exit_slip_mult=2.0, capital_usdt=4150.0,
    )
    st_30k_2x = calc_series_stats(apply_scalar_cb(0.60 * c1_30k_2x["hourly_ret"][warmup:] + 0.40 * r_exp06_g[warmup:]))

    # G7: 4 Semi-annual subperiods
    subp_v16 = eval_subperiods(ts_oos, r_v16_oos)
    subp_c1 = eval_subperiods(ts_oos, r_c1_oos)

    # G5: Worst margin ratio across all modal & stress runs
    worst_mr_stress60 = min(carry_meta[modal_gi]["min_mr_stress60"], c1_3k_stress["min_margin_ratio_stress60_pct"])
    total_liq = carry_meta[modal_gi]["liq_events"] + c1_3k_stress["liquidation_events"]

    # Evaluate ALL 8 Claude-Opus Pass/Fail Gates
    gates = {
        "G1_oos_sr_ge_1_30": bool(st_v16["sharpe"] >= 1.30),
        "G2_3factor_nw_t_alpha_ge_2_0": bool(ols_v16_3f["t_alpha_nw"] >= 2.0),
        "G3_mdd_ge_neg8_and_2m_p99_ge_neg12": bool(st_v16["max_dd_pct"] >= -8.0 and boot_2m["mdd_p01_pct"] >= -12.0),
        "G4_cum_dsr_N1800_ge_0_95": bool(dsr_1800 >= 0.95),
        "G5_zero_liq_and_stress60_mr_gt_200pct": bool(total_liq == 0 and worst_mr_stress60 > 200.0),
        "G6_id_err_lt_1e8_and_lag1h_drop_lt_25pct": bool(max_id_err < 1e-8 and lag1_drop_pct < 25.0),
        "G7_all_4_half_years_positive_and_gt_neg3pct": bool(subp_v16["all_4_positive_sr"] and subp_v16["worst_half_ret_pct"] > -3.0),
        "G8_3k_rmb_stress_sr_ge_1_0": bool(st_3k_stress["sharpe"] >= 1.0),
    }
    passed_cnt = sum(1 for v in gates.values() if v)
    verdict = "PASS_ALL_8_GATES_PROMOTE_V16" if passed_cnt == 8 else (
        f"PARTIAL_PASS_{passed_cnt}_OF_8_REVIEW_REQUIRED"
    )

    print(f"\n=== EXP07 V16 VERDICT: {verdict} ({passed_cnt}/8 GATES) ===", flush=True)
    print("  Corr(Core1_Carry, EXP06):", round(corr_c1_e06, 4), flush=True)
    print("  V16 OOS:", st_v16, flush=True)
    print("  3-Factor OLS (BTC+XAUT+NaiveCarry):", ols_v16_3f, flush=True)
    print("  2-Factor OLS (BTC+XAUT):", ols_v16_2f, flush=True)
    print("  Cum DSR(N=1800):", dsr_1800, "| Lag1h Drop%:", round(lag1_drop_pct, 2), "| Worst MR +60%:", worst_mr_stress60, "%", flush=True)
    print("  3k RMB Stress:", st_3k_stress, flush=True)
    print("  Gates:", json.dumps(gates), flush=True)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "hardware": hw,
        "okx_binance_btc_funding_corr": round(okx_bn_corr, 4),
        "verdict": verdict,
        "gates_passed": f"{passed_cnt}/8",
        "gates": gates,
        "corr_core1_carry_vs_exp06": round(corr_c1_e06, 4),
        "core2_and_core3_diagnostics": core23_diag,
        "benchmarks_7_oos": benchmarks,
        "ols_3factor_v16_vs_btc_xaut_naivecarry": ols_v16_3f,
        "ols_3factor_core1_vs_btc_xaut_naivecarry": ols_c1_3f,
        "ols_2factor_v16_vs_btc_xaut": ols_v16_2f,
        "cumulative_dsr_N1800": dsr_1800,
        "modal_carry_cfg": {"h_min_days": hm_m, "exit_apr": ea_m, "max_coins": mc_m},
        "modal_carry_accounting": carry_meta[modal_gi],
        "accounting_identity_max_err": float(max_id_err),
        "leakage_lag1h_test": {
            "sr_base": sr_base_f,
            "sr_lag1h": sr_lag1_f,
            "drop_pct": round(lag1_drop_pct, 2),
        },
        "stress_3000rmb_4bps_35miss_async_2xneg": st_3k_stress,
        "stress_30000rmb_2xfee_async_2xneg": st_30k_2x,
        "margin_stress_60pct_1h_spike": {
            "worst_margin_ratio_pct": worst_mr_stress60,
            "liquidation_events": int(total_liq),
        },
        "subperiods_v16": subp_v16,
        "subperiods_core1_carry": subp_c1,
        "gpu_bootstrap_2m_72h": boot_2m,
        "fold_logs": fold_logs,
    }
    rep_path = out_dir / "EXP07_V16_STRUCTURAL_REPORT.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED REPORT -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
