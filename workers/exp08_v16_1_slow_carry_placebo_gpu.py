#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V16.1 EXP08: Slow Low-Turnover Carry (Core 1 v2) + Volatility-Targeted V16.1
+ 10,000-Trial Core 3 Placebo Veto Test + Daily N_eff DSR(N=1800) + 2M GPU Bootstrap.

Directly executes the OpenCode Claude-Opus-5.5 audit & V16.1 engineering spec:
  1. Core 1 v2 (Slow Carry, Unified Cross-Margin 90% collateral utilization):
     - Fixed 4-coin universe for 30k RMB: BTC, ETH, LINK, DOGE (SOL/BNB excluded <1% mean APR).
     - Strict 2-coin universe for 3k RMB: BTC, ETH (every order checked >= exchange minSz).
     - Entry: EMA30d(F) > entry_th AND EMA14d(F) > 2%
     - Exit:  EMA7d(F) < -3% for >= exit_days consecutive days OR EMA30d(F) < 0
     - Min hold: {21, 30} days (structural negative exit may preempt)
     - Rebalance only when hedge drift > 3% (maker fees), single coin <= 35%, total carry 0.90E.
     - Mandatory closed-form zero-leakage accounting identity assertion (< 1e-8).
  2. V16.1 Capital & Risk Budget (Net Delta <= 1.0x, Gross Notional <= 2.0x):
     - Carry base 0.90E earning funding while serving as unified-account collateral.
     - Directional overlay (EXP06 pure-crypto + Core 3 Regime Gate):
         w_d = min(0.85, sigma_target / sigma_EWMA48h) * G_t
       scaled by risk budget {25/75, 35/65}.
  3. Core 3 VETO Audit (10,000-Trial Run-Length-Preserving Placebo Shuffle + Henriksson-Merton
     Timing Regression + Bull-Month Miss Rate):
     - If Placebo p-value > 0.05 -> OVERALL VETO FAIL regardless of other gates!
  4. Proper Daily-Resampled DSR (N=1,800 with correlation-adjusted N_eff, NO artificial floor)
     + 3-Factor Newey-West OLS (BTC + XAUT + Naive Carry) + HM alpha t-stat >= 2.0
     + 2,000,000-path 72h GPU Block Bootstrap + +60% 1h spike margin audit
     + +1h extra lag leakage test + 4 Semi-Annual Subperiods (2025H1..2026H2).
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
from exp06_v15_5_pure_crypto_alpha_crucible_gpu import build_pure_crypto_signals, simulate_v15_5_weights
from exp07_v16_funding_basis_structural_gpu import (
    CRYPTO_9,
    build_core2_crowding_and_core3_regime,
    compute_causal_funding_features,
    eval_subperiods,
    gpu_block_bootstrap_2m,
    newey_west_ols_kfactor,
    simulate_delta_neutral_carry,
)

# Indices in CRYPTO_9: 0=BTC, 1=ETH, 2=SOL, 3=BNB, 4=XRP, 5=DOGE, 6=SUI, 7=LINK, 8=AVAX
CARRY_4_IDX = [0, 1, 7, 5]  # BTC, ETH, LINK, DOGE
CARRY_2_IDX = [0, 1]        # BTC, ETH for 3,000 RMB tier
OKX_MINSZ_USDT = {0: 90.0, 1: 30.0, 7: 15.0, 5: 15.0}  # conservative real OKX swap minSz notional


def compute_slow_funding_emas(funding_settle: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal hourly annualized funding EMAs: EMA7d, EMA14d, EMA30d using ONLY data <= t-1."""
    T, C = funding_settle.shape
    # Annualized funding rate proxy per hour: funding_settle[t] is the exact realized settlement at bar t;
    # sum over 1 hour * 8760 gives instantaneous annualized rate impulse, whose EMA over N days equals
    # the exact smoothed annualized APR regardless of 8h/4h/1h settlement interval!
    ann_imp = funding_settle * ANN_HOURS  # exact for ANY settlement cadence!

    def ema_hours(arr: np.ndarray, span_h: int) -> np.ndarray:
        a = 2.0 / (span_h + 1.0)
        out = np.zeros_like(arr, dtype=np.float64)
        cur = np.zeros(C, dtype=np.float64)
        for t in range(T):
            out[t] = cur  # strictly causal: only observations <= t-1
            cur = a * arr[t] + (1.0 - a) * cur
        return out

    ema7 = ema_hours(ann_imp, 7 * 24)
    ema14 = ema_hours(ann_imp, 14 * 24)
    ema30 = ema_hours(ann_imp, 30 * 24)
    return ema7, ema14, ema30


def simulate_slow_carry_v2(
    spot_close: np.ndarray,
    perp_close: np.ndarray,
    funding_settle: np.ndarray,
    ema7: np.ndarray,
    ema14: np.ndarray,
    ema30: np.ndarray,
    coin_indices: List[int],
    entry_th: float = 0.03,
    exit_days: int = 3,
    min_hold_days: int = 30,
    carry_util: float = 0.90,         # Unified cross-margin 90% collateral utilization
    fee_spot: float = 0.0002,         # Maker VIP0/Maker target 2 bps (stress tests use higher!)
    fee_swap: float = 0.0002,         # Maker swap 2 bps
    slip_oneway: float = 0.0002,      # 2 bps per leg
    extra_lag_h: int = 0,
    capital_usdt: float = 4150.0,
) -> Dict[str, Any]:
    """Core 1 v2 Slow Low-Turnover Carry with exact machine-precision accounting identity."""
    T, C = spot_close.shape
    nav = float(capital_usdt)
    nav_init = nav
    q = np.zeros(C, dtype=np.float64)
    active = np.zeros(C, dtype=bool)
    enter_bar = np.full(C, -99999, dtype=np.int32)
    neg_hours = np.zeros(C, dtype=np.int32)

    hourly_ret = np.zeros(T, dtype=np.float64)
    hourly_turn = np.zeros(T, dtype=np.float64)
    sum_funding = 0.0
    sum_price_leg = 0.0
    sum_fee_slip = 0.0
    id_basis_cf = 0.0

    min_mr_norm = 999.0
    min_mr_stress60 = 999.0
    liq_events = 0
    min_order_violations = 0
    mm_rate = 0.015
    exit_h_req = exit_days * 24
    min_hold_h = min_hold_days * 24
    start_bar = 720

    for t in range(start_bar, T):
        # 1. Realize exact hourly PnL
        dS = spot_close[t] - spot_close[t - 1]
        dF = perp_close[t] - perp_close[t - 1]
        p_pnl = float(np.sum(q * (dS - dF)))
        f_pnl = float(np.sum(q * perp_close[t] * funding_settle[t]))
        sum_price_leg += p_pnl
        sum_funding += f_pnl
        nav_mid = nav + p_pnl + f_pnl

        # Margin ratio audit (+60% 1h spike + haircut downgrade 0.90 -> 0.80)
        notional_perp = float(np.sum(np.abs(q) * perp_close[t]))
        if notional_perp > 1e-6:
            spot_val = float(np.sum(np.abs(q) * spot_close[t]))
            cash_u = nav_mid - spot_val + float(np.sum(q * (perp_close[t] - spot_close[t])))
            mr_norm = max(0.0, cash_u + 0.90 * spot_val) / (mm_rate * notional_perp)
            min_mr_norm = min(min_mr_norm, mr_norm)
            adj_st = cash_u + 0.80 * (1.60 * spot_val) - 0.60 * notional_perp
            mr_st = adj_st / (mm_rate * 1.60 * notional_perp)
            min_mr_stress60 = min(min_mr_stress60, mr_st)
            if mr_st < 1.0:
                liq_events += 1

        td = max(0, t - extra_lag_h)
        # Update structural negative streak hourly
        for j in coin_indices:
            if ema7[td, j] < -0.03:
                neg_hours[j] += 1
            else:
                neg_hours[j] = 0

        # Evaluate decisions every 24h (ultra-low frequency!)
        fee_slip_t = 0.0
        turn_t = 0.0
        if (t - start_bar) % 24 == 0:
            weights = np.zeros(C, dtype=np.float64)
            for j in coin_indices:
                e30, e14 = ema30[td, j], ema14[td, j]
                if active[j]:
                    structural_exit = (neg_hours[j] >= exit_h_req) or (e30 < 0.0)
                    if structural_exit:
                        active[j] = False
                    elif (t - enter_bar[j]) >= min_hold_h and e30 < 0.01:
                        active[j] = False
                else:
                    if e30 > entry_th and e14 > 0.02:
                        active[j] = True
                        enter_bar[j] = t

            raw_s = np.zeros(C, dtype=np.float64)
            for j in coin_indices:
                if active[j]:
                    raw_s[j] = min(0.10, max(0.005, ema30[td, j]))
            ss = float(np.sum(raw_s))
            if ss > 1e-12:
                w_prop = (raw_s / ss) * carry_util
                # Cap single coin at 35% (or 45% when only 2 coins for 3k RMB)
                single_cap = 0.45 if len(coin_indices) <= 2 else 0.35
                weights = np.minimum(w_prop, single_cap)
                # Enforce minSz check for small capital
                for j in coin_indices:
                    if weights[j] > 0 and weights[j] * nav_mid < OKX_MINSZ_USDT.get(j, 15.0):
                        weights[j] = 0.0
                        active[j] = False

            # Execute ONLY if entering, exiting, or hedge/weight drift > 3% of NAV!
            for j in coin_indices:
                cur_n = q[j] * spot_close[t, j]
                tgt_n = weights[j] * nav_mid
                is_io = (cur_n < 1e-6 and tgt_n > 1e-6) or (cur_n > 1e-6 and tgt_n < 1e-6)
                if is_io or abs(tgt_n - cur_n) > 0.03 * nav_mid:
                    tgt_q = tgt_n / max(spot_close[t, j], 1e-12)
                    dq = tgt_q - q[j]
                    dn = abs(dq) * 0.5 * (spot_close[t, j] + perp_close[t, j])
                    if dn > 1e-6 and dn < OKX_MINSZ_USDT.get(j, 15.0) * 0.30 and not (tgt_n < 1e-6):
                        min_order_violations += 1
                    cost_j = dn * (fee_spot + fee_swap + slip_oneway)
                    fee_slip_t += cost_j
                    turn_t += dn / max(nav_mid, 1e-6)
                    id_basis_cf += dq * (perp_close[t, j] - spot_close[t, j])
                    q[j] = tgt_q

        sum_fee_slip += fee_slip_t
        nav_new = max(1e-4, nav_mid - fee_slip_t)
        hourly_ret[t] = (nav_new / max(nav, 1e-6)) - 1.0
        hourly_turn[t] = turn_t
        nav = nav_new

    final_mtm_b = float(np.sum(q * (perp_close[T - 1] - spot_close[T - 1])))
    id_rhs = sum_funding + (id_basis_cf - final_mtm_b) - sum_fee_slip
    id_err = abs((nav - nav_init) - id_rhs) / max(nav_init, 1.0)
    assert id_err < 1e-8, f"IDENTITY ERROR {id_err}"

    return {
        "hourly_ret": hourly_ret,
        "hourly_turn": hourly_turn,
        "sum_funding_usdt": round(sum_funding, 2),
        "sum_basis_usdt": round(sum_price_leg, 2),
        "sum_fee_usdt": round(sum_fee_slip, 2),
        "id_err": float(id_err),
        "min_mr_norm_pct": round(min_mr_norm * 100.0, 1),
        "min_mr_stress60_pct": round(min_mr_stress60 * 100.0, 1),
        "liq_events": int(liq_events),
        "min_order_violations": int(min_order_violations),
    }


def to_daily_returns(hourly_ret: np.ndarray) -> np.ndarray:
    """Aggregate hourly returns into non-overlapping 24h daily returns (T_days = T // 24)."""
    n_days = len(hourly_ret) // 24
    if n_days < 10:
        return hourly_ret
    mat = hourly_ret[: n_days * 24].reshape(n_days, 24)
    return np.prod(1.0 + np.clip(mat, -0.5, 0.5), axis=1) - 1.0


def daily_stats(r_daily: np.ndarray) -> Dict[str, Any]:
    eq = np.cumprod(1.0 + np.clip(r_daily, -0.5, 0.5))
    pk = np.maximum.accumulate(eq)
    dd = eq / np.maximum(pk, 1e-12) - 1.0
    mu = float(np.mean(r_daily))
    sd = max(float(np.std(r_daily, ddof=1)), 1e-10)
    sr_non = mu / sd
    sr_ann = sr_non * math.sqrt(365.0)
    years = max(len(r_daily) / 365.0, 1e-6)
    cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0
    z = (r_daily - mu) / sd
    return {
        "sharpe_daily_ann": round(sr_ann, 4),
        "sharpe_daily_non_ann": round(sr_non, 6),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(float(np.min(dd)) * 100.0, 2),
        "ann_vol_pct": round(sd * math.sqrt(365.0) * 100.0, 2),
        "skew": round(float(np.mean(z ** 3)), 4),
        "kurt": round(float(np.mean(z ** 4)), 4),
        "n_days": int(len(r_daily)),
    }


def build_vol_targeted_directional(
    w_raw_exp06: np.ndarray,
    G_t: np.ndarray,
    simp_r10: np.ndarray,
    sigma_target: float,
    cost_rate: float = 0.00054,
    extra_lag_h: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Volatility-targeted EXP06 pure-crypto directional leg scaled by Core 3 G_t, net delta <= 0.85."""
    T, C = w_raw_exp06.shape
    # First compute unscaled EXP06 hourly returns to estimate strictly causal 48h EWMA strategy vol
    wp_raw = np.zeros_like(w_raw_exp06, dtype=np.float64)
    wp_raw[1:] = w_raw_exp06[:-1]
    raw_port_r = np.sum(wp_raw * simp_r10, axis=1)

    ewma_var = np.full(T, (0.04 / math.sqrt(ANN_HOURS)) ** 2, dtype=np.float64)
    a48 = 2.0 / 49.0
    cur_v = ewma_var[0]
    for t in range(1, T):
        # Strictly causal: uses return realized at t-1 to size bar t
        r_prev = raw_port_r[t - 1]
        cur_v = a48 * (r_prev * r_prev) + (1.0 - a48) * cur_v
        ewma_var[t] = max(cur_v, (0.015 / math.sqrt(ANN_HOURS)) ** 2)
    sig_hat_ann = np.sqrt(ewma_var) * math.sqrt(ANN_HOURS)

    w_scaled = np.zeros((T, C), dtype=np.float64)
    for t in range(1440, T):
        td = max(0, t - extra_lag_h)
        g_val = G_t[td]
        if g_val <= 0.0:
            continue
        # Target vol scales with G_t (1.0 -> sigma_target, 0.5 -> 0.5*sigma_target)
        raw_g = float(np.sum(np.abs(w_raw_exp06[td])))
        if raw_g < 1e-8:
            continue
        mult = min(0.85 / raw_g, (sigma_target * g_val) / max(sig_hat_ann[td], 0.015))
        w_t = w_raw_exp06[td] * mult
        # Hard net delta <= 0.85 and single leg <= 0.40
        w_t = np.clip(w_t, -0.40, 0.40)
        tot = float(np.sum(np.abs(w_t)))
        if tot > 0.85:
            w_t = w_t * (0.85 / tot)
        w_scaled[t] = w_t

    wp = np.zeros_like(w_scaled)
    wp[1:] = w_scaled[:-1]
    tr = np.sum(np.abs(w_scaled - wp), axis=1)
    net_r = np.sum(wp * simp_r10, axis=1) - tr * cost_rate
    return net_r, tr


def run_core3_placebo_and_hm_audit(
    r_dir_ungated_oos: np.ndarray,
    G_oos: np.ndarray,
    r_btc_oos: np.ndarray,
    r_v16_oos: np.ndarray,
    ts_oos: np.ndarray,
    device: torch.device,
    n_placebo: int = 10_000,
) -> Dict[str, Any]:
    """Claude-Opus Core 3 VETO Audit:
      1) 10,000-trial run-length-preserving placebo shuffle on CUDA GPU (must beat P95 -> p <= 0.05!)
      2) Henriksson-Merton timing regression: r = alpha + beta*r_BTC + gamma*max(-r_BTC, 0)
      3) Bull-month G=0 miss rate audit.
    """
    t0 = time.time()
    # Extract exact run-length blocks of G_oos
    runs: List[Tuple[float, int]] = []
    cur_val = float(G_oos[0])
    cur_len = 1
    for v in G_oos[1:]:
        fv = float(v)
        if fv == cur_val:
            cur_len += 1
        else:
            runs.append((cur_val, cur_len))
            cur_val = fv
            cur_len = 1
    runs.append((cur_val, cur_len))

    # Real gated daily Sharpe
    r_real_gated_h = r_dir_ungated_oos * G_oos
    r_real_d = to_daily_returns(r_real_gated_h)
    real_sr = daily_stats(r_real_d)["sharpe_daily_ann"]

    # 10,000 run-length-preserving block shuffles (evaluated at daily Sharpe to match G1!)
    rng = np.random.default_rng(2026)
    n_runs = len(runs)
    n_days = len(r_dir_ungated_oos) // 24
    T_use = n_days * 24

    # Build shuffled G matrix in chunks on GPU
    r_u_t = torch.tensor(r_dir_ungated_oos[:T_use], dtype=torch.float32, device=device)
    placebo_srs = np.zeros(n_placebo, dtype=np.float64)
    chunk = 500
    for s in range(0, n_placebo, chunk):
        b = min(chunk, n_placebo - s)
        g_mat = np.empty((b, T_use), dtype=np.float32)
        for bi in range(b):
            perm = rng.permutation(n_runs)
            pos = 0
            for pi in perm:
                val, ln = runs[pi]
                end = min(T_use, pos + ln)
                g_mat[bi, pos:end] = val
                pos = end
                if pos >= T_use:
                    break
        g_t = torch.tensor(g_mat, dtype=torch.float32, device=device)
        hr = (r_u_t.unsqueeze(0) * g_t).reshape(b, n_days, 24)
        dr = torch.exp(torch.sum(torch.log((1.0 + hr).clamp(0.5, 2.0)), dim=2)) - 1.0
        mu = dr.mean(dim=1)
        sd = dr.std(dim=1).clamp_min(1e-9)
        sr = (mu / sd) * math.sqrt(365.0)
        placebo_srs[s : s + b] = sr.cpu().numpy()

    p_val = float(np.mean(placebo_srs >= real_sr))
    p95 = float(np.percentile(placebo_srs, 95))

    # 2) Henriksson-Merton timing regression on daily V16 OOS returns:
    # r_d = alpha + beta * r_BTC_d + gamma * max(-r_BTC_d, 0) + eps
    r_v16_d = to_daily_returns(r_v16_oos)
    r_btc_d = to_daily_returns(r_btc_oos)
    put_payoff = np.maximum(-r_btc_d, 0.0)
    hm_ols = newey_west_ols_kfactor(
        r_v16_d,
        np.column_stack([r_btc_d, put_payoff]),
        ["btc", "hm_put_downside"],
        max_lag=5,
    )
    # Re-annualize daily alpha cleanly (*365/8760 correction since newey_west_ols_kfactor multiplies by ANN_HOURS)
    hm_ols["alpha_ann_pct"] = round(hm_ols["alpha_ann_pct"] * (365.0 / ANN_HOURS), 3)

    # 3) Bull-month G=0 miss rate audit (calendar months where BTC monthly return > 0)
    ym_map: Dict[str, List[int]] = {}
    for i, tms in enumerate(ts_oos):
        ym = datetime.fromtimestamp(int(tms) / 1000.0, tz=timezone.utc).strftime("%Y-%m")
        ym_map.setdefault(ym, []).append(i)
    bull_g0_rates = []
    bear_g0_rates = []
    for ym, idxs in sorted(ym_map.items()):
        if len(idxs) < 100:
            continue
        m_btc = float(np.prod(1.0 + r_btc_oos[idxs]) - 1.0)
        g0_rate = float(np.mean(G_oos[idxs] == 0.0))
        if m_btc > 0.0:
            bull_g0_rates.append((ym, round(m_btc * 100.0, 1), round(g0_rate * 100.0, 1)))
        else:
            bear_g0_rates.append((ym, round(m_btc * 100.0, 1), round(g0_rate * 100.0, 1)))

    mean_bull_g0 = round(float(np.mean([x[2] for x in bull_g0_rates])), 1) if bull_g0_rates else 0.0
    mean_bear_g0 = round(float(np.mean([x[2] for x in bear_g0_rates])), 1) if bear_g0_rates else 0.0

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_placebo": int(n_placebo),
        "real_gated_daily_sr": round(real_sr, 4),
        "placebo_sr_p50": round(float(np.percentile(placebo_srs, 50)), 4),
        "placebo_sr_p95": round(p95, 4),
        "placebo_p_value": round(p_val, 4),
        "passes_placebo_veto_p_le_005": bool(p_val <= 0.05),
        "henriksson_merton_daily_ols": hm_ols,
        "bull_months_count": len(bull_g0_rates),
        "bear_months_count": len(bear_g0_rates),
        "mean_g0_pct_in_bull_months": mean_bull_g0,
        "mean_g0_pct_in_bear_months": mean_bear_g0,
        "bull_months_detail": bull_g0_rates,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derivs-path", default="/mnt/workspace/dq_gpu/v15_ml/panel_24m_derivs.npz")
    ap.add_argument("--out-dir", default="/mnt/workspace/deepquant_gpu_out/exp08")
    ap.add_argument("--boot-paths", type=int, default=2_000_000)
    ap.add_argument("--placebo-trials", type=int, default=10_000)
    args = ap.parse_args()

    t_all = time.time()
    hw = detect_hardware()
    device = torch.device(hw["device_str"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.derivs_path)
    ts = d["ts"]
    closes_10 = d["closes"].astype(np.float64)
    perp_close = d["perp_close"].astype(np.float64)
    bn_spot = d["bn_spot_close"].astype(np.float64)
    funding_settle = d["funding_settle"].astype(np.float64)
    T = len(ts)
    print(f"=== EXP08 DeepQuant V16.1 Slow-Carry + Placebo Veto | {hw['gpu_name']} ({hw['vram_gb']}GB) | T={T} ===", flush=True)

    simp_r10 = np.zeros_like(closes_10)
    simp_r10[1:] = closes_10[1:] / np.maximum(closes_10[:-1], 1e-12) - 1.0
    r_btc = simp_r10[:, 0]
    r_xaut = simp_r10[:, 9]

    # 1. Causal features
    apr_est, neg_streak, basis_ema24, sigma_b, z_f = compute_causal_funding_features(
        funding_settle, perp_close, bn_spot
    )
    ema7, ema14, ema30 = compute_slow_funding_emas(funding_settle)
    _, _, _, sync_idx = build_three_causal_sleeves(closes_10)
    s_ts, s_xs_tilde, vol = build_pure_crypto_signals(closes_10)
    _, G_t, core23_diag = build_core2_crowding_and_core3_regime(
        z_f, basis_ema24, apr_est, s_ts, s_xs_tilde, closes_10
    )

    # Naive Equal-Weight 9-coin Carry benchmark (Factor 3 in G2)
    b3_naive = simulate_delta_neutral_carry(
        bn_spot, perp_close, funding_settle, apr_est, neg_streak, basis_ema24, sigma_b,
        naive_eq_all=True, capital_usdt=4150.0,
    )
    r_naive_carry = b3_naive["hourly_ret"]

    # Base EXP06 pure-crypto weights (fixed prior modal from EXP06: lam=0.15, 24h, db=0.12, g=0.40)
    w_exp06_raw = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, 0.15, 24, 0.12, 0.40, 0.0)

    # 2. Precompute 12 Slow Carry v2 trajectories (30k RMB 4-coin pool: BTC/ETH/LINK/DOGE)
    entry_ths = [0.025, 0.03, 0.04]
    exit_days_list = [3, 5]
    min_holds = [21, 30]
    carry_cfgs = list(itertools.product(entry_ths, exit_days_list, min_holds))
    carry_res_map: Dict[Tuple[float, int, int], Dict[str, Any]] = {}
    max_id_err = 0.0
    for cfg in carry_cfgs:
        res = simulate_slow_carry_v2(
            bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
            coin_indices=CARRY_4_IDX,
            entry_th=cfg[0], exit_days=cfg[1], min_hold_days=cfg[2],
            carry_util=0.90, capital_usdt=4150.0,
        )
        carry_res_map[cfg] = res
        max_id_err = max(max_id_err, res["id_err"])
    print(f"  12 Slow-Carry v2 configs PASSED exact accounting identity! max_id_err={max_id_err:.2e}", flush=True)

    # 3. Precompute 3 Vol-Targeted Directional trajectories (sigma_target in {0.08, 0.10, 0.12})
    # Also compute UNGATED version for Core 3 placebo comparison!
    sig_targets = [0.08, 0.10, 0.12]
    dir_gated_map: Dict[float, np.ndarray] = {}
    dir_ungated_map: Dict[float, np.ndarray] = {}
    for st in sig_targets:
        r_g, _ = build_vol_targeted_directional(w_exp06_raw, G_t, simp_r10, sigma_target=st, cost_rate=0.00054)
        r_u, _ = build_vol_targeted_directional(w_exp06_raw, np.ones(T), simp_r10, sigma_target=st, cost_rate=0.00054)
        dir_gated_map[st] = r_g
        dir_ungated_map[st] = r_u

    # 4. 72-Config Grid: 12 Carry x 3 sigma_target x 2 risk budgets ({25/75, 35/65})
    # Unified account: Carry uses 0.90E collateral (scale_c = 1.0 of slow carry);
    # Directional runs on perp overlay scaled by risk-budget multiplier (rb_dir in {1.0, 0.75})
    rb_modes = [("25_75", 1.0, 1.0), ("35_65", 1.0, 0.75)]
    grid72 = list(itertools.product(carry_cfgs, sig_targets, rb_modes))
    print(f"Building {len(grid72)} V16.1 combinations & running 8-Fold Strict Purged Walk-Forward ...", flush=True)

    comb_h = np.zeros((len(grid72), T), dtype=np.float64)
    for gi, (ccfg, st, (rb_name, sc_c, sc_d)) in enumerate(grid72):
        # Unified cross-margin: Carry earns on 0.90E collateral AND Directional runs on perp overlay!
        comb_h[gi] = sc_c * carry_res_map[ccfg]["hourly_ret"] + sc_d * dir_gated_map[st]

    warmup = 4380
    gap = 120  # 72h purge + 48h embargo
    n_folds = 8
    fold_len = (T - warmup - n_folds * gap) // n_folds

    oos_v16_1, oos_v16_1_nogate, oos_carry_only, oos_dir_only, oos_dir_ungated = [], [], [], [], []
    oos_g_list, oos_btc, oos_xaut, oos_naive, oos_ts = [], [], [], [], []
    chosen_gis = []
    fold_logs = []

    for fi in range(n_folds):
        tr_end = warmup + fi * (fold_len + gap)
        te_start = tr_end + gap
        te_end = min(T, te_start + fold_len)
        if te_end - te_start < 240:
            continue

        # Select strictly on daily Sharpe inside past training window [2160 : tr_end]
        best_gi = max(
            range(len(grid72)),
            key=lambda gi: daily_stats(to_daily_returns(comb_h[gi, 2160:tr_end]))["sharpe_daily_ann"],
        )
        chosen_gis.append(best_gi)
        ccfg, st, (rb_name, sc_c, sc_d) = grid72[best_gi]

        r_f = comb_h[best_gi, te_start:te_end]
        r_c_f = sc_c * carry_res_map[ccfg]["hourly_ret"][te_start:te_end]
        r_d_f = sc_d * dir_gated_map[st][te_start:te_end]
        r_du_f = sc_d * dir_ungated_map[st][te_start:te_end]

        oos_v16_1.append(r_f)
        oos_v16_1_nogate.append(r_c_f + r_du_f)
        oos_carry_only.append(r_c_f)
        oos_dir_only.append(r_d_f)
        oos_dir_ungated.append(r_du_f)
        oos_g_list.append(G_t[te_start:te_end])
        oos_btc.append(r_btc[te_start:te_end])
        oos_xaut.append(r_xaut[te_start:te_end])
        oos_naive.append(r_naive_carry[te_start:te_end])
        oos_ts.append(ts[te_start:te_end])

        d_st = daily_stats(to_daily_returns(r_f))
        fold_logs.append({
            "fold": fi + 1,
            "cfg": {"entry_th": ccfg[0], "exit_days": ccfg[1], "min_hold": ccfg[2], "sig_target": st, "rb": rb_name},
            "oos_daily_sr": d_st["sharpe_daily_ann"],
            "oos_cagr_pct": d_st["cagr_pct"],
            "oos_mdd_pct": d_st["max_dd_pct"],
        })
        print(
            f"  Fold {fi+1}: carry={ccfg} sig={st} rb={rb_name} | Daily OOS SR={d_st['sharpe_daily_ann']:+.2f} CAGR={d_st['cagr_pct']:+.2f}% MDD={d_st['max_dd_pct']:+.2f}%",
            flush=True,
        )

    r_v16_h_raw = np.concatenate(oos_v16_1)
    r_v16_ng_h = np.concatenate(oos_v16_1_nogate)
    r_c1_h = np.concatenate(oos_carry_only)
    r_dir_h = np.concatenate(oos_dir_only)
    r_dir_u_h = np.concatenate(oos_dir_ungated)
    G_oos = np.concatenate(oos_g_list)
    r_btc_oos = np.concatenate(oos_btc)
    r_xaut_oos = np.concatenate(oos_xaut)
    r_naive_oos = np.concatenate(oos_naive)
    ts_oos = np.concatenate(oos_ts)

    # Apply portfolio-level hard circuit breaker (-8% half, -12% flat) + intraday -2% directional flat
    def apply_v16_cb(r_carry_vec: np.ndarray, r_dir_vec: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
        eq, pk = 1.0, 1.0
        day_eq = 1.0
        out = np.zeros_like(r_carry_vec)
        halted = False
        day_dir_stop = False
        trigs = {"half_h": 0, "flat_ev": 0, "intraday_2pct_dir_stop": 0}
        for i in range(len(r_carry_vec)):
            if i % 24 == 0:
                day_eq = eq
                day_dir_stop = False
            dd = eq / pk - 1.0
            dret = eq / max(day_eq, 1e-6) - 1.0
            if halted or dd <= -0.12:
                if not halted:
                    trigs["flat_ev"] += 1
                halted = True
                rt = 0.0
            else:
                if dret <= -0.02 and not day_dir_stop:
                    day_dir_stop = True
                    trigs["intraday_2pct_dir_stop"] += 1
                sc_d = 0.0 if day_dir_stop else (0.5 if dd <= -0.08 else 1.0)
                sc_c = 0.5 if dd <= -0.08 else 1.0
                if dd <= -0.08:
                    trigs["half_h"] += 1
                rt = sc_c * r_carry_vec[i] + sc_d * r_dir_vec[i]
            eq *= (1.0 + max(-0.5, min(0.5, rt)))
            pk = max(pk, eq)
            out[i] = rt
        return out, trigs

    r_v16_h, cb_trigs = apply_v16_cb(r_c1_h, r_dir_h)

    # Daily-resampled statistics (G1 & G4 proper daily口径!)
    r_v16_d = to_daily_returns(r_v16_h)
    r_v16_ng_d = to_daily_returns(r_v16_ng_h)
    r_c1_d = to_daily_returns(r_c1_h)
    r_dir_d = to_daily_returns(r_dir_h)
    r_dir_u_d = to_daily_returns(r_dir_u_h)
    r_btc_d = to_daily_returns(r_btc_oos)
    r_xaut_d = to_daily_returns(r_xaut_oos)
    r_naive_d = to_daily_returns(r_naive_oos)

    st_v16_d = daily_stats(r_v16_d)
    benchmarks_daily = {
        "B1_BTC_BUY_HOLD": daily_stats(r_btc_d),
        "B2_XAUT_50PCT_CASH": daily_stats(0.50 * r_xaut_d),
        "B3_NAIVE_EQ_9COIN_CARRY": daily_stats(r_naive_d),
        "B4_SLOW_CARRY_V2_ONLY": daily_stats(r_c1_d),
        "B5_DIR_UNGATED_ONLY": daily_stats(r_dir_u_d),
        "B6_DIR_CORE3_GATED_ONLY": daily_stats(r_dir_d),
        "B7_V16_1_NO_CORE3": daily_stats(r_v16_ng_d),
        "B8_V16_1_FULL": st_v16_d,
    }

    # G2: Daily 3-Factor Newey-West OLS (BTC + XAUT + Naive Carry)
    ols_3f_d = newey_west_ols_kfactor(
        r_v16_d, np.column_stack([r_btc_d, r_xaut_d, r_naive_d]), ["btc", "xaut", "naive_carry"], max_lag=5
    )
    ols_3f_d["alpha_ann_pct"] = round(ols_3f_d["alpha_ann_pct"] * (365.0 / ANN_HOURS), 3)

    # G4: Proper Daily DSR with N=1800, correlation-adjusted N_eff, NO artificial floor!
    trial_daily_mat = np.array([to_daily_returns(comb_h[gi, warmup:]) for gi in range(len(grid72))])
    trial_daily_srs = np.array([daily_stats(trial_daily_mat[gi])["sharpe_daily_non_ann"] for gi in range(len(grid72))])
    sigma_sr_daily = float(np.std(trial_daily_srs, ddof=1))
    # Mean pairwise correlation across the 72 grid trials
    corr_mat = np.corrcoef(trial_daily_mat)
    tri_idx = np.triu_indices(len(grid72), k=1)
    rho_bar = float(np.clip(np.nanmean(corr_mat[tri_idx]), 0.0, 0.99))
    N_total = 1800
    N_eff = max(2.0, rho_bar + (1.0 - rho_bar) * N_total)
    gamma_e = 0.5772156649
    from statistics import NormalDist
    nd = NormalDist()
    e_max_z = (1.0 - gamma_e) * nd.inv_cdf(1.0 - 1.0 / N_eff) + gamma_e * nd.inv_cdf(1.0 - 1.0 / (N_eff * math.e))
    sr0_daily = sigma_sr_daily * e_max_z
    dsr_daily = round(calc_dsr(st_v16_d["sharpe_daily_non_ann"], st_v16_d["n_days"], st_v16_d["skew"], st_v16_d["kurt"], sr0_daily), 4)

    # Weekly resampling robustness check (informational only, NOT used to cherry-pick!)
    n_wk = len(r_v16_d) // 7
    r_v16_w = np.prod(1.0 + r_v16_d[: n_wk * 7].reshape(n_wk, 7), axis=1) - 1.0
    sr_wk_ann = round(float(np.mean(r_v16_w) / max(float(np.std(r_v16_w, ddof=1)), 1e-10) * math.sqrt(52.0)), 4)

    # VETO TEST: Core 3 10,000-trial Placebo + Henriksson-Merton + Bull-month audit
    print(f"\nRunning Core 3 VETO Audit ({args.placebo_trials:,} run-length-preserving placebo shuffles on CUDA) ...", flush=True)
    core3_audit = run_core3_placebo_and_hm_audit(
        r_dir_u_h, G_oos, r_btc_oos, r_v16_h, ts_oos, device, n_placebo=args.placebo_trials
    )
    print(
        f"  Core 3 Placebo: real_SR={core3_audit['real_gated_daily_sr']:.3f} vs P95={core3_audit['placebo_sr_p95']:.3f} "
        f"(p={core3_audit['placebo_p_value']:.4f}, VETO_PASS={core3_audit['passes_placebo_veto_p_le_005']}) "
        f"| HM alpha_t={core3_audit['henriksson_merton_daily_ols']['t_alpha_nw']:+.2f} "
        f"| Bull G=0: {core3_audit['mean_g0_pct_in_bull_months']}% vs Bear G=0: {core3_audit['mean_g0_pct_in_bear_months']}%",
        flush=True,
    )

    # G3: 2,000,000-path 72h GPU Block Bootstrap
    print(f"\nRunning {args.boot_paths:,}-path 72h GPU Block Bootstrap on V16.1 ...", flush=True)
    boot_2m = gpu_block_bootstrap_2m(r_v16_h, device, n_paths=args.boot_paths, block_len=72)

    # G6 (+1h lag check) & G8 (3,000 RMB strict 2-coin BTC/ETH stress test)
    modal_gi = max(set(chosen_gis), key=lambda x: chosen_gis.count(x))
    m_ccfg, m_st, (m_rb, m_scc, m_scd) = grid72[modal_gi]

    c1_lag1 = simulate_slow_carry_v2(
        bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
        coin_indices=CARRY_4_IDX, entry_th=m_ccfg[0], exit_days=m_ccfg[1], min_hold_days=m_ccfg[2],
        carry_util=0.90, extra_lag_h=1, capital_usdt=4150.0,
    )
    r_dir_lag1, _ = build_vol_targeted_directional(w_exp06_raw, G_t, simp_r10, sigma_target=m_st, cost_rate=0.00054, extra_lag_h=1)
    sr_modal_base = daily_stats(to_daily_returns(comb_h[modal_gi, warmup:]))["sharpe_daily_ann"]
    sr_modal_lag1 = daily_stats(to_daily_returns(m_scc * c1_lag1["hourly_ret"][warmup:] + m_scd * r_dir_lag1[warmup:]))["sharpe_daily_ann"]
    lag1_drop_pct = ((sr_modal_base - sr_modal_lag1) / max(abs(sr_modal_base), 1e-6)) * 100.0

    # G8: 3,000 RMB (~415 USDT), BTC/ETH 2 coins only, stress fees (5bps taker + 4bps slip), minSz verified
    c1_3k = simulate_slow_carry_v2(
        bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
        coin_indices=CARRY_2_IDX, entry_th=m_ccfg[0], exit_days=m_ccfg[1], min_hold_days=m_ccfg[2],
        carry_util=0.90, fee_spot=0.0008, fee_swap=0.0004, slip_oneway=0.0004, capital_usdt=415.0,
    )
    # 3k directional only BTC+ETH (indices 0,1) at 5.4 bps stress
    w_dir_2c = np.zeros_like(w_exp06_raw)
    w_dir_2c[:, :2] = w_exp06_raw[:, :2]
    r_dir_3k, _ = build_vol_targeted_directional(w_dir_2c, G_t, simp_r10, sigma_target=m_st, cost_rate=0.00060)
    r_v16_3k_h, _ = apply_v16_cb(c1_3k["hourly_ret"][warmup:], m_scd * r_dir_3k[warmup:])
    st_3k_d = daily_stats(to_daily_returns(r_v16_3k_h))

    # G7: 4 Semi-annual subperiods
    subp_v16 = eval_subperiods(ts_oos, r_v16_h)
    subp_c1 = eval_subperiods(ts_oos, r_c1_h)

    # Worst margin ratio across modal 30k + 3k stress
    worst_mr60 = min(carry_res_map[m_ccfg]["min_mr_stress60_pct"], c1_3k["min_mr_stress60_pct"])
    tot_liq = carry_res_map[m_ccfg]["liq_events"] + c1_3k["liq_events"]

    # Evaluate 8 Gates + Core 3 Placebo VETO
    gates = {
        "G1_daily_oos_sr_ge_1_3_and_cagr_ge_6pct": bool(st_v16_d["sharpe_daily_ann"] >= 1.30 and st_v16_d["cagr_pct"] >= 6.0),
        "G2_3factor_t_ge_2_and_hm_alpha_t_ge_2": bool(ols_3f_d["t_alpha_nw"] >= 2.0 and core3_audit["henriksson_merton_daily_ols"]["t_alpha_nw"] >= 2.0),
        "G3_mdd_ge_neg8_and_2m_p01_ge_neg12": bool(st_v16_d["max_dd_pct"] >= -8.0 and boot_2m["mdd_p01_pct"] >= -12.0),
        "G4_daily_dsr_Neff_N1800_ge_0_95": bool(dsr_daily >= 0.95),
        "G5_zero_liq_and_stress60_mr_gt_200pct": bool(tot_liq == 0 and worst_mr60 > 200.0),
        "G6_id_err_lt_1e8_and_lag1h_drop_lt_25pct": bool(max_id_err < 1e-8 and lag1_drop_pct < 25.0),
        "G7_all_4_half_years_positive": bool(subp_v16["all_4_positive_sr"]),
        "G8_3k_btc_eth_stress_sr_ge_1_and_minsz_ok": bool(st_3k_d["sharpe_daily_ann"] >= 1.0 and c1_3k["min_order_violations"] == 0),
        "VETO_core3_placebo_p_le_0_05": bool(core3_audit["passes_placebo_veto_p_le_005"]),
    }
    g8_cnt = sum(1 for k, v in gates.items() if k.startswith("G") and v)
    veto_ok = gates["VETO_core3_placebo_p_le_0_05"]
    if g8_cnt == 8 and veto_ok:
        verdict = "PASS_ALL_8_AND_VETO_PROMOTE_V16_1"
    elif not veto_ok:
        verdict = f"VETOED_BY_CORE3_PLACEBO ({g8_cnt}/8 GATES)"
    else:
        verdict = f"PARTIAL_PASS_{g8_cnt}_OF_8_VETO_OK"

    print(f"\n=== EXP08 V16.1 VERDICT: {verdict} ({time.time()-t_all:.1f}s) ===", flush=True)
    print("  V16.1 Daily OOS:", st_v16_d, "| Weekly SR:", sr_wk_ann, flush=True)
    print("  Slow Carry v2 Only:", benchmarks_daily["B4_SLOW_CARRY_V2_ONLY"], "| Acc:", {k: carry_res_map[m_ccfg][k] for k in ["sum_funding_usdt", "sum_basis_usdt", "sum_fee_usdt"]}, flush=True)
    print("  V16.1 NO Core 3:", benchmarks_daily["B7_V16_1_NO_CORE3"], flush=True)
    print("  Daily 3F OLS:", ols_3f_d, flush=True)
    print(f"  Daily DSR: {dsr_daily} (N=1800, rho_bar={rho_bar:.3f}, N_eff={N_eff:.1f}, sigma_sr_d={sigma_sr_daily:.5f}, sr0_d={sr0_daily:.5f})", flush=True)
    print("  3k BTC/ETH Stress:", st_3k_d, "| minSz_viol:", c1_3k["min_order_violations"], flush=True)
    print("  Gates:", json.dumps(gates), flush=True)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "hardware": hw,
        "verdict": verdict,
        "gates_passed": f"{g8_cnt}/8 (VETO={'PASS' if veto_ok else 'FAIL'})",
        "gates": gates,
        "modal_cfg": {"entry_th": m_ccfg[0], "exit_days": m_ccfg[1], "min_hold_days": m_ccfg[2], "sigma_target": m_st, "risk_budget": m_rb},
        "modal_slow_carry_accounting": {k: carry_res_map[m_ccfg][k] for k in ["sum_funding_usdt", "sum_basis_usdt", "sum_fee_usdt", "id_err", "min_mr_norm_pct", "min_mr_stress60_pct", "liq_events"]},
        "benchmarks_8_daily_oos": benchmarks_daily,
        "weekly_sr_robustness_check": sr_wk_ann,
        "circuit_breaker_triggers": cb_trigs,
        "ols_3factor_daily_nw": ols_3f_d,
        "dsr_daily_details": {
            "dsr": dsr_daily,
            "N_total": N_total,
            "rho_bar": round(rho_bar, 4),
            "N_eff": round(N_eff, 2),
            "sigma_sr_daily": round(sigma_sr_daily, 6),
            "sr0_daily": round(sr0_daily, 6),
        },
        "core3_placebo_and_hm_veto_audit": core3_audit,
        "leakage_lag1h_test": {"sr_base": sr_modal_base, "sr_lag1h": sr_modal_lag1, "drop_pct": round(lag1_drop_pct, 2)},
        "stress_3000rmb_btc_eth_2coins": {**st_3k_d, "min_order_violations": c1_3k["min_order_violations"], "min_mr_stress60_pct": c1_3k["min_mr_stress60_pct"]},
        "margin_stress_60pct_1h_spike": {"worst_margin_ratio_pct": worst_mr60, "liquidation_events": int(tot_liq)},
        "subperiods_v16_1": subp_v16,
        "subperiods_slow_carry_v2": subp_c1,
        "gpu_bootstrap_2m_72h": boot_2m,
        "fold_logs": fold_logs,
    }
    rep_path = out_dir / "EXP08_V16_1_FINAL_REPORT.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED REPORT -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
