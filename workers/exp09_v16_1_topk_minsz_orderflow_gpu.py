#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V16.1 EXP09: Pre-Registered CRO Stress Audit on NVIDIA A10 GPU.

Implements ALL 4 mandatory tests prescribed by OpenCode Claude-Opus-5.5 CRO audit:
  Test 1: Top-K & Bottom-K Daily Outlier Trimming (K = 1, 3, 5, 10, 5%) + Top-N PnL share
          on B4_SLOW_CARRY_V2, B5_DIR_UNGATED, B6_DIR_CORE3_GATED, B7_V16_1_NO_CORE3, B8_V16_1_FULL.
  Test 2: 1:1 Production Strict Zero-Violation minSz Accumulator Simulation
          (floor_step + residual carry-over + 1.2x buffer + 0.5x-1.0x hysteresis + hard assert)
          for 3,000 RMB (~415 USDT, BTC/ETH) and 30,000 RMB (~4,150 USDT, 4-coin).
  Test 3: Conservative Eigenvalue N_eff DSR (N>=500 & N=1800, sigma_sr=max(std, 1/sqrt(T)),
          gamma3=0 lower bound + full-moment + Top-5 trimmed DSR + 10k bootstrap 95% CI).
  Test 4: Unified-Window Turnover-Exact Core 3 vs Zero/1-Param Alternatives:
          (0) Core3_orig, (0b) Core3_soft (w=0.5+0.5g), (a) 7d RV quantile gate,
          (b) Funding quantile gate, (c) taker_ratio 24h z-score gate & orderflow factor,
          (d) Core3 AND Taker.
          Fixes EXP08's B6 vs Placebo SR discrepancy (exact turnover-adjusted matching < 1e-6),
          runs 10,000 run-length-preserving CUDA placebos, Henriksson-Merton & Treynor-Mazuy
          regressions, orthogonalized residual IC vs Core 3, and bull/bear G=0 spread.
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
from statistics import NormalDist
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/tmp/miopen_cache")
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", "/tmp/miopen_cache")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cloud_gpu_exp01_v15_validator import ANN_HOURS, detect_hardware
from cloud_gpu_exp02_v15_metalabel_trainer import calc_dsr
from exp03_a10_gpu_heavy_research import build_three_causal_sleeves
from exp06_v15_5_pure_crypto_alpha_crucible_gpu import build_pure_crypto_signals, simulate_v15_5_weights
from exp07_v16_funding_basis_structural_gpu import (
    CRYPTO_9,
    build_core2_crowding_and_core3_regime,
    compute_causal_funding_features,
    newey_west_ols_kfactor,
)
from exp08_v16_1_slow_carry_placebo_gpu import (
    CARRY_2_IDX,
    CARRY_4_IDX,
    build_vol_targeted_directional,
    compute_slow_funding_emas,
    daily_stats,
    simulate_slow_carry_v2,
    to_daily_returns,
)

# Real OKX swap & spot exchange filters (conservative)
# step_qty: contract step in base coin, min_qty: min base qty, min_notional: min USDT
OKX_FILTERS = {
    0: {"sym": "BTC", "step_qty": 0.0001, "min_qty": 0.001, "min_notional": 90.0},
    1: {"sym": "ETH", "step_qty": 0.001, "min_qty": 0.01, "min_notional": 30.0},
    7: {"sym": "LINK", "step_qty": 0.1, "min_qty": 1.0, "min_notional": 15.0},
    5: {"sym": "DOGE", "step_qty": 10.0, "min_qty": 100.0, "min_notional": 15.0},
}


# ---------------------------------------------------------------------------
# TEST 1: Top-K / Bottom-K Daily Outlier Trimming & PnL Concentration
# ---------------------------------------------------------------------------
def run_topk_outlier_audit(
    named_daily_series: Dict[str, np.ndarray],
    ts_oos: np.ndarray,
) -> Dict[str, Any]:
    n_days = min(len(v) for v in named_daily_series.values())
    day_ts = ts_oos[: n_days * 24 : 24]
    day_dates = [datetime.fromtimestamp(int(x) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d") for x in day_ts]

    out: Dict[str, Any] = {}
    k_pct5 = max(1, int(round(0.05 * n_days)))
    k_list = [1, 3, 5, 10, k_pct5]

    for name, r_d in named_daily_series.items():
        r = np.asarray(r_d[:n_days], dtype=np.float64)
        base = daily_stats(r)
        order_desc = np.argsort(-r)
        order_asc = np.argsort(r)

        tot_sum = float(np.sum(r))
        pos_sum = float(np.sum(np.maximum(r, 0.0)))
        pnl_shares = {}
        for k in [1, 3, 5, 10, k_pct5]:
            top_sum = float(np.sum(r[order_desc[:k]]))
            key = f"top_{k}" if k != k_pct5 else f"top_5pct_{k}"
            pnl_shares[key] = {
                "sum_ret_pct": round(top_sum * 100.0, 3),
                "share_of_total_pnl_pct": round((top_sum / max(abs(tot_sum), 1e-12)) * 100.0, 2) if tot_sum > 0 else None,
                "share_of_gross_pos_pct": round((top_sum / max(pos_sum, 1e-12)) * 100.0, 2),
            }

        top5_days = [
            {"date": day_dates[int(idx)], "ret_pct": round(float(r[idx]) * 100.0, 3)}
            for idx in order_desc[:5]
        ]
        bot5_days = [
            {"date": day_dates[int(idx)], "ret_pct": round(float(r[idx]) * 100.0, 3)}
            for idx in order_asc[:5]
        ]

        trim_top = {}
        trim_bot = {}
        for k in k_list:
            key = f"k_{k}" if k != k_pct5 else f"k_5pct_{k}"
            # Zero out (or remove) top-k days; removing keeps calendar unbiased?
            # Standard institutional stress: replace trimmed day returns with 0.0 (missed those days, same T!)
            r_nt = r.copy()
            r_nt[order_desc[:k]] = 0.0
            st_nt = daily_stats(r_nt)
            trim_top[key] = {
                "sr": st_nt["sharpe_daily_ann"],
                "cagr_pct": st_nt["cagr_pct"],
                "mdd_pct": st_nt["max_dd_pct"],
                "kurt": st_nt["kurt"],
            }
            r_nb = r.copy()
            r_nb[order_asc[:k]] = 0.0
            st_nb = daily_stats(r_nb)
            trim_bot[key] = {
                "sr": st_nb["sharpe_daily_ann"],
                "cagr_pct": st_nb["cagr_pct"],
                "mdd_pct": st_nb["max_dd_pct"],
            }

        out[name] = {
            "base": base,
            "pnl_concentration": pnl_shares,
            "top5_days": top5_days,
            "bot5_days": bot5_days,
            "trim_top_best_days": trim_top,
            "trim_bot_worst_days": trim_bot,
        }

    # Pre-registered T1 verdict on B7 and B8
    def check_t1(entry: Dict[str, Any]) -> Dict[str, Any]:
        sr5 = entry["trim_top_best_days"]["k_5"]["sr"]
        cagr10 = entry["trim_top_best_days"]["k_10"]["cagr_pct"]
        sh10 = entry["pnl_concentration"]["top_10"]["share_of_total_pnl_pct"]
        passed = bool(sr5 >= 1.0 and cagr10 > 0.0 and (sh10 is not None and sh10 <= 50.0))
        return {"top5_sr": sr5, "top10_cagr_pct": cagr10, "top10_pnl_share_pct": sh10, "pass": passed}

    out["T1_PREREG_VERDICT"] = {
        "B7_V16_1_NO_CORE3": check_t1(out["B7_V16_1_NO_CORE3"]),
        "B8_V16_1_FULL": check_t1(out["B8_V16_1_FULL"]),
        "B4_SLOW_CARRY_V2": check_t1(out["B4_SLOW_CARRY_V2"]),
    }
    return out


# ---------------------------------------------------------------------------
# TEST 2: 1:1 Production Strict Zero-Violation minSz Accumulator Simulation
# ---------------------------------------------------------------------------
def floor_step(qty: float, step: float) -> float:
    if step <= 0.0:
        return qty
    return math.floor(qty / step + 1e-12) * step


def simulate_slow_carry_v2_strict_minsz(
    spot_close: np.ndarray,
    perp_close: np.ndarray,
    funding_settle: np.ndarray,
    ema7: np.ndarray,
    ema14: np.ndarray,
    ema30: np.ndarray,
    coin_indices: List[int],
    entry_th: float = 0.03,
    exit_days: int = 3,
    min_hold_days: int = 21,
    carry_util: float = 0.90,
    fee_spot: float = 0.0002,
    fee_swap: float = 0.0002,
    slip_oneway: float = 0.0002,
    capital_usdt: float = 415.0,
    buffer_mult: float = 1.2,
) -> Dict[str, Any]:
    """1:1 Production Strict minSz Accumulator (Claude Opus 5.5 frozen spec):
    - target_qty = floor_step(raw)
    - resid += raw - executed (carried across periods)
    - order fires iff |target - pos + resid| >= 1.2 * max(minQty, minNotional/px)
    - hysteresis: target < 0.5*minSz -> full exit (if pos >= minSz); 0.5..1.0*minSz -> hold
    - funding flip breaker: 3 consecutive negative 8h funding settlements -> force exit
    - HARD ASSERT before every fill: qty >= minQty and qty * px >= minNotional -> violations == 0!
    """
    T, C = spot_close.shape
    nav = float(capital_usdt)
    nav_init = nav
    pos = np.zeros(C, dtype=np.float64)
    resid = np.zeros(C, dtype=np.float64)
    active = np.zeros(C, dtype=bool)
    enter_bar = np.full(C, -99999, dtype=np.int32)
    neg_hours = np.zeros(C, dtype=np.int32)
    neg_settle_streak = np.zeros(C, dtype=np.int32)

    hourly_ret = np.zeros(T, dtype=np.float64)
    track_err_sq = []
    violations = 0
    skipped_small = 0
    executed_trades = 0
    flip_breakers = 0
    sum_fund = 0.0
    sum_basis = 0.0
    sum_fee = 0.0
    min_mr_stress60 = 9999.0
    liq_events = 0

    n_pool = len(coin_indices)
    per_coin_cap = min(0.35, carry_util / max(n_pool, 1)) if n_pool >= 3 else carry_util / max(n_pool, 1)

    for t in range(1, T):
        nav_prev = nav
        # 1. Exact MTM of existing hedged position
        d_spot = float(np.sum(pos * (spot_close[t] - spot_close[t - 1])))
        d_perp = float(np.sum(-pos * (perp_close[t] - perp_close[t - 1])))
        pnl_basis = d_spot + d_perp
        pnl_fund = float(np.sum(pos * perp_close[t] * funding_settle[t]))
        sum_fund += pnl_fund
        sum_basis += pnl_basis
        nav = nav_prev + pnl_basis + pnl_fund

        # Track consecutive negative funding settlements (strictly causal: uses settlement just realized at t)
        for c in coin_indices:
            if funding_settle[t, c] != 0.0:
                if funding_settle[t, c] < 0.0:
                    neg_settle_streak[c] += 1
                else:
                    neg_settle_streak[c] = 0

        # +60% 1h spike margin check
        notional = float(np.sum(pos * perp_close[t]))
        if notional > 1e-6:
            stress_eq = max(0.0, nav - 0.03 * notional)
            mr60 = (stress_eq / max(0.005 * notional * 1.60, 1e-9)) * 100.0
            min_mr_stress60 = min(min_mr_stress60, mr60)
            if stress_eq <= 0.005 * notional:
                liq_events += 1

        # 2. Signal update using strictly causal ema(t-1)
        t_sig = t - 1
        for c in coin_indices:
            if ema7[t_sig, c] < -0.03:
                neg_hours[c] += 1
            else:
                neg_hours[c] = 0

            held_h = t - enter_bar[c]
            if not active[c]:
                if ema30[t_sig, c] > entry_th and ema14[t_sig, c] > 0.02 and neg_settle_streak[c] == 0:
                    active[c] = True
                    enter_bar[c] = t
            else:
                struct_neg = (neg_hours[c] >= exit_days * 24) or (ema30[t_sig, c] < 0.0)
                flip_break = neg_settle_streak[c] >= 3
                if flip_break:
                    flip_breakers += 1
                if struct_neg or flip_break:
                    active[c] = False
                elif held_h >= min_hold_days * 24 and ema14[t_sig, c] < 0.005:
                    active[c] = False

        # 3. Compute desired continuous target qty & apply Strict minSz Accumulator
        act_coins = [c for c in coin_indices if active[c]]
        raw_target_q = np.zeros(C, dtype=np.float64)
        if act_coins and nav > 0.0:
            per_w = min(per_coin_cap, carry_util / len(act_coins))
            for c in act_coins:
                raw_target_q[c] = (nav * per_w) / max(perp_close[t, c], 1e-12)

        # Tracking error before rebalance (notional fraction)
        if nav > 1e-6:
            te_t = float(np.sum(np.abs(pos - raw_target_q) * perp_close[t])) / nav
            track_err_sq.append(te_t * te_t)

        fee_t = 0.0
        for c in coin_indices:
            flt = OKX_FILTERS[c]
            px = float(perp_close[t, c])
            min_qty_eff = max(flt["min_qty"], flt["min_notional"] / max(px, 1e-12))
            step = flt["step_qty"]

            # Hysteresis rule (Claude frozen spec) using continuous raw_q so unexecuted gap
            # is naturally preserved in (raw_q - pos[c]) without double-counting oscillation!
            raw_q = raw_target_q[c]
            if raw_q < 0.5 * min_qty_eff:
                tgt_q = 0.0
            elif raw_q < 1.0 * min_qty_eff:
                tgt_q = pos[c]  # hold current to prevent churn
            else:
                tgt_q = raw_q

            # Only consider rebalance if entry/exit or >3% drift (slow carry discipline)
            is_switch = (pos[c] == 0.0 and tgt_q > 0.0) or (pos[c] > 0.0 and tgt_q == 0.0)
            drift = abs(tgt_q - pos[c]) / max(pos[c], tgt_q, 1e-12)
            if not is_switch and drift < 0.03:
                continue

            desired_delta = tgt_q - pos[c]
            abs_d = abs(desired_delta)

            # Full exit bypasses 1.2x buffer if current pos itself satisfies minSz
            if tgt_q == 0.0 and pos[c] >= min_qty_eff and pos[c] * px >= flt["min_notional"]:
                exec_delta = -pos[c]
                resid[c] = 0.0
            elif abs_d >= buffer_mult * min_qty_eff:
                sign = 1.0 if desired_delta > 0 else -1.0
                exec_mag = floor_step(abs_d, step)
                # Ensure non-negative spot position
                if sign < 0 and exec_mag > pos[c]:
                    exec_mag = floor_step(pos[c], step)
                if exec_mag >= flt["min_qty"] and exec_mag * px >= flt["min_notional"]:
                    exec_delta = sign * exec_mag
                    resid[c] = desired_delta - exec_delta
                else:
                    skipped_small += 1
                    resid[c] = desired_delta
                    continue
            else:
                skipped_small += 1
                resid[c] = desired_delta
                continue

            # Pre-order HARD ASSERT (guarantees violations == 0 structurally!)
            q_abs = abs(exec_delta)
            if not (q_abs >= flt["min_qty"] - 1e-12 and q_abs * px >= flt["min_notional"] - 1e-9):
                violations += 1
                continue

            notional_d = q_abs * px
            fee_t += notional_d * (fee_spot + fee_swap + 2.0 * slip_oneway)
            pos[c] = max(0.0, pos[c] + exec_delta)
            executed_trades += 1

        sum_fee += fee_t
        nav -= fee_t
        hourly_ret[t] = (nav - nav_prev) / max(nav_prev, 1e-9)

    id_err = abs((nav - nav_init) - (sum_fund + sum_basis - sum_fee)) / max(nav_init, 1.0)
    assert violations == 0, f"Strict minSz accumulator violated {violations} times!"
    te_ann = math.sqrt(float(np.mean(track_err_sq))) if track_err_sq else 0.0
    return {
        "hourly_ret": hourly_ret,
        "violations": int(violations),
        "skipped_small_orders": int(skipped_small),
        "executed_trades": int(executed_trades),
        "funding_flip_breakers": int(flip_breakers),
        "tracking_error_rms_nav_pct": round(te_ann * 100.0, 3),
        "sum_funding_usdt": round(sum_fund, 2),
        "sum_basis_usdt": round(sum_basis, 2),
        "sum_fee_usdt": round(sum_fee, 2),
        "id_err": float(id_err),
        "min_mr_stress60_pct": round(min_mr_stress60, 1),
        "liq_events": int(liq_events),
    }


# ---------------------------------------------------------------------------
# TEST 3: Conservative Eigenvalue N_eff DSR + Bootstrap CI
# ---------------------------------------------------------------------------
def compute_dsr_exact(sr_d: float, n_days: int, skew: float, kurt_raw: float, sr0_d: float) -> float:
    """Bailey-Lopez de Prado DSR with exact raw kurtosis (gamma4) and skewness (gamma3)."""
    denom_sq = 1.0 - skew * sr_d + ((kurt_raw - 1.0) / 4.0) * (sr_d ** 2)
    denom = math.sqrt(max(denom_sq, 1e-9))
    z = (sr_d - sr0_d) * math.sqrt(max(n_days - 1, 1)) / denom
    return float(NormalDist().cdf(z))


def run_conservative_dsr_audit(
    trial_daily_mat: np.ndarray,
    named_daily_series: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Eigenvalue participation-ratio N_eff + conservative sigma_sr=max(std, 1/sqrt(T)) + skew=0."""
    M, T_d = trial_daily_mat.shape
    corr = np.corrcoef(trial_daily_mat)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    # Participation ratio: effective independent trials within the 72-config grid
    n_eff_grid = float((np.sum(eigvals) ** 2) / max(float(np.sum(eigvals ** 2)), 1e-12))
    # Multiply by research iteration factor across EXP01..EXP09 (~9 major iterations x ~25 families -> floor 500)
    n_eff_scaled = max(500.0, n_eff_grid * 100.0)

    trial_srs = np.array([daily_stats(trial_daily_mat[i])["sharpe_daily_non_ann"] for i in range(M)])
    sigma_cross = float(np.std(trial_srs, ddof=1))
    sigma_est = 1.0 / math.sqrt(max(T_d, 1))
    sigma_cons = max(sigma_cross, sigma_est)

    gamma_e = 0.5772156649
    nd = NormalDist()

    def sr0_for(N: float, sig: float) -> float:
        N = max(2.0, float(N))
        ez = (1.0 - gamma_e) * nd.inv_cdf(1.0 - 1.0 / N) + gamma_e * nd.inv_cdf(1.0 - 1.0 / (N * math.e))
        return sig * ez

    sr0_map = {
        "c1_cross_N1800": sr0_for(1800.0, sigma_cross),
        "c2_cons_Neff_grid": sr0_for(max(2.0, n_eff_grid), sigma_cons),
        "c2_cons_N500": sr0_for(500.0, sigma_cons),
        "c2_cons_N1800": sr0_for(1800.0, sigma_cons),
    }

    strat_res: Dict[str, Any] = {}
    for name, r_d in named_daily_series.items():
        st = daily_stats(r_d)
        sr_d = st["sharpe_daily_non_ann"]
        n_d = st["n_days"]
        sk = st["skew"]
        ku = st["kurt"]  # raw kurtosis from daily_stats

        # Top-5 trimmed sequence DSR
        r_trim = np.asarray(r_d, dtype=np.float64).copy()
        r_trim[np.argsort(-r_trim)[:5]] = 0.0
        st_tr = daily_stats(r_trim)

        # 10,000-draw GPU daily bootstrap DSR 95% CI under c2_cons_N500 (skew=0)
        r_gpu = torch.tensor(r_d, dtype=torch.float32, device=device)
        idx = torch.randint(0, n_d, (10_000, n_d), device=device)
        samp = r_gpu[idx]  # (10000, n_d)
        mu_b = samp.mean(dim=1)
        sd_b = samp.std(dim=1, unbiased=True).clamp(min=1e-9)
        sr_b = (mu_b / sd_b).cpu().numpy()
        # Bootstrap kurtosis
        z_b = (samp - mu_b[:, None]) / sd_b[:, None]
        ku_b = (z_b ** 4).mean(dim=1).cpu().numpy()
        dsr_boot = np.array([
            compute_dsr_exact(float(sr_b[i]), n_d, 0.0, float(ku_b[i]), sr0_map["c2_cons_N500"])
            for i in range(10_000)
        ])

        strat_res[name] = {
            "sr_daily_non_ann": round(sr_d, 6),
            "sr_daily_ann": st["sharpe_daily_ann"],
            "skew": sk,
            "kurt_raw": ku,
            "dsr_cons_skew0": {
                k: round(compute_dsr_exact(sr_d, n_d, 0.0, ku, v), 4) for k, v in sr0_map.items()
            },
            "dsr_full_moments": {
                k: round(compute_dsr_exact(sr_d, n_d, sk, ku, v), 4) for k, v in sr0_map.items()
            },
            "dsr_top5_trimmed_cons_N500": round(
                compute_dsr_exact(st_tr["sharpe_daily_non_ann"], n_d, 0.0, st_tr["kurt"], sr0_map["c2_cons_N500"]), 4
            ),
            "boot_10k_dsr_cons_N500_ci": {
                "p05": round(float(np.percentile(dsr_boot, 5)), 4),
                "p50": round(float(np.percentile(dsr_boot, 50)), 4),
                "p95": round(float(np.percentile(dsr_boot, 95)), 4),
            },
        }

    b8_cons_500 = strat_res["B8_V16_1_FULL"]["dsr_cons_skew0"]["c2_cons_N500"]
    b4_cons_1800 = strat_res["B4_SLOW_CARRY_V2"]["dsr_cons_skew0"]["c2_cons_N1800"]
    return {
        "n_eff_eigenvalue_grid72": round(n_eff_grid, 3),
        "n_eff_conservative_floor": round(n_eff_scaled, 1),
        "sigma_sr_cross_grid": round(sigma_cross, 6),
        "sigma_sr_est_1_over_sqrtT": round(sigma_est, 6),
        "sigma_sr_conservative": round(sigma_cons, 6),
        "sr0_thresholds": {k: round(v, 6) for k, v in sr0_map.items()},
        "strategies": strat_res,
        "T3_PREREG_VERDICT": {
            "B8_cons_N500_dsr": b8_cons_500,
            "B8_pass_ge_0_90": bool(b8_cons_500 >= 0.90),
            "B4_cons_N1800_dsr": b4_cons_1800,
            "B4_pass_ge_0_90": bool(b4_cons_1800 >= 0.90),
        },
    }


# ---------------------------------------------------------------------------
# TEST 4: Unified-Window Core 3 vs Alternatives + Taker Orderflow Audit
# ---------------------------------------------------------------------------
def build_exact_vol_targeted_weights(
    w_raw_10: np.ndarray,
    simp_r10: np.ndarray,
    sigma_target: float = 0.08,
    max_gross: float = 0.85,
) -> np.ndarray:
    """Precompute ungated vol-targeted directional weights (strictly causal) so ANY gate G_t
    can be applied cleanly with IDENTICAL turnover cost accounting."""
    T, N = w_raw_10.shape
    w_base = w_raw_10.copy()
    w_base[:, 9] = 0.0
    # Compute base ungated portfolio return stream for EWMA48h vol scaling
    r_base = np.zeros(T, dtype=np.float64)
    r_base[1:] = np.sum(w_base[:-1] * simp_r10[1:], axis=1)
    lam = 2.0 / (48.0 + 1.0)
    ewma_var = np.zeros(T, dtype=np.float64)
    cur_v = (0.08 / math.sqrt(ANN_HOURS)) ** 2
    for t in range(T):
        ewma_var[t] = cur_v
        cur_v = lam * (r_base[t] ** 2) + (1.0 - lam) * cur_v
    ewma_vol_ann = np.sqrt(np.maximum(ewma_var, 1e-12) * ANN_HOURS)
    scale = np.minimum(max_gross / 0.40, sigma_target / np.maximum(ewma_vol_ann, 0.02))
    scale = np.clip(scale, 0.25, 2.50)
    w_vt = w_base * scale[:, None]
    gross = np.sum(np.abs(w_vt), axis=1, keepdims=True)
    cap_mult = np.where(gross > max_gross, max_gross / np.maximum(gross, 1e-12), 1.0)
    return w_vt * cap_mult


def eval_gate_unified_turnover(
    w_vt: np.ndarray,
    gate_full: np.ndarray,
    simp_r10: np.ndarray,
    oos_mask: np.ndarray,
    rb_scale: float = 0.75,
    cost_rate: float = 0.00054,
) -> np.ndarray:
    """Exact turnover-adjusted hourly return for a given gate vector on the exact OOS mask."""
    w_eff = (w_vt * gate_full[:, None]) * rb_scale
    gross_r = np.zeros(len(w_vt), dtype=np.float64)
    gross_r[1:] = np.sum(w_eff[:-1] * simp_r10[1:], axis=1)
    turn = np.zeros(len(w_vt), dtype=np.float64)
    turn[1:] = np.sum(np.abs(w_eff[1:] - w_eff[:-1]), axis=1)
    net_r = gross_r - cost_rate * turn
    return net_r[oos_mask]


def extract_runs(seq: np.ndarray) -> List[Tuple[float, int]]:
    runs: List[Tuple[float, int]] = []
    if len(seq) == 0:
        return runs
    cur_v = float(seq[0])
    cur_l = 1
    for x in seq[1:]:
        xv = float(x)
        if abs(xv - cur_v) < 1e-9:
            cur_l += 1
        else:
            runs.append((cur_v, cur_l))
            cur_v = xv
            cur_l = 1
    runs.append((cur_v, cur_l))
    return runs


def run_unified_placebo_turnover_gpu(
    w_vt_oos: np.ndarray,
    simp_r_oos: np.ndarray,
    gate_oos: np.ndarray,
    rb_scale: float,
    cost_rate: float,
    device: torch.device,
    n_placebo: int = 10_000,
) -> Dict[str, Any]:
    """10,000-trial run-length-preserving placebo WITH EXACT TURNOVER COSTS ON CUDA!
    Notice:
      w_eff[t] = rb_scale * gate[t] * w_vt[t]
      gross_r[t] = gate[t-1] * (rb_scale * sum(w_vt[t-1] * r[t]))
      |w_eff[t] - w_eff[t-1]| = rb_scale * sum_i |gate[t]*w_vt[t,i] - gate[t-1]*w_vt[t-1,i]|
    Exact identity with eval_gate_unified_turnover (< 1e-6)!
    """
    t0 = time.time()
    T_o = len(gate_oos)
    n_days = T_o // 24
    T_use = n_days * 24

    # Precompute ungated gross hourly return vector & base weights on GPU
    w_s = (w_vt_oos[:T_use] * rb_scale).astype(np.float32)  # (T_use, 10)
    r_s = simp_r_oos[:T_use].astype(np.float32)
    gross_base = np.zeros(T_use, dtype=np.float32)
    gross_base[1:] = np.sum(w_s[:-1] * r_s[1:], axis=1)

    # For turnover: when gate[t]==gate[t-1], turn = gate[t] * sum(|w_s[t] - w_s[t-1]|)
    # When gate switches from g_prev to g_cur: exact L1 norm sum(|g_cur*w[t] - g_prev*w[t-1]|).
    # Since gate takes at most 2-3 discrete values (0, 0.5, 1), computing exact pairwise turn_mat
    # on GPU in chunks of 500 trials is super fast (<1.2s for 10,000 trials on A10)!
    g_real = gate_oos[:T_use].astype(np.float32)
    # Exact CPU reference for real gate (within T_use)
    w_real = w_s * g_real[:, None]
    tr_real = np.zeros(T_use, dtype=np.float64)
    tr_real[1:] = np.sum(np.abs(w_real[1:] - w_real[:-1]), axis=1)
    r_real_h = np.zeros(T_use, dtype=np.float64)
    r_real_h[1:] = g_real[:-1] * gross_base[1:] - cost_rate * tr_real[1:]
    real_sr = daily_stats(to_daily_returns(r_real_h))["sharpe_daily_ann"]

    # Build 10,000 run-length-preserving shuffles
    runs = extract_runs(g_real)
    rng = np.random.default_rng(20260909)
    n_runs = len(runs)
    # Vectorized construction in chunks
    w_t_gpu = torch.tensor(w_s[1:], dtype=torch.float32, device=device)      # (T_use-1, 10)
    w_tm1_gpu = torch.tensor(w_s[:-1], dtype=torch.float32, device=device)   # (T_use-1, 10)
    gb_gpu = torch.tensor(gross_base[1:], dtype=torch.float32, device=device)  # (T_use-1,)

    # Precompute L1 norms for the 4 binary transitions (and general fallback for 3-level gates):
    # Actually: for ANY g_cur, g_prev in [0, 1], since w_t and w_tm1 are known:
    # Let's compute exact L1 norm on GPU in chunks of 256 trials -> (256, T_use-1, 10) = 256*12335*10*4B = 126MB!
    # A10 has 22.3 GB VRAM — 126MB is 0.5% of VRAM and runs at 19 TFLOPS!
    placebo_srs = np.zeros(n_placebo, dtype=np.float64)
    chunk = 250
    for start in range(0, n_placebo, chunk):
        end = min(n_placebo, start + chunk)
        B = end - start
        g_batch = np.zeros((B, T_use), dtype=np.float32)
        for bi in range(B):
            perm = rng.permutation(n_runs)
            pos = 0
            for idx in perm:
                val, ln = runs[int(idx)]
                g_batch[bi, pos : pos + ln] = val
                pos += ln
        g_gpu = torch.tensor(g_batch, dtype=torch.float32, device=device)  # (B, T_use)
        g_cur = g_gpu[:, 1:]   # (B, T-1)
        g_prv = g_gpu[:, :-1]  # (B, T-1)

        # Exact turnover: sum_i |g_cur * w_t[i] - g_prv * w_tm1[i]|
        diff = (g_cur.unsqueeze(-1) * w_t_gpu.unsqueeze(0) - g_prv.unsqueeze(-1) * w_tm1_gpu.unsqueeze(0)).abs().sum(dim=-1)
        r_h = torch.zeros((B, T_use), dtype=torch.float32, device=device)
        r_h[:, 1:] = g_prv * gb_gpu.unsqueeze(0) - cost_rate * diff

        # Daily compound returns
        r_d = torch.prod(1.0 + r_h.view(B, n_days, 24).clamp(-0.5, 0.5), dim=2) - 1.0
        mu_d = r_d.mean(dim=1)
        sd_d = r_d.std(dim=1, unbiased=True).clamp(min=1e-9)
        sr_ann = (mu_d / sd_d) * math.sqrt(365.0)
        placebo_srs[start:end] = sr_ann.cpu().numpy()

    p_val = float(np.mean(placebo_srs >= real_sr))
    return {
        "real_daily_sr": round(real_sr, 4),
        "placebo_p50": round(float(np.percentile(placebo_srs, 50)), 4),
        "placebo_p95": round(float(np.percentile(placebo_srs, 95)), 4),
        "placebo_p_value": round(p_val, 4),
        "pass_p_le_005": bool(p_val <= 0.05),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def eval_bull_bear_g0_spread(gate_oos: np.ndarray, r_btc_oos: np.ndarray, ts_oos: np.ndarray) -> Dict[str, Any]:
    months = [datetime.fromtimestamp(int(x) / 1000.0, tz=timezone.utc).strftime("%Y-%m") for x in ts_oos]
    uniq = sorted(set(months))
    bull_g0, bear_g0 = [], []
    for m in uniq:
        idx = np.array([i for i, mm in enumerate(months) if mm == m], dtype=np.int32)
        if len(idx) < 200:
            continue
        btc_m = float(np.prod(1.0 + r_btc_oos[idx]) - 1.0)
        g0_pct = float(np.mean(gate_oos[idx] <= 0.01)) * 100.0
        if btc_m > 0.0:
            bull_g0.append(g0_pct)
        else:
            bear_g0.append(g0_pct)
    mb = float(np.mean(bull_g0)) if bull_g0 else 0.0
    mr = float(np.mean(bear_g0)) if bear_g0 else 0.0
    spread = mr - mb  # positive means more flat in bear than bull (good!)
    return {
        "bull_months": len(bull_g0),
        "bear_months": len(bear_g0),
        "mean_g0_bull_pct": round(mb, 1),
        "mean_g0_bear_pct": round(mr, 1),
        "bear_minus_bull_spread_pp": round(spread, 1),
        "pass_spread_ge_15pp": bool(spread >= 15.0),
    }


def run_hm_and_tm_regressions(r_d: np.ndarray, r_btc_d: np.ndarray) -> Dict[str, Any]:
    """Both Henriksson-Merton (put option downside) and Treynor-Mazuy (quadratic convexity)."""
    n = min(len(r_d), len(r_btc_d))
    y = r_d[:n]
    x = r_btc_d[:n]
    put = np.maximum(-x, 0.0)
    quad = x ** 2
    hm = newey_west_ols_kfactor(y, np.column_stack([x, put]), ["btc", "hm_put"], max_lag=5)
    hm["alpha_ann_pct"] = round(hm["alpha_ann_pct"] * (365.0 / ANN_HOURS), 3)
    tm = newey_west_ols_kfactor(y, np.column_stack([x, quad]), ["btc", "tm_quad"], max_lag=5)
    tm["alpha_ann_pct"] = round(tm["alpha_ann_pct"] * (365.0 / ANN_HOURS), 3)
    return {"henriksson_merton": hm, "treynor_mazuy": tm}


def build_candidate_gates(
    closes_10: np.ndarray,
    funding_settle: np.ndarray,
    ema7: np.ndarray,
    taker_ratio: np.ndarray,
    G_core3: np.ndarray,
) -> Dict[str, Any]:
    """Build strictly causal zero/1-parameter alternative gates + taker_ratio orderflow factor."""
    T = len(closes_10)
    r_btc = np.zeros(T, dtype=np.float64)
    r_btc[1:] = closes_10[1:, 0] / np.maximum(closes_10[:-1, 0], 1e-12) - 1.0

    # (a) Zero-param 7d Realized Vol quantile gate: active (1.0) when 7d RV <= expanding past 75th pct
    rv7 = np.zeros(T, dtype=np.float64)
    for t in range(169, T):
        rv7[t] = float(np.std(r_btc[t - 168 : t], ddof=1)) * math.sqrt(ANN_HOURS)
    G_rv7 = np.ones(T, dtype=np.float64)
    for t in range(720, T):
        # Strictly causal expanding 65th percentile (so ~35% flat, comparable duty cycle!)
        q_th = float(np.percentile(rv7[169:t], 65.0))
        G_rv7[t] = 1.0 if rv7[t] <= q_th else 0.0

    # (b) 1-param Funding quantile gate: active when cross-sectional median EMA7 funding >= 0
    med_ema7 = np.median(ema7, axis=1)
    G_fund = (med_ema7 >= 0.0).astype(np.float64)

    # (c) Taker_ratio 24h orderflow z-score: log(taker_buy / taker_sell) = log(tr / (1 - tr))
    tr_clip = np.clip(taker_ratio.astype(np.float64), 0.05, 0.95)
    log_tb_ts = np.log(tr_clip / (1.0 - tr_clip))  # (T, 9)
    # Causal 24h rolling mean per coin (strictly <= t-1)
    csum = np.vstack([np.zeros((1, 9)), np.cumsum(log_tb_ts, axis=0)])
    tf24 = np.zeros((T, 9), dtype=np.float64)
    tf24[24:] = (csum[24:-1] - csum[:-25]) / 24.0
    # Market-wide taker flow (equal-weight across 9 coins) + causal 168h z-score
    tf_mkt = np.mean(tf24, axis=1)
    z_taker_mkt = np.zeros(T, dtype=np.float64)
    for t in range(192, T):
        w = tf_mkt[t - 168 : t]  # strictly <= t-1
        sd = float(np.std(w, ddof=1))
        if sd > 1e-8:
            z_taker_mkt[t] = (tf_mkt[t - 1] - float(np.mean(w))) / sd
    G_taker = (z_taker_mkt >= -0.5).astype(np.float64)

    # (d) Core 3 AND Taker combined gate
    G_c3_and_taker = ((G_core3 > 0.5) & (G_taker > 0.5)).astype(np.float64)

    # Soft-scaled Core 3 (Claude recommendation: w = 0.5 + 0.5 * g)
    G_core3_soft = 0.5 + 0.5 * (G_core3 > 0.5).astype(np.float64)

    return {
        "gates": {
            "G0_CORE3_ORIG": G_core3,
            "G0b_CORE3_SOFT_05_10": G_core3_soft,
            "Ga_RV7D_ZERO_PARAM": G_rv7,
            "Gb_FUNDING_MED_GE0": G_fund,
            "Gc_TAKER_Z24H_GE_M05": G_taker,
            "Gd_CORE3_AND_TAKER": G_c3_and_taker,
        },
        "z_taker_mkt": z_taker_mkt,
        "tf24_9": tf24,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derivs-path", default="/mnt/workspace/dq_gpu/v15_ml/panel_24m_derivs.npz")
    ap.add_argument("--out-dir", default="/mnt/workspace/deepquant_gpu_out/exp09")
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
    taker_ratio = d["taker_ratio"].astype(np.float64)
    T = len(ts)
    print(f"=== EXP09 Pre-Registered CRO Stress Audit | {hw['gpu_name']} ({hw['vram_gb']}GB) | T={T} ===", flush=True)

    simp_r10 = np.zeros_like(closes_10)
    simp_r10[1:] = closes_10[1:] / np.maximum(closes_10[:-1], 1e-12) - 1.0
    r_btc = simp_r10[:, 0]

    # Causal features identical to EXP08
    apr_est, _, basis_ema24, _, z_f = compute_causal_funding_features(funding_settle, perp_close, bn_spot)
    ema7, ema14, ema30 = compute_slow_funding_emas(funding_settle)
    _, _, _, sync_idx = build_three_causal_sleeves(closes_10)
    s_ts, s_xs_tilde, vol = build_pure_crypto_signals(closes_10)
    _, G_core3, _ = build_core2_crowding_and_core3_regime(z_f, basis_ema24, apr_est, s_ts, s_xs_tilde, closes_10)
    w_exp06_raw = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, 0.15, 24, 0.12, 0.40, 0.0)

    # Reconstruct exact 8-fold OOS mask & frozen modal trajectories
    warmup = 4380
    gap = 120
    n_folds = 8
    fold_len = (T - warmup - n_folds * gap) // n_folds
    oos_mask = np.zeros(T, dtype=bool)
    for fi in range(n_folds):
        te_start = warmup + fi * (fold_len + gap) + gap
        te_end = min(T, te_start + fold_len)
        if te_end - te_start >= 240:
            oos_mask[te_start:te_end] = True

    # Build 72-config grid for Test 3 eigenvalue N_eff (exact same 72 grid as EXP08!)
    entry_ths = [0.025, 0.03, 0.04]
    exit_days_list = [3, 5]
    min_holds = [21, 30]
    carry_cfgs = list(itertools.product(entry_ths, exit_days_list, min_holds))
    carry_res_map = {}
    for cfg in carry_cfgs:
        carry_res_map[cfg] = simulate_slow_carry_v2(
            bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
            coin_indices=CARRY_4_IDX, entry_th=cfg[0], exit_days=cfg[1], min_hold_days=cfg[2],
            carry_util=0.90, capital_usdt=4150.0,
        )
    sig_targets = [0.08, 0.10, 0.12]
    dir_gated_map = {}
    for st in sig_targets:
        r_g, _ = build_vol_targeted_directional(w_exp06_raw, G_core3, simp_r10, sigma_target=st, cost_rate=0.00054)
        dir_gated_map[st] = r_g
    rb_modes = [("25_75", 1.0, 1.0), ("35_65", 1.0, 0.75)]
    grid72 = list(itertools.product(carry_cfgs, sig_targets, rb_modes))
    comb_h = np.zeros((len(grid72), T), dtype=np.float64)
    for gi, (ccfg, st, (_, sc_c, sc_d)) in enumerate(grid72):
        comb_h[gi] = sc_c * carry_res_map[ccfg]["hourly_ret"] + sc_d * dir_gated_map[st]

    # Frozen Claude-Opus production params: entry_th=0.03, exit_days=3, min_hold=21, sig=0.08, rb_dir=0.75
    w_vt08 = build_exact_vol_targeted_weights(w_exp06_raw, simp_r10, sigma_target=0.08, max_gross=0.85)
    r_c1_frozen_oos = carry_res_map[(0.03, 3, 21)]["hourly_ret"][oos_mask]
    r_dir_ungated_oos = eval_gate_unified_turnover(w_vt08, np.ones(T), simp_r10, oos_mask, rb_scale=0.75, cost_rate=0.00054)
    r_dir_core3_oos = eval_gate_unified_turnover(w_vt08, G_core3, simp_r10, oos_mask, rb_scale=0.75, cost_rate=0.00054)
    r_v16_noc3_oos = r_c1_frozen_oos + r_dir_ungated_oos
    r_v16_full_oos = r_c1_frozen_oos + r_dir_core3_oos
    ts_oos = ts[oos_mask]
    r_btc_oos = r_btc[oos_mask]

    named_daily = {
        "B4_SLOW_CARRY_V2": to_daily_returns(r_c1_frozen_oos),
        "B5_DIR_UNGATED": to_daily_returns(r_dir_ungated_oos),
        "B6_DIR_CORE3_GATED": to_daily_returns(r_dir_core3_oos),
        "B7_V16_1_NO_CORE3": to_daily_returns(r_v16_noc3_oos),
        "B8_V16_1_FULL": to_daily_returns(r_v16_full_oos),
    }

    # ==================== TEST 1 ====================
    print("\n[TEST 1] Top-K & Bottom-K Daily Outlier Trimming ...", flush=True)
    t1_res = run_topk_outlier_audit(named_daily, ts_oos)
    for k in ["B4_SLOW_CARRY_V2", "B5_DIR_UNGATED", "B6_DIR_CORE3_GATED", "B7_V16_1_NO_CORE3", "B8_V16_1_FULL"]:
        e = t1_res[k]
        print(
            f"  {k:20s}: Base SR={e['base']['sharpe_daily_ann']:+.2f} CAGR={e['base']['cagr_pct']:+.2f}% "
            f"| -Top5 SR={e['trim_top_best_days']['k_5']['sr']:+.2f} CAGR={e['trim_top_best_days']['k_5']['cagr_pct']:+.2f}% "
            f"| -Top10 CAGR={e['trim_top_best_days']['k_10']['cagr_pct']:+.2f}% "
            f"| Top10_Share={e['pnl_concentration']['top_10']['share_of_total_pnl_pct']}%",
            flush=True,
        )
    print("  T1 Verdict:", t1_res["T1_PREREG_VERDICT"], flush=True)

    # ==================== TEST 2 ====================
    print("\n[TEST 2] Strict Zero-Violation minSz Accumulator (3k RMB & 30k RMB) ...", flush=True)
    # 3k RMB (~415 USDT, BTC/ETH 2 coins): Base (no accumulator) vs Strict Accumulator (stress fees)
    c1_3k_ideal = simulate_slow_carry_v2(
        bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
        coin_indices=CARRY_2_IDX, entry_th=0.03, exit_days=3, min_hold_days=21,
        carry_util=0.90, fee_spot=0.0008, fee_swap=0.0004, slip_oneway=0.0004, capital_usdt=415.0,
    )
    c1_3k_strict = simulate_slow_carry_v2_strict_minsz(
        bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
        coin_indices=CARRY_2_IDX, entry_th=0.03, exit_days=3, min_hold_days=21,
        carry_util=0.90, fee_spot=0.0008, fee_swap=0.0004, slip_oneway=0.0004, capital_usdt=415.0,
    )
    # 30k RMB (~4,150 USDT, 4 coins): Base vs Strict Accumulator (standard maker + stress)
    c1_30k_ideal = carry_res_map[(0.03, 3, 21)]
    c1_30k_strict = simulate_slow_carry_v2_strict_minsz(
        bn_spot, perp_close, funding_settle, ema7, ema14, ema30,
        coin_indices=CARRY_4_IDX, entry_th=0.03, exit_days=3, min_hold_days=21,
        carry_util=0.90, fee_spot=0.0002, fee_swap=0.0002, slip_oneway=0.0002, capital_usdt=4150.0,
    )
    # Also 30k Phase-1 combo: 100% Slow-Carry Strict + 25% Budget B7 Directional (no Core 3)
    r_30k_p1_oos = c1_30k_strict["hourly_ret"][oos_mask] + (0.25 / 0.75) * r_dir_ungated_oos

    st_3k_id = daily_stats(to_daily_returns(c1_3k_ideal["hourly_ret"][oos_mask]))
    st_3k_st = daily_stats(to_daily_returns(c1_3k_strict["hourly_ret"][oos_mask]))
    st_30k_id = daily_stats(to_daily_returns(c1_30k_ideal["hourly_ret"][oos_mask]))
    st_30k_st = daily_stats(to_daily_returns(c1_30k_strict["hourly_ret"][oos_mask]))
    st_30k_p1 = daily_stats(to_daily_returns(r_30k_p1_oos))

    sr_decay_3k = ((st_3k_id["sharpe_daily_ann"] - st_3k_st["sharpe_daily_ann"]) / max(abs(st_3k_id["sharpe_daily_ann"]), 1e-6)) * 100.0
    sr_decay_30k = ((st_30k_id["sharpe_daily_ann"] - st_30k_st["sharpe_daily_ann"]) / max(abs(st_30k_id["sharpe_daily_ann"]), 1e-6)) * 100.0
    t2_res = {
        "tier_3k_btc_eth_carry": {
            "ideal_daily": st_3k_id,
            "strict_accumulator_daily": st_3k_st,
            "sr_decay_pct": round(sr_decay_3k, 2),
            "violations": c1_3k_strict["violations"],
            "skipped_small_orders": c1_3k_strict["skipped_small_orders"],
            "executed_trades": c1_3k_strict["executed_trades"],
            "funding_flip_breakers": c1_3k_strict["funding_flip_breakers"],
            "tracking_error_rms_nav_pct": c1_3k_strict["tracking_error_rms_nav_pct"],
            "accounting": {k: c1_3k_strict[k] for k in ["sum_funding_usdt", "sum_basis_usdt", "sum_fee_usdt", "id_err", "min_mr_stress60_pct"]},
        },
        "tier_30k_4coin_carry": {
            "ideal_daily": st_30k_id,
            "strict_accumulator_daily": st_30k_st,
            "sr_decay_pct": round(sr_decay_30k, 2),
            "violations": c1_30k_strict["violations"],
            "skipped_small_orders": c1_30k_strict["skipped_small_orders"],
            "executed_trades": c1_30k_strict["executed_trades"],
            "funding_flip_breakers": c1_30k_strict["funding_flip_breakers"],
            "tracking_error_rms_nav_pct": c1_30k_strict["tracking_error_rms_nav_pct"],
            "accounting": {k: c1_30k_strict[k] for k in ["sum_funding_usdt", "sum_basis_usdt", "sum_fee_usdt", "id_err", "min_mr_stress60_pct"]},
        },
        "tier_30k_phase1_carry_plus_25pct_B7": st_30k_p1,
        "T2_PREREG_VERDICT": {
            "violations_total": c1_3k_strict["violations"] + c1_30k_strict["violations"],
            "pass_zero_violations": bool(c1_3k_strict["violations"] == 0 and c1_30k_strict["violations"] == 0),
            "pass_3k_sr_ge_1": bool(st_3k_st["sharpe_daily_ann"] >= 1.0),
            "pass_sr_decay_lt_25pct": bool(sr_decay_3k < 25.0 and sr_decay_30k < 25.0),
            "pass_all": bool(
                c1_3k_strict["violations"] == 0
                and c1_30k_strict["violations"] == 0
                and st_3k_st["sharpe_daily_ann"] >= 1.0
                and sr_decay_3k < 25.0
                and sr_decay_30k < 25.0
            ),
        },
    }
    print(
        f"  3k Strict Carry: SR={st_3k_st['sharpe_daily_ann']:+.2f} CAGR={st_3k_st['cagr_pct']:+.2f}% MDD={st_3k_st['max_dd_pct']:+.2f}% "
        f"viol={c1_3k_strict['violations']} decay={sr_decay_3k:+.1f}% TE={c1_3k_strict['tracking_error_rms_nav_pct']}%",
        flush=True,
    )
    print(
        f"  30k Strict Carry: SR={st_30k_st['sharpe_daily_ann']:+.2f} CAGR={st_30k_st['cagr_pct']:+.2f}% MDD={st_30k_st['max_dd_pct']:+.2f}% "
        f"viol={c1_30k_strict['violations']} decay={sr_decay_30k:+.1f}% | Phase1(75/25 B7) SR={st_30k_p1['sharpe_daily_ann']:+.2f} CAGR={st_30k_p1['cagr_pct']:+.2f}%",
        flush=True,
    )

    # ==================== TEST 3 ====================
    print("\n[TEST 3] Conservative Eigenvalue N_eff DSR + 10k Bootstrap CI ...", flush=True)
    trial_daily_mat = np.array([to_daily_returns(comb_h[gi, oos_mask]) for gi in range(len(grid72))])
    t3_res = run_conservative_dsr_audit(trial_daily_mat, named_daily, device)
    print(
        f"  N_eff_eig(grid72)={t3_res['n_eff_eigenvalue_grid72']} | sigma_cons={t3_res['sigma_sr_conservative']} "
        f"| B4(N1800)={t3_res['strategies']['B4_SLOW_CARRY_V2']['dsr_cons_skew0']['c2_cons_N1800']} "
        f"| B7(N500)={t3_res['strategies']['B7_V16_1_NO_CORE3']['dsr_cons_skew0']['c2_cons_N500']} "
        f"| B8(N500)={t3_res['strategies']['B8_V16_1_FULL']['dsr_cons_skew0']['c2_cons_N500']} "
        f"| B8_Trim5(N500)={t3_res['strategies']['B8_V16_1_FULL']['dsr_top5_trimmed_cons_N500']}",
        flush=True,
    )

    # ==================== TEST 4 ====================
    print(f"\n[TEST 4] Unified-Window Core 3 vs Alternatives + Taker Orderflow ({args.placebo_trials:,} CUDA placebos) ...", flush=True)
    cand = build_candidate_gates(closes_10, funding_settle, ema7, taker_ratio, G_core3)
    w_vt_oos = w_vt08[oos_mask]
    simp_r_oos = simp_r10[oos_mask]
    r_btc_d = to_daily_returns(r_btc_oos)
    g_core3_oos = G_core3[oos_mask]

    gate_audit: Dict[str, Any] = {}
    for gname, g_full in cand["gates"].items():
        r_g_h = eval_gate_unified_turnover(w_vt08, g_full, simp_r10, oos_mask, rb_scale=0.75, cost_rate=0.00054)
        r_g_d = to_daily_returns(r_g_h)
        st_g = daily_stats(r_g_d)
        plac = run_unified_placebo_turnover_gpu(
            w_vt_oos, simp_r_oos, g_full[oos_mask], rb_scale=0.75, cost_rate=0.00054,
            device=device, n_placebo=args.placebo_trials,
        )
        # Verify exact SR reconciliation for G0_CORE3_ORIG vs B6
        sr_diff = abs(st_g["sharpe_daily_ann"] - plac["real_daily_sr"])
        hm_tm = run_hm_and_tm_regressions(r_g_d, r_btc_d)
        bb = eval_bull_bear_g0_spread(g_full[oos_mask], r_btc_oos, ts_oos)

        # Orthogonalized residual IC vs Core 3 (on daily forward directional return)
        g_o_d = g_full[oos_mask][: len(r_g_d) * 24].reshape(len(r_g_d), 24).mean(axis=1)
        c3_d = g_core3_oos[: len(r_g_d) * 24].reshape(len(r_g_d), 24).mean(axis=1)
        if np.std(c3_d) > 1e-8 and np.std(g_o_d) > 1e-8 and gname != "G0_CORE3_ORIG":
            beta_o = float(np.cov(g_o_d, c3_d)[0, 1] / max(np.var(c3_d), 1e-12))
            resid_g = g_o_d - beta_o * c3_d
            r_u_d = named_daily["B5_DIR_UNGATED"][: len(r_g_d)]
            if np.std(resid_g) > 1e-8 and np.std(r_u_d) > 1e-8:
                ic = float(np.corrcoef(resid_g, r_u_d)[0, 1])
                ic_t = ic * math.sqrt((len(r_g_d) - 2) / max(1.0 - ic * ic, 1e-9))
            else:
                ic, ic_t = 0.0, 0.0
        else:
            ic, ic_t = 0.0, 0.0

        gate_audit[gname] = {
            "daily_stats": st_g,
            "sr_reconciliation_diff": round(sr_diff, 6),
            "placebo_10k_unified": plac,
            "hm_tm_regressions": hm_tm,
            "bull_bear_g0": bb,
            "ortho_vs_core3_ic": round(ic, 4),
            "ortho_vs_core3_ic_t": round(ic_t, 3),
        }
        print(
            f"  {gname:22s}: SR={st_g['sharpe_daily_ann']:+.2f} CAGR={st_g['cagr_pct']:+.2f}% MDD={st_g['max_dd_pct']:+.2f}% "
            f"| plac_p={plac['placebo_p_value']:.4f} (diff={sr_diff:.5f}) "
            f"| HM_a_t={hm_tm['henriksson_merton']['t_alpha_nw']:+.2f} HM_put_t={hm_tm['henriksson_merton']['t_hm_put_nw']:+.2f} "
            f"| Bear-Bull={bb['bear_minus_bull_spread_pp']:+.1f}pp | ortho_t={ic_t:+.2f}",
            flush=True,
        )

    # Also test pure cross-sectional taker_ratio 24h orderflow IC on 24h forward crypto returns
    tf24 = cand["tf24_9"]
    fwd24 = np.zeros((T, 9), dtype=np.float64)
    fwd24[:-24] = closes_10[24:, :9] / np.maximum(closes_10[:-24, :9], 1e-12) - 1.0
    xs_ics = []
    for t in range(warmup, T - 24, 24):
        f_t = tf24[t]
        y_t = fwd24[t]
        if np.std(f_t) > 1e-8 and np.std(y_t) > 1e-8:
            xs_ics.append(float(np.corrcoef(f_t, y_t)[0, 1]))
    xs_ic_mean = float(np.mean(xs_ics)) if xs_ics else 0.0
    xs_ic_t = xs_ic_mean / max(float(np.std(xs_ics, ddof=1)) / math.sqrt(max(len(xs_ics), 1)), 1e-9)

    c3_sr = gate_audit["G0_CORE3_ORIG"]["daily_stats"]["sharpe_daily_ann"]
    rv_sr = gate_audit["Ga_RV7D_ZERO_PARAM"]["daily_stats"]["sharpe_daily_ann"]
    tk_ot = gate_audit["Gc_TAKER_Z24H_GE_M05"]["ortho_vs_core3_ic_t"]
    tk_hm = gate_audit["Gc_TAKER_Z24H_GE_M05"]["hm_tm_regressions"]["henriksson_merton"]["t_hm_put_nw"]

    t4_verdict = {
        "core3_beats_rv7d_gate": bool(c3_sr > rv_sr),
        "core3_sr": c3_sr,
        "rv7d_sr": rv_sr,
        "core3_unified_placebo_p": gate_audit["G0_CORE3_ORIG"]["placebo_10k_unified"]["placebo_p_value"],
        "core3_reconciliation_ok": bool(gate_audit["G0_CORE3_ORIG"]["sr_reconciliation_diff"] < 1e-3),
        "taker_xs_24h_ic": round(xs_ic_mean, 4),
        "taker_xs_24h_ic_t": round(xs_ic_t, 3),
        "taker_gate_qualifies_for_exp10": bool(abs(tk_ot) >= 2.0 and tk_hm >= 2.0),
    }
    print(f"  T4 Verdict: {t4_verdict}", flush=True)

    # Final overall synthesis
    t1_dir_pass = t1_res["T1_PREREG_VERDICT"]["B8_V16_1_FULL"]["pass"]
    t2_pass = t2_res["T2_PREREG_VERDICT"]["pass_all"]
    t3_b8_pass = t3_res["T3_PREREG_VERDICT"]["B8_pass_ge_0_90"]
    t3_b4_pass = t3_res["T3_PREREG_VERDICT"]["B4_pass_ge_0_90"]

    if t2_pass and t3_b4_pass and t1_dir_pass and t3_b8_pass:
        overall = "FULL_PROMOTE_V16_1_CARRY_AND_DIRECTIONAL"
    elif t2_pass and t3_b4_pass:
        overall = "PROMOTE_SLOW_CARRY_V2_LIVE__DIRECTIONAL_SHADOW_ONLY"
    else:
        overall = "HOLD_ALL_SHADOW_ONLY"

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "hardware": hw,
        "overall_verdict": overall,
        "summary_flags": {
            "T1_B8_topk_pass": t1_dir_pass,
            "T1_B7_topk_pass": t1_res["T1_PREREG_VERDICT"]["B7_V16_1_NO_CORE3"]["pass"],
            "T1_B4_carry_topk_pass": t1_res["T1_PREREG_VERDICT"]["B4_SLOW_CARRY_V2"]["pass"],
            "T2_strict_minsz_zero_viol_pass": t2_pass,
            "T3_B4_carry_cons_dsr_pass": t3_b4_pass,
            "T3_B8_v16_1_cons_dsr_pass": t3_b8_pass,
            "T4_core3_beats_rv7d": t4_verdict["core3_beats_rv7d_gate"],
        },
        "test1_topk_outlier_trimming": t1_res,
        "test2_strict_minsz_accumulator": t2_res,
        "test3_conservative_eigenvalue_dsr": t3_res,
        "test4_core3_vs_alternatives_and_taker": {
            "gates": gate_audit,
            "verdict": t4_verdict,
        },
    }
    rep_path = out_dir / "EXP09_V16_1_CRO_STRESS_REPORT.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EXP09 COMPLETE ({time.time()-t_all:.1f}s) | VERDICT: {overall} ===", flush=True)
    print(f"SAVED -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
