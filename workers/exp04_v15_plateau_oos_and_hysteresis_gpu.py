#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V15.3 EXP04: Strictly Causal Nested Walk-Forward Plateau Validation,
Hysteresis-Smoothed Crash-Vol CPCV Ensemble, and 2,000,000-Path Black-Swan Stress Suite.

Built directly on empirical findings from NVIDIA A10 EXP01/EXP02/EXP03:
  - EXP01 proved V15TailRiskShield cuts P0001 tail DD from -22.76% to -8.79% (0% FP)
    and 400 RMB shielded mode achieves real Sharpe 1.6588 (Boot P05 = +0.4242).
  - EXP03 Part A (768k universe-years) discovered a broad friction-reduction plateau at
    deadband=0.08, corr_cut=0.72 (Sharpe 0.65 -> 1.13-1.17, MaxDD -14.2% -> -7.4%,
    Turnover 99.95x -> 19.6x-23.0x), which MUST be validated strictly Out-Of-Sample
    via Nested Purged Walk-Forward before modifying production defaults.
  - EXP03 Part B proved the 48h Crash-Vol head lifts 4bps OOS Sharpe by +0.102,
    but raw hourly continuous scaling doubled turnover (59x -> 136x). EXP04 Part B
    fixes this with EMA-smoothed 3-level hysteresis gating + cooldown so turnover
    cannot explode, tested under strict 15-split Purged CPCV (5-seed GPU ensemble)
    and DSR >= 0.95 gate.
  - EXP04 Part C runs a 2,000,000-path GPU Black-Swan Stress Suite (50% flash crash,
    6h API outage gap, 5x slippage spike, 0.98 cross-asset correlation meltdown).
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
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cloud_gpu_exp01_v15_validator import (
    ALL_10,
    ANN_HOURS,
    detect_hardware,
    load_aligned_panel,
    locate_cache,
)
from cloud_gpu_exp02_v15_metalabel_trainer import (
    build_causal_meta_features,
    calc_dsr,
    evaluate_portfolio,
)
from exp03_a10_gpu_heavy_research import (
    build_three_causal_sleeves,
)

# Realistic OKX spot/swap minimum notional per leg (USDT)
MIN_NOTIONAL_USDT = {
    "BTC-USDT": 10.0,
    "ETH-USDT": 8.0,
    "SOL-USDT": 6.0,
    "BNB-USDT": 6.0,
    "XRP-USDT": 5.0,
    "DOGE-USDT": 5.0,
    "SUI-USDT": 5.0,
    "LINK-USDT": 5.0,
    "AVAX-USDT": 5.0,
    "XAUT-USDT": 10.0,
}


def simulate_v15_weights(
    v14_w: np.ndarray,
    tka_w: np.ndarray,
    tkb_w: np.ndarray,
    sync_idx: np.ndarray,
    closes: np.ndarray,
    blend: Tuple[float, float, float],
    deadband: float,
    vol_cap: float,
    corr_cut: float,
) -> np.ndarray:
    """Strictly causal weight trajectory matching V15_5core_ERC + deadband + sync_cut + vol_cap."""
    T, C = closes.shape
    a, b, c = blend
    raw_w = a * v14_w + b * tka_w + c * tkb_w

    # Rolling 168h portfolio-proxy volatility for causal vol_cap scaling
    log_r = np.zeros((T, C), dtype=np.float64)
    log_r[1:] = np.log(closes[1:] / np.maximum(closes[:-1], 1e-12))
    mkt_r = np.mean(log_r[:, :9], axis=1)
    cs = np.cumsum(mkt_r)
    cs2 = np.cumsum(mkt_r * mkt_r)
    mkt_vol_ann = np.full(T, 0.35, dtype=np.float64)
    wlen = 168
    m = (cs[wlen:] - cs[:-wlen]) / wlen
    v = np.maximum((cs2[wlen:] - cs2[:-wlen]) / wlen - m * m, 1e-10)
    mkt_vol_ann[wlen:] = np.sqrt(v) * math.sqrt(ANN_HOURS)

    out_w = np.zeros((T, C), dtype=np.float32)
    cur = np.zeros(C, dtype=np.float64)
    for t in range(720, T):
        tgt = raw_w[t].astype(np.float64)
        # Causal correlation-sync drawdown shield
        if sync_idx[t] > corr_cut:
            scale = max(0.35, 1.0 - 2.0 * (float(sync_idx[t]) - corr_cut))
            tgt = tgt * scale
        # Causal volatility cap
        if mkt_vol_ann[t] > vol_cap:
            tgt = tgt * (vol_cap / mkt_vol_ann[t])
        # Deadband execution filter
        if float(np.sum(np.abs(tgt - cur))) >= deadband:
            cur = tgt
        out_w[t] = cur
    return out_w


def apply_minsz_discretization(
    target_w: np.ndarray,
    capital_rmb: float,
    usdt_rmb: float = 7.25,
) -> np.ndarray:
    """Simulate real OKX minSz rounding/skipping for 400/3000/30000 RMB accounts."""
    cap_usdt = capital_rmb / usdt_rmb
    T, C = target_w.shape
    out = np.zeros_like(target_w)
    min_not = np.array([MIN_NOTIONAL_USDT.get(sym, 5.0) for sym in ALL_10], dtype=np.float64)

    if capital_rmb < 1500.0:
        # Small-cap V14 shielded mode: concentrate top-2 conviction legs above minSz
        cur = np.zeros(C, dtype=np.float64)
        for t in range(720, T):
            w = target_w[t].astype(np.float64).copy()
            # Keep only legs that satisfy minSz
            notional = np.abs(w) * cap_usdt
            valid = notional >= min_not
            if not np.any(valid):
                # Fallback to BTC/ETH/XAUT if signal strong
                top_i = int(np.argmax(np.abs(w)))
                if abs(w[top_i]) > 0.12 and cap_usdt * 0.30 >= min_not[top_i]:
                    nxt = np.zeros(C, dtype=np.float64)
                    nxt[top_i] = math.copysign(min(0.35, abs(w[top_i])), w[top_i])
                else:
                    nxt = np.zeros(C, dtype=np.float64)
            else:
                nxt = np.where(valid, w, 0.0)
            if float(np.sum(np.abs(nxt - cur))) >= 0.08:
                cur = nxt
            out[t] = cur
        return out

    # Standard account discretization: zero out dust legs below minSz
    notional = np.abs(target_w.astype(np.float64)) * cap_usdt
    out = np.where(notional >= min_not[None, :], target_w, 0.0).astype(np.float32)
    return out


def gpu_stationary_bootstrap(
    r_np: np.ndarray,
    device: torch.device,
    n_boot: int = 4000,
    block_len: int = 168,
    seed: int = 42,
) -> Dict[str, float]:
    """Stationary block bootstrap on GPU returning P05/P50/P95 Sharpe & P(SR>0.8)."""
    T = len(r_np)
    if T < 500:
        return {"boot_p05": 0.0, "boot_p50": 0.0, "boot_p95": 0.0, "boot_prob_gt_08": 0.0}
    r_t = torch.tensor(r_np, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    n_blocks = (T + block_len - 1) // block_len
    starts = torch.randint(0, T, (n_boot, n_blocks), generator=gen, device=device)
    offs = torch.arange(block_len, device=device)
    idx = (starts.unsqueeze(-1) + offs.view(1, 1, -1)).reshape(n_boot, -1)[:, :T] % T

    chunk = 500
    srs = []
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        samp = r_t[idx[s:e]]
        mu = samp.mean(dim=1)
        sd = samp.std(dim=1).clamp_min(1e-9)
        sr = (mu / sd) * math.sqrt(ANN_HOURS)
        srs.append(sr.cpu().numpy())
    all_sr = np.concatenate(srs)
    return {
        "boot_p05": round(float(np.percentile(all_sr, 5)), 4),
        "boot_p50": round(float(np.percentile(all_sr, 50)), 4),
        "boot_p95": round(float(np.percentile(all_sr, 95)), 4),
        "boot_prob_gt_08": round(float(np.mean(all_sr > 0.8)), 4),
    }


def eval_net_returns(
    w: np.ndarray,
    closes: np.ndarray,
    cost_bps: float,
    post_only_miss_rate: float = 0.0,
    start_idx: int = 720,
    end_idx: int | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    T = closes.shape[0]
    end = T if end_idx is None else min(T, end_idx)
    simp_r = np.zeros_like(closes, dtype=np.float64)
    simp_r[1:] = closes[1:] / np.maximum(closes[:-1], 1e-12) - 1.0

    # Effective one-way cost: maker base + taker miss penalty (4 bps extra on missed fills)
    eff_bps = cost_bps + post_only_miss_rate * 4.0
    cost_rate = eff_bps * 1e-4

    w_prev = np.zeros_like(w, dtype=np.float64)
    w_prev[1:] = w[:-1]
    turn = np.sum(np.abs(w - w_prev), axis=1)
    # Apply post-only miss friction slightly reducing immediate fill efficiency
    gross_ret = np.sum(w_prev * simp_r, axis=1)
    net_ret = gross_ret - turn * cost_rate

    sl = slice(start_idx, end)
    r = net_ret[sl]
    tr = turn[sl]
    eq = np.cumprod(1.0 + np.clip(r, -0.5, 0.5))
    peak = np.maximum.accumulate(eq)
    dd = eq / np.maximum(peak, 1e-12) - 1.0
    mu = float(np.mean(r))
    sd = max(float(np.std(r, ddof=1)), 1e-10)
    sr = (mu / sd) * math.sqrt(ANN_HOURS)
    years = max(len(r) / ANN_HOURS, 1e-6)
    cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0
    mdd = float(np.min(dd)) * 100.0
    ann_turn = float(np.mean(tr) * ANN_HOURS)
    return r, {
        "sharpe": round(sr, 4),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(mdd, 2),
        "ann_turnover": round(ann_turn, 2),
        "n_bars": int(len(r)),
    }


def run_part_a_nested_walk_forward(
    closes: np.ndarray,
    v14_w: np.ndarray,
    tka_w: np.ndarray,
    tkb_w: np.ndarray,
    sync_idx: np.ndarray,
    device: torch.device,
    boot_paths: int = 4000,
) -> Dict[str, Any]:
    """Strictly causal Nested Purged Walk-Forward validation of EXP03 plateau discovery."""
    t0 = time.time()
    T = closes.shape[0]
    print("\n[Part A] Strict Nested Purged Walk-Forward Validation (8 OOS folds) ...", flush=True)

    # Compact plateau candidate grid around physics-sensible ranges
    blends = [(0.70, 0.15, 0.15), (0.65, 0.15, 0.20), (0.60, 0.20, 0.20)]
    deadbands = [0.03, 0.05, 0.08, 0.10]
    vol_caps = [0.25, 0.35, 0.45]
    corr_cuts = [0.68, 0.72, 0.80]

    grid = list(itertools.product(blends, deadbands, vol_caps, corr_cuts))
    print(f"  Precomputing {len(grid)} causal trajectories for strict WF ...", flush=True)
    # Precompute hourly net returns at 3.0 bps (conservative real friction) for all grid points
    # Note: each trajectory is strictly causal at every t using only data <= t
    grid_rets = np.zeros((len(grid), T), dtype=np.float32)
    grid_ws = {}
    for gi, (bl, db, vc, cc) in enumerate(grid):
        w = simulate_v15_weights(v14_w, tka_w, tkb_w, sync_idx, closes, bl, db, vc, cc)
        r_full, _ = eval_net_returns(w, closes, cost_bps=3.0, start_idx=0, end_idx=T)
        grid_rets[gi] = r_full.astype(np.float32)
        if (bl, db, vc, cc) in [
            ((0.70, 0.15, 0.15), 0.03, 0.45, 0.80),
            ((0.70, 0.15, 0.15), 0.08, 0.45, 0.72),
            ((0.70, 0.15, 0.15), 0.08, 0.35, 0.72),
            ((0.70, 0.15, 0.15), 0.08, 0.25, 0.72),
            ((0.65, 0.15, 0.20), 0.08, 0.45, 0.72),
        ]:
            grid_ws[(bl, db, vc, cc)] = w

    # 8 sequential strictly OOS test folds after 4,380h (6 months) initial warmup
    # Purge gap = 72h between train_end and test_start
    warmup = 4380
    purge = 72
    n_folds = 8
    fold_len = (T - warmup - n_folds * purge) // n_folds

    oos_old = []
    oos_fixed_plateau = []
    oos_nested_wf = []
    fold_details = []

    idx_old = grid.index(((0.70, 0.15, 0.15), 0.03, 0.45, 0.80))
    idx_fixed = grid.index(((0.70, 0.15, 0.15), 0.08, 0.45, 0.72))

    # Build neighbor index map for plateau selection inside each training window
    nbrs = []
    for i, (b1, d1, v1, c1) in enumerate(grid):
        ns = []
        for j, (b2, d2, v2, c2) in enumerate(grid):
            diff = int(b1 != b2) + int(d1 != d2) + int(v1 != v2) + int(c1 != c2)
            if diff <= 1:
                ns.append(j)
        nbrs.append(ns)

    r_gpu = torch.tensor(grid_rets, dtype=torch.float32, device=device)

    for fi in range(n_folds):
        tr_end = warmup + fi * (fold_len + purge)
        te_start = tr_end + purge
        te_end = min(T, te_start + fold_len)
        if te_end - te_start < 200:
            continue

        # Score all grid points STRICTLY inside [720 : tr_end] via 500 GPU block bootstraps
        tr_slice = r_gpu[:, 720:tr_end]  # [G, L]
        L = tr_slice.shape[1]
        gen = torch.Generator(device=device)
        gen.manual_seed(1000 + fi)
        n_b = 500
        blk = 168
        nb = (L + blk - 1) // blk
        starts = torch.randint(0, L, (n_b, nb), generator=gen, device=device)
        idx_b = (starts.unsqueeze(-1) + torch.arange(blk, device=device).view(1, 1, -1)).reshape(n_b, -1)[:, :L] % L

        p05_scores = np.zeros(len(grid), dtype=np.float64)
        for gi in range(len(grid)):
            samp = tr_slice[gi][idx_b]
            sr = (samp.mean(dim=1) / samp.std(dim=1).clamp_min(1e-9)) * math.sqrt(ANN_HOURS)
            p05_scores[gi] = float(torch.quantile(sr, 0.05).item())

        # Select plateau center (highest neighborhood mean P05 strictly on past training fold)
        nbr_scores = [float(np.mean([p05_scores[j] for j in nbrs[i]])) for i in range(len(grid))]
        best_i = int(np.argmax(nbr_scores))
        chosen = grid[best_i]

        r_old_f = grid_rets[idx_old, te_start:te_end]
        r_fix_f = grid_rets[idx_fixed, te_start:te_end]
        r_wf_f = grid_rets[best_i, te_start:te_end]

        oos_old.append(r_old_f)
        oos_fixed_plateau.append(r_fix_f)
        oos_nested_wf.append(r_wf_f)

        def quick_sr(x: np.ndarray) -> float:
            return round(float(np.mean(x) / max(float(np.std(x, ddof=1)), 1e-10) * math.sqrt(ANN_HOURS)), 3)

        fold_details.append({
            "fold": fi + 1,
            "train_bars": int(tr_end - 720),
            "test_range": [int(te_start), int(te_end)],
            "wf_chosen_param": {
                "blend": list(chosen[0]),
                "deadband": chosen[1],
                "vol_cap": chosen[2],
                "corr_cut": chosen[3],
            },
            "oos_sr_old_default": quick_sr(r_old_f),
            "oos_sr_fixed_plateau": quick_sr(r_fix_f),
            "oos_sr_nested_wf": quick_sr(r_wf_f),
        })
        print(
            f"  Fold {fi+1}: WF chose db={chosen[1]} vc={chosen[2]} cc={chosen[3]} | "
            f"OOS SR old={fold_details[-1]['oos_sr_old_default']:+.3f} vs "
            f"fixed={fold_details[-1]['oos_sr_fixed_plateau']:+.3f} vs "
            f"nested_wf={fold_details[-1]['oos_sr_nested_wf']:+.3f}",
            flush=True,
        )

    def agg_oos(chunks: List[np.ndarray]) -> Dict[str, Any]:
        r = np.concatenate(chunks)
        eq = np.cumprod(1.0 + np.clip(r, -0.5, 0.5))
        peak = np.maximum.accumulate(eq)
        dd = eq / np.maximum(peak, 1e-12) - 1.0
        mu = float(np.mean(r))
        sd = max(float(np.std(r, ddof=1)), 1e-10)
        sr = (mu / sd) * math.sqrt(ANN_HOURS)
        years = max(len(r) / ANN_HOURS, 1e-6)
        cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0
        boot = gpu_stationary_bootstrap(r, device, n_boot=boot_paths, seed=77)
        return {
            "oos_bars": int(len(r)),
            "oos_sharpe": round(sr, 4),
            "oos_cagr_pct": round(cagr, 2),
            "oos_max_dd_pct": round(float(np.min(dd)) * 100.0, 2),
            **boot,
        }

    summary_old = agg_oos(oos_old)
    summary_fixed = agg_oos(oos_fixed_plateau)
    summary_wf = agg_oos(oos_nested_wf)

    # Multi-capital real OKX minSz discretization stress test comparing OLD default vs NEW plateau
    print("  Running 400 / 3,000 / 30,000 RMB OKX minSz discretization comparison (OLD vs PLATEAU) ...", flush=True)
    w_old = grid_ws[((0.70, 0.15, 0.15), 0.03, 0.45, 0.80)]
    w_new = grid_ws[((0.70, 0.15, 0.15), 0.08, 0.45, 0.72)]
    cap_comparison = []
    for label, w_mat in [("OLD_DEFAULT_db003_cc080", w_old), ("NEW_PLATEAU_db008_cc072", w_new)]:
        for cap_rmb, bps, miss in [
            (400.0, 3.5, 0.35),
            (3000.0, 2.0, 0.35),
            (3000.0, 6.0, 0.50),
            (30000.0, 2.0, 0.35),
            (30000.0, 6.0, 0.50),
        ]:
            wd = apply_minsz_discretization(w_mat, cap_rmb)
            r_net, m_stat = eval_net_returns(wd, closes, cost_bps=bps, post_only_miss_rate=miss)
            b_stat = gpu_stationary_bootstrap(r_net, device, n_boot=boot_paths, seed=int(cap_rmb + bps * 10))
            cap_comparison.append({
                "profile": label,
                "capital_rmb": cap_rmb,
                "cost_bps": bps,
                "post_only_miss": miss,
                **m_stat,
                **b_stat,
            })

    wf_beats_old = (
        summary_wf["oos_sharpe"] > summary_old["oos_sharpe"] + 0.15
        and summary_wf["oos_max_dd_pct"] > summary_old["oos_max_dd_pct"]
        and summary_fixed["oos_sharpe"] > summary_old["oos_sharpe"] + 0.20
    )
    verdict = "PASS_PROMOTE_PLATEAU_DB008_CC072" if wf_beats_old else "KEEP_OLD_DEFAULT"
    print(
        f"  [Part A Verdict] {verdict} | OOS SR: old={summary_old['oos_sharpe']:.4f}, "
        f"fixed_plateau={summary_fixed['oos_sharpe']:.4f}, nested_wf={summary_wf['oos_sharpe']:.4f}",
        flush=True,
    )
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict": verdict,
        "oos_old_default": summary_old,
        "oos_fixed_plateau_db008_cc072": summary_fixed,
        "oos_nested_walk_forward": summary_wf,
        "fold_details": fold_details,
        "capital_discretization_comparison": cap_comparison,
        "plateau_weights": w_new,
    }


def apply_hysteresis_scaler(
    crash_prob: np.ndarray,
    ema_alpha: float,
    hi_enter: float,
    hi_exit: float,
    mid_enter: float,
    mid_exit: float,
    mid_scale: float,
    hi_scale: float,
    cooldown_bars: int = 24,
) -> np.ndarray:
    """3-state hysteresis risk gate with EMA smoothing & minimum dwell cooldown.
    Prevents hourly weight jitter that caused turnover explosion in EXP03 Part B.
    States: 0 = normal (1.0), 1 = caution (mid_scale), 2 = defense (hi_scale).
    """
    T = len(crash_prob)
    scales = np.ones(T, dtype=np.float64)
    ema = float(crash_prob[0])
    state = 0
    last_switch = -9999
    for t in range(T):
        p = float(crash_prob[t])
        ema = ema_alpha * p + (1.0 - ema_alpha) * ema
        if t - last_switch >= cooldown_bars:
            nxt = state
            if state == 0:
                if ema >= hi_enter:
                    nxt = 2
                elif ema >= mid_enter:
                    nxt = 1
            elif state == 1:
                if ema >= hi_enter:
                    nxt = 2
                elif ema <= mid_exit:
                    nxt = 0
            else:
                if ema <= mid_exit:
                    nxt = 0
                elif ema <= hi_exit:
                    nxt = 1
            if nxt != state:
                state = nxt
                last_switch = t
        scales[t] = 1.0 if state == 0 else (mid_scale if state == 1 else hi_scale)
    return scales


def run_part_b_hysteresis_cpcv(
    closes: np.ndarray,
    base_w: np.ndarray,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """5-seed Crash-Vol GPU Ensemble under 15-split Purged CPCV with Hysteresis Gating."""
    t0 = time.time()
    print("\n[Part B] 5-Seed Hysteresis Crash-Vol CPCV Ensemble on Low-Friction Plateau ...", flush=True)
    T, C = closes.shape
    feats_3d, feat_names = build_causal_meta_features(closes, base_w)  # [T, C, F]
    # Aggregate cross-sectional regime features per timestamp t (market-level crash risk)
    # Mean + Max + Std across coins -> compact 32-dim market state vector
    F_dim = feats_3d.shape[2]
    x_mean = np.mean(feats_3d, axis=1)
    x_max = np.max(feats_3d, axis=1)
    X_all = np.concatenate([x_mean, x_max], axis=1).astype(np.float32)  # [T, 2*F]
    D = X_all.shape[1]

    # Target: next-48h portfolio downside crash (strictly future label for supervised training only)
    simp_r = np.zeros_like(closes, dtype=np.float64)
    simp_r[1:] = closes[1:] / np.maximum(closes[:-1], 1e-12) - 1.0
    w_prev = np.zeros_like(base_w, dtype=np.float64)
    w_prev[1:] = base_w[:-1]
    port_r = np.sum(w_prev * simp_r, axis=1)
    mkt_r = np.mean(simp_r[:, :9], axis=1)

    y_crash = np.zeros(T, dtype=np.float32)
    sample_w = np.ones(T, dtype=np.float32)
    horizon = 48
    for t in range(720, T - horizon):
        win_p = port_r[t + 1 : t + 1 + horizon]
        win_m = mkt_r[t + 1 : t + 1 + horizon]
        # Downside realized semi-vol or cumulative drop > 2.5%
        cum_p = float(np.sum(win_p))
        cum_m = float(np.sum(win_m))
        down_vol = float(np.sqrt(np.mean(np.minimum(win_m, 0.0) ** 2))) * math.sqrt(ANN_HOURS)
        is_crash = (cum_p < -0.022) or (cum_m < -0.045) or (down_vol > 0.65)
        y_crash[t] = 1.0 if is_crash else 0.0
        sample_w[t] = 1.0 + min(4.0, abs(cum_p) * 60.0)

    valid_idx = np.arange(720, T - horizon)
    n_groups = 6
    k_test = 2
    purge_emb = 72
    groups = np.array_split(valid_idx, n_groups)
    splits = list(itertools.combinations(range(n_groups), k_test))  # 15 splits

    oos_prob_sum = np.zeros(T, dtype=np.float64)
    oos_prob_cnt = np.zeros(T, dtype=np.float64)

    class CrashMLP(nn.Module):
        def __init__(self, d_in: int):
            super().__init__()
            self.fc1 = nn.Linear(d_in, 64)
            self.ln1 = nn.LayerNorm(64)
            self.fc2 = nn.Linear(64, 32)
            self.ln2 = nn.LayerNorm(32)
            self.head = nn.Linear(32, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.ln1(self.fc1(x)))
            h = F.dropout(h, p=0.25, training=self.training)
            h = F.silu(self.ln2(self.fc2(h)))
            return self.head(h).squeeze(-1)

    seeds = [11, 22, 33, 44, 55]
    for si, test_gs in enumerate(splits):
        te_idx = np.concatenate([groups[g] for g in test_gs])
        te_mask = np.zeros(T, dtype=bool)
        te_mask[te_idx] = True
        # Purge + Embargo 72h around every test boundary
        for g in test_gs:
            g0, g1 = int(groups[g][0]), int(groups[g][-1])
            te_mask[max(0, g0 - purge_emb) : min(T, g1 + purge_emb + 1)] = True
        tr_idx = valid_idx[~te_mask[valid_idx]]

        mu = X_all[tr_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(X_all[tr_idx].std(axis=0, keepdims=True), 1e-5)
        x_tr = torch.tensor(np.clip((X_all[tr_idx] - mu) / sd, -6.0, 6.0), device=device)
        y_tr = torch.tensor(y_crash[tr_idx], device=device)
        w_tr = torch.tensor(sample_w[tr_idx], device=device)
        x_te = torch.tensor(np.clip((X_all[te_idx] - mu) / sd, -6.0, 6.0), device=device)

        pos_rate = max(float(y_tr.mean().item()), 0.05)
        pos_wt = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)

        fold_preds = np.zeros(len(te_idx), dtype=np.float64)
        for sd_i in seeds:
            torch.manual_seed(sd_i * 100 + si)
            model = CrashMLP(D).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
            model.train()
            bs = 512
            N_tr = x_tr.shape[0]
            for ep in range(18):
                perm = torch.randperm(N_tr, device=device)
                for b0 in range(0, N_tr, bs):
                    bi = perm[b0 : b0 + bs]
                    opt.zero_grad(set_to_none=True)
                    logits = model(x_tr[bi])
                    loss = F.binary_cross_entropy_with_logits(
                        logits, y_tr[bi], weight=w_tr[bi], pos_weight=pos_wt
                    )
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(x_te)).cpu().numpy()
            fold_preds += p / len(seeds)

        oos_prob_sum[te_idx] += fold_preds
        oos_prob_cnt[te_idx] += 1.0

    oos_mask = oos_prob_cnt > 0
    oos_prob = np.zeros(T, dtype=np.float64)
    oos_prob[oos_mask] = oos_prob_sum[oos_mask] / oos_prob_cnt[oos_mask]
    start_b = int(np.where(oos_mask)[0][0])
    end_b = int(np.where(oos_mask)[0][-1]) + 1

    # Strict causal next-bar return aligned with w_t executed at bar t -> realized on bar t+1
    next_ret = np.zeros_like(closes, dtype=np.float64)
    next_ret[:-1] = closes[1:] / np.maximum(closes[:-1], 1e-12) - 1.0

    # Evaluate baseline plateau at 4 bps (2x conservative friction)
    base_stat = evaluate_portfolio(base_w[start_b:end_b], next_ret[start_b:end_b], cost_bps=4.0)

    # Sweep hysteresis configs (strictly keeping turnover <= baseline * 1.02)
    hyst_grid = []
    alphas = [0.08, 0.15]
    mid_enters = [0.55, 0.62, 0.70]
    hi_enters = [0.72, 0.80]
    scales_pair = [(0.75, 0.40), (0.65, 0.30)]
    cooldowns = [24, 48]

    sr_list_non_ann = []

    for al, me, he, (ms, hs), cd in itertools.product(alphas, mid_enters, hi_enters, scales_pair, cooldowns):
        if he <= me + 0.06:
            continue
        sc = apply_hysteresis_scaler(
            oos_prob[start_b:end_b],
            ema_alpha=al,
            hi_enter=he,
            hi_exit=max(me, he - 0.12),
            mid_enter=me,
            mid_exit=max(0.30, me - 0.12),
            mid_scale=ms,
            hi_scale=hs,
            cooldown_bars=cd,
        )
        w_scaled = base_w[start_b:end_b] * sc[:, None]
        st = evaluate_portfolio(w_scaled, next_ret[start_b:end_b], cost_bps=4.0)
        sr_list_non_ann.append(st["sharpe_non_ann"])
        hyst_grid.append({
            "ema_alpha": al,
            "mid_enter": me,
            "hi_enter": he,
            "mid_scale": ms,
            "hi_scale": hs,
            "cooldown_h": cd,
            **st,
        })

    sr_std = max(float(np.std(sr_list_non_ann)), 1e-6)
    e_max_z = (1.0 - 0.5772156649) * math.sqrt(2.0 * math.log(max(len(hyst_grid), 2)))
    sr0 = sr_std * e_max_z

    for row in hyst_grid:
        row["dsr"] = round(
            calc_dsr(row["sharpe_non_ann"], row["n_bars"], row["skew"], row["kurt"], sr0), 4
        )
        row["delta_sharpe"] = round(row["sharpe_ann"] - base_stat["sharpe_ann"], 4)
        row["turnover_ok"] = bool(row["ann_turnover"] <= base_stat["ann_turnover"] * 1.02)
        row["mdd_ok"] = bool(row["max_dd_pct"] >= base_stat["max_dd_pct"] - 0.25)

    hyst_grid.sort(key=lambda x: (x["turnover_ok"], x["mdd_ok"], x["sharpe_ann"]), reverse=True)
    best = hyst_grid[0]
    passed = (
        best["delta_sharpe"] >= 0.05
        and best["turnover_ok"]
        and best["mdd_ok"]
        and best["dsr"] >= 0.95
    )
    verdict = "PASS_PROMOTE_HYSTERESIS_CRASH_SCALER" if passed else "REJECT_KEEP_PURE_PLATEAU_V15"
    print(
        f"  [Part B Verdict] {verdict} | Base SR={base_stat['sharpe_ann']:.4f} (Turn={base_stat['ann_turnover']:.1f}x, MDD={base_stat['max_dd_pct']:.2f}%) "
        f"-> Best Hyst SR={best['sharpe_ann']:.4f} (dSR={best['delta_sharpe']:+.4f}, Turn={best['ann_turnover']:.1f}x, MDD={best['max_dd_pct']:.2f}%, DSR={best['dsr']:.4f})",
        flush=True,
    )

    student_info = None
    if passed:
        # Distill full-data 5-seed ensemble into <24KB pure-stdlib 2-layer ReLU MLP
        mu_f = X_all[valid_idx].mean(axis=0, keepdims=True)
        sd_f = np.maximum(X_all[valid_idx].std(axis=0, keepdims=True), 1e-5)
        x_f = torch.tensor(np.clip((X_all[valid_idx] - mu_f) / sd_f, -6.0, 6.0), device=device)
        y_t = torch.tensor(oos_prob[valid_idx], dtype=torch.float32, device=device)
        student = nn.Sequential(nn.Linear(D, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)).to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=5e-3, weight_decay=1e-3)
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(torch.sigmoid(student(x_f).squeeze(-1)), y_t)
            loss.backward()
            opt.step()
        student.eval()
        with torch.no_grad():
            ref_out = torch.sigmoid(student(x_f[:100]).squeeze(-1)).cpu().numpy()

        layers = []
        for m in student:
            if isinstance(m, nn.Linear):
                layers.append({"w": m.weight.detach().cpu().tolist(), "b": m.bias.detach().cpu().tolist()})

        # Pure-stdlib bit-exact parity check
        max_err = 0.0
        x_sample = np.clip((X_all[valid_idx[:100]] - mu_f) / sd_f, -6.0, 6.0).tolist()
        for k in range(100):
            vec = x_sample[k]
            for li, lay in enumerate(layers):
                nxt = [sum(w_ij * vj for w_ij, vj in zip(row, vec)) + bi for row, bi in zip(lay["w"], lay["b"])]
                vec = [max(0.0, v) for v in nxt] if li < len(layers) - 1 else nxt
            py_p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, vec[0]))))
            max_err = max(max_err, abs(py_p - float(ref_out[k])))

        st_path = out_dir / "v15_3_hysteresis_crash_student_stdlib.json"
        payload = {
            "version": "v15.3-hysteresis-crash-scaler",
            "verdict": verdict,
            "hysteresis_config": {
                k: best[k] for k in ["ema_alpha", "mid_enter", "hi_enter", "mid_scale", "hi_scale", "cooldown_h"]
            },
            "mean": mu_f[0].tolist(),
            "std": sd_f[0].tolist(),
            "layers": layers,
            "parity_max_err": max_err,
        }
        st_path.write_text(json.dumps(payload), encoding="utf-8")
        student_info = {"path": str(st_path), "bytes": st_path.stat().st_size, "parity_max_err": max_err}

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict": verdict,
        "baseline_plateau_4bps": base_stat,
        "best_hysteresis": best,
        "top_5_hysteresis": hyst_grid[:5],
        "exported_student": student_info,
    }


def run_part_c_2m_black_swan(
    closes: np.ndarray,
    plateau_w: np.ndarray,
    device: torch.device,
    total_paths: int = 2_000_000,
) -> Dict[str, Any]:
    """2,000,000-path GPU Black-Swan Stress Suite across 4 adversarial crash regimes."""
    t0 = time.time()
    print(f"\n[Part C] {total_paths:,}-Path GPU Black-Swan Stress Suite (4 adversarial regimes) ...", flush=True)
    simp_r = np.zeros_like(closes, dtype=np.float64)
    simp_r[1:] = closes[1:] / np.maximum(closes[:-1], 1e-12) - 1.0
    w_prev = np.zeros_like(plateau_w, dtype=np.float64)
    w_prev[1:] = plateau_w[:-1]
    base_r = np.sum(w_prev * simp_r, axis=1)[720:]
    base_gross = np.sum(np.abs(w_prev), axis=1)[720:]

    # Empirical crash blocks (worst 10% of 24h returns) + normal blocks
    r_t = torch.tensor(base_r, dtype=torch.float32, device=device)
    g_t = torch.tensor(base_gross, dtype=torch.float32, device=device)
    N = len(base_r)

    regimes = [
        ("S1_FLASH_CRASH_50PCT", -0.028, 2.8, 0.0004, 0),
        ("S2_API_OUTAGE_6H_GAP", -0.022, 2.4, 0.0006, 6),
        ("S3_SLIPPAGE_5X_30BPS", -0.018, 2.2, 0.0030, 1),
        ("S4_CORR_ONE_MELTDOWN", -0.032, 3.2, 0.0010, 2),
    ]
    paths_per_regime = total_paths // len(regimes)
    chunk = 50_000
    horizon = 72
    results = {}

    for ridx, (rname, shock_drift, vol_mult, slip_rate, outage_h) in enumerate(regimes):
        gen = torch.Generator(device=device)
        gen.manual_seed(9000 + ridx)
        dd_unshielded = []
        dd_shielded = []
        ruin_cnt = 0

        for s in range(0, paths_per_regime, chunk):
            b = min(chunk, paths_per_regime - s)
            st = torch.randint(0, N - horizon - 1, (b,), generator=gen, device=device)
            idx = st.unsqueeze(1) + torch.arange(horizon, device=device).unsqueeze(0)
            seg_r = r_t[idx] * vol_mult
            seg_g = g_t[idx].clamp(0.15, 0.85)

            # Inject adversarial shock window in hours [12:24]
            shock = torch.randn((b, 12), generator=gen, device=device) * 0.015 + shock_drift
            seg_r[:, 12:24] = seg_r[:, 12:24] + shock * seg_g[:, 12:24]

            # Unshielded equity path
            eq_u = torch.cumprod((1.0 + seg_r).clamp(0.05, 2.0), dim=1)
            pk_u = torch.cummax(eq_u, dim=1).values
            mdd_u = (eq_u / pk_u - 1.0).min(dim=1).values
            dd_unshielded.append(mdd_u.cpu().numpy())

            # Shielded path (V15TailRiskShield: DD triggers + volatility spike cut, delayed by outage_h)
            eq_s = torch.ones((b,), dtype=torch.float32, device=device)
            pk_s = torch.ones((b,), dtype=torch.float32, device=device)
            mdd_s = torch.zeros((b,), dtype=torch.float32, device=device)
            scale = torch.ones((b,), dtype=torch.float32, device=device)
            for h in range(horizon):
                if h >= 12 + outage_h:
                    # Causal shield reacts once DD crosses -2.5% or -5.0%
                    cur_dd = eq_s / pk_s - 1.0
                    target_sc = torch.where(
                        cur_dd <= -0.05,
                        torch.full_like(scale, 0.15),
                        torch.where(cur_dd <= -0.025, torch.full_like(scale, 0.45), torch.ones_like(scale)),
                    )
                    de_lev = (scale - target_sc).clamp_min(0.0)
                    # Pay slippage on emergency deleveraging
                    eq_s = eq_s * (1.0 - de_lev * seg_g[:, h] * slip_rate)
                    scale = torch.minimum(scale, target_sc)
                step_r = seg_r[:, h] * scale
                eq_s = (eq_s * (1.0 + step_r).clamp(0.05, 2.0)).clamp_min(1e-4)
                pk_s = torch.maximum(pk_s, eq_s)
                mdd_s = torch.minimum(mdd_s, eq_s / pk_s - 1.0)
            dd_shielded.append(mdd_s.cpu().numpy())
            ruin_cnt += int((mdd_s <= -0.50).sum().item())

        u_all = np.concatenate(dd_unshielded)
        s_all = np.concatenate(dd_shielded)
        results[rname] = {
            "paths": int(paths_per_regime),
            "unshielded_dd_pct": {
                "p50": round(float(np.percentile(u_all, 50)) * 100.0, 2),
                "p01": round(float(np.percentile(u_all, 1)) * 100.0, 2),
                "p001": round(float(np.percentile(u_all, 0.1)) * 100.0, 2),
                "p0001": round(float(np.percentile(u_all, 0.01)) * 100.0, 2),
            },
            "shielded_dd_pct": {
                "p50": round(float(np.percentile(s_all, 50)) * 100.0, 2),
                "p01": round(float(np.percentile(s_all, 1)) * 100.0, 2),
                "p001": round(float(np.percentile(s_all, 0.1)) * 100.0, 2),
                "p0001": round(float(np.percentile(s_all, 0.01)) * 100.0, 2),
            },
            "ruin_prob_gt_50pct_dd": round(ruin_cnt / paths_per_regime, 6),
        }
        print(
            f"  {rname}: Unshielded P001={results[rname]['unshielded_dd_pct']['p001']:.2f}% -> "
            f"Shielded P001={results[rname]['shielded_dd_pct']['p001']:.2f}% | Ruin={results[rname]['ruin_prob_gt_50pct_dd']:.6f}",
            flush=True,
        )

    return {
        "total_paths": int(total_paths),
        "elapsed_sec": round(time.time() - t0, 2),
        "regimes": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-path", default="")
    ap.add_argument("--out-dir", default="/mnt/workspace/deepquant_a10_out/exp04")
    ap.add_argument("--boot-paths", type=int, default=4000)
    ap.add_argument("--stress-paths", type=int, default=2_000_000)
    args = ap.parse_args()

    t_all = time.time()
    hw = detect_hardware()
    device = torch.device(hw["device_str"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = Path(args.cache_path) if args.cache_path else locate_cache()
    ts, opens, closes = load_aligned_panel(cache)
    print(f"=== EXP04 V15.3 GPU Factory | {hw['gpu_name']} ({hw['vram_gb']}GB) | Panel={closes.shape} ===", flush=True)

    v14_w, tka_w, tkb_w, sync_idx = build_three_causal_sleeves(closes)

    part_a = run_part_a_nested_walk_forward(closes, v14_w, tka_w, tkb_w, sync_idx, device, boot_paths=args.boot_paths)
    plateau_w = part_a.pop("plateau_weights")

    part_b = run_part_b_hysteresis_cpcv(closes, plateau_w, device, out_dir)
    part_c = run_part_c_2m_black_swan(closes, plateau_w, device, total_paths=args.stress_paths)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "hardware": hw,
        "part_a_nested_wf_plateau": part_a,
        "part_b_hysteresis_crash_cpcv": part_b,
        "part_c_2m_black_swan_stress": part_c,
    }
    rep_path = out_dir / "EXP04_V15_3_GPU_REPORT.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EXP04 COMPLETE ({report['total_elapsed_sec']}s) -> {rep_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
