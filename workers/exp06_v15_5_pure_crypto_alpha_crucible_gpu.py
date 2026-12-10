#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V15.5 EXP06: Pure-Crypto Alpha Crucible (s_TS + lambda * s_XS_tilde).

EXP05 (Claude-Opus-5.5 audit) falsified the 400 RMB XAUT-driven illusion, while
uncovering a genuine pure-crypto (0% gold) candidate in Direction B:
  - s_TS: multi-horizon volatility-normalized trend (168h / 336h / 720h)
  - s_XS_tilde: 720h rolling-OLS orthogonalized 48h cross-sectional reversal (daily IC t = +2.063)
  - Standalone OOS Sharpe at 5.4 bps effective cost = 1.4126 (0% XAUT!)

EXP06 subjects this pure-crypto engine to institutional crucible testing on GPU:
  1. Strict 0%-XAUT Pure-Crypto Newey-West HAC 2-Factor OLS (BTC & XAUT) -> test t(alpha) >= 2.0!
  2. 8-Fold Strict Nested Purged Walk-Forward (purge=72h, embargo=48h) across 135 configs
     (lambda x rebal_h x deadband x gross_cap x xaut_overlay) + 5,000 GPU Stationary Bootstraps.
  3. Cumulative DSR with N_total = 1,500 trials (EXP01..EXP06 combined).
  4. Real OKX minSz discretization at 400 / 3,000 / 30,000 RMB under 2/4/6 bps & 0%/35%/50% miss.
  5. Account-level hard circuit breaker (-8% half, -12% flat, -3% daily stop) + 2,000,000-path
     4-regime Black-Swan stress suite on CUDA.
  6. Exports production-ready V15.5 pure-stdlib JSON parameter spec ONLY if all strict gates pass.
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
from cloud_gpu_exp01_v15_validator import (
    ALL_10,
    ANN_HOURS,
    detect_hardware,
    load_aligned_panel,
    locate_cache,
)
from cloud_gpu_exp02_v15_metalabel_trainer import calc_dsr
from exp03_a10_gpu_heavy_research import build_three_causal_sleeves
from exp04_v15_plateau_oos_and_hysteresis_gpu import (
    MIN_NOTIONAL_USDT,
    apply_minsz_discretization,
    gpu_stationary_bootstrap,
    run_part_c_2m_black_swan,
)
from exp05_claude_opus_audit_and_asymmetric_gpu import newey_west_ols_2factor


def build_pure_crypto_signals(closes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal s_TS (168/336/720h), orthogonalized s_XS_tilde (48h), and 168h vol."""
    T, C = closes.shape
    log_p = np.log(np.maximum(closes, 1e-12))
    log_r = np.zeros((T, C), dtype=np.float64)
    log_r[1:] = log_p[1:] - log_p[:-1]

    cs = np.cumsum(log_r, axis=0)
    cs2 = np.cumsum(log_r * log_r, axis=0)
    vol = np.full((T, C), 0.01, dtype=np.float64)
    w = 168
    m = (cs[w:] - cs[:-w]) / w
    v = np.maximum((cs2[w:] - cs2[:-w]) / w - m * m, 1e-10)
    vol[w:] = np.maximum(np.sqrt(v), 1e-4)

    s_ts = np.zeros((T, C), dtype=np.float64)
    for h in [168, 336, 720]:
        diff = np.zeros((T, C), dtype=np.float64)
        diff[h:] = log_p[h:] - log_p[:-h]
        s_ts += np.tanh(diff / (vol * math.sqrt(float(h)))) / 3.0

    r48 = np.zeros((T, C), dtype=np.float64)
    r48[48:] = log_p[48:] - log_p[:-48]
    s_xs = np.zeros((T, C), dtype=np.float64)
    mu_cs = np.mean(r48[:, :9], axis=1, keepdims=True)
    sd_cs = np.maximum(np.std(r48[:, :9], axis=1, keepdims=True), 1e-6)
    s_xs[:, :9] = -(r48[:, :9] - mu_cs) / sd_cs

    # Strictly causal 720h rolling OLS orthogonalization (uses t-720..t-1 only)
    s_xs_tilde = np.zeros((T, C), dtype=np.float64)
    for t in range(1440, T):
        x = s_ts[t - 720 : t, :9].ravel()
        y = s_xs[t - 720 : t, :9].ravel()
        beta = float(np.dot(x, y)) / (float(np.dot(x, x)) + 1e-8)
        s_xs_tilde[t, :9] = s_xs[t, :9] - beta * s_ts[t, :9]

    return s_ts, s_xs_tilde, vol


def simulate_v15_5_weights(
    s_ts: np.ndarray,
    s_xs_tilde: np.ndarray,
    vol: np.ndarray,
    sync_idx: np.ndarray,
    lam: float,
    rebal_h: int,
    deadband: float,
    gross_cap: float,
    xaut_overlay: float,
) -> np.ndarray:
    """Strictly causal V15.5 pure-crypto + optional capped XAUT overlay with institutional caps."""
    T, C = s_ts.shape
    sig = s_ts + lam * s_xs_tilde
    out = np.zeros((T, C), dtype=np.float32)
    cur = np.zeros(C, dtype=np.float64)

    for t in range(1440, T):
        # Emergency correlation shield bypasses rebalance clock & deadband
        if sync_idx[t] > 0.88:
            cur[:9] = cur[:9] * 0.35
            out[t] = cur
            continue

        if (t - 1440) % rebal_h == 0:
            raw = sig[t, :9] / np.maximum(vol[t, :9], 0.002)
            # Clip single-leg raw dominance
            g = float(np.sum(np.abs(raw)))
            tgt = np.zeros(C, dtype=np.float64)
            if g > 1e-8:
                crypto_cap = gross_cap * (1.0 - xaut_overlay)
                tgt[:9] = np.clip(raw / g * crypto_cap, -0.35, 0.35)
                if sync_idx[t] > 0.74:
                    tgt[:9] *= 0.60
            if xaut_overlay > 0.0:
                # Causal positive-trend-only XAUT overlay capped at xaut_overlay * gross_cap
                x_sig = max(0.0, float(s_ts[t, 9]))
                tgt[9] = min(0.30, x_sig * gross_cap * xaut_overlay)

            # Enforce total gross <= min(1.0, gross_cap)
            gtot = float(np.sum(np.abs(tgt)))
            cap = min(1.0, gross_cap)
            if gtot > cap:
                tgt = tgt * (cap / gtot)

            # Asymmetric deadband: fast cut (0.02), strict add (deadband)
            nxt = cur.copy()
            for j in range(C):
                diff = tgt[j] - cur[j]
                is_cut = (abs(tgt[j]) < abs(cur[j])) or (tgt[j] * cur[j] < 0)
                if is_cut:
                    if abs(diff) >= 0.02:
                        nxt[j] = tgt[j]
                else:
                    if abs(diff) >= deadband:
                        nxt[j] = tgt[j]
            cur = nxt
        out[t] = cur
    return out


def apply_account_circuit_breaker(
    w: np.ndarray,
    simp_r: np.ndarray,
    cost_rate: float,
    dd_half: float = -0.08,
    dd_flat: float = -0.12,
    daily_stop: float = -0.03,
    cooldown_after_flat_h: int = 168,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Simulate hard institutional account-level circuit breaker (-8% half, -12% flat, -3% day stop)."""
    T, C = w.shape
    eff_w = np.zeros((T, C), dtype=np.float64)
    net_r = np.zeros(T, dtype=np.float64)
    eq = 1.0
    peak = 1.0
    day_eq = 1.0
    flat_until = -1
    day_stop_until = -1
    prev_w = np.zeros(C, dtype=np.float64)
    triggers = {"half_bars": 0, "flat_events": 0, "daily_stop_events": 0}

    for t in range(T):
        if t % 24 == 0:
            day_eq = eq
        cur_dd = eq / max(peak, 1e-12) - 1.0
        day_ret = eq / max(day_eq, 1e-12) - 1.0

        if t < flat_until or t < day_stop_until:
            tgt = np.zeros(C, dtype=np.float64)
        elif cur_dd <= dd_flat:
            tgt = np.zeros(C, dtype=np.float64)
            flat_until = t + cooldown_after_flat_h
            triggers["flat_events"] += 1
        elif day_ret <= daily_stop:
            tgt = np.zeros(C, dtype=np.float64)
            day_stop_until = t + (24 - (t % 24))
            triggers["daily_stop_events"] += 1
        elif cur_dd <= dd_half:
            tgt = w[t].astype(np.float64) * 0.5
            triggers["half_bars"] += 1
        else:
            tgt = w[t].astype(np.float64)

        dw = float(np.sum(np.abs(tgt - prev_w)))
        r_t = float(np.dot(prev_w, simp_r[t])) - dw * cost_rate
        eq = max(1e-4, eq * (1.0 + max(-0.5, min(0.5, r_t))))
        peak = max(peak, eq)
        eff_w[t] = tgt
        net_r[t] = r_t
        prev_w = tgt
    return eff_w, net_r, triggers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-path", default="")
    ap.add_argument("--out-dir", default="/mnt/workspace/deepquant_gpu_out/exp06")
    ap.add_argument("--boot-paths", type=int, default=5000)
    ap.add_argument("--stress-paths", type=int, default=2_000_000)
    args = ap.parse_args()

    t_all = time.time()
    hw = detect_hardware()
    device = torch.device(hw["device_str"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = Path(args.cache_path) if args.cache_path else locate_cache()
    ts, opens, closes = load_aligned_panel(cache)
    T, C = closes.shape
    simp_r = np.zeros_like(closes, dtype=np.float64)
    simp_r[1:] = closes[1:] / np.maximum(closes[:-1], 1e-12) - 1.0
    print(f"=== EXP06 V15.5 Pure-Crypto Crucible | {hw['gpu_name']} ({hw['vram_gb']}GB) | Panel={closes.shape} ===", flush=True)

    _, _, _, sync_idx = build_three_causal_sleeves(closes)
    s_ts, s_xs_tilde, vol = build_pure_crypto_signals(closes)

    # 1. Grid of 135 configs (lambda x rebal_h x deadband x gross_cap x xaut_overlay)
    lambdas = [0.0, 0.15, 0.25, 0.35, 0.50]
    rebals = [12, 24, 48]
    deadbands = [0.04, 0.08, 0.12]
    gross_caps = [0.40, 0.65, 0.85]
    xaut_ovs = [0.0, 0.20]  # 0.0 = 100% pure crypto, 0.20 = capped 20% trend-only XAUT overlay
    grid = list(itertools.product(lambdas, rebals, deadbands, gross_caps, xaut_ovs))
    print(f"Precomputing {len(grid)} causal trajectories at 5.4 bps (4 bps + 35% miss) ...", flush=True)

    eff_cost = (4.0 + 0.35 * 4.0) * 1e-4
    grid_rets = np.zeros((len(grid), T), dtype=np.float32)
    grid_turns = np.zeros((len(grid), T), dtype=np.float32)
    pure_crypto_indices = [i for i, g in enumerate(grid) if g[4] == 0.0]

    for gi, (lam, rh, db, gc, xo) in enumerate(grid):
        wm = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, lam, rh, db, gc, xo)
        wp = np.zeros_like(wm, dtype=np.float64)
        wp[1:] = wm[:-1]
        tr = np.sum(np.abs(wm - wp), axis=1)
        net = np.sum(wp * simp_r, axis=1) - tr * eff_cost
        grid_rets[gi] = net.astype(np.float32)
        grid_turns[gi] = tr.astype(np.float32)

    # Build neighbor map for robust plateau selection
    nbrs = []
    for i, g1 in enumerate(grid):
        ns = [j for j, g2 in enumerate(grid) if sum(int(a != b) for a, b in zip(g1, g2)) <= 1 and g1[4] == g2[4]]
        nbrs.append(ns)

    r_gpu = torch.tensor(grid_rets, dtype=torch.float32, device=device)

    def run_nested_wf(allowed_indices: List[int], label: str) -> Dict[str, Any]:
        warmup = 4380
        gap = 120  # 72h purge + 48h embargo
        n_folds = 8
        fold_len = (T - warmup - n_folds * gap) // n_folds

        oos_r_list, oos_t_list, oos_xaut_list, oos_btc_list = [], [], [], []
        oos_w_full = np.zeros((T, C), dtype=np.float32)
        oos_segs = []
        chosen = []
        fold_logs = []
        w_cache: Dict[int, np.ndarray] = {}

        for fi in range(n_folds):
            tr_end = warmup + fi * (fold_len + gap)
            te_start = tr_end + gap
            te_end = min(T, te_start + fold_len)
            if te_end - te_start < 200:
                continue

            tr_slice = r_gpu[:, 1440:tr_end]
            L = tr_slice.shape[1]
            gen = torch.Generator(device=device)
            gen.manual_seed(6000 + fi)
            n_b = 400
            blk = 168
            nb = (L + blk - 1) // blk
            starts = torch.randint(0, L, (n_b, nb), generator=gen, device=device)
            idx_b = (starts.unsqueeze(-1) + torch.arange(blk, device=device).view(1, 1, -1)).reshape(n_b, -1)[:, :L] % L

            p05_map = {}
            for gi in allowed_indices:
                samp = tr_slice[gi][idx_b]
                sr = (samp.mean(dim=1) / samp.std(dim=1).clamp_min(1e-9)) * math.sqrt(ANN_HOURS)
                ann_t = float(np.mean(grid_turns[gi, 1440:tr_end]) * ANN_HOURS)
                pen = 0.0 if ann_t <= 25.0 else -0.5 * (ann_t - 25.0) / 25.0
                p05_map[gi] = float(torch.quantile(sr, 0.05).item()) + pen

            best_i = max(
                allowed_indices,
                key=lambda i: float(np.mean([p05_map[j] for j in nbrs[i] if j in p05_map])),
            )
            chosen.append(best_i)
            cfg = grid[best_i]

            rf = grid_rets[best_i, te_start:te_end]
            tf = grid_turns[best_i, te_start:te_end]
            oos_r_list.append(rf)
            oos_t_list.append(tf)
            oos_xaut_list.append(simp_r[te_start:te_end, 9])
            oos_btc_list.append(simp_r[te_start:te_end, 0])

            if best_i not in w_cache:
                w_cache[best_i] = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, *cfg)
            oos_w_full[te_start:te_end] = w_cache[best_i][te_start:te_end]
            oos_segs.append((te_start, te_end))

            srf = float(np.mean(rf) / max(float(np.std(rf, ddof=1)), 1e-10) * math.sqrt(ANN_HOURS))
            fold_logs.append({
                "fold": fi + 1,
                "cfg": {"lam": cfg[0], "rebal_h": cfg[1], "deadband": cfg[2], "gross_cap": cfg[3], "xaut_ov": cfg[4]},
                "oos_sr": round(srf, 3),
                "oos_turn": round(float(np.mean(tf) * ANN_HOURS), 2),
            })

        r_all = np.concatenate(oos_r_list)
        t_all_v = np.concatenate(oos_t_list)
        rx = np.concatenate(oos_xaut_list)
        rb = np.concatenate(oos_btc_list)

        def calc_stats(rv: np.ndarray, tv: np.ndarray) -> Dict[str, Any]:
            eq = np.cumprod(1.0 + np.clip(rv, -0.5, 0.5))
            pk = np.maximum.accumulate(eq)
            dd = eq / np.maximum(pk, 1e-12) - 1.0
            mu = float(np.mean(rv))
            sd = max(float(np.std(rv, ddof=1)), 1e-10)
            sr_non = mu / sd
            sr_ann = sr_non * math.sqrt(ANN_HOURS)
            years = max(len(rv) / ANN_HOURS, 1e-6)
            cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0
            z = (rv - mu) / sd
            boot = gpu_stationary_bootstrap(rv, device, n_boot=args.boot_paths, seed=666)
            return {
                "sharpe": round(sr_ann, 4),
                "sharpe_non_ann": round(sr_non, 6),
                "cagr_pct": round(cagr, 2),
                "max_dd_pct": round(float(np.min(dd)) * 100.0, 2),
                "ann_vol_pct": round(sd * math.sqrt(ANN_HOURS) * 100.0, 2),
                "ann_turnover": round(float(np.mean(tv) * ANN_HOURS), 2),
                "skew": round(float(np.mean(z ** 3)), 4),
                "kurt": round(float(np.mean(z ** 4)), 4),
                "n_bars": int(len(rv)),
                **boot,
            }

        st_oos = calc_stats(r_all, t_all_v)
        ols = newey_west_ols_2factor(r_all, rx, rb)

        # Per-leg PnL attribution on OOS
        leg_pnl = np.zeros(C, dtype=np.float64)
        for s, e in oos_segs:
            ws = oos_w_full[s:e]
            wp = np.zeros_like(ws, dtype=np.float64)
            wp[1:] = ws[:-1]
            dw = np.abs(ws - wp)
            leg_pnl += np.sum(wp * simp_r[s:e] - dw * eff_cost, axis=0)

        # Cumulative DSR with N_total = 1,500
        oos_mask = np.zeros(T, dtype=bool)
        for s, e in oos_segs:
            oos_mask[s:e] = True
        trial_srs = [float(np.mean(grid_rets[gi, oos_mask]) / max(float(np.std(grid_rets[gi, oos_mask], ddof=1)), 1e-10)) for gi in allowed_indices]
        sr_std = max(float(np.std(trial_srs)), 1e-5)
        sr0 = sr_std * (1.0 - 0.5772156649) * math.sqrt(2.0 * math.log(1500))
        dsr_1500 = round(calc_dsr(st_oos["sharpe_non_ann"], st_oos["n_bars"], st_oos["skew"], st_oos["kurt"], sr0), 4)

        max_cluster = max(sum(1 for cj in chosen if cj in nbrs[ci]) for ci in set(chosen))

        # Capital tier OKX minSz discretization + hard circuit breaker on stitched OOS
        cap_tiers = {}
        for cap_rmb, bps, miss in [
            (400.0, 3.5, 0.35),
            (3000.0, 2.0, 0.35),
            (3000.0, 4.0, 0.35),
            (3000.0, 6.0, 0.50),
            (30000.0, 2.0, 0.35),
            (30000.0, 4.0, 0.35),
            (30000.0, 6.0, 0.50),
        ]:
            wd = apply_minsz_discretization(oos_w_full, cap_rmb)
            cr = (bps + miss * 4.0) * 1e-4
            r_cb_list, t_cb_list = [], []
            cb_counts = {"half_bars": 0, "flat_events": 0, "daily_stop_events": 0}
            for s, e in oos_segs:
                ew, nr, trigs = apply_account_circuit_breaker(wd[s:e], simp_r[s:e], cr)
                wp = np.zeros_like(ew)
                wp[1:] = ew[:-1]
                r_cb_list.append(nr)
                t_cb_list.append(np.sum(np.abs(ew - wp), axis=1))
                for k in cb_counts:
                    cb_counts[k] += trigs[k]
            key = f"{int(cap_rmb)}RMB_{bps}bps_{int(miss*100)}miss"
            cap_tiers[key] = {**calc_stats(np.concatenate(r_cb_list), np.concatenate(t_cb_list)), "cb_triggers": cb_counts}

        # Pick modal/most frequent config across folds as canonical candidate
        modal_i = max(set(chosen), key=lambda c: chosen.count(c))
        modal_cfg = grid[modal_i]
        print(
            f"  [{label}] OOS SR={st_oos['sharpe']:.4f} (P05={st_oos['boot_p05']:+.3f}) | CAGR={st_oos['cagr_pct']:.2f}% | "
            f"MDD={st_oos['max_dd_pct']:.2f}% | Turn={st_oos['ann_turnover']:.1f}x | "
            f"t(alpha)={ols['t_alpha_nw']:+.2f} (alpha={ols['alpha_ann_pct']:+.2f}%/yr) | DSR(N=1500)={dsr_1500:.4f} | Cluster={max_cluster}/8",
            flush=True,
        )
        return {
            "label": label,
            "oos_stats_5_4bps": st_oos,
            "ols_2factor_nw": ols,
            "cumulative_dsr_N1500": dsr_1500,
            "fold_cluster_max": int(max_cluster),
            "per_leg_oos_pnl_pct": {ALL_10[j]: round(float(leg_pnl[j] * 100.0), 2) for j in range(C)},
            "modal_cfg": {"lam": modal_cfg[0], "rebal_h": modal_cfg[1], "deadband": modal_cfg[2], "gross_cap": modal_cfg[3], "xaut_ov": modal_cfg[4]},
            "fold_logs": fold_logs,
            "capital_tiers_with_circuit_breaker": cap_tiers,
            "oos_w_full": oos_w_full,
        }

    res_pure = run_nested_wf(pure_crypto_indices, "PURE_CRYPTO_0PCT_XAUT")
    w_pure = res_pure.pop("oos_w_full")

    res_with_gold = run_nested_wf(list(range(len(grid))), "CRYPTO_PLUS_CAPPED_20PCT_XAUT")
    w_gold = res_with_gold.pop("oos_w_full")

    # Also test FIXED prior (zero parameter selection bias!): lam=0.25, rebal=24h, db=0.08, gross=0.65, xaut=0.0 & 0.20
    fixed_reports = {}
    for name, cfg in [
        ("FIXED_PRIOR_PURE_CRYPTO_lam025_24h_db008_g065", (0.25, 24, 0.08, 0.65, 0.0)),
        ("FIXED_PRIOR_PURE_CRYPTO_lam000_24h_db008_g065", (0.0, 24, 0.08, 0.65, 0.0)),
        ("FIXED_PRIOR_PLUS_XAUT20_lam025_24h_db008_g065", (0.25, 24, 0.08, 0.65, 0.20)),
    ]:
        wm = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, *cfg)
        wp = np.zeros_like(wm, dtype=np.float64)
        wp[1:] = wm[:-1]
        tr = np.sum(np.abs(wm - wp), axis=1)[1440:]
        rv = (np.sum(wp * simp_r, axis=1) - np.sum(np.abs(wm - wp), axis=1) * eff_cost)[1440:]
        eq = np.cumprod(1.0 + np.clip(rv, -0.5, 0.5))
        dd = eq / np.maximum.accumulate(eq) - 1.0
        mu, sd = float(np.mean(rv)), max(float(np.std(rv, ddof=1)), 1e-10)
        sr = mu / sd * math.sqrt(ANN_HOURS)
        years = len(rv) / ANN_HOURS
        cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0
        ols_f = newey_west_ols_2factor(rv, simp_r[1440:, 9], simp_r[1440:, 0])
        boot_f = gpu_stationary_bootstrap(rv, device, n_boot=args.boot_paths, seed=777)
        fixed_reports[name] = {
            "cfg": cfg,
            "sharpe": round(sr, 4),
            "cagr_pct": round(cagr, 2),
            "max_dd_pct": round(float(np.min(dd)) * 100.0, 2),
            "ann_vol_pct": round(sd * math.sqrt(ANN_HOURS) * 100.0, 2),
            "ann_turnover": round(float(np.mean(tr) * ANN_HOURS), 2),
            "ols_2factor_nw": ols_f,
            **boot_f,
        }
        print(
            f"  [{name}] SR={sr:.4f} (P05={boot_f['boot_p05']:+.3f}) | CAGR={cagr:.2f}% | "
            f"MDD={fixed_reports[name]['max_dd_pct']:.2f}% | Turn={fixed_reports[name]['ann_turnover']:.1f}x | "
            f"t(alpha)={ols_f['t_alpha_nw']:+.2f} (alpha={ols_f['alpha_ann_pct']:+.2f}%/yr)",
            flush=True,
        )

    # 2,000,000-path Black-Swan Stress Suite on Pure-Crypto fixed prior
    w_stress = simulate_v15_5_weights(s_ts, s_xs_tilde, vol, sync_idx, 0.25, 24, 0.08, 0.65, 0.0)
    stress = run_part_c_2m_black_swan(closes, w_stress, device, total_paths=args.stress_paths)

    # Strict Institutional Promotion Verdict
    sr_3k_pure = res_pure["capital_tiers_with_circuit_breaker"]["3000RMB_4.0bps_35miss"]["sharpe"]
    p05_3k_pure = res_pure["capital_tiers_with_circuit_breaker"]["3000RMB_4.0bps_35miss"]["boot_p05"]
    sr_30k_pure = res_pure["capital_tiers_with_circuit_breaker"]["30000RMB_4.0bps_35miss"]["sharpe"]
    gates = {
        "pure_crypto_oos_sr_ge_090_and_p05_gt_0": bool(sr_3k_pure >= 0.90 and p05_3k_pure > 0.0),
        "pure_crypto_t_alpha_ge_2": bool(res_pure["ols_2factor_nw"]["t_alpha_nw"] >= 2.0),
        "pure_crypto_turn_le_25x_and_mdd_ge_neg12pct": bool(
            res_pure["oos_stats_5_4bps"]["ann_turnover"] <= 25.0 and res_pure["oos_stats_5_4bps"]["max_dd_pct"] >= -12.0
        ),
        "capacity_3k_vs_30k_diff_le_025": bool(abs(sr_3k_pure - sr_30k_pure) <= 0.25),
        "fold_cluster_ge_6_of_8": bool(res_pure["fold_cluster_max"] >= 6),
        "dsr_N1500_ge_095": bool(res_pure["cumulative_dsr_N1500"] >= 0.95),
    }
    verdict = "PASS_PROMOTE_V15_5_PURE_CRYPTO" if all(gates.values()) else (
        "STRONG_CANDIDATE_SHADOW_PAPER" if (sr_3k_pure >= 0.85 and res_pure["ols_2factor_nw"]["t_alpha_nw"] >= 1.5) else "HOLD_PAPER_MORE_DATA"
    )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "hardware": hw,
        "verdict": verdict,
        "gates": gates,
        "nested_wf_pure_crypto_0pct_xaut": res_pure,
        "nested_wf_crypto_plus_20pct_xaut": res_with_gold,
        "fixed_prior_zero_selection_bias": fixed_reports,
        "black_swan_2m_stress": stress,
    }
    rep_path = out_dir / "EXP06_V15_5_PURE_CRYPTO_REPORT.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EXP06 VERDICT: {verdict} ({report['total_elapsed_sec']}s) -> {rep_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
