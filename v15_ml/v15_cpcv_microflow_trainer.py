#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V15 causal micro-flow trainer.

The module is intentionally self contained.  NumPy is the only required
runtime dependency.  When PyTorch is installed, ``train_teacher_torch`` uses
DataParallel and CUDA AMP.  The deterministic NumPy teacher is used as a
portable CPU fallback and by the local smoke test.

The implementation follows the AFML workflow:
causal OHLCV features -> anti-wick triple barrier events -> sample uniqueness
weights -> timestamp-group CPCV with event-time purge/embargo -> PSR/DSR gate
-> compact distilled MLP export that can be evaluated by pure stdlib code.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # Optional.  The required venv intentionally does not need torch.
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from torch.cuda.amp import GradScaler, autocast  # type: ignore
except Exception:  # pragma: no cover - exercised in the CPU smoke run
    torch = None
    nn = None
    F = None
    GradScaler = None
    autocast = None


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CACHE = ROOT / "models" / "okx_24month_17520h_cache.json"
BAR_MS = 3600_000
EPS = 1e-12
REQUIRED_NPZ_KEYS = frozenset({
    "feat_mean", "feat_std", "feat_winsor_lo", "feat_winsor_hi",
    "w1", "b1", "w2", "b2", "w3", "b3",
    "feature_names_utf8_f32", "schema_version",
})


def _finite(x: np.ndarray) -> bool:
    return bool(np.isfinite(x).all())


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.maximum(e.sum(axis=1, keepdims=True), EPS)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _normal_cdf(x: float) -> float:
    return NormalDist().cdf(float(x))


def _safe_std(x: np.ndarray) -> float:
    s = float(np.std(x))
    return s if math.isfinite(s) and s > 1e-12 else 1.0


def _amp_scaler(enabled: bool) -> Any:
    """Create a CUDA GradScaler across PyTorch 1.x and 2.x APIs."""
    if torch is None:
        return None
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        try:
            return amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    if hasattr(torch.cuda, "amp"):
        return torch.cuda.amp.GradScaler(enabled=enabled)
    return None


def _amp_context(enabled: bool) -> Any:
    """Return an autocast context that is safe on CPU and old PyTorch."""
    if not enabled or torch is None:
        return nullcontext()
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "autocast"):
        try:
            return amp.autocast("cuda", enabled=True)
        except TypeError:
            pass
    return torch.cuda.amp.autocast(enabled=True)


def _quantile(x: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(x, dtype=np.float64), q))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def load_panel(cache_path: Path, symbols: Optional[Sequence[str]] = None,
               max_bars: Optional[int] = None) -> Tuple[List[str], Dict[str, Dict[str, np.ndarray]], np.ndarray]:
    """Strict timestamp inner join.  Missing timestamps are never backfilled."""
    with cache_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    wanted = list(symbols or [])
    if not wanted:
        preferred = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT",
                     "DOGE-USDT", "SUI-USDT", "LINK-USDT", "AVAX-USDT", "XAUT-USDT"]
        wanted = [s for s in preferred if s in raw]
    if len(wanted) < 2:
        wanted = sorted(s for s, v in raw.items() if isinstance(v, dict) and "Ts" in v and "Close" in v)
    required = ("Ts", "Open", "High", "Low", "Close", "Volume")
    if len(wanted) < 2 or any(s not in raw or any(k not in raw[s] for k in required) for s in wanted):
        raise ValueError("缓存缺少至少两个完整 OHLCV 品种")
    common = sorted(set.intersection(*(set(int(x) for x in raw[s]["Ts"]) for s in wanted)))
    if max_bars is not None:
        common = common[-int(max_bars):]
    if len(common) < 240:
        raise ValueError(f"inner join 后公共 bar 过少: {len(common)}")
    panel: Dict[str, Dict[str, np.ndarray]] = {}
    common_arr = np.asarray(common, dtype=np.int64)
    for s in wanted:
        ts = [int(x) for x in raw[s]["Ts"]]
        idx = {t: i for i, t in enumerate(ts)}
        ii = np.asarray([idx[t] for t in common], dtype=np.int64)
        panel[s] = {
            "ts": common_arr.copy(),
            "o": np.asarray(raw[s]["Open"], dtype=np.float64)[ii],
            "h": np.asarray(raw[s]["High"], dtype=np.float64)[ii],
            "l": np.asarray(raw[s]["Low"], dtype=np.float64)[ii],
            "c": np.asarray(raw[s]["Close"], dtype=np.float64)[ii],
            "v": np.asarray(raw[s]["Volume"], dtype=np.float64)[ii],
        }
        if any(not _finite(panel[s][k]) for k in ("o", "h", "l", "c", "v")):
            raise ValueError(f"{s} 原始 OHLCV 含 NaN/Inf")
    return wanted, panel, common_arr


def causal_features(o: np.ndarray, h: np.ndarray, l: np.ndarray,
                    c: np.ndarray, v: np.ndarray,
                    benchmark_close: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Causal feature calculation with explicit NaN warm-up.

    The returned feature set deliberately removes V12/V13 placeholders and
    keeps one representative per highly redundant horizon family.
    """
    n = len(c)
    names = ["ret_1_atr", "ret_6_atr", "ret_24_atr", "rsi_14", "vol_z20",
             "bb_pos20", "er20", "trend_12_48", "body_r", "wick_asym",
             "donch20", "clv", "signed_vol_z20", "idio_mom_xbtc"]
    f = np.full((n, len(names)), np.nan, dtype=np.float64)
    atr = np.full(n, np.nan, dtype=np.float64)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1)))
                    )
    tr[0] = h[0] - l[0]
    logret = np.full(n, np.nan, dtype=np.float64)
    logret[1:] = np.log(np.maximum(c[1:], EPS) / np.maximum(c[:-1], EPS))
    benchmark_lr = np.full(n, np.nan, dtype=np.float64)
    if benchmark_close is not None:
        benchmark_lr[1:] = np.log(np.maximum(benchmark_close[1:], EPS) /
                                   np.maximum(benchmark_close[:-1], EPS))
    rng = np.maximum(h - l, EPS)
    signed_vol = v * ((c - o) / rng)
    for i in range(60, n):
        c0 = max(float(c[i]), EPS)
        a14 = float(np.mean(tr[i - 13:i + 1])) / c0
        if not math.isfinite(a14) or a14 <= 0:
            continue
        atr[i] = a14
        r1 = (c[i] / max(c[i - 1], EPS) - 1.0) / a14
        r6 = (c[i] / max(c[i - 6], EPS) - 1.0) / (a14 * math.sqrt(6.0))
        r24 = (c[i] / max(c[i - 24], EPS) - 1.0) / (a14 * math.sqrt(24.0))
        diffs = np.diff(c[i - 14:i + 1])
        up = float(np.mean(np.maximum(diffs, 0.0)))
        dn = float(np.mean(np.maximum(-diffs, 0.0)))
        rsi = (up / max(up + dn, EPS) - 0.5) * 2.0
        w20 = c[i - 19:i + 1]
        mu20, sd20 = float(np.mean(w20)), _safe_std(w20)
        bb = (c0 - mu20) / (2.0 * sd20)
        vma = max(float(np.mean(v[i - 19:i + 1])), EPS)
        vol_z = math.log(max(float(v[i]), EPS) / vma)
        path = float(np.sum(np.abs(np.diff(w20)))) + EPS
        er = abs(float(c[i] - c[i - 19])) / path
        ma12, ma48 = float(np.mean(c[i - 11:i + 1])), float(np.mean(c[i - 47:i + 1]))
        trend = (ma12 / max(ma48, EPS) - 1.0) / max(a14 * 4.0, EPS)
        body = float(c[i] - o[i]) / float(rng[i])
        lo_w = (min(float(o[i]), float(c[i])) - float(l[i])) / float(rng[i])
        up_w = (float(h[i]) - max(float(o[i]), float(c[i]))) / float(rng[i])
        wick = lo_w - up_w
        hi20, lo20 = float(np.max(h[i - 19:i + 1])), float(np.min(l[i - 19:i + 1]))
        donch = (c0 - lo20) / max(hi20 - lo20, EPS) * 2.0 - 1.0
        clv = ((c0 - float(l[i])) - (float(h[i]) - c0)) / float(rng[i])
        sv = signed_vol[i - 19:i + 1]
        sv_z = (signed_vol[i] - float(np.mean(sv))) / (_safe_std(sv) + EPS)
        # Strictly aligned benchmark residual momentum.  The panel loader has
        # already performed an inner join, so no historical value is backfilled.
        if np.isfinite(benchmark_lr[i - 47:i + 1]).all():
            x_b = benchmark_lr[i - 47:i + 1]
            y_b = logret[i - 47:i + 1]
            b_var = float(np.var(x_b)) + 1e-8
            beta = float(np.mean((y_b - np.mean(y_b)) * (x_b - np.mean(x_b)))) / b_var
            residual = y_b - beta * x_b
            idio = float(np.sum(residual[-6:])) / (math.sqrt(float(np.sum(residual[-24:] ** 2))) + 1e-5)
        else:
            idio = np.nan
        vals = np.asarray([r1, r6, r24, rsi, vol_z, bb, er, trend, body, wick,
                           donch, clv, sv_z, idio], dtype=np.float64)
        f[i] = np.clip(vals, -8.0, 8.0)
    return f, atr, names


@dataclass
class Events:
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    symbol: np.ndarray
    t0: np.ndarray
    t1: np.ndarray
    t0_idx: np.ndarray
    t1_idx: np.ndarray
    ret: np.ndarray
    atr: np.ndarray
    feature_names: List[str]
    label_stats: Dict[str, int]
    fee_bps: float = 5.0
    slippage_bps: float = 2.0


def _confirmed_touch(high: float, low: float, close: float, open_: float,
                     barrier_up: float, barrier_dn: float, atr: float) -> Tuple[bool, bool]:
    """Suppress isolated extreme wick touches unless close/body confirms."""
    wick_cap = max(4.0 * atr, 1e-6)
    up_raw = high >= barrier_up
    dn_raw = low <= barrier_dn
    # A spike that is many ATR away from the candle body is not a confirmed hit.
    up = up_raw and (close >= barrier_up or high - max(open_, close) <= 1.5 * wick_cap)
    dn = dn_raw and (close <= barrier_dn or min(open_, close) - low <= 1.5 * wick_cap)
    return bool(up), bool(dn)


def build_events(symbols: Sequence[str], panel: Dict[str, Dict[str, np.ndarray]],
                 timestamps: np.ndarray, horizon: int = 12,
                 fee_bps: float = 5.0, slippage_bps: float = 2.0,
                 tp_atr: float = 1.35, sl_atr: float = 1.00,
                 max_events: Optional[int] = None) -> Events:
    """Create mutually-exclusive anti-wick triple-barrier events."""
    all_x: List[np.ndarray] = []
    all_y: List[int] = []
    all_w: List[float] = []
    all_sym: List[str] = []
    all_t0: List[int] = []
    all_t1: List[int] = []
    all_i0: List[int] = []
    all_i1: List[int] = []
    all_ret: List[float] = []
    all_atr: List[float] = []
    names: List[str] = []
    ambiguous = 0
    wick_filtered = 0
    for s_idx, s in enumerate(symbols):
        q = panel[s]
        benchmark = panel[symbols[0]]["c"]
        feats, atr, fnames = causal_features(q["o"], q["h"], q["l"], q["c"], q["v"], benchmark)
        if not names:
            names = fnames
        n = len(q["c"])
        # t0 must have both a fully causal feature window and a complete label horizon.
        for i in range(60, n - horizon):
            if not np.isfinite(feats[i]).all() or not math.isfinite(float(atr[i])):
                continue
            px = float(q["c"][i])
            a = max(float(atr[i]), 1e-5)
            # Barrier levels and event returns are gross price movements.  The
            # round-trip fee/slippage is charged once by ``strategy_returns``
            # after a directional prediction is actually entered.
            up_bar = px * (1.0 + float(tp_atr) * a)
            dn_bar = px * (1.0 - float(sl_atr) * a)
            label = 1  # flat/time barrier
            end_i = i + horizon
            # ``ret`` is always a pure, direction-neutral gross return.  A
            # strategy applies the predicted direction sign and round-trip
            # costs exactly once at execution time.  In particular, a short
            # barrier is negative here, so negating it cannot turn a cost
            # into a positive contribution.
            event_ret = float(q["c"][end_i] / px - 1.0)
            first_touch: Optional[int] = None
            for j in range(i + 1, i + horizon + 1):
                raw_up = float(q["h"][j]) >= up_bar
                raw_dn = float(q["l"][j]) <= dn_bar
                # OHLC has no intrabar ordering.  Any same-bar raw double hit
                # is ambiguous even if a wick filter would reject one side.
                if raw_up and raw_dn:
                    ambiguous += 1
                    first_touch = -1
                    break
                hup, hdn = _confirmed_touch(float(q["h"][j]), float(q["l"][j]),
                                             float(q["c"][j]), float(q["o"][j]),
                                             up_bar, dn_bar, a)
                if raw_up or raw_dn:
                    raw_touch = True
                else:
                    raw_touch = False
                if raw_touch and not (hup or hdn):
                    wick_filtered += 1
                if hup:
                    first_touch = 2  # long
                    end_i = j
                    event_ret = float(up_bar / px - 1.0)
                    break
                if hdn:
                    first_touch = 0  # short
                    end_i = j
                    event_ret = float(dn_bar / px - 1.0)
                    break
            if first_touch == -1:
                continue
            if first_touch is not None:
                label = first_touch
            all_x.append(feats[i])
            all_y.append(label)
            all_sym.append(s)
            all_t0.append(int(timestamps[i]))
            all_t1.append(int(timestamps[end_i]))
            all_i0.append(i)
            all_i1.append(end_i)
            all_ret.append(event_ret)
            all_atr.append(a)
    if not all_x:
        raise ValueError("没有生成有效事件")
    x = np.asarray(all_x, dtype=np.float64)
    y = np.asarray(all_y, dtype=np.int64)
    t0 = np.asarray(all_t0, dtype=np.int64)
    t1 = np.asarray(all_t1, dtype=np.int64)
    i0 = np.asarray(all_i0, dtype=np.int64)
    i1 = np.asarray(all_i1, dtype=np.int64)
    ret = np.asarray(all_ret, dtype=np.float64)
    atrv = np.asarray(all_atr, dtype=np.float64)
    order = np.lexsort((np.asarray([symbols.index(s) for s in all_sym]), t0))
    x, y, t0, t1, i0, i1, ret, atrv = (z[order] for z in (x, y, t0, t1, i0, i1, ret, atrv))
    sym_arr = np.asarray(all_sym, dtype="U24")[order]
    if max_events is not None and len(y) > int(max_events):
        keep = np.linspace(0, len(y) - 1, int(max_events), dtype=np.int64)
        x, y, t0, t1, i0, i1, ret, atrv, sym_arr = (z[keep] for z in (x, y, t0, t1, i0, i1, ret, atrv, sym_arr))
    # Fold weights are computed only after a CPCV train mask is known.  Keep a
    # neutral, finite default here for backwards-compatible callers of
    # ``build_events`` and never use it as a source of test/holdout statistics.
    weights = np.ones(len(y), dtype=np.float64)
    stats = {"n_events": int(len(y)), "ambiguous_dropped": int(ambiguous),
             "wick_touches_filtered": int(wick_filtered),
             "class_0_short": int(np.sum(y == 0)), "class_1_flat": int(np.sum(y == 1)),
             "class_2_long": int(np.sum(y == 2))}
    return Events(x, y, weights, sym_arr, t0, t1, i0, i1, ret, atrv, names, stats,
                  fee_bps=float(fee_bps), slippage_bps=float(slippage_bps))


def sample_uniqueness_weights(i0: np.ndarray, i1: np.ndarray, ret: np.ndarray,
                              n_bars: int, decay_half_life: float = 24.0) -> np.ndarray:
    """Backwards-compatible single-symbol uniqueness helper.

    New training code must call :func:`compute_fold_sample_weights`, which
    receives an explicit train mask and computes every statistic inside that
    fold.  This helper remains useful for callers that already provide a
    single, train-only event slice.
    """
    i0 = np.asarray(i0, dtype=np.int64)
    i1 = np.asarray(i1, dtype=np.int64)
    ret = np.asarray(ret, dtype=np.float64)
    symbols = np.zeros(len(i0), dtype=np.int8)
    fake = Events(np.empty((len(i0), 0)), np.zeros(len(i0), dtype=np.int64),
                  np.ones(len(i0)), symbols, np.zeros(len(i0), dtype=np.int64),
                  np.zeros(len(i0), dtype=np.int64), i0, i1, ret,
                  np.zeros(len(i0)), [], {})
    return compute_fold_sample_weights(fake, np.ones(len(i0), dtype=bool),
                                       decay_half_life=decay_half_life)[np.ones(len(i0), dtype=bool)]


def compute_fold_sample_weights(events: Events, train_mask: np.ndarray,
                                decay_half_life: float = 24.0) -> np.ndarray:
    """Compute AFML sample weights strictly inside one CPCV train fold.

    Concurrency is built on an independent bar axis for each symbol.  Return
    attribution uses only the same symbol's train events, and time decay is
    anchored to that symbol's latest train timestamp.  The returned vector is
    zero outside ``train_mask`` and has mean one over the train rows.
    """
    mask = np.asarray(train_mask, dtype=bool)
    n = len(events.y)
    if mask.shape != (n,):
        raise ValueError("train_mask length mismatch")
    out = np.zeros(n, dtype=np.float64)
    train_idx = np.flatnonzero(mask)
    if len(train_idx) == 0:
        return out
    for symbol in np.unique(events.symbol[train_idx]):
        idx = train_idx[events.symbol[train_idx] == symbol]
        if len(idx) == 0:
            continue
        lo = int(np.min(events.t0_idx[idx]))
        hi = int(np.max(events.t1_idx[idx]))
        diff = np.zeros(max(hi - lo + 2, 2), dtype=np.int64)
        local_a = events.t0_idx[idx] - lo
        local_b = events.t1_idx[idx] - lo
        for a, b in zip(local_a, local_b):
            diff[int(a)] += 1
            diff[int(b) + 1] -= 1
        conc = np.cumsum(diff)[:-1]
        uniq = np.empty(len(idx), dtype=np.float64)
        for k, (a, b) in enumerate(zip(local_a, local_b)):
            c = conc[int(a):int(b) + 1]
            uniq[k] = float(np.mean(1.0 / np.maximum(c, 1)))
        absret = np.abs(np.asarray(events.ret[idx], dtype=np.float64))
        med = float(np.median(absret))
        med = max(med, 1e-8)
        attribution = 0.5 + np.minimum(absret / med, 3.0) / 3.0
        latest = float(np.max(events.t0_idx[idx]))
        age = np.maximum(0.0, latest - events.t0_idx[idx].astype(np.float64))
        time_decay = np.exp(-math.log(2.0) * age / max(float(decay_half_life), 1.0))
        out[idx] = np.maximum(uniq * attribution * time_decay, 1e-8)
    out[train_idx] /= max(float(np.mean(out[train_idx])), EPS)
    if not _finite(out[train_idx]):
        raise FloatingPointError("fold sample weights contain NaN/Inf")
    return out


class RobustScaler:
    """Train-only median/MAD winsorization and standardization."""

    def __init__(self) -> None:
        self.median: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None
        self.lo: Optional[np.ndarray] = None
        self.hi: Optional[np.ndarray] = None
        self.keep: Optional[np.ndarray] = None
        self.feature_names: List[str] = []

    def fit(self, x: np.ndarray, names: Sequence[str], corr_threshold: float = 0.985) -> "RobustScaler":
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError("scaler fit 输入为空")
        med0 = np.nanmedian(x, axis=0)
        fill = np.where(np.isfinite(x), x, med0[None, :])
        med = np.median(fill, axis=0)
        mad = np.median(np.abs(fill - med), axis=0)
        scale = np.maximum(1.4826 * mad, 1e-8)
        lo = med - 5.0 * scale
        hi = med + 5.0 * scale
        keep = np.ones(x.shape[1], dtype=bool)
        for j in range(x.shape[1]):
            if float(np.ptp(fill[:, j])) <= 1e-10:
                keep[j] = False
        # Train-fold-only correlation pruning.  Keep the earlier representative.
        corr = np.corrcoef(fill, rowvar=False) if fill.shape[1] > 1 else np.ones((1, 1))
        for i in range(fill.shape[1]):
            if not keep[i]:
                continue
            for j in range(i):
                if keep[j] and math.isfinite(float(corr[i, j])) and abs(float(corr[i, j])) >= corr_threshold:
                    keep[i] = False
                    break
        if not np.any(keep):
            keep[np.argmax(np.ptp(fill, axis=0))] = True
        self.median, self.scale, self.lo, self.hi, self.keep = med, scale, lo, hi, keep
        self.feature_names = [str(n) for n, k in zip(names, keep) if k]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.median is None or self.scale is None or self.lo is None or self.hi is None or self.keep is None:
            raise RuntimeError("scaler 尚未 fit")
        a = np.asarray(x, dtype=np.float64)
        a = np.where(np.isfinite(a), a, self.median[None, :])
        a = np.clip(a, self.lo[None, :], self.hi[None, :])
        z = (a - self.median[None, :]) / self.scale[None, :]
        z = z[:, self.keep]
        if not _finite(z):
            raise FloatingPointError("scaler transform 产生 NaN/Inf")
        return z

    def metadata(self) -> Dict[str, Any]:
        if self.median is None or self.scale is None or self.lo is None or self.hi is None or self.keep is None:
            raise RuntimeError("scaler 尚未 fit")
        return {"median": self.median.tolist(), "scale": self.scale.tolist(),
                "winsor_lo": self.lo.tolist(), "winsor_hi": self.hi.tolist(),
                "keep_mask": self.keep.astype(int).tolist(), "feature_names": self.feature_names}


def effective_class_weights(y: np.ndarray, beta: float = 0.999) -> np.ndarray:
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=3).astype(np.float64)
    w = np.zeros(3, dtype=np.float64)
    for k, n in enumerate(counts):
        w[k] = (1.0 - beta) / max(1.0 - beta ** max(n, 1.0), EPS)
    w *= 3.0 / max(float(w.sum()), EPS)
    return w


def weighted_focal_loss(logits: np.ndarray, y: np.ndarray, sample_w: np.ndarray,
                        class_w: np.ndarray, gamma: float = 1.5) -> Tuple[float, np.ndarray]:
    """Focal loss where pt is computed from *unweighted* CE."""
    p = _softmax(logits)
    yi = np.asarray(y, dtype=np.int64)
    ce = -np.log(np.maximum(p[np.arange(len(y)), yi], 1e-12))
    pt = np.exp(-ce)  # deliberately before class weighting
    loss_vec = sample_w * class_w[yi] * ((1.0 - pt) ** gamma) * ce
    return float(np.sum(loss_vec) / max(float(np.sum(sample_w)), EPS)), p


class NumpyMLP:
    """Small deterministic MLP used by both the fallback teacher and student."""

    def __init__(self, in_dim: int, h1: int, h2: int, out_dim: int = 3, seed: int = 17) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, math.sqrt(2.0 / max(in_dim, 1)), (in_dim, h1)).astype(np.float64)
        self.b1 = np.zeros(h1, dtype=np.float64)
        self.w2 = rng.normal(0, math.sqrt(2.0 / h1), (h1, h2)).astype(np.float64)
        self.b2 = np.zeros(h2, dtype=np.float64)
        self.w3 = rng.normal(0, math.sqrt(2.0 / h2), (h2, out_dim)).astype(np.float64)
        self.b3 = np.zeros(out_dim, dtype=np.float64)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(z2, 0.0)
        return h2 @ self.w3 + self.b3, (z1, z2)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return _softmax(self.forward(x)[0])

    def fit_teacher(self, x: np.ndarray, y: np.ndarray, sw: np.ndarray,
                    epochs: int = 8, lr: float = 0.01, seed: int = 17) -> Dict[str, Any]:
        cw = effective_class_weights(y)
        rng = np.random.default_rng(seed)
        n = len(y)
        losses: List[float] = []
        for _ in range(max(1, epochs)):
            order = rng.permutation(n)
            for start in range(0, n, min(512, n)):
                ix = order[start:start + min(512, n)]
                xb, yb, wb = x[ix], y[ix], sw[ix]
                logits, (z1, z2) = self.forward(xb)
                loss, p = weighted_focal_loss(logits, yb, wb, cw)
                losses.append(loss)
                one = np.zeros_like(p)
                one[np.arange(len(yb)), yb] = 1.0
                ce_unweighted_grad = (p - one) / max(len(yb), 1)
                # Focal modulation is applied to the gradient as a stable first-order
                # approximation.  Class/sample weights remain single-application.
                pt = p[np.arange(len(yb)), yb]
                mod = wb * cw[yb] * np.power(np.maximum(1.0 - pt, 1e-6), 1.5)
                grad = ce_unweighted_grad * mod[:, None]
                grad = np.clip(grad, -5.0, 5.0)
                g_w3 = np.maximum(z2, 0.0).T @ grad
                g_b3 = grad.sum(axis=0)
                gh2 = grad @ self.w3.T
                gz2 = gh2 * (z2 > 0.0)
                g_w2 = np.maximum(z1, 0.0).T @ gz2
                g_b2 = gz2.sum(axis=0)
                gh1 = gz2 @ self.w2.T
                gz1 = gh1 * (z1 > 0.0)
                g_w1 = xb.T @ gz1
                g_b1 = gz1.sum(axis=0)
                grads = [g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]
                if not all(_finite(g) for g in grads):
                    raise FloatingPointError("Teacher 梯度含 NaN/Inf")
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                clip = min(1.0, 5.0 / max(norm, EPS))
                self.w1 -= lr * clip * g_w1
                self.b1 -= lr * clip * g_b1
                self.w2 -= lr * clip * g_w2
                self.b2 -= lr * clip * g_b2
                self.w3 -= lr * clip * g_w3
                self.b3 -= lr * clip * g_b3
        return {"backend": "numpy", "class_weights": cw.tolist(),
                "focal_unweighted_pt": True, "loss": float(np.mean(losses[-max(1, n // 512):]))}

    def fit_student(self, x: np.ndarray, y: np.ndarray, teacher_p: np.ndarray,
                    sw: np.ndarray, epochs: int = 10, lr: float = 0.02,
                    temperature: float = 2.0, alpha: float = 0.65, seed: int = 19) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        n = len(y)
        losses: List[float] = []
        teacher_t = _softmax(np.log(np.maximum(teacher_p, 1e-8)) / temperature)
        for _ in range(max(1, epochs)):
            order = rng.permutation(n)
            for start in range(0, n, min(512, n)):
                ix = order[start:start + min(512, n)]
                xb, yb, wb, tp = x[ix], y[ix], sw[ix], teacher_t[ix]
                logits, (z1, z2) = self.forward(xb)
                p = _softmax(logits / temperature)
                one = np.zeros_like(p)
                one[np.arange(len(yb)), yb] = 1.0
                grad_hard = p - one
                grad_kl = p - tp
                grad = ((1.0 - alpha) * grad_hard + alpha * grad_kl) * wb[:, None] / max(len(yb), 1)
                hard_loss = -np.log(np.maximum(p[np.arange(len(yb)), yb], 1e-12))
                kl_loss = np.sum(tp * (np.log(np.maximum(tp, 1e-12)) - np.log(np.maximum(p, 1e-12))), axis=1)
                losses.append(float(np.mean((1.0 - alpha) * hard_loss + alpha * kl_loss)))
                g_w3 = np.maximum(z2, 0.0).T @ grad
                g_b3 = grad.sum(axis=0)
                gz2 = (grad @ self.w3.T) * (z2 > 0.0)
                g_w2 = np.maximum(z1, 0.0).T @ gz2
                g_b2 = gz2.sum(axis=0)
                gz1 = (gz2 @ self.w2.T) * (z1 > 0.0)
                g_w1 = xb.T @ gz1
                g_b1 = gz1.sum(axis=0)
                grads = [g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]
                if not all(_finite(g) for g in grads):
                    raise FloatingPointError("Student 梯度含 NaN/Inf")
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                clip = min(1.0, 5.0 / max(norm, EPS))
                self.w1 -= lr * clip * g_w1
                self.b1 -= lr * clip * g_b1
                self.w2 -= lr * clip * g_w2
                self.b2 -= lr * clip * g_b2
                self.w3 -= lr * clip * g_w3
                self.b3 -= lr * clip * g_b3
        return {"backend": "numpy", "temperature": temperature, "alpha_kl": alpha,
                "loss": float(np.mean(losses)) if losses else 0.0}

    def parameter_count(self) -> int:
        return int(sum(a.size for a in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3)))


if torch is not None:  # pragma: no cover - optional GPU path
    class TorchTeacherNet(nn.Module):
        def __init__(self, in_dim: int, h1: int = 64, h2: int = 32) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 3))

        def forward(self, x: Any) -> Any:
            return self.net(x)


    class TorchStudentNet(nn.Module):
        def __init__(self, in_dim: int, h1: int = 48, h2: int = 24) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.ReLU(),
                                     nn.Linear(h1, h2), nn.ReLU(),
                                     nn.Linear(h2, 3))

        def forward(self, x: Any) -> Any:
            return self.net(x)


def train_teacher_torch(x: np.ndarray, y: np.ndarray, sw: np.ndarray,
                        epochs: int = 4, seed: int = 17) -> Tuple[Any, Dict[str, Any]]:
    """Optional DataParallel + AMP Teacher path with unscale/clip/finite checks."""
    if torch is None:
        raise RuntimeError("torch unavailable")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: Any = TorchTeacherNet(x.shape[1])
    gpu_count = int(torch.cuda.device_count())
    # DataParallel cannot split a batch smaller than the number of devices.
    # Keep the single-device path for tiny mock batches and smoke tests.
    use_parallel = bool(device.type == "cuda" and gpu_count > 1 and len(x) >= gpu_count)
    if use_parallel:
        model = nn.DataParallel(model)
    model.to(device)
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    wt = torch.as_tensor(sw, dtype=torch.float32, device=device)
    cw = torch.as_tensor(effective_class_weights(y), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    amp_enabled = bool(device.type == "cuda")
    scaler = _amp_scaler(amp_enabled)
    if scaler is None:
        raise RuntimeError("PyTorch GradScaler API unavailable")
    model.train()
    for _ in range(max(1, epochs)):
        opt.zero_grad(set_to_none=True)
        with _amp_context(amp_enabled):
            logits = model(xt)
            ce = F.cross_entropy(logits, yt, weight=None, reduction="none")
            pt = torch.exp(-ce)
            loss = (wt * cw[yt] * (1.0 - pt).pow(1.5) * ce).sum() / wt.sum().clamp_min(1e-8)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError("Torch Teacher 梯度含 NaN/Inf")
        scaler.step(opt)
        scaler.update()
    # Return the underlying module so downstream state_dict consumers never
    # depend on a ``module.`` prefix produced by DataParallel.
    if isinstance(model, nn.DataParallel):
        model = model.module
    return model, {"backend": "torch", "device": str(device), "gpu_count": gpu_count,
                   "data_parallel": use_parallel, "amp": amp_enabled,
                   "class_weights": effective_class_weights(y).tolist(), "focal_unweighted_pt": True}


def train_student_torch(x: np.ndarray, y: np.ndarray, teacher_p: np.ndarray,
                        sw: np.ndarray, epochs: int = 8, seed: int = 19,
                        temperature: float = 2.0, alpha: float = 0.65
                        ) -> Tuple[Any, Dict[str, Any]]:
    """Distill the Student entirely in PyTorch before NumPy export."""
    if torch is None:
        raise RuntimeError("torch unavailable")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: Any = TorchStudentNet(x.shape[1])
    gpu_count = int(torch.cuda.device_count())
    use_parallel = bool(device.type == "cuda" and gpu_count > 1 and len(x) >= gpu_count)
    if use_parallel:
        model = nn.DataParallel(model)
    model.to(device)
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    wt = torch.as_tensor(sw, dtype=torch.float32, device=device)
    teacher_t = torch.softmax(torch.log(torch.as_tensor(np.maximum(teacher_p, 1e-8),
                                                         dtype=torch.float32, device=device)) /
                              float(temperature), dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    amp_enabled = bool(device.type == "cuda")
    scaler = _amp_scaler(amp_enabled)
    if scaler is None:
        raise RuntimeError("PyTorch GradScaler API unavailable")
    losses: List[float] = []
    model.train()
    for _ in range(max(1, epochs)):
        opt.zero_grad(set_to_none=True)
        with _amp_context(amp_enabled):
            logits = model(xt)
            p = torch.softmax(logits / float(temperature), dim=1)
            hard = F.cross_entropy(logits / float(temperature), yt, reduction="none")
            kl = torch.sum(teacher_t * (torch.log(torch.clamp(teacher_t, min=1e-8)) -
                                        torch.log(torch.clamp(p, min=1e-8))), dim=1)
            loss = (wt * ((1.0 - float(alpha)) * hard + float(alpha) * kl)).sum() / wt.sum().clamp_min(1e-8)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not all(torch.isfinite(param.grad).all() for param in model.parameters()
                   if param.grad is not None):
            raise FloatingPointError("Torch Student gradient contains NaN/Inf")
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
    if isinstance(model, nn.DataParallel):
        model = model.module
    return model, {"backend": "torch", "device": str(device), "gpu_count": gpu_count,
                   "data_parallel": use_parallel, "amp": amp_enabled,
                   "temperature": float(temperature), "alpha_kl": float(alpha),
                   "loss": float(np.mean(losses)) if losses else 0.0}


def _torch_predict(model: Any, x: np.ndarray) -> np.ndarray:
    """Run a Torch model and return finite C-contiguous float32 probabilities."""
    if torch is None:
        raise RuntimeError("torch unavailable")
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = torch.softmax(model(torch.as_tensor(x, dtype=torch.float32, device=device)), dim=1)
    result = np.ascontiguousarray(out.detach().cpu().numpy(), dtype=np.float32)
    if not result.flags["C_CONTIGUOUS"] or not _finite(result):
        raise FloatingPointError("Torch prediction contains NaN/Inf")
    return result


def _torch_student_to_numpy(model: Any) -> NumpyMLP:
    """Copy a trained Torch Student into the export-compatible NumPy shape."""
    if torch is None:
        raise RuntimeError("torch unavailable")
    base = model.module if isinstance(model, nn.DataParallel) else model
    layers = [m for m in base.net if isinstance(m, nn.Linear)]
    if len(layers) != 3:
        raise ValueError("unexpected Torch Student architecture")
    student = NumpyMLP(layers[0].in_features, layers[0].out_features,
                       layers[1].out_features, layers[2].out_features, seed=0)
    for target, layer in zip((student.w1, student.w2, student.w3), layers):
        target[...] = np.asarray(layer.weight.detach().cpu().numpy(), dtype=np.float64).T
    for target, layer in zip((student.b1, student.b2, student.b3), layers):
        target[...] = np.asarray(layer.bias.detach().cpu().numpy(), dtype=np.float64)
    return student


def cpcv_splits(t0: np.ndarray, t1: np.ndarray, timestamps: np.ndarray,
                n_groups: int = 6, k_test: int = 2, embargo_hours: int = 24,
                holdout_fraction: float = 0.15) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Timestamp-group CPCV with exact event-time purge and post-test embargo."""
    unique = np.asarray(sorted(set(int(x) for x in t0)), dtype=np.int64)
    holdout_start_pos = max(1, int(math.floor(len(unique) * (1.0 - holdout_fraction))))
    holdout_start = int(unique[holdout_start_pos])
    pre = unique[unique < holdout_start]
    if len(pre) < n_groups * 4:
        raise ValueError("CPCV 训练区时间组不足")
    edges = np.linspace(0, len(pre), n_groups + 1, dtype=np.int64)
    groups = [pre[edges[g]:edges[g + 1]] for g in range(n_groups)]
    valid_global = t1 < holdout_start
    holdout_embargo_ms = int(embargo_hours * BAR_MS)
    # A pre-holdout event may be label-purged by an event ending at the
    # holdout boundary, or embargoed when its start is immediately before the
    # untouched holdout.  Both conditions are applied to every CPCV train
    # mask below.
    holdout_embargo = (t0 < holdout_start) & (t0 >= holdout_start - holdout_embargo_ms)
    holdout_boundary_purge = t1 >= holdout_start
    combos = list(itertools.combinations(range(n_groups), k_test))
    splits: List[Dict[str, Any]] = []
    purge_total = embargo_total = 0
    for combo_id, combo in enumerate(combos):
        test_ts = np.concatenate([groups[g] for g in combo])
        test_start, test_end = int(test_ts.min()), int(test_ts.max())
        test = valid_global & np.isin(t0, test_ts) & (t1 < holdout_start)
        train = valid_global & ~test & ~holdout_embargo & ~holdout_boundary_purge
        # Test groups can be disjoint, for example groups (0, 5).  Purging the
        # single min-to-max interval incorrectly removes every middle group
        # and can leave an empty training fold.  Purge each test block's event
        # interval independently, then apply embargo after each block.
        block_bounds = []
        for g in combo:
            block_rows = valid_global & np.isin(t0, groups[g])
            if not np.any(block_rows):
                continue
            # The embargo anchor is the event-time max(t1) of the test block,
            # never merely the last test start timestamp max(t0).
            block_bounds.append((int(groups[g].min()), int(np.max(t1[block_rows]))))
        purge_mask = np.zeros(len(t0), dtype=bool)
        embargo_mask = np.zeros(len(t0), dtype=bool)
        for block_start, block_end in block_bounds:
            purge_mask |= train & (t0 <= block_end) & (t1 >= block_start)
            embargo_end = block_end + holdout_embargo_ms
            embargo_mask |= train & (t0 > block_end) & (t0 <= embargo_end)
        train &= ~purge_mask
        train &= ~embargo_mask
        # Explicit event interval assertions.  A train event cannot overlap test,
        # and no post-test train start may fall inside the embargo interval.
        overlap_after_purge = np.zeros(len(t0), dtype=bool)
        for block_start, block_end in block_bounds:
            overlap_after_purge |= (t0 <= block_end) & (t1 >= block_start)
        if np.any(overlap_after_purge & train):
            raise AssertionError("CPCV purge 泄漏")
        embargo_after = np.zeros(len(t0), dtype=bool)
        for _, block_end in block_bounds:
            embargo_after |= (t0 > block_end) & (t0 <= block_end + holdout_embargo_ms)
        if np.any(embargo_after & train):
            raise AssertionError("CPCV embargo 泄漏")
        purge_total += int(np.sum(purge_mask))
        embargo_total += int(np.sum(embargo_mask))
        splits.append({"combo_id": combo_id, "test_groups": list(combo), "train_mask": train,
                       "test_mask": test, "purged": int(np.sum(purge_mask)),
                       "embargoed": int(np.sum(embargo_mask)), "test_start": test_start,
                       "test_end": test_end, "test_blocks": block_bounds,
                       "embargo_hours": int(embargo_hours)})
    holdout = (t0 >= holdout_start) & (t1 >= t0)
    # Five complete paths for N=6, k=2.  Every path consists of three disjoint
    # test pairings from a round-robin perfect matching.
    matchings: List[List[Tuple[int, int]]] = []
    circle = list(range(n_groups))
    for _ in range(n_groups - 1):
        matchings.append([(circle[i], circle[-1 - i]) for i in range(n_groups // 2)])
        circle = [circle[0]] + [circle[-1]] + circle[1:-1]
    paths = [{"path_id": i, "combo_ids": [combos.index(tuple(sorted(pair))) for pair in matching]}
             for i, matching in enumerate(matchings)]
    meta = {"n_groups": n_groups, "k_test": k_test, "n_combinations": len(combos),
            "phi_paths": len(paths), "holdout_start": holdout_start,
            "untouched_holdout_n": int(np.sum(holdout)), "purged_total": purge_total,
            "embargoed_total": embargo_total, "embargo_hours": embargo_hours,
            "holdout_boundary_purged_n": int(np.sum(holdout_boundary_purge & (t0 < holdout_start))),
            "holdout_embargoed_n": int(np.sum(holdout_embargo)),
            "zero_leakage_assertions": True, "paths": paths}
    return splits, {"meta": meta, "holdout_mask": holdout}


def sharpe_stats(returns: np.ndarray, period_hours: float = 1.0) -> Dict[str, float]:
    """Risk statistics for equal-weight event-cycle portfolio returns.

    ``returns`` contains one observation per timestamp bucket, rather than one
    observation per symbol/event.  The annualization factor therefore uses the
    observed event holding period and does not multiply overlapping multi-asset
    events by ``sqrt(365*24)``.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    ph = max(float(period_hours), 1.0)
    ann_factor = math.sqrt(365.0 * 24.0 / ph)
    if len(r) < 2:
        return {"n": float(len(r)), "mean_return": float(np.mean(r)) if len(r) else 0.0,
                "std_return": 0.0, "sharpe_non_annualized": 0.0, "sharpe": 0.0,
                "sortino": 0.0, "calmar": 0.0, "max_drawdown": 0.0,
                "period_hours": ph, "annualization_factor": ann_factor,
                "skew": 0.0, "excess_kurtosis": 0.0}
    mu, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    non_ann = mu / max(sd, EPS)
    sr = non_ann * ann_factor
    downside = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))
    sortino = mu / max(downside, EPS) * ann_factor
    equity = np.cumprod(np.maximum(1.0 + r, 1e-9))
    running = np.maximum.accumulate(equity)
    drawdown = equity / np.maximum(running, EPS) - 1.0
    max_dd = float(np.min(drawdown))
    years = len(r) * ph / (365.0 * 24.0)
    cagr = float(equity[-1] ** (1.0 / max(years, EPS)) - 1.0)
    calmar = cagr / max(abs(max_dd), EPS) if max_dd < -EPS else 0.0
    z = (r - mu) / max(sd, EPS)
    return {"n": float(len(r)), "mean_return": mu, "std_return": sd,
            "sharpe_non_annualized": non_ann, "sharpe": sr,
            "sortino": sortino, "calmar": float(calmar),
            "max_drawdown": max_dd, "period_hours": ph,
            "annualization_factor": ann_factor, "skew": float(np.mean(z ** 3)),
            "excess_kurtosis": float(np.mean(z ** 4) - 3.0)}


def psr(sharpe: float, benchmark: float, n_obs: int, skew: float, excess_kurtosis: float) -> float:
    """Probabilistic Sharpe Ratio for *non-annualized* per-period returns.

    Bailey and López de Prado use the raw fourth central moment
    ``gamma_4 = excess_kurtosis + 3``.  Keeping the statistic in per-period
    units is essential because annualizing the numerator without annualizing
    the sampling distribution changes the probability itself.
    """
    if n_obs < 2:
        return 0.0
    raw_kurtosis = excess_kurtosis + 3.0
    denom2 = 1.0 - skew * sharpe + ((raw_kurtosis - 1.0) / 4.0) * sharpe * sharpe
    denom = math.sqrt(max(denom2, 1e-12))
    z = (sharpe - benchmark) * math.sqrt(max(n_obs - 1, 1)) / denom
    return float(np.clip(_normal_cdf(z), 0.0, 1.0))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Euler--Mascheroni expected maximum of trial Sharpe estimates.

    ``sharpe_variance`` is the observed cross-trial variance of the
    non-annualized Sharpe estimates.  The two normal quantiles are the full
    Bailey--López de Prado approximation, including the Euler--Mascheroni
    correction, rather than an asymptotic ``sqrt(2 log N)`` shortcut.
    """
    n = max(int(n_trials), 1)
    if n <= 1:
        return 0.0
    variance = float(sharpe_variance)
    if not math.isfinite(variance) or variance < 0.0:
        variance = 0.0
    sigma = math.sqrt(variance)
    gamma_e = 0.5772156649015329
    p1 = min(max(1.0 - 1.0 / n, 1e-12), 1.0 - 1e-12)
    p2 = min(max(1.0 - 1.0 / (n * math.e), 1e-12), 1.0 - 1e-12)
    z1 = NormalDist().inv_cdf(p1)
    z2 = NormalDist().inv_cdf(p2)
    return float(sigma * ((1.0 - gamma_e) * z1 + gamma_e * z2))


def dsr(sharpe: float, n_obs: int, n_trials: int, skew: float,
        excess_kurtosis: float, sharpe_variance: Optional[float] = None,
        trial_sharpes: Optional[Sequence[float]] = None) -> Tuple[float, float]:
    """Return ``(SR_0, DSR)`` in non-annualized per-period units.

    Callers with several realized trials should pass ``trial_sharpes`` so the
    variance is measured from those actual estimates.  The explicit variance
    argument remains useful for a precomputed cross-trial estimate and is
    protected against NaN, negative, and one-trial degeneracies.
    """
    values = None if trial_sharpes is None else np.asarray(list(trial_sharpes), dtype=np.float64)
    if values is not None:
        values = values[np.isfinite(values)]
        variance = float(np.var(values, ddof=1)) if len(values) >= 2 else 0.0
    elif sharpe_variance is not None:
        variance = float(sharpe_variance)
    else:
        variance = 0.0
    sr0 = expected_max_sharpe(n_trials, variance)
    return sr0, psr(float(sharpe), sr0, int(n_obs), float(skew), float(excess_kurtosis))


def strategy_returns(prob: np.ndarray, event_ret: np.ndarray,
                     fee_bps: float = 5.0, slippage_bps: float = 2.0,
                     conf_threshold: float = 0.0) -> np.ndarray:
    """Apply one directional sign and one round-trip cost per entry.

    ``event_ret`` is a pure gross price return.  A short prediction reverses
    that return and pays the same two-sided cost as a long prediction.  A
    confidence threshold turns uncertain argmax predictions into flat rows.
    """
    p = np.asarray(prob, dtype=np.float64)
    gross = np.asarray(event_ret, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(gross) != len(p):
        raise ValueError("strategy_returns input shape mismatch")
    threshold = float(np.clip(conf_threshold, 0.0, 1.0))
    cls = np.argmax(p, axis=1)
    confident = np.max(p, axis=1) >= threshold
    direction = np.where(confident, cls - 1, 0)
    cost = 2.0 * (float(fee_bps) + float(slippage_bps)) / 10_000.0
    return np.where(direction > 0, gross - cost,
                    np.where(direction < 0, -gross - cost, 0.0))


def portfolio_returns(prob: np.ndarray, event_ret: np.ndarray,
                      t0: np.ndarray, t1: np.ndarray, fee_bps: float = 5.0,
                      slippage_bps: float = 2.0, conf_threshold: float = 0.0
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate overlapping multi-symbol events into equal-weight time buckets."""
    r_event = strategy_returns(prob, event_ret, fee_bps=fee_bps,
                               slippage_bps=slippage_bps,
                               conf_threshold=conf_threshold)
    ts = np.asarray(t0, dtype=np.int64)
    te = np.asarray(t1, dtype=np.int64)
    if len(ts) != len(r_event) or len(te) != len(r_event):
        raise ValueError("portfolio_returns 输入长度不一致")
    if len(ts) == 0:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    times, inverse = np.unique(ts, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(times)).astype(np.float64)
    sums = np.bincount(inverse, weights=r_event, minlength=len(times))
    durations = (te.astype(np.float64) - ts.astype(np.float64)) / BAR_MS
    duration_sum = np.bincount(inverse, weights=durations, minlength=len(times))
    return times, sums / np.maximum(counts, 1.0), duration_sum / np.maximum(counts, 1.0)


def train_and_score(events: Events, split_info: Dict[str, Any],
                    output_dir: Path, seed: int = 17,
                    use_torch: bool = True, require_torch: bool = False,
                    conf_threshold: float = 0.0) -> Dict[str, Any]:
    if require_torch and (not use_torch or torch is None):
        raise RuntimeError("--require-torch requires an available PyTorch runtime")
    splits = split_info["splits"]
    # Every CPCV combination gets an independent train-only scaler, Teacher,
    # and Student.  This prevents later test combinations from contaminating
    # either robust statistics or learned weights.
    combo_predictions: Dict[int, np.ndarray] = {}
    combo_returns: Dict[int, np.ndarray] = {}
    combo_times: Dict[int, np.ndarray] = {}
    combo_periods: Dict[int, np.ndarray] = {}
    first_scaler: Optional[RobustScaler] = None
    first_student: Optional[NumpyMLP] = None
    first_x_all: Optional[np.ndarray] = None
    first_student_info: Dict[str, Any] = {}
    teacher_info: Dict[str, Any] = {}
    for combo_id, sp in enumerate(splits):
        train_mask = sp["train_mask"]
        scaler_i = RobustScaler().fit(events.x[train_mask], events.feature_names)
        x_i = scaler_i.transform(events.x)
        train_x = x_i[train_mask]
        train_y = events.y[train_mask]
        # Every weight statistic is recomputed from this combination's
        # train-only rows.  Test and untouched-holdout rows are never visible
        # to concurrency, return attribution, or time-decay calculations.
        train_w_all = compute_fold_sample_weights(events, train_mask)
        train_w = train_w_all[train_mask]
        teacher_np = NumpyMLP(x_i.shape[1], 64, 32, 3, seed=seed + combo_id)
        fold_teacher_info: Dict[str, Any]
        if use_torch and torch is not None:
            try:
                torch_model, fold_teacher_info = train_teacher_torch(train_x, train_y, train_w, epochs=4, seed=seed + combo_id)
                teacher_p_all = _torch_predict(torch_model, x_i)
            except Exception as exc:  # fallback remains deterministic and auditable
                if require_torch:
                    raise RuntimeError(f"Torch Teacher failed under --require-torch: {exc}") from exc
                fold_teacher_info = {"backend": "numpy", "torch_fallback_reason": str(exc)}
                teacher_np.fit_teacher(train_x, train_y, train_w, epochs=5, seed=seed + combo_id)
                teacher_p_all = teacher_np.predict(x_i)
        else:
            fold_teacher_info = {"backend": "numpy", "torch_available": torch is not None}
            teacher_np.fit_teacher(train_x, train_y, train_w, epochs=5, seed=seed + combo_id)
            teacher_p_all = teacher_np.predict(x_i)
        if not _finite(teacher_p_all):
            raise FloatingPointError("Teacher 输出含 NaN/Inf")
        student_i: NumpyMLP
        if use_torch and torch is not None:
            try:
                torch_student, student_info_i = train_student_torch(
                    train_x, train_y, teacher_p_all[train_mask], train_w,
                    epochs=8, seed=seed + combo_id + 2)
                student_p_all = _torch_predict(torch_student, x_i)
                student_i = _torch_student_to_numpy(torch_student)
            except Exception as exc:
                if require_torch:
                    raise RuntimeError(f"Torch Student failed under --require-torch: {exc}") from exc
                student_i = NumpyMLP(x_i.shape[1], 48, 24, 3, seed=seed + combo_id + 2)
                student_info_i = {"backend": "numpy", "torch_fallback_reason": str(exc)}
                student_info_i.update(student_i.fit_student(
                    train_x, train_y, teacher_p_all[train_mask], train_w,
                    epochs=8, seed=seed + combo_id + 2))
                student_p_all = student_i.predict(x_i)
        else:
            student_i = NumpyMLP(x_i.shape[1], 48, 24, 3, seed=seed + combo_id + 2)
            student_info_i = student_i.fit_student(train_x, train_y, teacher_p_all[train_mask], train_w,
                                                   epochs=8, seed=seed + combo_id + 2)
            student_p_all = student_i.predict(x_i)
        if not _finite(student_p_all):
            raise FloatingPointError("Student 输出含 NaN/Inf")
        ix = sp["test_mask"]
        combo_predictions[combo_id] = student_p_all[ix]
        ct, cr, cp = portfolio_returns(student_p_all[ix], events.ret[ix], events.t0[ix], events.t1[ix],
                                       fee_bps=events.fee_bps, slippage_bps=events.slippage_bps,
                                       conf_threshold=conf_threshold)
        combo_times[combo_id] = ct
        combo_returns[combo_id] = cr
        combo_periods[combo_id] = cp
        if combo_id == 0:
            first_scaler, first_student, first_x_all = scaler_i, student_i, x_i
            first_student_info, teacher_info = student_info_i, fold_teacher_info

    if first_scaler is None or first_student is None or first_x_all is None:
        raise RuntimeError("CPCV 未产生首个训练折")
    combo_stats: List[Dict[str, float]] = []
    for combo_id in range(len(splits)):
        r = combo_returns[combo_id]
        combo_stats.append(sharpe_stats(
            r, float(np.mean(combo_periods[combo_id])) if len(combo_periods[combo_id]) else 1.0))
    trial_sharpes = [float(st["sharpe_non_annualized"]) for st in combo_stats]
    combo_metrics: List[Dict[str, Any]] = []
    for combo_id, sp in enumerate(splits):
        r = combo_returns[combo_id]
        st = combo_stats[combo_id]
        sr = float(st["sharpe_non_annualized"])
        sr0, d = dsr(sr, int(st["n"]), len(splits), st["skew"],
                     st["excess_kurtosis"], trial_sharpes=trial_sharpes)
        combo_metrics.append({"combo_id": combo_id, "test_groups": sp["test_groups"],
                              "purged": sp["purged"], "embargoed": sp["embargoed"],
                              "test_start": sp["test_start"], "test_end": sp["test_end"],
                              "returns_n": int(len(r)), **st, "sr0": sr0,
                              "expected_max_sharpe": sr0,
                              "expected_max_sharpe_annualized": sr0 * float(st["annualization_factor"]),
                              "psr": psr(sr, 0.0, int(st["n"]), st["skew"], st["excess_kurtosis"]),
                              "dsr": d})
    path_metrics: List[Dict[str, Any]] = []
    for path in split_info["cpcv_meta"]["paths"]:
        parts = [(combo_times[c], combo_returns[c], combo_periods[c]) for c in path["combo_ids"]]
        times = np.concatenate([p[0] for p in parts])
        r0 = np.concatenate([p[1] for p in parts])
        periods = np.concatenate([p[2] for p in parts])
        order = np.argsort(times, kind="mergesort")
        r = r0[order]
        st = sharpe_stats(r, float(np.mean(periods[order])) if len(periods) else 1.0)
        sr = float(st["sharpe_non_annualized"])
        expected, d = dsr(sr, int(st["n"]), len(splits), st["skew"],
                          st["excess_kurtosis"], trial_sharpes=trial_sharpes)
        path_metrics.append({"path_id": path["path_id"], "combo_ids": path["combo_ids"],
                             "unique_timestamps": int(len(np.unique(times))), **st,
                             "sr0": expected, "expected_max_sharpe": expected,
                             "expected_max_sharpe_annualized": expected * float(st["annualization_factor"]),
                             "psr": psr(sr, 0.0, int(st["n"]), st["skew"], st["excess_kurtosis"]), "dsr": d,
                             "dsr_gate": bool(d >= 0.95)})
    hold = split_info["holdout_mask"]
    hold_t, hold_r, hold_p = portfolio_returns(first_student.predict(first_x_all[hold]), events.ret[hold],
                                               events.t0[hold], events.t1[hold],
                                               fee_bps=events.fee_bps, slippage_bps=events.slippage_bps,
                                               conf_threshold=conf_threshold)
    hold_st = sharpe_stats(hold_r, float(np.mean(hold_p)) if len(hold_p) else 1.0)
    hold_sr = float(hold_st["sharpe_non_annualized"])
    hold_expected, hold_dsr = dsr(hold_sr, int(hold_st["n"]), len(splits), hold_st["skew"],
                                  hold_st["excess_kurtosis"], trial_sharpes=trial_sharpes)
    hold_psr = psr(hold_sr, 0.0, int(hold_st["n"]), hold_st["skew"], hold_st["excess_kurtosis"])
    gate_passed = bool(all(float(m["dsr"]) >= 0.95 for m in path_metrics))
    manifest = export_student(output_dir, first_student, first_scaler, first_scaler.feature_names,
                              {"teacher": teacher_info, "student": first_student_info,
                               "student_parameter_count": first_student.parameter_count(),
                               "path_metrics": path_metrics,
                               "untouched_holdout": {**hold_st, "expected_max_sharpe": hold_expected,
                                                       "sr0": hold_expected,
                                                       "expected_max_sharpe_annualized": hold_expected * float(hold_st["annualization_factor"]),
                                                       "psr": hold_psr, "dsr": hold_dsr},
                               "dsr_gate_threshold": 0.95, "hard_dsr_gate_passed": gate_passed},
                               events.x[0][first_scaler.keep], first_x_all[0],
                               first_student.predict(first_x_all[0:1])[0])
    return {"teacher": teacher_info, "student": first_student_info, "student_parameter_count": first_student.parameter_count(),
            "scaler": first_scaler, "cpcv_combinations": combo_metrics, "cpcv_paths": path_metrics,
            "untouched_holdout": {**hold_st, "expected_max_sharpe": hold_expected,
                                   "sr0": hold_expected,
                                   "expected_max_sharpe_annualized": hold_expected * float(hold_st["annualization_factor"]),
                                   "psr": hold_psr, "dsr": hold_dsr},
            "hard_dsr_gate_passed": gate_passed, "manifest": manifest}


def export_student(output_dir: Path, student: NumpyMLP, scaler: RobustScaler,
                   feature_names: Sequence[str], cpcv: Dict[str, Any],
                   golden_raw_input: np.ndarray, golden_scaled_input: np.ndarray,
                   golden_output: np.ndarray) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    def f32(a: Any) -> np.ndarray:
        arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
        if not arr.flags["C_CONTIGUOUS"] or not _finite(arr):
            raise AssertionError("导出数组必须是有限 C_CONTIGUOUS float32")
        return arr
    if scaler.median is None or scaler.scale is None or scaler.keep is None:
        raise RuntimeError("scaler metadata missing")
    # The name matrix is encoded as float32 UTF-8 code points so every NPZ
    # numeric array obeys the same C_CONTIGUOUS/float32 contract.
    encoded = np.zeros((len(feature_names), max([len(n.encode("utf-8")) for n in feature_names] + [1])), dtype=np.float32)
    for i, name in enumerate(feature_names):
        b = name.encode("utf-8")
        encoded[i, :len(b)] = np.frombuffer(b, dtype=np.uint8).astype(np.float32)
    arrays = {
        "feat_mean": f32(scaler.median[scaler.keep]),
        "feat_std": f32(scaler.scale[scaler.keep]),
        "feat_winsor_lo": f32(scaler.lo[scaler.keep]),
        "feat_winsor_hi": f32(scaler.hi[scaler.keep]),
        "w1": f32(student.w1), "b1": f32(student.b1),
        "w2": f32(student.w2), "b2": f32(student.b2),
        "w3": f32(student.w3), "b3": f32(student.b3),
        "feature_names_utf8_f32": f32(encoded),
        "schema_version": f32([15.0]),
    }
    npz_path = output_dir / "v15_student_microflow.npz"
    np.savez_compressed(npz_path, **arrays)
    size = npz_path.stat().st_size
    if size >= 180 * 1024:
        raise AssertionError(f"Student NPZ 超过 180KB: {size}")
    raw = npz_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if hashlib.sha256(npz_path.read_bytes()).hexdigest() != sha:
        raise AssertionError("NPZ sha256 changed while exporting")
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != set(REQUIRED_NPZ_KEYS):
            raise AssertionError(f"NPZ required_keys mismatch: {sorted(z.files)}")
        for key in sorted(REQUIRED_NPZ_KEYS):
            arr = np.asarray(z[key])
            if arr.shape != arrays[key].shape:
                raise AssertionError(f"NPZ shape mismatch: {key}")
            if arr.dtype != np.dtype(np.float32) or not arr.flags["C_CONTIGUOUS"] or not _finite(arr):
                raise AssertionError(f"NPZ dtype/contiguity/finite mismatch: {key}")

        # Rebuild preprocessing from raw features and the exported scaler.
        # This catches truncation, transposition, and accidental non-contiguous
        # writes before the manifest is published.
        raw_golden = np.ascontiguousarray(np.asarray(golden_raw_input, dtype=np.float32).reshape(1, -1))
        if raw_golden.shape[1] != arrays["feat_mean"].shape[0]:
            raise AssertionError("golden raw feature dimension does not match exported model")
        gx = np.clip(raw_golden, arrays["feat_winsor_lo"], arrays["feat_winsor_hi"])
        gx = (gx - arrays["feat_mean"]) / np.maximum(arrays["feat_std"], np.float32(EPS))
        scaled_error = float(np.max(np.abs(gx.astype(np.float64) -
                                           np.asarray(golden_scaled_input, dtype=np.float64).reshape(1, -1))))
        if not math.isfinite(scaled_error) or scaled_error >= 1e-6:
            raise AssertionError(f"golden preprocessing mismatch: max_abs_error={scaled_error}")
        g1 = np.maximum(gx @ np.asarray(z["w1"], dtype=np.float32) + np.asarray(z["b1"], dtype=np.float32), 0.0)
        g2 = np.maximum(g1 @ np.asarray(z["w2"], dtype=np.float32) + np.asarray(z["b2"], dtype=np.float32), 0.0)
        gl = g2 @ np.asarray(z["w3"], dtype=np.float32) + np.asarray(z["b3"], dtype=np.float32)
        gout = _softmax(np.asarray(gl, dtype=np.float64))[0]
    golden_error = float(np.max(np.abs(gout - np.asarray(golden_output, dtype=np.float64))))
    if not math.isfinite(golden_error) or golden_error >= 1e-6:
        raise AssertionError(f"golden_input_output mismatch: max_abs_error={golden_error}")
    golden = {"raw_features": np.asarray(golden_raw_input, dtype=np.float32).tolist(),
              "scaled_features": np.asarray(gx[0], dtype=np.float32).tolist(),
              "softmax_output": np.asarray(golden_output, dtype=np.float32).tolist(),
              "preprocess_max_abs_error": scaled_error,
              "readback_max_abs_error": golden_error}
    compact_cpcv = {
        "path_metrics": [{"path_id": int(m["path_id"]), "n": int(m["n"]),
                          "sharpe": float(m["sharpe"]), "sortino": float(m["sortino"]),
                          "calmar": float(m["calmar"]), "max_drawdown": float(m["max_drawdown"]),
                          "sharpe_non_annualized": float(m["sharpe_non_annualized"]),
                          "sr0": float(m["sr0"]), "psr": float(m["psr"]), "dsr": float(m["dsr"])}
                         for m in cpcv.get("path_metrics", [])],
        "holdout": {k: float(cpcv["untouched_holdout"][k])
                    for k in ("n", "sharpe", "sharpe_non_annualized", "sortino", "calmar",
                              "max_drawdown", "sr0", "psr", "dsr")
                    if k in cpcv.get("untouched_holdout", {})},
        "dsr_gate_threshold": float(cpcv.get("dsr_gate_threshold", 0.95)),
        "hard_dsr_gate_passed": bool(cpcv.get("hard_dsr_gate_passed", False)),
    }
    manifest = {"schema_version": "v15.student.microflow.1", "npz": npz_path.name,
                "npz_bytes": int(size), "sha256": sha, "feature_names": list(feature_names),
                "feature_dim": int(len(feature_names)), "dtype": "float32",
                "required_keys": sorted(REQUIRED_NPZ_KEYS),
                "arrays_shapes": {k: list(v.shape) for k, v in arrays.items()},
                "arrays_dtypes": {k: str(v.dtype) for k, v in arrays.items()},
                "arrays_c_contiguous": {k: bool(v.flags["C_CONTIGUOUS"]) for k, v in arrays.items()},
                "arrays_finite": {k: bool(_finite(v)) for k, v in arrays.items()},
                "cpcv_dsr": _jsonable(compact_cpcv), "golden_input_output": golden,
                "export_contract": {"required_keys": sorted(REQUIRED_NPZ_KEYS),
                                    "stdlib_keys": ["feat_mean", "feat_std", "w1", "b1", "w2", "b2", "w3", "b3"],
                                    "preprocess": "clip raw features to winsor bounds, then (x-feat_mean)/feat_std",
                                    "activation": "ReLU", "output": "softmax"}}
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if manifest_path.stat().st_size >= 100 * 1024:
        raise AssertionError(f"manifest.json 超过 100KB: {manifest_path.stat().st_size}")
    return manifest


def run(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.require_torch and (args.no_torch or torch is None):
        raise RuntimeError("--require-torch requested but PyTorch is unavailable or disabled")
    cache = Path(args.cache_path).resolve() if args.cache_path else DEFAULT_CACHE
    output_dir = Path(args.output_dir).resolve()
    if args.smoke:
        symbols, panel, ts = load_panel(cache, symbols=["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT"], max_bars=720)
        horizon = 12
    else:
        symbols, panel, ts = load_panel(cache, max_bars=args.max_bars)
        horizon = args.horizon
    events = build_events(symbols, panel, ts, horizon=horizon,
                          fee_bps=args.fee_bps, slippage_bps=args.slippage_bps,
                          tp_atr=args.tp_atr, sl_atr=args.sl_atr,
                          max_events=args.max_events)
    splits, split_meta = cpcv_splits(events.t0, events.t1, ts, args.n_groups, args.k_test,
                                      args.embargo_hours, holdout_fraction=args.holdout_fraction)
    split_info = {"splits": splits, "cpcv_meta": split_meta["meta"], "holdout_mask": split_meta["holdout_mask"]}
    result = train_and_score(events, split_info, output_dir, seed=args.seed,
                             use_torch=not args.no_torch, require_torch=args.require_torch,
                             conf_threshold=args.conf_threshold)
    result_summary = {"cache_path": str(cache), "symbols": symbols, "bars": int(len(ts)),
                      "events": events.label_stats, "cpcv": split_meta["meta"],
                      "teacher": result["teacher"], "student": result["student"],
                      "student_parameter_count": result["student_parameter_count"],
                      "cpcv_paths": result["cpcv_paths"], "untouched_holdout": result["untouched_holdout"],
                      "npz_bytes": result["manifest"]["npz_bytes"], "npz_sha256": result["manifest"]["sha256"],
                      "feature_names": result["manifest"]["feature_names"],
                      "zero_nan_inf": True, "exit_code": 0}
    (output_dir / "smoke_summary.json").write_text(json.dumps(_jsonable(result_summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(_jsonable(result_summary), ensure_ascii=False, indent=2))
    return result_summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V15 CPCV + DSR + uniqueness weighted micro-flow trainer")
    p.add_argument("--cache-path", default=str(DEFAULT_CACHE))
    p.add_argument("--output-dir", default=str(HERE / "v15_out"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-torch", action="store_true")
    p.add_argument("--require-torch", action="store_true",
                   help="Torch unavailable or any Torch training error causes fail-fast")
    p.add_argument("--max-bars", type=int, default=None)
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--n-groups", type=int, default=6)
    p.add_argument("--k-test", type=int, default=2)
    p.add_argument("--embargo-hours", type=int, default=24)
    p.add_argument("--holdout-fraction", type=float, default=0.15)
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--slippage-bps", type=float, default=2.0)
    p.add_argument("--conf-threshold", type=float, default=0.0)
    p.add_argument("--tp-atr", type=float, default=1.35)
    p.add_argument("--sl-atr", type=float, default=1.00)
    p.add_argument("--seed", type=int, default=17)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
        return 0
    except Exception as exc:
        print(f"V15 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
