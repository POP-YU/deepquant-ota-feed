#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V15.0.0 Five-Core ERC + Tail Risk Shield Production Engine.

Pure Python standard-library implementation (python -S safe, zero numpy/torch/pandas).
Combines the verified V15_5core_ERC_15_15 architecture:
  - 70% DeepQuantV14TriCoreEngine (3-Core all-weather CTA + XAUT gold sleeve)
  - 15% Causal TKA_10 (0.5 * TKA_01 hourly-dispersion gated residual + 0.5 * TKA_02 Kaufman/flow residual)
  - 15% Causal TKB_08 (168h Betting-Against-Beta defensive neutral arbitrage)
  - V15TailRiskShield (CPPI profit-lock floor ratchet + lagged EWMA vol target + correlation/AR crowd control + XAUT tail shield)

Capital tier discipline (strict minSz protection):
  - Below `v15_unlock_usdt` (~207 USDT / 1,500 RMB): runs V14 3-Core SPOT-safe core + tail shield without
    diluting small capital across 15% sleeves that would be truncated by OKX minSz.
  - At or above `v15_unlock_usdt` (~3,000 RMB+ production): activates full V15_5core_ERC_15_15 + tail shield.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from v14_all_weather_cta_engine import DeepQuantV14TriCoreEngine
from v15_tail_risk_shield import ShieldConfig, V15TailRiskShield


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std_sample(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return math.sqrt(max(var, 0.0))


def _std_pop(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 1:
        return 0.0
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / n
    return math.sqrt(max(var, 0.0))


def _cov_sample(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = _mean(xs[:n])
    my = _mean(ys[:n])
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / (n - 1)


def _var_sample(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - 1)


def _var_pop(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 1:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / n


def _median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return float(statistics.median(xs))


def _cs_weights(scores: Sequence[float], cap: float = 0.24, per_name: float = 0.10) -> List[float]:
    """Dollar-neutral cross-sectional weights over non-BTC crypto indices [1..8]."""
    n = len(scores)
    out = [0.0] * n
    vals = [scores[j] for j in range(1, n)]
    if not vals:
        return out
    med = _median(vals)
    centered = [0.0] + [scores[j] - med for j in range(1, n)]
    pos = [max(0.0, centered[j]) for j in range(n)]
    neg = [max(0.0, -centered[j]) for j in range(n)]
    sp = sum(pos[1:])
    sn = sum(neg[1:])
    if sp <= 1e-12 or sn <= 1e-12:
        return out
    half = cap * 0.5
    for j in range(1, n):
        w = (pos[j] / sp) * half - (neg[j] / sn) * half
        out[j] = max(-per_name, min(per_name, w))
    gross = sum(abs(x) for x in out)
    if gross > cap and gross > 1e-12:
        scale = cap / gross
        out = [x * scale for x in out]
    return out


class _StatefulSleeve:
    """Strictly causal decision-step state machine matching Round 2 red-team harness."""

    def __init__(self, period: int, hold: int, cooldown: int, hysteresis: float, syms: Sequence[str]) -> None:
        self.period = int(period)
        self.hold = int(hold)
        self.cooldown = int(cooldown)
        self.hysteresis = float(hysteresis)
        self.syms = list(syms)
        self.bar_index: int = 0
        self.hold_until: int = 0
        self.cooldown_until: int = 0
        self.position: Dict[str, float] = {s: 0.0 for s in self.syms}

    def step(self, target_map: Dict[str, float], active: bool) -> Dict[str, float]:
        t = self.bar_index
        self.bar_index += 1
        if t < self.hold_until:
            return dict(self.position)
        if t % self.period != 0:
            return dict(self.position)
        was_active = any(abs(v) > 1e-12 for v in self.position.values())
        if not active:
            if was_active:
                self.position = {s: 0.0 for s in self.syms}
                self.cooldown_until = t + self.cooldown
            return dict(self.position)
        if not was_active and t < self.cooldown_until:
            return dict(self.position)
        l1_diff = sum(abs(target_map.get(s, 0.0) - self.position.get(s, 0.0)) for s in self.syms)
        if l1_diff >= self.hysteresis:
            self.position = {s: _finite(target_map.get(s, 0.0)) for s in self.syms}
            self.hold_until = t + self.hold
        return dict(self.position)

    def dump_state(self) -> Dict[str, Any]:
        return {
            "bar_index": self.bar_index,
            "hold_until": self.hold_until,
            "cooldown_until": self.cooldown_until,
            "position": dict(self.position),
        }

    def load_state(self, st: Optional[Mapping[str, Any]]) -> None:
        if not isinstance(st, Mapping):
            return
        self.bar_index = int(st.get("bar_index", 0) or 0)
        self.hold_until = int(st.get("hold_until", 0) or 0)
        self.cooldown_until = int(st.get("cooldown_until", 0) or 0)
        pos = st.get("position")
        if isinstance(pos, Mapping):
            self.position = {s: _finite(pos.get(s, 0.0)) for s in self.syms}


class DeepQuantV15FiveCoreEngine(DeepQuantV14TriCoreEngine):
    """Drop-in V15.0 upgrade of DeepQuantV14TriCoreEngine with V15_5core_ERC_15_15 + V15TailRiskShield."""

    ALL_10: List[str] = list(DeepQuantV14TriCoreEngine.CRYPTO_9) + [DeepQuantV14TriCoreEngine.GOLD_SYM]

    def __init__(
        self,
        max_total_leverage: float = 1.0,
        min_order_usdt: float = 6.8,
        usd_cny_rate: float = 7.24,
        v15_unlock_usdt: float = 207.0,
        enable_k4_k5: bool = True,
        enable_tail_shield: bool = True,
        w_v14: float = 0.70,
        w_tka10: float = 0.15,
        w_tkb08: float = 0.15,
    ) -> None:
        super().__init__(max_total_leverage=max_total_leverage, min_order_usdt=min_order_usdt)
        self.usd_cny_rate = max(1.0, _finite(usd_cny_rate, 7.24))
        self.v15_unlock_usdt = max(50.0, _finite(v15_unlock_usdt, 207.0))
        self.enable_k4_k5 = bool(enable_k4_k5)
        self.enable_tail_shield = bool(enable_tail_shield)
        self.w_v14 = float(w_v14)
        self.w_tka10 = float(w_tka10)
        self.w_tkb08 = float(w_tkb08)

        self._tka01_sleeve = _StatefulSleeve(period=72, hold=120, cooldown=72, hysteresis=0.025, syms=self.ALL_10)
        self._tka02_sleeve = _StatefulSleeve(period=96, hold=144, cooldown=96, hysteresis=0.025, syms=self.ALL_10)
        self._tkb08_sleeve = _StatefulSleeve(period=168, hold=168, cooldown=168, hysteresis=0.018, syms=self.ALL_10)
        self._tka01_disp_hist: List[float] = []

        self._shield: Optional[V15TailRiskShield] = None
        self.last_v15_diag: Dict[str, Any] = {}

    def _ensure_shield(self, equity_rmb: float) -> V15TailRiskShield:
        if self._shield is None:
            cfg = ShieldConfig(
                initial_equity=max(50.0, float(equity_rmb)),
                min_notional_rmb=max(10.0, self.min_order_usdt * self.usd_cny_rate),
                xaut_symbol=self.GOLD_SYM,
            )
            self._shield = V15TailRiskShield(config=cfg, symbols=self.ALL_10)
        return self._shield

    @classmethod
    def _residual_components_std(
        cls,
        crypto_rets: Dict[str, List[float]],
        horizon: int = 168,
        momentum: int = 72,
    ) -> Tuple[List[float], float]:
        """Pure-stdlib BTC-residual momentum scores and cross-sectional dispersion."""
        btc_r = crypto_rets[cls.CRYPTO_9[0]][-horizon:]
        var_b = _var_pop(btc_r)
        scores = [0.0] * len(cls.CRYPTO_9)
        for j in range(1, len(cls.CRYPTO_9)):
            sym = cls.CRYPTO_9[j]
            xr = crypto_rets[sym][-horizon:]
            n = min(len(xr), len(btc_r))
            if n < max(24, momentum):
                continue
            x_win = xr[-n:]
            b_win = btc_r[-n:]
            beta = (_cov_sample(x_win, b_win) / var_b) if var_b > 1e-12 else 0.0
            resid = [x_win[i] - beta * b_win[i] for i in range(n)]
            sd = max(_std_sample(resid), 1e-4)
            scores[j] = sum(resid[-momentum:]) / sd
        valid = scores[1:]
        return scores, _std_pop(valid) if valid else 0.0

    def _compute_tka10_tkb08(
        self,
        ohlc_pack: Mapping[str, Mapping[str, Sequence[float]]],
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Any]]:
        """Compute strictly causal TKA_10 and TKB_08 sleeves using only completed bars through t."""
        crypto_rets: Dict[str, List[float]] = {}
        crypto_closes: Dict[str, List[float]] = {}
        for sym in self.CRYPTO_9:
            cs = [float(x) for x in ohlc_pack[sym]["close"]]
            rets = self._log_rets(cs)
            if len(rets) < 200:
                zero = {s: 0.0 for s in self.ALL_10}
                return zero, zero, {"status": "insufficient_bars"}
            crypto_closes[sym] = cs
            crypto_rets[sym] = rets

        # Strict hourly dispersion history (fixes Round 2 P1 decision-step leakage bug)
        score, disp = self._residual_components_std(crypto_rets, horizon=168, momentum=72)
        prev_median = _median(self._tka01_disp_hist[-720:]) if self._tka01_disp_hist else disp
        self._tka01_disp_hist.append(disp)
        if len(self._tka01_disp_hist) > 800:
            self._tka01_disp_hist = self._tka01_disp_hist[-800:]

        # TKA_01: Dispersion-gated residual momentum
        tka01_active = disp >= max(prev_median, 0.30) and disp > 0.30
        w01_vec = _cs_weights(score, cap=0.24, per_name=0.10)
        w01_map = {self.CRYPTO_9[j]: w01_vec[j] for j in range(len(self.CRYPTO_9))}
        w01_map[self.GOLD_SYM] = 0.0
        tka01_pos = self._tka01_sleeve.step(w01_map, tka01_active)

        # TKA_02: Efficiency-ratio residual momentum (volume optional; pure price-efficiency safe)
        tka02_raw = [0.0] * len(self.CRYPTO_9)
        for j in range(1, len(self.CRYPTO_9)):
            sym = self.CRYPTO_9[j]
            cs = crypto_closes[sym]
            seg = cs[-120:]
            if len(seg) < 24:
                continue
            path = sum(abs(seg[i] - seg[i - 1]) for i in range(1, len(seg)))
            er = abs(seg[-1] - seg[0]) / max(path, 1e-12)
            er_clipped = max(0.15, min(1.0, er))
            # Optional dollar-volume flow ratio if volume is provided
            vol_seq = ohlc_pack[sym].get("volume") or ohlc_pack[sym].get("vol")
            flow_mult = 1.0
            if isinstance(vol_seq, Sequence) and len(vol_seq) >= 168:
                dv24 = _mean([max(0.0, _finite(vol_seq[-24 + k]) * cs[-24 + k]) for k in range(24)])
                dv168 = _mean([max(0.0, _finite(vol_seq[-168 + k]) * cs[-168 + k]) for k in range(168)])
                flow = math.log(max(dv24, 1e-12) / max(dv168, 1e-12))
                flow_mult = max(0.0, min(3.0, 1.0 + flow))
            tka02_raw[j] = score[j] * flow_mult * er_clipped

        tka02_vals = tka02_raw[1:]
        tka02_active = _std_pop(tka02_vals) > 0.25 and _mean([max(0.0, v) for v in tka02_vals]) > 0.0
        w02_vec = _cs_weights(tka02_raw, cap=0.24, per_name=0.10)
        w02_map = {self.CRYPTO_9[j]: w02_vec[j] for j in range(len(self.CRYPTO_9))}
        w02_map[self.GOLD_SYM] = 0.0
        tka02_pos = self._tka02_sleeve.step(w02_map, tka02_active)

        # TKA_10 = 0.5 * TKA_01 + 0.5 * TKA_02
        tka10_pos = {s: 0.5 * tka01_pos.get(s, 0.0) + 0.5 * tka02_pos.get(s, 0.0) for s in self.ALL_10}

        # TKB_08: 168h Betting-Against-Beta defensive neutral arbitrage
        btc_168 = crypto_rets[self.CRYPTO_9[0]][-168:]
        var_btc = max(_var_sample(btc_168), 1e-10)
        betas: List[float] = []
        for j in range(1, len(self.CRYPTO_9)):
            xr = crypto_rets[self.CRYPTO_9[j]][-168:]
            betas.append(_cov_sample(xr, btc_168) / var_btc)
        low_i = min(range(len(betas)), key=lambda i: betas[i])
        high_i = max(range(len(betas)), key=lambda i: betas[i])
        low_b, high_b = betas[low_i], betas[high_i]
        tkb08_map = {s: 0.0 for s in self.ALL_10}
        tkb08_active = (high_b - low_b) >= 0.28
        if tkb08_active:
            low_sym = self.CRYPTO_9[low_i + 1]
            high_sym = self.CRYPTO_9[high_i + 1]
            hedge_ratio = max(0.25, min(1.5, low_b / max(high_b, 0.25)))
            tkb08_map[low_sym] = 0.09
            tkb08_map[high_sym] = -0.09 * hedge_ratio
        tkb08_pos = self._tkb08_sleeve.step(tkb08_map, tkb08_active)

        diag = {
            "disp": round(disp, 4),
            "disp_med720": round(prev_median, 4),
            "tka01_active": tka01_active,
            "tka02_active": tka02_active,
            "tkb08_active": tkb08_active,
            "beta_spread": round(high_b - low_b, 4),
        }
        return tka10_pos, tkb08_pos, diag

    def compute_target_weights(
        self,
        ohlc_pack: Dict[str, Dict[str, List[float]]],
        account_usdt: float = 100.0,
        rebalance_daily: bool = True,
        bar_ts_ms: Optional[int] = None,
    ) -> Dict[str, float]:
        # Step 1: Run verified V14 3-Core engine (strictly preserves all V14 state)
        v14_target = super().compute_target_weights(
            ohlc_pack,
            account_usdt=account_usdt,
            rebalance_daily=rebalance_daily,
            bar_ts_ms=bar_ts_ms,
        )
        # Reconstruct raw continuous V14 weights before capital truncation
        f_gross = sum(abs(v) for v in self.flush_active_w.values())
        f_scale = min(1.0, 0.60 / f_gross) if f_gross > 1e-9 else 1.0
        v14_raw: Dict[str, float] = {self.GOLD_SYM: max(0.0, 0.78 * self.prev_gold_w)}
        for s_c in self.CRYPTO_9:
            v14_raw[s_c] = 0.85 * (self.flush_active_w.get(s_c, 0.0) * f_scale) + 0.78 * self.prev_cta_w.get(s_c, 0.0)
        tot_v14 = sum(abs(v) for v in v14_raw.values())
        if tot_v14 > self.max_total_leverage:
            v14_raw = {k: v * (self.max_total_leverage / tot_v14) for k, v in v14_raw.items()}

        # Step 2: Advance causal TKA_10 & TKB_08 sleeves every closed bar
        tka10_w, tkb08_w, k45_diag = self._compute_tka10_tkb08(ohlc_pack)

        # Capital tier gate: only blend 15%/15% sleeves when capital >= v15_unlock_usdt (~1500 RMB)
        use_five_core = self.enable_k4_k5 and (float(account_usdt) >= self.v15_unlock_usdt)
        if use_five_core:
            blended: Dict[str, float] = {}
            for s in self.ALL_10:
                val = self.w_v14 * v14_raw.get(s, 0.0) + self.w_tka10 * tka10_w.get(s, 0.0) + self.w_tkb08 * tkb08_w.get(s, 0.0)
                blended[s] = val
            # Gold short lock
            if blended.get(self.GOLD_SYM, 0.0) < 0.0:
                blended[self.GOLD_SYM] = 0.0
            gross = sum(abs(v) for v in blended.values())
            if gross > self.max_total_leverage and gross > 1e-12:
                scale = self.max_total_leverage / gross
                blended = {k: v * scale for k, v in blended.items()}
        else:
            blended = dict(v14_raw)

        # Step 3: Apply V15TailRiskShield (CPPI floor ratchet + EWMA vol target + corr/AR + XAUT guard)
        equity_rmb = max(50.0, float(account_usdt) * self.usd_cny_rate)
        shield_diag: Dict[str, Any] = {"enabled": False}
        if self.enable_tail_shield:
            shield = self._ensure_shield(equity_rmb)
            latest_rets: List[float] = []
            for s in self.ALL_10:
                cs = ohlc_pack.get(s, {}).get("close") or []
                if len(cs) >= 2 and _finite(cs[-2]) > 0 and _finite(cs[-1]) > 0:
                    latest_rets.append((float(cs[-1]) / float(cs[-2])) - 1.0)
                else:
                    latest_rets.append(0.0)
            try:
                dec = shield.decide(
                    equity=equity_rmb,
                    target_weights=blended,
                    returns=latest_rets,
                    observation_id=bar_ts_ms,
                )
                final_w = dict(dec.target_weights)
                if final_w.get(self.GOLD_SYM, 0.0) < 0.0:
                    final_w[self.GOLD_SYM] = 0.0
                shield_diag = {
                    "enabled": True,
                    "cppi_scale": round(dec.cppi_scale, 4),
                    "vol_scale": round(dec.volatility_scale, 4),
                    "corr_scale": round(dec.correlation_scale, 4),
                    "effective_scale": round(dec.effective_scale, 4),
                    "avg_corr": round(dec.correlation, 4),
                    "absorption_ratio": round(dec.absorption_ratio, 4),
                    "floor_rmb": round(dec.floor, 2),
                    "reasons": list(dec.reasons),
                }
            except Exception as exc:
                # Fail-safe fallback to V14 capital-adapted weights if shield encounters malformed inputs
                final_w = self._adapt_to_capital(blended, account_usdt) if use_five_core else dict(v14_target)
                shield_diag = {"enabled": True, "fallback_error": str(exc)[:120]}
        else:
            final_w = self._adapt_to_capital(blended, account_usdt) if use_five_core else dict(v14_target)

        self.last_raw_comb = dict(blended)
        self._last_target_weights = dict(final_w)
        self.last_v15_diag = {
            "mode": "V15_5CORE_ERC" if use_five_core else "V14_SMALL_CAP_SHIELDED",
            "account_usdt": round(float(account_usdt), 2),
            "k45": k45_diag,
            "shield": shield_diag,
        }
        return final_w

    def dump_state(self) -> Dict[str, Any]:
        base = super().dump_state()
        shield_st: Dict[str, Any] = {}
        if self._shield is not None:
            st = self._shield.state
            shield_st = {
                "initial_equity": st.initial_equity,
                "peak_equity": st.peak_equity,
                "floor": st.floor,
                "cooldown_remaining": st.cooldown_remaining,
                "covariance": st.covariance,
                "returns_history": st.returns_history[-360:],
                "steps": st.steps,
            }
        base["v15_state"] = {
            "tka01": self._tka01_sleeve.dump_state(),
            "tka02": self._tka02_sleeve.dump_state(),
            "tkb08": self._tkb08_sleeve.dump_state(),
            "tka01_disp_hist": self._tka01_disp_hist[-720:],
            "shield": shield_st,
            "last_v15_diag": self.last_v15_diag,
        }
        return base

    def load_state(self, st: Optional[Dict[str, Any]]) -> None:
        super().load_state(st)
        if not isinstance(st, Mapping):
            return
        v15 = st.get("v15_state")
        if not isinstance(v15, Mapping):
            return
        self._tka01_sleeve.load_state(v15.get("tka01"))
        self._tka02_sleeve.load_state(v15.get("tka02"))
        self._tkb08_sleeve.load_state(v15.get("tkb08"))
        hist = v15.get("tka01_disp_hist")
        if isinstance(hist, list):
            self._tka01_disp_hist = [_finite(x) for x in hist[-720:]]
        sh = v15.get("shield")
        if isinstance(sh, Mapping) and _finite(sh.get("initial_equity")) > 0:
            shield = self._ensure_shield(float(sh["initial_equity"]))
            shield.state.initial_equity = float(sh["initial_equity"])
            shield.state.peak_equity = max(shield.state.initial_equity, _finite(sh.get("peak_equity"), shield.state.initial_equity))
            shield.state.floor = max(0.0, _finite(sh.get("floor"), shield.state.floor))
            shield.state.cooldown_remaining = max(0, int(sh.get("cooldown_remaining", 0) or 0))
            if isinstance(sh.get("covariance"), list):
                shield.state.covariance = sh["covariance"]
            if isinstance(sh.get("returns_history"), list):
                shield.state.returns_history = sh["returns_history"][-360:]
            shield.state.steps = max(0, int(sh.get("steps", 0) or 0))
        if isinstance(v15.get("last_v15_diag"), Mapping):
            self.last_v15_diag = dict(v15["last_v15_diag"])


__all__ = ["DeepQuantV15FiveCoreEngine"]
