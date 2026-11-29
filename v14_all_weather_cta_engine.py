#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepQuant V14.1.0 all-weather CTA engine.

Pure Python standard-library implementation.  The historical public class,
attributes, and call signature remain compatible with the live trader.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional, Tuple


class DeepQuantV14TriCoreEngine:
    CRYPTO_9: List[str] = [
        "BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT",
        "XRP-USDT", "DOGE-USDT", "SUI-USDT", "LINK-USDT", "AVAX-USDT",
    ]
    GOLD_SYM: str = "XAUT-USDT"
    EMA_SPANS: Tuple[int, ...] = (48, 168, 336, 720)
    HOUR_MS: int = 3_600_000

    def __init__(self, max_total_leverage: float = 1.0, min_order_usdt: float = 6.8) -> None:
        self.max_total_leverage = float(max_total_leverage)
        self.min_order_usdt = float(min_order_usdt)
        self.bar_count: int = 0
        self.prev_gold_w: float = 0.0
        self.prev_cta_w: Dict[str, float] = {s: 0.0 for s in self.CRYPTO_9}
        self.flush_hold_left: Dict[str, int] = {s: 0 for s in self.CRYPTO_9}
        self.flush_active_w: Dict[str, float] = {s: 0.0 for s in self.CRYPTO_9}
        self.ema_state: Dict[str, Dict[int, float]] = {}
        self.last_bar_ts_ms: Optional[int] = None
        self.last_daily_ts_ms: Optional[int] = None
        self.flush_entry_px: Dict[str, float] = {s: 0.0 for s in self.CRYPTO_9}
        self.flush_cooldown_left: Dict[str, int] = {s: 0 for s in self.CRYPTO_9}
        self.last_raw_comb: Dict[str, float] = {s: 0.0 for s in self.CRYPTO_9 + [self.GOLD_SYM]}
        self._last_target_weights: Dict[str, float] = {s: 0.0 for s in self.CRYPTO_9 + [self.GOLD_SYM]}

    @staticmethod
    def _finite_positive(x: object) -> bool:
        try:
            value = float(x)
            return math.isfinite(value) and value > 0.0
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _ewma(xs: List[float], span: int) -> float:
        if xs is None or len(xs) == 0:
            return 0.0
        alpha = 2.0 / (span + 1.0)
        value = float(xs[0])
        for x in xs[1:]:
            value = alpha * float(x) + (1.0 - alpha) * value
        return value

    @classmethod
    def _log_rets(cls, cs: List[float]) -> List[float]:
        """Keep the time axis contiguous and fail closed on any bad price."""
        if len(cs) < 2:
            return []
        values = [float(x) for x in cs]
        if any(not math.isfinite(x) or x <= 0.0 for x in values):
            return []
        return [math.log(values[i] / values[i - 1]) for i in range(1, len(values))]

    @classmethod
    def _vol_1h(cls, cs: List[float], win: int = 168) -> float:
        returns = cls._log_rets(cs[-(win + 1):])
        if len(returns) < 24:
            return 0.01
        value = statistics.stdev(returns)
        return max(value, 0.001) if math.isfinite(value) else 0.01

    @classmethod
    def _avg_pairwise_corr(cls, crypto_closes: Dict[str, List[float]], win: int = 168) -> float:
        symbols = list(crypto_closes)
        returns: Dict[str, List[float]] = {}
        for sym in symbols:
            current = cls._log_rets(crypto_closes[sym][-(win + 1):])
            if len(current) >= 24:
                returns[sym] = current
        correlations: List[float] = []
        for index, left in enumerate(symbols):
            for right in symbols[index + 1:]:
                if left not in returns or right not in returns:
                    continue
                size = min(len(returns[left]), len(returns[right]))
                if size < 24:
                    continue
                x, y = returns[left][-size:], returns[right][-size:]
                mean_x, mean_y = statistics.mean(x), statistics.mean(y)
                dx = math.sqrt(sum((a - mean_x) ** 2 for a in x))
                dy = math.sqrt(sum((b - mean_y) ** 2 for b in y))
                if dx <= 1e-12 or dy <= 1e-12:
                    continue
                corr = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y)) / (dx * dy)
                if math.isfinite(corr):
                    correlations.append(corr)
        return max(0.0, min(1.0, statistics.mean(correlations))) if correlations else 0.5

    def _clear_flush(self, sym: str, cooldown: int = 0) -> None:
        self.flush_active_w[sym] = 0.0
        self.flush_hold_left[sym] = 0
        self.flush_entry_px[sym] = 0.0
        self.flush_cooldown_left[sym] = max(0, int(cooldown))

    def _clear_symbol(self, sym: str) -> None:
        if sym == self.GOLD_SYM:
            self.prev_gold_w = 0.0
        if sym in self.prev_cta_w:
            self.prev_cta_w[sym] = 0.0
        if sym in self.flush_active_w:
            self._clear_flush(sym)
        self.ema_state.pop(sym, None)

    @classmethod
    def _valid_price_window(cls, data: Dict[str, List[float]], minimum: int) -> bool:
        try:
            if any(key not in data or len(data[key]) < minimum for key in ("open", "high", "low", "close")):
                return False
            for key in ("open", "high", "low", "close"):
                if any(not cls._finite_positive(value) for value in data[key][-minimum:]):
                    return False
            return True
        except (TypeError, ValueError):
            return False

    def _prepare_ohlc(self, source: Dict[str, Dict[str, List[float]]]):
        prepared: Dict[str, Dict[str, List[float]]] = {}
        invalid: set[str] = set()
        timestamp_maps: Dict[str, Dict[int, int]] = {}
        for sym, raw in (source or {}).items():
            if not isinstance(raw, dict):
                invalid.add(sym)
                continue
            # Timestamp-free hot paths can safely retain the caller's
            # sequences.  Timestamp alignment below materializes only the
            # columns that need reindexing.
            data = dict(raw)
            ts_key = "ts" if "ts" in data else ("Ts" if "Ts" in data else None)
            if ts_key is not None:
                ts = data.get(ts_key)
                good = isinstance(ts, list) and len(ts) > 0
                values: List[int] = []
                if good:
                    try:
                        values = [int(x) for x in ts]
                        good = all(float(x) == x for x in ts)
                    except (TypeError, ValueError, OverflowError):
                        good = False
                if good:
                    good = all(values[i] > values[i - 1] and values[i] - values[i - 1] == self.HOUR_MS for i in range(1, len(values)))
                if not good or any(len(data.get(key, [])) != len(values) for key in ("open", "high", "low", "close")):
                    invalid.add(sym)
                    continue
                timestamp_maps[sym] = {stamp: index for index, stamp in enumerate(values)}
                data[ts_key] = values
            prepared[sym] = data

        common_latest: Optional[int] = None
        if timestamp_maps:
            common = set.intersection(*(set(mapping) for mapping in timestamp_maps.values()))
            ordered = sorted(common)
            for sym, mapping in timestamp_maps.items():
                if sym in invalid:
                    continue
                data = prepared[sym]
                for key in ("open", "high", "low", "close", "volume"):
                    if isinstance(data.get(key), list):
                        data[key] = [data[key][mapping[stamp]] for stamp in ordered]
                ts_key = "ts" if "ts" in data else "Ts"
                data[ts_key] = ordered
            if ordered:
                common_latest = ordered[-1]
        return prepared, invalid, common_latest

    def _update_ema_state(self, sym: str, closes: List[float], step_bars: int) -> None:
        if closes is None or len(closes) == 0 or any(not self._finite_positive(value) for value in closes):
            self._clear_symbol(sym)
            return
        current = self.ema_state.get(sym)
        if current is None or step_bars > len(closes):
            self.ema_state[sym] = {span: self._ewma(closes, span) for span in self.EMA_SPANS}
            return
        tail = closes[-max(1, step_bars):]
        for span in self.EMA_SPANS:
            value = current.get(span)
            if value is None or not math.isfinite(value):
                self.ema_state[sym] = {s: self._ewma(closes, s) for s in self.EMA_SPANS}
                return
            alpha = 2.0 / (span + 1.0)
            for x in tail:
                value = alpha * float(x) + (1.0 - alpha) * value
            current[span] = value

    def _advance_protection(self, elapsed_bars: int, gap_reset: bool) -> None:
        if gap_reset:
            for sym in self.CRYPTO_9:
                self._clear_flush(sym)
            return
        for sym in self.CRYPTO_9:
            self.flush_cooldown_left[sym] = max(0, self.flush_cooldown_left.get(sym, 0) - elapsed_bars)

    def is_tradeable_notional(self, notional_usdt: float) -> bool:
        try:
            return math.isfinite(float(notional_usdt)) and float(notional_usdt) >= self.min_order_usdt
        except (TypeError, ValueError, OverflowError):
            return False

    def get_raw_combined_weights(self) -> Dict[str, float]:
        return dict(self.last_raw_comb)

    def _adapt_to_capital(self, weights: Dict[str, float], account_usdt: float) -> Dict[str, float]:
        if not math.isfinite(account_usdt) or account_usdt <= 0.0:
            return {symbol: 0.0 for symbol in weights}
        clean = {symbol: (float(weight) if math.isfinite(float(weight)) else 0.0) for symbol, weight in weights.items()}
        if account_usdt >= 450.0:
            adapted = {symbol: weight if self.is_tradeable_notional(abs(weight) * account_usdt) else 0.0 for symbol, weight in clean.items()}
        else:
            adapted = {symbol: 0.0 for symbol in clean}
            gold = clean.get(self.GOLD_SYM, 0.0)
            if self.is_tradeable_notional(abs(gold) * account_usdt):
                adapted[self.GOLD_SYM] = max(0.0, gold)
            candidates = sorted(((s, w) for s, w in clean.items() if s != self.GOLD_SYM and abs(w) > 1e-12), key=lambda pair: abs(pair[1]), reverse=True)
            if candidates:
                picked = candidates[:1 if account_usdt < 140.0 else 2]
                picked_abs = sum(abs(weight) for _, weight in picked)
                total_abs = sum(abs(weight) for _, weight in candidates)
                for symbol, weight in picked:
                    cap = 0.50 if account_usdt < 140.0 else 0.65
                    scaled = min(cap, total_abs * abs(weight) / max(picked_abs, 1e-12))
                    value = math.copysign(scaled, weight)
                    if self.is_tradeable_notional(abs(value) * account_usdt):
                        adapted[symbol] = value
        gross = sum(abs(value) for value in adapted.values())
        if gross > self.max_total_leverage and gross > 0.0:
            scale = self.max_total_leverage / gross
            adapted = {symbol: value * scale for symbol, value in adapted.items()}
        if self.GOLD_SYM in adapted:
            adapted[self.GOLD_SYM] = max(0.0, adapted[self.GOLD_SYM])
        return adapted

    def compute_target_weights(self, ohlc_by_sym: Dict[str, Dict[str, List[float]]], account_usdt: float, rebalance_daily: bool = True, bar_ts_ms: Optional[int] = None) -> Dict[str, float]:
        prepared, invalid, common_latest = self._prepare_ohlc(ohlc_by_sym)
        if bar_ts_ms is not None:
            try:
                eff_ts = int(bar_ts_ms) if float(bar_ts_ms) == int(bar_ts_ms) else None
            except (TypeError, ValueError, OverflowError):
                eff_ts = None
        else:
            eff_ts = common_latest
        if eff_ts is not None and self.last_bar_ts_ms is not None and eff_ts <= self.last_bar_ts_ms:
            return dict(self._last_target_weights)

        elapsed = 1
        if eff_ts is not None and self.last_bar_ts_ms is not None:
            elapsed = max(1, (eff_ts - self.last_bar_ts_ms) // self.HOUR_MS)
        gap_reset = self.last_bar_ts_ms is not None and elapsed >= 6
        self._advance_protection(elapsed, gap_reset)
        self.bar_count += 1
        if eff_ts is not None:
            utc_boundary = (eff_ts // self.HOUR_MS) % 24 == 0
            do_daily = (not rebalance_daily) or self.last_daily_ts_ms is None or utc_boundary or (eff_ts - self.last_daily_ts_ms >= 24 * self.HOUR_MS) or gap_reset
        else:
            # Timestamp-free callers retain the historical call-count cadence.
            do_daily = (not rebalance_daily) or ((self.bar_count - 1) % 24 == 0)

        all_symbols = self.CRYPTO_9 + [self.GOLD_SYM]
        for symbol in all_symbols:
            if symbol in invalid or symbol not in prepared:
                self._clear_symbol(symbol)
        step = 1 if self.last_bar_ts_ms is None or eff_ts is None else max(1, (eff_ts - self.last_bar_ts_ms) // self.HOUR_MS)
        for symbol, data in prepared.items():
            closes = data.get("close")
            if not hasattr(closes, "__len__") or len(closes) == 0 or any(not self._finite_positive(value) for value in closes):
                self._clear_symbol(symbol)
            else:
                self._update_ema_state(symbol, closes, step)

        btc_data = prepared.get("BTC-USDT", {})
        btc_ema = self.ema_state.get("BTC-USDT", {})
        btc_bear = len(btc_data.get("close", [])) >= 721 and btc_ema.get(168, 0.0) < btc_ema.get(720, 0.0)

        for symbol in self.CRYPTO_9:
            data = prepared.get(symbol)
            if not data or not self._valid_price_window(data, 25):
                continue
            closes, opens = data["close"], data["open"]
            highs, lows = data["high"], data["low"]
            if self.flush_hold_left[symbol] > 0:
                entry = self.flush_entry_px.get(symbol, 0.0)
                active = self.flush_active_w.get(symbol, 0.0)
                stop = (active > 0.0 and entry > 0.0 and lows[-1] <= entry * 0.93) or (active < 0.0 and entry > 0.0 and highs[-1] >= entry * 1.07)
                if stop:
                    self._clear_flush(symbol, cooldown=12)
                    continue
                v1 = self._vol_1h(closes, 168)
                r24 = math.log(closes[-1] / closes[-25])
                rng = max(highs[-1] - lows[-1], 1e-12)
                lower_wick = (min(closes[-1], opens[-1]) - lows[-1]) / rng
                upper_wick = (highs[-1] - max(closes[-1], opens[-1])) / rng
                reverse = (active > 0.0 and btc_bear and r24 > 3.5 * v1 * math.sqrt(24.0) and upper_wick >= 0.40) or (active < 0.0 and r24 < -3.2 * v1 * math.sqrt(24.0) and lower_wick >= 0.35)
                if reverse:
                    self._clear_flush(symbol, cooldown=12)
                    continue
                self.flush_hold_left[symbol] = max(0, self.flush_hold_left[symbol] - elapsed)
                if self.flush_hold_left[symbol] == 0:
                    self.flush_active_w[symbol] = 0.0
                    self.flush_entry_px[symbol] = 0.0
                continue
            if self.flush_cooldown_left.get(symbol, 0) > 0 or len(closes) < 170:
                continue
            volatility = self._vol_1h(closes, 168)
            r24 = math.log(closes[-1] / closes[-25])
            range_now = max(highs[-1] - lows[-1], 1e-12)
            lower_wick = (min(closes[-1], opens[-1]) - lows[-1]) / range_now
            upper_wick = (highs[-1] - max(closes[-1], opens[-1])) / range_now
            if r24 < -3.2 * volatility * math.sqrt(24.0) and lower_wick >= 0.35:
                self.flush_active_w[symbol] = min(0.22, 0.0016 / volatility)
                self.flush_entry_px[symbol] = closes[-1]
                self.flush_hold_left[symbol] = 24
            elif btc_bear and r24 > 3.5 * volatility * math.sqrt(24.0) and upper_wick >= 0.40:
                self.flush_active_w[symbol] = -min(0.18, 0.0013 / volatility)
                self.flush_entry_px[symbol] = closes[-1]
                self.flush_hold_left[symbol] = 24
            else:
                self.flush_active_w[symbol] = 0.0
                self.flush_entry_px[symbol] = 0.0

        flush_gross = sum(abs(value) for value in self.flush_active_w.values())
        flush_scale = min(1.0, 0.60 / flush_gross) if flush_gross > 1e-12 else 1.0
        if do_daily:
            gold = prepared.get(self.GOLD_SYM, {})
            gold_closes = gold.get("close", [])
            gold_ema = self.ema_state.get(self.GOLD_SYM, {})
            if len(gold_closes) >= 721 and self._valid_price_window(gold, 721):
                short_vol = self._vol_1h(gold_closes, 168)
                long_vol = self._vol_1h(gold_closes, 720)
                signal = (0.5 if gold_ema.get(48, 0.0) > gold_ema.get(336, 0.0) else 0.0) + (0.5 if gold_ema.get(168, 0.0) > gold_ema.get(720, 0.0) else 0.0)
                if gold_closes[-1] < gold_ema.get(336, 0.0) and short_vol > 1.25 * long_vol:
                    signal *= 0.5
                gold_weight = min(0.75, signal * 0.0013 / max(short_vol, 1e-12))
                if abs(gold_weight - self.prev_gold_w) >= 0.08 or gold_weight == 0.0:
                    self.prev_gold_w = max(0.0, gold_weight)
            c_map = {s: prepared[s]["close"] for s in self.CRYPTO_9 if s in prepared and len(prepared[s].get("close", [])) >= 721 and self._valid_price_window(prepared[s], 721)}
            if len(c_map) >= 3:
                correlation = self._avg_pairwise_corr(c_map, 168)
                count = len(c_map)
                dedup = 1.0 / math.sqrt(count * (1.0 + (count - 1) * correlation))
                raw_cta: Dict[str, float] = {}
                for symbol, closes in c_map.items():
                    state = self.ema_state[symbol]
                    s1 = 1.0 if state[48] > state[168] else (-1.0 if state[48] < state[168] else 0.0)
                    s2 = 1.0 if state[168] > state[336] else (-1.0 if state[168] < state[336] else 0.0)
                    s3 = 1.0 if state[336] > state[720] else (-1.0 if state[336] < state[720] else 0.0)
                    signal = s1 if abs(s1 + s2 + s3) == 3.0 else 0.0
                    raw_cta[symbol] = signal * 0.00055 / self._vol_1h(closes, 168) * dedup * math.sqrt(count)
                cta_gross = sum(abs(value) for value in raw_cta.values())
                cta_scale = min(1.0, 0.35 / cta_gross) if cta_gross > 1e-12 else 1.0
                for symbol, value in raw_cta.items():
                    target = value * cta_scale
                    previous = self.prev_cta_w.get(symbol, 0.0)
                    self.prev_cta_w[symbol] = target if abs(target - previous) >= 0.03 or target == 0.0 else previous
            if eff_ts is not None:
                self.last_daily_ts_ms = eff_ts

        combined: Dict[str, float] = {self.GOLD_SYM: max(0.0, 0.78 * self.prev_gold_w)}
        for symbol in self.CRYPTO_9:
            combined[symbol] = 0.85 * self.flush_active_w[symbol] * flush_scale + 0.78 * self.prev_cta_w[symbol]
        gross = sum(abs(value) for value in combined.values())
        if gross > self.max_total_leverage and gross > 0.0:
            scale = self.max_total_leverage / gross
            combined = {symbol: value * scale for symbol, value in combined.items()}
        combined[self.GOLD_SYM] = max(0.0, combined.get(self.GOLD_SYM, 0.0))
        self.last_raw_comb = {symbol: float(combined.get(symbol, 0.0)) for symbol in all_symbols}
        result = self._adapt_to_capital(self.last_raw_comb, account_usdt)
        result = {symbol: float(result.get(symbol, 0.0)) for symbol in all_symbols}
        result[self.GOLD_SYM] = max(0.0, result[self.GOLD_SYM])
        self._last_target_weights = dict(result)
        if eff_ts is not None:
            self.last_bar_ts_ms = eff_ts
        return result

    def dump_state(self) -> dict:
        return {
            "bar_count": int(self.bar_count),
            "prev_gold_w": float(self.prev_gold_w),
            "prev_cta_w": dict(self.prev_cta_w),
            "flush_hold_left": dict(self.flush_hold_left),
            "flush_active_w": dict(self.flush_active_w),
            "ema_state": {symbol: dict(values) for symbol, values in self.ema_state.items()},
            "last_bar_ts_ms": self.last_bar_ts_ms,
            "last_daily_ts_ms": self.last_daily_ts_ms,
            "flush_entry_px": dict(self.flush_entry_px),
            "flush_cooldown_left": dict(self.flush_cooldown_left),
            "last_raw_comb": dict(self.last_raw_comb),
            "last_target_weights": dict(self._last_target_weights),
        }

    def load_state(self, state: dict) -> None:
        if not isinstance(state, dict):
            return

        def finite(value: object, default: float = 0.0) -> float:
            try:
                result = float(value)
                return result if math.isfinite(result) else default
            except (TypeError, ValueError, OverflowError):
                return default

        try:
            self.bar_count = max(0, int(state.get("bar_count", 0)))
        except (TypeError, ValueError, OverflowError):
            self.bar_count = 0
        self.prev_gold_w = min(1.0, max(0.0, finite(state.get("prev_gold_w", 0.0))))
        for symbol, value in (state.get("prev_cta_w") or {}).items():
            if symbol in self.prev_cta_w:
                self.prev_cta_w[symbol] = max(-self.max_total_leverage, min(self.max_total_leverage, finite(value)))
        for symbol, value in (state.get("flush_active_w") or {}).items():
            if symbol in self.flush_active_w:
                self.flush_active_w[symbol] = max(-self.max_total_leverage, min(self.max_total_leverage, finite(value)))
        for symbol, value in (state.get("flush_hold_left") or {}).items():
            if symbol in self.flush_hold_left:
                try:
                    self.flush_hold_left[symbol] = max(0, min(24, int(value)))
                except (TypeError, ValueError, OverflowError):
                    self.flush_hold_left[symbol] = 0
        for symbol, value in (state.get("flush_entry_px") or {}).items():
            if symbol in self.flush_entry_px:
                price = finite(value)
                self.flush_entry_px[symbol] = price if price > 0.0 else 0.0
        for symbol, value in (state.get("flush_cooldown_left") or {}).items():
            if symbol in self.flush_cooldown_left:
                try:
                    self.flush_cooldown_left[symbol] = max(0, min(12, int(value)))
                except (TypeError, ValueError, OverflowError):
                    self.flush_cooldown_left[symbol] = 0

        self.ema_state = {}
        for symbol, values in (state.get("ema_state") or {}).items():
            if symbol not in self.CRYPTO_9 + [self.GOLD_SYM] or not isinstance(values, dict):
                continue
            clean: Dict[int, float] = {}
            for span in self.EMA_SPANS:
                value = values.get(span, values.get(str(span)))
                number = finite(value, float("nan"))
                if math.isfinite(number) and number > 0.0:
                    clean[span] = number
            if len(clean) == len(self.EMA_SPANS):
                self.ema_state[symbol] = clean

        for attribute in ("last_bar_ts_ms", "last_daily_ts_ms"):
            value = state.get(attribute)
            try:
                setattr(self, attribute, None if value is None else int(value))
            except (TypeError, ValueError, OverflowError):
                setattr(self, attribute, None)
        raw = state.get("last_raw_comb") or {}
        for symbol in self.last_raw_comb:
            self.last_raw_comb[symbol] = finite(raw.get(symbol, 0.0))
        targets = state.get("last_target_weights") or {}
        for symbol in self._last_target_weights:
            self._last_target_weights[symbol] = finite(targets.get(symbol, 0.0))
        self._last_target_weights[self.GOLD_SYM] = max(0.0, self._last_target_weights[self.GOLD_SYM])
