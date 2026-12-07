"""标准库实现的 OKX SPOT/SWAP 智能执行计划器。

本模块只依赖 Python 标准库。所有交易步长都通过 Decimal 的本地高精度
上下文计算，入口会拦截 NaN/Infinity，输出始终是可 JSON 序列化的有限数值。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


class Route(str, Enum):
    POST_ONLY_REPEG_IOC = "POST_ONLY_REPEG_IOC"
    POST_ONLY_STATIC_IOC = "POST_ONLY_STATIC_IOC"
    SLICED_IOC_TAKER = "SLICED_IOC_TAKER"


def _parse_decimal(value: Any) -> Optional[Decimal]:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return result if result.is_finite() else None


def _dec(value: Any, default: str = "0") -> Decimal:
    result = _parse_decimal(value)
    return result if result is not None else Decimal(default)


def _positive(value: Any, default: Decimal = Decimal("0")) -> Decimal:
    result = _parse_decimal(value)
    return result if result is not None and result > 0 else default


def _float(value: Decimal) -> float:
    if not value.is_finite():
        return 0.0
    try:
        result = float(value)
    except (OverflowError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _floor_step(value: Decimal, step: Decimal) -> Decimal:
    """Return the largest step multiple below ``value`` without quantize()."""
    if step <= 0:
        return value
    with localcontext() as context:
        context.prec = 60
        return (value // step) * step


def _ceil_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        return value
    with localcontext() as context:
        context.prec = 60
        quotient = value // step
        if value % step:
            quotient += 1
        return quotient * step


def _round_tick(value: Decimal, tick: Decimal, direction: str) -> Decimal:
    return _floor_step(value, tick) if direction == "down" else _ceil_step(value, tick)


def _json_number(value: Decimal) -> float:
    return _float(value)


def _as_levels(orderbook: Any) -> Tuple[List[Any], List[Any]]:
    if not isinstance(orderbook, Mapping):
        return [], []
    book: Any = orderbook
    if isinstance(book.get("book"), Mapping):
        book = book["book"]
    if isinstance(book.get("levels"), Mapping):
        book = book["levels"]
    raw_bids = book.get("bids", []) or []
    raw_asks = book.get("asks", []) or []
    try:
        bids = raw_bids if isinstance(raw_bids, list) else list(raw_bids)
        asks = raw_asks if isinstance(raw_asks, list) else list(raw_asks)
    except TypeError:
        return [], []
    return bids, asks


def _level(level: Any) -> Optional[Tuple[Decimal, Decimal]]:
    if isinstance(level, Mapping):
        price = _positive(level.get("price"))
        size = _positive(level.get("size", level.get("sz", 0)))
    elif isinstance(level, Sequence) and not isinstance(level, (str, bytes)):
        price = _positive(level[0] if level else 0)
        size = _positive(level[1] if len(level) > 1 else 0)
    else:
        return None
    return (price, size) if price > 0 and size > 0 else None


def _clean_levels(levels: Iterable[Any], reverse: bool) -> List[Tuple[Decimal, Decimal]]:
    parsed = [item for item in (_level(level) for level in levels) if item is not None]
    return sorted(parsed, key=lambda item: item[0], reverse=reverse)


def _symbol_parts(symbol: str) -> Tuple[str, str]:
    raw = str(symbol or "").upper().strip()
    if "-" not in raw:
        return raw, f"{raw}-USDT"
    return raw.split("-", 1)[0], raw


def _default_deadzone(fund_tier_rmb: Optional[float]) -> float:
    if fund_tier_rmb is None:
        return 0.35
    tier = float(fund_tier_rmb)
    if tier <= 3000:
        return 0.45
    if tier <= 30000:
        return 0.35
    if tier <= 200000:
        return 0.25
    return 0.15


def _fee_defaults(inst_type: str) -> Tuple[float, float]:
    return (2.0, 5.0) if str(inst_type).upper() == "SWAP" else (8.0, 10.0)


_RULE_ALIASES = {
    "instid": "instId", "insttype": "instType", "lotsz": "lotSz", "minsz": "minSz",
    "ticksz": "tickSz", "ctval": "ctVal", "ctmult": "ctMult", "maxlmtsz": "maxLmtSz",
    "maxmktsz": "maxMktSz", "state": "state", "available": "available",
}


def _normalise_rule_keys(source: Mapping[str, Any]) -> Dict[str, Any]:
    return {_RULE_ALIASES.get(str(key).lower(), key): value for key, value in source.items()}


def _rules_with_defaults(instrument_rules: Optional[Mapping[str, Any]], symbol: str) -> Dict[str, Any]:
    source = _normalise_rule_keys(instrument_rules) if isinstance(instrument_rules, Mapping) else {}
    rules = dict(source)
    inst_id = str(rules.get("instId") or symbol).upper()
    inst_type = str(rules.get("instType") or ("SWAP" if inst_id.endswith("-SWAP") else "SPOT")).upper()
    rules.setdefault("instId", inst_id)
    rules.setdefault("instType", inst_type)
    rules.setdefault("state", "live")
    rules.setdefault("available", True)
    if instrument_rules is None:
        rules.setdefault("lotSz", "1")
        rules.setdefault("minSz", rules.get("lotSz", "1"))
        rules.setdefault("tickSz", "0.01")
        rules.setdefault("ctVal", "0.01" if inst_type == "SWAP" else "1")
    elif inst_type == "SPOT":
        # OKX SPOT rows commonly expose empty contract-only fields.  Empty is
        # equivalent to not-applicable, while an absent key or explicit zero
        # remains invalid and is reported by _validate_rules.
        if "ctVal" in rules and rules.get("ctVal") in (None, ""):
            rules["ctVal"] = "1"
        if rules.get("ctMult") in (None, ""):
            rules["ctMult"] = "1"
    rules.setdefault("ctMult", "1")
    rules.setdefault("maxLmtSz", "999999999999")
    rules.setdefault("maxMktSz", rules["maxLmtSz"])
    return rules


def _validate_rules(instrument_rules: Optional[Mapping[str, Any]], symbol: str) -> Tuple[Dict[str, Any], List[str]]:
    if instrument_rules is not None and not isinstance(instrument_rules, Mapping):
        return {}, ["instrument_rules"]
    rules = _rules_with_defaults(instrument_rules, symbol)
    inst_type = str(rules.get("instType", "SPOT")).upper()
    required = ["lotSz", "minSz", "tickSz", "ctVal"]
    invalid: List[str] = []
    for name in required + ["ctMult", "maxLmtSz", "maxMktSz"]:
        parsed = _parse_decimal(rules.get(name))
        if parsed is None or parsed <= 0:
            invalid.append(name)
    return rules, invalid


def _notional(price: Decimal, size: Decimal, multiplier: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 60
        return price * size * multiplier


def _depth(levels: Sequence[Tuple[Decimal, Decimal]], count: int, multiplier: Decimal) -> Decimal:
    return sum((_notional(price, size, multiplier) for price, size in levels[:count]), Decimal("0"))


def _ratio(value: Decimal, denominator: Decimal) -> float:
    if denominator <= 0:
        return 0.0
    with localcontext() as context:
        context.prec = 60
        return _float(value / denominator)


def _finite(value: Any) -> bool:
    return _parse_decimal(value) is not None


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"false", "0", "no", "off"}:
            return False
        if lowered in {"true", "1", "yes", "on"}:
            return True
    return bool(value) if value is not None else default


@dataclass
class ExecutionPlan:
    status: str
    symbol: str
    side: str
    target_usdt: float = 0.0
    route: str = Route.SLICED_IOC_TAKER.value
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = {"status": self.status, "symbol": self.symbol, "side": self.side,
                "target_usdt": self.target_usdt, "route": self.route}
        data.update(self.details)
        return data

    def to_json(self, **kwargs: Any) -> str:
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


class SmartExecutionOptimizer:
    """五档深度、自适应 Micro-TWAP 和 Post-Only/IOC 路由器。"""

    def __init__(self, usd_cny_rate: float = 7.24) -> None:
        parsed_rate = _parse_decimal(usd_cny_rate)
        self.usd_cny_rate = float(parsed_rate) if parsed_rate is not None and parsed_rate > 0 else 7.24
        self._levels_cache_key: Optional[Tuple[int, int, str, str]] = None
        self._levels_cache: Optional[Tuple[List[Tuple[Decimal, Decimal]], List[Tuple[Decimal, Decimal]]]] = None
        self._rules_cache_key: Optional[Tuple[int, str]] = None
        self._rules_cache: Optional[Dict[str, Any]] = None

    def optimize(self, symbol: str, side: str, target_usdt: Optional[float] = None,
                 orderbook: Optional[Mapping[str, Any]] = None,
                 instrument_rules: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        started = time.perf_counter()
        requested_side = str(side or "").lower().strip()
        if requested_side not in ("buy", "sell"):
            return self._early("INVALID_SIDE", symbol, requested_side, "side must be buy or sell")
        numeric_fields = ("current_usdt", "current_weight", "target_weight", "equity_usdt", "fund_tier_rmb",
                          "deadzone_pct", "maker_fee_bps", "taker_fee_bps", "offset_bps", "notional_usdt",
                          "full_notional_usdt")
        invalid_inputs = []
        if target_usdt is not None and not _finite(target_usdt):
            invalid_inputs.append("target_usdt")
        for name in numeric_fields:
            if name in kwargs and kwargs[name] is not None and not _finite(kwargs[name]):
                invalid_inputs.append(name)
        if "target_usdt" in kwargs and target_usdt is None and not _finite(kwargs["target_usdt"]):
            invalid_inputs.append("target_usdt")
        if invalid_inputs:
            return self._early("INVALID_INPUT", symbol, requested_side, "numeric input must be finite",
                               invalid_fields=sorted(set(invalid_inputs)))
        asset, inst_id = _symbol_parts(symbol)
        rules_key = (id(instrument_rules), repr(instrument_rules))
        if self._rules_cache_key == rules_key and self._rules_cache is not None:
            rules = self._rules_cache
            invalid_rule_fields: List[str] = []
        else:
            rules, invalid_rule_fields = _validate_rules(instrument_rules, inst_id)
            if not invalid_rule_fields:
                self._rules_cache_key = rules_key
                self._rules_cache = rules
        if invalid_rule_fields:
            return self._early("INVALID_INSTRUMENT_RULES", inst_id, requested_side,
                               "instrument rules contain missing, non-positive, or non-finite fields",
                               invalid_fields=sorted(set(invalid_rule_fields)))
        actual_id = str(rules.get("instId", inst_id)).upper()
        inst_type = str(rules.get("instType", "SWAP" if actual_id.endswith("-SWAP") else "SPOT")).upper()
        if instrument_rules is None and actual_id == "XAUT-USDT-SWAP":
            return self._early("INSTRUMENT_UNAVAILABLE", actual_id, requested_side,
                               f"{actual_id} unavailable; consider XAUT-USDT spot",
                               recommended_action="FALLBACK_TO_SPOT", fallback_symbol="XAUT-USDT")
        if not _as_bool(rules.get("available"), True) or str(rules.get("state", "live")).lower() not in ("live", "online", "trading"):
            spot_id = f"{asset}-USDT"
            return self._early("INSTRUMENT_UNAVAILABLE", actual_id, requested_side,
                               f"{actual_id} unavailable; consider {spot_id} spot",
                               recommended_action="FALLBACK_TO_SPOT", fallback_symbol=spot_id)

        bids_raw, asks_raw = _as_levels(orderbook)
        invalid_book_fields = self._invalid_book_fields(bids_raw, asks_raw)
        if invalid_book_fields:
            return self._early("INVALID_INPUT", actual_id, requested_side,
                               "orderbook price and size must be finite", invalid_fields=invalid_book_fields)
        levels_key = (id(bids_raw), id(asks_raw), repr(bids_raw), repr(asks_raw))
        if self._levels_cache_key == levels_key and self._levels_cache is not None:
            bids, asks = self._levels_cache
        else:
            bids = _clean_levels(bids_raw, True)
            asks = _clean_levels(asks_raw, False)
            self._levels_cache_key = levels_key
            self._levels_cache = (bids, asks)
        if not bids or not asks:
            return self._early("EMPTY_ORDERBOOK", actual_id, requested_side, "both bids and asks are required")
        bid1, ask1 = bids[0][0], asks[0][0]
        if bid1 <= 0 or ask1 <= 0 or bid1 >= ask1:
            return self._early("INVALID_ORDERBOOK", actual_id, requested_side, "non-positive or crossed BBO")

        lot = _dec(rules.get("lotSz")); min_sz = _dec(rules.get("minSz")); tick = _dec(rules.get("tickSz"))
        ct_val = _dec(rules.get("ctVal", "1")); ct_mult = _dec(rules.get("ctMult", "1"))
        multiplier = ct_val * ct_mult if inst_type == "SWAP" else Decimal("1")
        ref_px = (bid1 + ask1) / Decimal("2")
        target, execution_side, position_status, position_warnings, target_source = self._resolve_position(
            target_usdt, kwargs, inst_type, requested_side)
        if position_status == "SPOT_SHORT_NOT_SUPPORTED":
            return self._early(position_status, actual_id, execution_side,
                               "SPOT net short targets are not supported", target_usdt=0.0,
                               warnings=position_warnings, target_source=target_source,
                               recommended_action="REDUCE_TARGET_OR_USE_SWAP")
        if target <= 0:
            return self._early("NO_REBALANCE_REQUIRED", actual_id, execution_side,
                               "resolved position delta is zero", target_usdt=0.0,
                               warnings=position_warnings, target_source=target_source)

        fund_tier = kwargs.get("fund_tier_rmb")
        deadzone_value = kwargs.get("deadzone_pct")
        deadzone = (_default_deadzone(float(fund_tier)) if fund_tier is not None else 0.35) if deadzone_value is None else max(0.0, float(deadzone_value))
        deviation = self._deviation(kwargs, target_usdt)
        metrics = self._metrics(bids, asks, multiplier, target, execution_side)
        if deviation is not None and deviation < deadzone:
            return self._plan("HOLD_IN_DEADZONE", actual_id, execution_side, target, Route.SLICED_IOC_TAKER.value,
                              metrics=metrics, deadzone_pct=deadzone, deviation_pct=deviation,
                              target_source=target_source, warnings=position_warnings, slices=0, slice_schedule=[],
                              min_order_usdt=_float(min_sz * multiplier * ref_px),
                              min_order_rmb=_float(min_sz * multiplier * ref_px * _dec(self.usd_cny_rate)),
                              recommended_action="HOLD", elapsed_ms=(time.perf_counter() - started) * 1000.0)

        min_order = min_sz * multiplier * ref_px
        if target < min_order:
            shortfall = min_order - target
            has_spot_suggestion = inst_type == "SWAP"
            status = "FALLBACK_TO_SPOT" if has_spot_suggestion else "SKIP_BELOW_MIN_SZ"
            return self._plan(status, actual_id, execution_side, target, Route.SLICED_IOC_TAKER.value,
                              metrics=metrics, slices=0, slice_schedule=[], target_source=target_source,
                              warnings=position_warnings, min_order_usdt=_float(min_order),
                              min_order_rmb=_float(min_order * _dec(self.usd_cny_rate)),
                              min_shortfall_usdt=_float(shortfall), min_shortfall_rmb=_float(shortfall * _dec(self.usd_cny_rate)),
                              recommended_action="FALLBACK_TO_SPOT" if has_spot_suggestion else "CONCENTRATE_ALLOCATION",
                              fallback_symbol=f"{asset}-USDT" if has_spot_suggestion else None,
                              elapsed_ms=(time.perf_counter() - started) * 1000.0)

        maker_fee_default, taker_fee_default = _fee_defaults(inst_type)
        maker_fee_value = kwargs.get("maker_fee_bps")
        taker_fee_value = kwargs.get("taker_fee_bps")
        maker_fee = maker_fee_default if maker_fee_value is None else float(maker_fee_value)
        taker_fee = taker_fee_default if taker_fee_value is None else float(taker_fee_value)
        volatility = str(kwargs.get("volatility_regime", "normal")).lower(); urgency = str(kwargs.get("urgency", "normal")).lower()
        slices = self._slice_count(target, metrics, volatility, urgency, fund_tier)
        max_lmt = _dec(rules.get("maxLmtSz")); aligned_max_lmt = _floor_step(max_lmt, lot)
        if aligned_max_lmt < min_sz:
            return self._early("INVALID_INSTRUMENT_RULES", actual_id, execution_side,
                               "maxLmtSz has no positive lotSz-aligned capacity", invalid_fields=["maxLmtSz"], target_usdt=_float(target))
        requested_target = target
        total_qty = _floor_step(target / (ref_px * multiplier), lot)
        max_qty = aligned_max_lmt * max(1, slices); capped = total_qty > max_qty
        if capped:
            total_qty = max_qty; target = _notional(ref_px, total_qty, multiplier)
        schedule = self._schedule(total_qty, slices, lot, min_sz, aligned_max_lmt, ref_px, multiplier, urgency, volatility)
        if not schedule:
            return self._early("SKIP_BELOW_MIN_SZ", actual_id, execution_side,
                               "no lot-aligned slice satisfies minSz", target_usdt=_float(target), min_order_usdt=_float(min_order))

        actual_qty = sum((_dec(row["sz"]) for row in schedule), Decimal("0")); actual_scheduled_usdt = _notional(ref_px, actual_qty, multiplier)
        underfill_base = target
        underfill_pct = max(Decimal("0"), (underfill_base - actual_scheduled_usdt) / underfill_base * Decimal("100"))
        warnings = list(position_warnings)
        if underfill_pct > Decimal("25"):
            warnings.append("HIGH_PRECISION_UNDERFILL_RISK")
        route_data = self._route(metrics, execution_side, bid1, ask1, tick, target, maker_fee, taker_fee,
                                 volatility, urgency, kwargs, bids, asks, multiplier)
        warnings.extend(route_data["warnings"])
        status = position_status or ("CAP_AT_MAX_LMT_SZ" if capped else "OK")
        residual = max(Decimal("0"), requested_target - actual_scheduled_usdt); dust = residual > 0 and residual < min_order
        details: Dict[str, Any] = {
            "asset": asset, "inst_id": actual_id, "inst_type": inst_type,
            "instrument_rules": {"lotSz": _float(lot), "minSz": _float(min_sz), "tickSz": _float(tick), "ctVal": _float(ct_val),
                                  "ctMult": _float(ct_mult), "maxLmtSz": _float(max_lmt), "aligned_max_lmt_sz": _float(aligned_max_lmt)},
            "min_order_usdt": _float(min_order), "min_order_rmb": _float(min_order * _dec(self.usd_cny_rate)),
            "target_qty": _float(actual_qty), "target_usdt": _float(target), "requested_target_usdt": _float(requested_target),
            "actual_scheduled_usdt": _float(actual_scheduled_usdt), "underfill_pct": _float(underfill_pct),
            "slices": len(schedule), "slice_schedule": schedule, "metrics": metrics, "deadzone_pct": deadzone,
            "deviation_pct": deviation, "target_source": target_source, "rebalance_mode": kwargs.get("rebalance_mode", "partial"),
            "volatility_regime": volatility, "urgency": urgency, "maker_fee_bps": maker_fee, "taker_fee_bps": taker_fee,
            "capped_by_max_lmt_sz": capped, "post_only_px": route_data["post_only_px"], "ioc_protection_px": route_data["ioc_protection_px"],
            "repeg_trigger_bps": route_data["repeg_trigger_bps"], "timeout_s": route_data["timeout_s"], "expected_maker_fill_rate": route_data["expected_maker_fill_rate"],
            "maker_path": route_data["maker_path"], "taker_path": route_data["taker_path"], "explicit_fee_bps": route_data["explicit_fee_bps"],
            "spread_impact_bps": route_data["spread_impact_bps"], "adverse_selection_bps": route_data["adverse_selection_bps"],
            "opportunity_cost_bps": route_data["opportunity_cost_bps"], "total_is_bps": route_data["total_is_bps"], "baseline_is_bps": route_data["baseline_is_bps"],
            "estimated_saving_bps": route_data["estimated_saving_bps"], "estimated_saving_pct": route_data["estimated_saving_pct"],
            "cost_comparison": route_data["cost_comparison"], "estimated_max_fillable_usdt": route_data["estimated_max_fillable_usdt"],
            "counterparty_weighted_avg_px": route_data["counterparty_weighted_avg_px"], "warnings": warnings, "dust_residual": dust,
            "dust_residual_usdt": _float(residual if dust else Decimal("0")),
            "partial_fill_residual_policy": "CARRY_FORWARD_DUST_BELOW_MIN_SZ" if dust else ("RESUBMIT_REMAINDER" if residual > 0 else "NONE"),
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        }
        if capped:
            details["unfilled_usdt"] = _float(max(Decimal("0"), requested_target - target)); details["recommended_action"] = "REMAINING_NOTIONAL_REQUIRES_ADDITIONAL_BATCH"
        if "HIGH_PRECISION_UNDERFILL_RISK" in warnings:
            details["recommended_action"] = "CONCENTRATE_ALLOCATION_OR_SWITCH_TO_SPOT"
        return self._plan(status, actual_id, execution_side, target, route_data["route"], **details)

    def plan(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.optimize(*args, **kwargs)

    def _invalid_book_fields(self, bids: Sequence[Any], asks: Sequence[Any]) -> List[str]:
        invalid: List[str] = []
        for name, levels in (("bids", bids), ("asks", asks)):
            for index, level in enumerate(levels):
                if isinstance(level, Mapping):
                    values = (level.get("price"), level.get("size", level.get("sz")))
                elif isinstance(level, Sequence) and not isinstance(level, (str, bytes)):
                    values = (level[0] if level else None, level[1] if len(level) > 1 else None)
                else:
                    continue
                for suffix, value in (("price", values[0]), ("size", values[1])):
                    if value is not None and not _finite(value):
                        invalid.append(f"{name}[{index}].{suffix}")
        return invalid

    def _resolve_position(self, target_usdt: Optional[float], kwargs: Mapping[str, Any], inst_type: str,
                          requested_side: str) -> Tuple[Decimal, str, str, List[str], str]:
        explicit_target = target_usdt if target_usdt is not None else kwargs.get("target_usdt")
        current = kwargs.get("current_usdt"); warnings: List[str] = []; status = ""
        source = "target_usdt" if explicit_target is not None else "notional_usdt"
        if (str(kwargs.get("rebalance_mode", "partial")).lower() == "full_reopen"
                and explicit_target is not None):
            value = _dec(explicit_target)
            if inst_type == "SPOT" and value < 0:
                return Decimal("0"), "sell", "SPOT_SHORT_NOT_SUPPORTED", ["SPOT_SHORT_NOT_SUPPORTED"], "full_reopen_target_usdt"
            return abs(value), requested_side, status, warnings, "full_reopen_target_usdt"
        if explicit_target is not None and current is not None:
            desired = _dec(explicit_target); current_value = _dec(current); delta = desired - current_value; source = "target_usdt_minus_current_usdt"
            if inst_type == "SPOT" and desired < 0:
                if current_value > 0:
                    warnings.append("SPOT_SHORT_CLAMPED_TO_FLAT")
                    return current_value, "sell", "SPOT_SHORT_CLAMPED_TO_FLAT", warnings, source
                return Decimal("0"), "sell", "SPOT_SHORT_NOT_SUPPORTED", ["SPOT_SHORT_NOT_SUPPORTED"], source
            if delta == 0:
                return Decimal("0"), requested_side, status, warnings, source
            return abs(delta), "buy" if delta > 0 else "sell", status, warnings, source
        if explicit_target is not None:
            value = _dec(explicit_target)
            if inst_type == "SPOT" and value < 0:
                return Decimal("0"), "sell", "SPOT_SHORT_NOT_SUPPORTED", ["SPOT_SHORT_NOT_SUPPORTED"], source
            return abs(value), requested_side, status, warnings, source
        if kwargs.get("current_weight") is not None and kwargs.get("target_weight") is not None and kwargs.get("equity_usdt") is not None:
            equity = _dec(kwargs["equity_usdt"]); current_value = _dec(kwargs["current_weight"]) * equity; desired = _dec(kwargs["target_weight"]) * equity
            source = "target_weight_minus_current_weight"; delta = desired - current_value
            if inst_type == "SPOT" and desired < 0:
                if current_value > 0:
                    return current_value, "sell", "SPOT_SHORT_CLAMPED_TO_FLAT", ["SPOT_SHORT_CLAMPED_TO_FLAT"], source
                return Decimal("0"), "sell", "SPOT_SHORT_NOT_SUPPORTED", ["SPOT_SHORT_NOT_SUPPORTED"], source
            if delta == 0:
                return Decimal("0"), requested_side, status, warnings, source
            return abs(delta), "buy" if delta > 0 else "sell", status, warnings, source
        if kwargs.get("target_weight") is not None and kwargs.get("equity_usdt") is not None:
            value = _dec(kwargs["target_weight"]) * _dec(kwargs["equity_usdt"]); source = "target_weight_times_equity"
            if inst_type == "SPOT" and value < 0:
                return Decimal("0"), "sell", "SPOT_SHORT_NOT_SUPPORTED", ["SPOT_SHORT_NOT_SUPPORTED"], source
            return abs(value), requested_side, status, warnings, source
        if kwargs.get("notional_usdt") is not None:
            return abs(_dec(kwargs["notional_usdt"])), requested_side, status, warnings, "notional_usdt"
        if kwargs.get("fund_tier_rmb") is not None:
            return abs(_dec(kwargs["fund_tier_rmb"]) / _dec(self.usd_cny_rate)), requested_side, status, warnings, "fund_tier_rmb"
        return Decimal("0"), requested_side, status, warnings, "zero"

    def _deviation(self, kwargs: Mapping[str, Any], explicit_target: Optional[float] = None) -> Optional[float]:
        if kwargs.get("current_weight") is not None and kwargs.get("target_weight") is not None:
            target = abs(_dec(kwargs["target_weight"]))
            return _float(abs(_dec(kwargs["target_weight"]) - _dec(kwargs["current_weight"])) / max(target, Decimal("1e-18")))
        target_value = explicit_target if explicit_target is not None else kwargs.get("target_usdt")
        if kwargs.get("current_usdt") is not None and target_value is not None:
            target = abs(_dec(target_value))
            return _float(abs(_dec(target_value) - _dec(kwargs["current_usdt"])) / max(target, Decimal("1e-18")))
        return None

    def _metrics(self, bids: Sequence[Tuple[Decimal, Decimal]], asks: Sequence[Tuple[Decimal, Decimal]],
                 multiplier: Decimal, target: Decimal, side: str) -> Dict[str, Any]:
        bid1, ask1 = bids[0][0], asks[0][0]; mid = (bid1 + ask1) / Decimal("2")
        spread_bps = (ask1 - bid1) / mid * Decimal("10000") if mid > 0 else Decimal("0")
        bid_depth = {n: _depth(bids, n, multiplier) for n in (1, 5, 20)}; ask_depth = {n: _depth(asks, n, multiplier) for n in (1, 5, 20)}
        total5 = bid_depth[5] + ask_depth[5]; obi = (bid_depth[5] - ask_depth[5]) / total5 if total5 > 0 else Decimal("0")
        counterparty = ask_depth if side == "buy" else bid_depth
        return {"bid1": _float(bid1), "ask1": _float(ask1), "mid_px": _float(mid), "spread_bps": _float(spread_bps),
                "bid_l1_depth_usdt": _float(bid_depth[1]), "ask_l1_depth_usdt": _float(ask_depth[1]), "bid_l5_depth_usdt": _float(bid_depth[5]),
                "ask_l5_depth_usdt": _float(ask_depth[5]), "bid_l20_depth_usdt": _float(bid_depth[20]), "ask_l20_depth_usdt": _float(ask_depth[20]),
                "L1_depth_usdt": _float(bid_depth[1] + ask_depth[1]), "L5_depth_usdt": _float(bid_depth[5] + ask_depth[5]), "L20_depth_usdt": _float(bid_depth[20] + ask_depth[20]),
                "obi": _float(obi), "counterparty_l1_depth_usdt": _float(counterparty[1]), "counterparty_l5_depth_usdt": _float(counterparty[5]),
                "counterparty_l20_depth_usdt": _float(counterparty[20]), "l1_participation_ratio": _ratio(target, counterparty[1])}

    def _slice_count(self, target: Decimal, metrics: Mapping[str, Any], volatility: str, urgency: str, fund_tier: Any) -> int:
        base = 1 if urgency == "urgent" else (5 if urgency == "passive" else (4 if volatility in ("high", "high_volatility") else 2))
        depth = _dec(metrics.get("L5_depth_usdt"))
        if depth > 0 and target > depth:
            base = max(base, int(math.ceil(float(target / depth))))
        if fund_tier is not None and float(fund_tier) >= 200000:
            base += 1
        return max(1, min(20, base))

    def _schedule(self, total_qty: Decimal, count: int, lot: Decimal, min_sz: Decimal, max_lmt: Decimal,
                  ref_px: Decimal, multiplier: Decimal, urgency: str, volatility: str) -> List[Dict[str, Any]]:
        total_qty = _floor_step(total_qty, lot); total_units = int(total_qty // lot); min_units = int(_ceil_step(min_sz, lot) // lot); max_units = int(max_lmt // lot)
        if total_units < max(1, min_units) or max_units < max(1, min_units):
            return []
        count = max(1, min(count, total_units // max(1, min_units)))
        required = (total_units + max_units - 1) // max_units
        count = max(count, required)
        if count > total_units // max(1, min_units):
            return []
        base, remainder = divmod(total_units, count); units = [base + (1 if i < remainder else 0) for i in range(count)]
        if any(unit < min_units or unit > max_units for unit in units):
            return []
        delay = 0 if urgency == "urgent" else (1000 if urgency == "passive" else (500 if volatility in ("high", "high_volatility") else 250))
        return [{"slice_index": i + 1, "sz": _json_number(lot * Decimal(unit)), "notional_usdt": _json_number(_notional(ref_px, lot * Decimal(unit), multiplier)), "delay_ms": delay * i} for i, unit in enumerate(units)]

    def _weighted_vwap(self, levels: Sequence[Tuple[Decimal, Decimal]], target: Decimal, multiplier: Decimal) -> Tuple[Decimal, Decimal]:
        remaining = target; total_value = Decimal("0"); filled = Decimal("0")
        for price, size in levels[:20]:
            available = _notional(price, size, multiplier); take = min(remaining, available)
            if take <= 0:
                break
            total_value += take * price; filled += take; remaining -= take
            if remaining <= 0:
                break
        return (total_value / filled if filled > 0 else Decimal("0"), filled)

    def _route(self, metrics: Mapping[str, Any], side: str, bid1: Decimal, ask1: Decimal, tick: Decimal,
               target: Decimal, maker_fee: float, taker_fee: float, volatility: str, urgency: str,
               kwargs: Mapping[str, Any], bids: Sequence[Tuple[Decimal, Decimal]], asks: Sequence[Tuple[Decimal, Decimal]], multiplier: Decimal) -> Dict[str, Any]:
        mid = _dec(metrics["mid_px"])
        spread = _dec(metrics["spread_bps"])
        l5 = max(_dec(metrics["L5_depth_usdt"]), Decimal("1e-9"))
        raw_impact = target / l5
        impact = 1000.0 if raw_impact > Decimal("500") else _float(raw_impact * Decimal("2"))
        high = volatility in ("high", "high_volatility", "extreme")
        ratio_metric = float(metrics["l1_participation_ratio"])
        maker_fill = max(0.05, min(0.98, 0.72 - 0.020 * ratio_metric - (0.22 if high else 0.0)))
        if urgency == "passive":
            maker_fill = min(0.98, maker_fill + 0.12)
        spread_value = float(spread)
        adverse = (0.35 if high else 0.08) * max(1.0, spread_value) + (0.6 if high else 0.1) * ratio_metric
        urgency_factor = 0.4 if urgency == "urgent" else (0.8 if urgency == "normal" else 1.2)
        opportunity = (1.0 - maker_fill) * urgency_factor
        maker_spread_impact = max(0.0, -spread_value / 2.0 + 0.15) + adverse + opportunity
        taker_spread_impact = spread_value / 2.0 + impact
        maker_total = maker_fee + maker_spread_impact
        taker_total = taker_fee + taker_spread_impact
        fee_override_advantage = maker_fee + 0.5 < taker_fee
        choose_maker = urgency != "urgent" and not (high and maker_total >= taker_total - 0.25)
        if spread_value <= 0.05 and high:
            choose_maker = False
        if fee_override_advantage and not high and urgency != "urgent":
            choose_maker = True
        if choose_maker and maker_total > taker_total + 0.05:
            choose_maker = False
        re_peg = _as_bool(kwargs.get("re_peg"), True)
        if choose_maker:
            route = Route.POST_ONLY_REPEG_IOC.value if re_peg else Route.POST_ONLY_STATIC_IOC.value
        else:
            route = Route.SLICED_IOC_TAKER.value
        offset = _dec(kwargs.get("offset_bps", 0.0))
        if side == "buy":
            candidate = bid1 + max(tick, mid * offset / Decimal("10000"))
            post = _round_tick(min(candidate, ask1 - tick), tick, "down")
            protection = _round_tick(ask1 + max(tick, mid * Decimal("2") / Decimal("10000")), tick, "up")
            counterparty = asks
        else:
            candidate = ask1 - max(tick, mid * offset / Decimal("10000"))
            post = _round_tick(max(candidate, bid1 + tick), tick, "up")
            protection = _round_tick(max(tick, bid1 - max(tick, mid * Decimal("2") / Decimal("10000"))), tick, "down")
            counterparty = bids
        cp_l1 = _depth(counterparty, 1, multiplier)
        cp_l5 = _depth(counterparty, 5, multiplier)
        cp_l20 = _depth(counterparty, 20, multiplier)
        ratio = target / cp_l1 if cp_l1 > 0 else Decimal("Infinity")
        warnings: List[str] = []
        if cp_l1 <= 0 or ratio >= Decimal("5"):
            warnings.append("SHALLOW_COUNTERPARTY_BOOK")
        if target > cp_l5 or target > cp_l20:
            warnings.append("PARTIAL_FILL_LIQUIDITY_RISK")
        weighted_px, _ = self._weighted_vwap(counterparty, target, multiplier)
        if warnings:
            impact_bps = 500.0 if cp_l1 <= 0 or ratio > Decimal("250") else max(2.0, _float(ratio) * 2.0)
            if side == "buy":
                protection = _round_tick(max(protection, weighted_px * (Decimal("1") + _dec(impact_bps) / Decimal("10000"))), tick, "up")
            else:
                protection = _round_tick(min(protection, weighted_px * (Decimal("1") - _dec(impact_bps) / Decimal("10000"))), tick, "down")
        selected_total = maker_total if choose_maker else taker_total
        baseline = taker_fee + taker_spread_impact + impact * 0.75
        saving = baseline - selected_total
        return {
            "route": route,
            "post_only_px": _json_number(post),
            "ioc_protection_px": _json_number(protection),
            "repeg_trigger_bps": 0.5 if choose_maker and re_peg else None,
            "timeout_s": 3 if choose_maker else 0,
            "expected_maker_fill_rate": round(maker_fill, 8),
            "maker_path": {"explicit_fee_bps": round(maker_fee, 8), "spread_impact_bps": round(maker_spread_impact, 8), "total_is_bps": round(maker_total, 8)},
            "taker_path": {"explicit_fee_bps": round(taker_fee, 8), "spread_impact_bps": round(taker_spread_impact, 8), "total_is_bps": round(taker_total, 8)},
            "explicit_fee_bps": round(maker_fee if choose_maker else taker_fee, 8),
            "spread_impact_bps": round(maker_spread_impact if choose_maker else taker_spread_impact, 8),
            "adverse_selection_bps": round(adverse if choose_maker else adverse * 0.25, 8),
            "opportunity_cost_bps": round(opportunity if choose_maker else 0.0, 8),
            "total_is_bps": round(selected_total, 8), "baseline_is_bps": round(baseline, 8),
            "estimated_saving_bps": round(saving, 8),
            "estimated_saving_pct": round(saving / max(abs(baseline), 1e-9) * 100.0, 8),
            "cost_comparison": {
                "post_only_repeg_ioc_total_is_bps": round(maker_total, 8),
                "sliced_ioc_taker_total_is_bps": round(taker_total, 8),
                "selected": route,
            },
            "estimated_max_fillable_usdt": _float(cp_l20),
            "counterparty_weighted_avg_px": _float(weighted_px),
            "warnings": warnings,
        }

    def _plan(self, status: str, symbol: str, side: str, target: Decimal, route: str, **details: Any) -> Dict[str, Any]:
        return ExecutionPlan(status, str(symbol).upper(), side, _float(target), route, details).to_dict()

    def _early(self, status: str, symbol: str, side: str, message: str, **details: Any) -> Dict[str, Any]:
        details.setdefault("message", message); return self._plan(status, symbol, side, _dec(details.pop("target_usdt", 0)), Route.SLICED_IOC_TAKER.value, **details)


def optimize_execution(symbol: str, side: str, target_usdt: Optional[float] = None, orderbook: Optional[Mapping[str, Any]] = None, instrument_rules: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
    return SmartExecutionOptimizer().optimize(symbol, side, target_usdt, orderbook, instrument_rules, **kwargs)


def _demo() -> int:
    snapshot = json.loads(Path(__file__).with_name("okx_l2_snapshot.json").read_text(encoding="utf-8")); optimizer = SmartExecutionOptimizer(); funds = (400, 3000, 30000, 200000, 1000000); market = snapshot.get("markets", {}).get("BTC-USDT", {}); rows = []
    for fund in funds:
        result = optimizer.optimize("BTC-USDT", "buy", fund / 7.24 / 10.0, market.get("book", {}).get("levels", {}), market.get("instrument_rules", {}), fund_tier_rmb=fund, volatility_regime="normal", urgency="normal")
        rows.append({"fund_tier_rmb": fund, "status": result["status"], "route": result["route"], "slices": result.get("slices", 0), "total_is_bps": result.get("total_is_bps")})
    print(json.dumps({"demo": "smart_execution_optimizer", "plans": rows}, ensure_ascii=False, indent=2, allow_nan=False)); return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
