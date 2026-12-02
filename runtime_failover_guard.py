# -*- coding: utf-8 -*-
"""DeepQuant V14.2 pure standard-library failover primitives."""
from __future__ import annotations
import email.utils
import json
import os
import secrets
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence
import urllib.parse

DEFAULT_GATEWAYS = ("https://www.okx.com", "https://aws.okx.com", "https://my.okx.com")
TRANSIENT_CODES = frozenset((429, 500, 502, 503, 504))

class FailoverError(RuntimeError): pass
class UnknownSideEffect(FailoverError): pass
class CircuitOpen(FailoverError): pass

def parse_retry_after(value: Any, *, now: Optional[float] = None) -> float:
    if value is None: return 0.0
    try: return max(0.0, min(300.0, float(str(value).strip())))
    except (TypeError, ValueError):
        try:
            stamp = email.utils.parsedate_to_datetime(str(value)).timestamp()
            return max(0.0, min(300.0, stamp - (time.time() if now is None else now)))
        except (TypeError, ValueError, OverflowError): return 0.0

def _error_code(exc: BaseException) -> int:
    try: return int(getattr(exc, "code", 0) or getattr(exc, "status", 0) or 0)
    except (TypeError, ValueError): return 0

def _retry_after(exc: BaseException) -> float:
    headers = getattr(exc, "headers", None) or {}
    return parse_retry_after(headers.get("Retry-After") if hasattr(headers, "get") else None)

def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with FileMutex(lock):
        incoming_generation = value.get("generation") if isinstance(value, Mapping) else None
        if path.exists() and incoming_generation is not None:
            try:
                current_value = json.loads(path.read_text("utf-8"))
                current_generation = current_value.get("generation") if isinstance(current_value, dict) else None
                if current_generation is not None and int(current_generation) > int(incoming_generation):
                    return
            except (OSError, UnicodeError, ValueError, TypeError):
                pass
        tmp = path.with_name("." + path.name + ".%d.%d.tmp" % (os.getpid(), threading.get_ident()))
        try:
            with tmp.open("wb") as fh:
                fh.write((json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
                fh.flush(); os.fsync(fh.fileno())
            if path.exists():
                backup = path.with_name(path.name + ".bak")
                btmp = path.with_name("." + path.name + ".bak.%d.tmp" % os.getpid())
                btmp.write_bytes(path.read_bytes())
                os.replace(str(btmp), str(backup))
            os.replace(str(tmp), str(path))
        finally:
            try: tmp.unlink()
            except OSError: pass

def atomic_write_json(path: os.PathLike[str] | str, value: Mapping[str, Any]) -> None:
    _atomic_json(Path(path), value)

def recover_json(path: os.PathLike[str] | str, default: Any = None) -> Any:
    target = Path(path)
    for candidate in (target, target.with_name(target.name + ".bak")):
        try:
            value = json.loads(candidate.read_text("utf-8"))
            if isinstance(value, dict): return value
        except (OSError, UnicodeError, ValueError, TypeError):
            pass
    return {} if default is None else default


class AutoFailoverRouter:
    """Health-scored OKX pool. GET fails over; POST sends once then confirms."""
    def __init__(self, gateways: Sequence[str] = DEFAULT_GATEWAYS, *, health_path: Optional[os.PathLike[str] | str] = None, sleep: Callable[[float], None] = time.sleep, cooldown_seconds: float = 5.0, max_get_attempts: Optional[int] = None) -> None:
        clean = tuple(str(g).rstrip("/") for g in gateways if str(g).strip())
        self.gateways = clean or DEFAULT_GATEWAYS
        self.health_path = Path(health_path) if health_path else None
        self.sleep = sleep; self.cooldown_seconds = max(0.1, float(cooldown_seconds)); self.max_get_attempts = max_get_attempts or len(self.gateways)
        self._lock = threading.RLock(); self._cooldown = {g: 0.0 for g in self.gateways}; self._score = {g: 100.0 for g in self.gateways}
        self.active_gateway = self.gateways[0]; self.failover_switches = 0; self.last_failover_reason = ""; self.read_only = False; self.events = []
        self._persist()
    @property
    def health(self):
        now = time.time()
        return {g: {"score": self._score[g], "cooldown_until": self._cooldown[g], "cooling": max(0.0, self._cooldown[g]-now)} for g in self.gateways}
    def _persist(self):
        if self.health_path:
            _atomic_json(self.health_path, {"active_gateway": self.active_gateway, "failover_switches": self.failover_switches, "last_failover_reason": self.last_failover_reason, "gateway_health": self.health, "read_only": self.read_only, "updated_at": time.time()})
    def _choose_gateway(self, exclude=None):
        now = time.time(); c = [g for g in self.gateways if g != exclude and self._cooldown[g] <= now]
        if not c: c = [g for g in self.gateways if g != exclude]
        return max(c, key=lambda g:self._score[g], default=None)
    def _mark_bad(self, gateway, exc):
        code = _error_code(exc); retry = _retry_after(exc); reason = ("HTTP_%d" % code) if code else type(exc).__name__
        with self._lock:
            self._cooldown[gateway] = time.time() + max(self.cooldown_seconds, retry); self._score[gateway] = max(0.0, self._score[gateway] - (30.0 if code == 429 else 20.0)); self.events.append({"gateway":gateway,"reason":reason,"retry_after":retry,"ts":time.time()})
            if gateway == self.active_gateway:
                nxt = self._choose_gateway(exclude=gateway)
                if nxt and nxt != gateway: self.active_gateway = nxt; self.failover_switches += 1; self.last_failover_reason = reason
            self._persist()
    def _mark_good(self, gateway):
        with self._lock:
            self._score[gateway] = min(100.0, self._score[gateway] + 2.0)
            if self._cooldown[gateway] <= time.time(): self._cooldown[gateway] = 0.0
            self._persist()
    @staticmethod
    def _invoke(fn, method, path, body, gateway):
        try: return fn(method, path, body, gateway)
        except TypeError as exc:
            try: return fn(method, path, body)
            except TypeError: raise exc
    def request(self, method, path, body, send, confirm=None):
        method_u = str(method).upper(); payload = dict(body or {})
        if self.read_only: raise CircuitOpen("router is read-only after an uncertain side effect")
        if method_u != "GET":
            gateway = self.active_gateway
            try:
                result = self._invoke(send, method_u, path, payload, gateway); self._mark_good(gateway); return result
            except Exception as exc:
                self._mark_bad(gateway, exc); confirmed = None
                if confirm is not None:
                    try: confirmed = confirm(path, payload, self.active_gateway)
                    except TypeError: confirmed = confirm(path, payload)
                if confirmed is not None: self._mark_good(self.active_gateway); return confirmed
                self.read_only = True; self.last_failover_reason = "POST_UNCERTAIN:" + type(exc).__name__; self._persist()
                raise UnknownSideEffect("POST side effect uncertain; reconcile before retry") from exc
        last = None; attempted = set()
        for _ in range(max(1, int(self.max_get_attempts))):
            gateway = self._choose_gateway()
            if gateway is None or gateway in attempted: break
            attempted.add(gateway)
            try:
                result = self._invoke(send, method_u, path, payload, gateway); self._mark_good(gateway); return result
            except Exception as exc:
                last = exc; self._mark_bad(gateway, exc); code = _error_code(exc)
                if code not in TRANSIENT_CODES and not isinstance(exc, (TimeoutError, OSError)): break
                delay = _retry_after(exc) or min(1.0, 0.1 * (2 ** max(0, len(attempted)-1)))
                if delay: self.sleep(delay)
        self.read_only = True; self._persist(); raise CircuitOpen("all OKX gateways unavailable: %s" % last) from last

    route = request

    def get(self, path, send, *, confirm=None):
        return self.request("GET", path, {}, send, confirm)

    def post(self, path, body, send, confirm=None):
        return self.request("POST", path, body, send, confirm)

    def health_snapshot(self):
        return {"active_gateway": self.active_gateway, "failover_switches": self.failover_switches, "last_failover_reason": self.last_failover_reason, "gateway_health": self.health, "read_only": self.read_only}

class ProxyFailover:
    """Probe env proxy, 7897, 7890, then direct."""
    def __init__(self, *, host="127.0.0.1", ports=(7897, 7890), timeout=0.25): self.host=host; self.ports=tuple(ports); self.timeout=float(timeout); self.active_proxy=None; self.switches=0
    @staticmethod
    def _env_proxy():
        for key in ("HTTPS_PROXY","https_proxy","HTTP_PROXY","http_proxy"):
            value=(os.environ.get(key) or "").strip()
            if value and value.lower() not in {"direct","none","off"}: return value
        return ""
    def _reachable(self, value):
        try:
            parsed=urllib.parse.urlparse(value if "://" in value else "http://"+value)
            with socket.create_connection((parsed.hostname or self.host, parsed.port or 80), timeout=self.timeout): return True
        except Exception: return False
    def select(self):
        candidates=[]; env=self._env_proxy()
        if env: candidates.append(env)
        candidates.extend("http://%s:%d"%(self.host,p) for p in self.ports)
        for candidate in candidates:
            if self._reachable(candidate):
                if self.active_proxy != candidate: self.switches += 1
                self.active_proxy=candidate; return candidate
        if self.active_proxy is not None: self.switches += 1
        self.active_proxy=None; return None

def detect_proxy(*, host="127.0.0.1", ports=(7897,7890), timeout=0.25): return ProxyFailover(host=host, ports=ports, timeout=timeout).select()
ProxyFailoverRouter=AutoFailoverRouter
FailoverRouter=AutoFailoverRouter
GatewayPool=AutoFailoverRouter




class FileMutex:
    """跨进程互斥锁；禁止同一线程重入。"""
    _held = threading.local()
    def __init__(self, path: os.PathLike[str] | str, timeout: float = 10.0) -> None:
        self.path = Path(path); self.timeout = max(0.001, float(timeout)); self._fh = None; self._key = str(self.path.resolve())
    @classmethod
    def _held_paths(cls):
        paths = getattr(cls._held, "paths", None)
        if paths is None: paths = set(); cls._held.paths = paths
        return paths
    def __enter__(self):
        held = self._held_paths()
        if self._key in held: raise RuntimeError("same-process file lock re-entry forbidden")
        self.path.parent.mkdir(parents=True, exist_ok=True); self._fh = self.path.open("a+b")
        if self._fh.tell() == 0: self._fh.write(b"0"); self._fh.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self._fh.seek(0)
                if os.name == "nt":
                    import msvcrt; msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl; fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.add(self._key); return self
            except OSError:
                if time.monotonic() >= deadline:
                    self._fh.close(); self._fh = None; raise TimeoutError("file lock timeout")
                time.sleep(0.005)
    def __exit__(self, *_exc):
        if self._fh is None: return
        try:
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt; msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl; fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._held_paths().discard(self._key); self._fh.close(); self._fh = None


class CashflowLedger:
    """按 billId 和 transfer_id 双键幂等记账。"""
    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = Path(path); state = recover_json(self.path, {})
        self.seen_transfer_ids = {str(x) for x in state.get("seen_transfer_ids", [])}
        self.seen_bill_ids = {str(x) for x in state.get("seen_bill_ids", [])}
        self.confirmed_rmb = float(state.get("confirmed_rmb", 0.0) or 0.0)
        self.high_watermark_rmb = float(state.get("high_watermark_rmb", self.confirmed_rmb) or 0.0); self._lock = threading.RLock()
    def _persist(self, source="asset/bills"):
        atomic_write_json(self.path, {"seen_transfer_ids": sorted(self.seen_transfer_ids), "seen_bill_ids": sorted(self.seen_bill_ids), "confirmed_rmb": round(self.confirmed_rmb, 2), "high_watermark_rmb": round(self.high_watermark_rmb, 2), "source": source})
    def record(self, transfer_id, amount_rmb, *, confirmed, pending_withdrawal=False, source="asset/bills", bill_id=None):
        tid, bid = str(transfer_id or ""), str(bill_id or "")
        with self._lock:
            if not confirmed or pending_withdrawal or (tid and tid in self.seen_transfer_ids) or (bid and bid in self.seen_bill_ids): return False
            if tid: self.seen_transfer_ids.add(tid)
            if bid: self.seen_bill_ids.add(bid)
            self.confirmed_rmb = round(self.confirmed_rmb + float(amount_rmb), 2); self.high_watermark_rmb = max(self.high_watermark_rmb, self.confirmed_rmb); self._persist(source); return True
    def record_bill(self, bill, *, amount_rmb=None, confirmed=True):
        bill_id = str(bill.get("billId") or bill.get("bill_id") or ""); tid = str(bill.get("transferId") or bill.get("transfer_id") or bill_id)
        amount = float(amount_rmb if amount_rmb is not None else bill.get("amt", 0.0) or 0.0)
        if str(bill.get("type", "1")) in {"2", "130", "withdrawal"}: amount = -abs(amount)
        return self.record(tid, amount, confirmed=confirmed, pending_withdrawal=not confirmed, bill_id=bill_id)
    def delta_for_pnl(self, transfer_id, amount_rmb, *, confirmed):
        return float(amount_rmb) if self.record(transfer_id, amount_rmb, confirmed=confirmed) else 0.0


class RiskGate:
    """USDC、点差深度和负资金费率均采用 fail-closed。"""
    def __init__(self, state_path: os.PathLike[str] | str, *, funding_ttl_seconds=1800.0, cooldown_seconds=300.0) -> None:
        self.state_path = Path(state_path); self.funding_ttl_seconds = max(1.0, float(funding_ttl_seconds)); self.cooldown_seconds = max(1.0, float(cooldown_seconds)); state = recover_json(self.state_path, {})
        self.funding_sticky = bool(state.get("funding_sticky", False)); self.triggered_at = float(state.get("triggered_at", 0.0) or 0.0); self.source = str(state.get("source", "")); self.confirm_count = int(state.get("confirm_count", 0) or 0); self._fresh_sources = set()
    def _persist(self):
        atomic_write_json(self.state_path, {"funding_sticky": self.funding_sticky, "triggered_at": self.triggered_at, "source": self.source, "confirm_count": self.confirm_count, "cooldown_until": self.triggered_at + self.cooldown_seconds})
    def assess_usdc(self, ticker, *, secondary=None):
        if not ticker or ticker.get("last") in (None, ""): return {"allow_entry": False, "depeg_emergency": True, "reason": "missing_ticker", "usdc_px": None}
        try:
            px = float(ticker["last"]); px = min(px, float(secondary)) if secondary is not None else px
            if px <= 0: raise ValueError
        except (KeyError, TypeError, ValueError): return {"allow_entry": False, "depeg_emergency": True, "reason": "invalid_ticker", "usdc_px": None}
        emergency = abs(px - 1.0) >= 0.0065; return {"allow_entry": not emergency, "depeg_emergency": emergency, "usdc_px": px, "depeg_bps": abs(px - 1.0) * 10000.0}
    def assess_book(self, bid, ask, *, depth_usd=0.0):
        try: b, a, d = float(bid), float(ask), float(depth_usd)
        except (TypeError, ValueError): return {"allow_entry": False, "reason": "empty_book"}
        if b <= 0 or a <= 0 or a < b: return {"allow_entry": False, "reason": "empty_book"}
        spread = (a / b - 1.0) * 10000.0; return {"allow_entry": spread <= 26.0 and d > 0.0, "spread_bps": round(spread, 3), "depth_usd": d}
    def observe_funding(self, annual_pct, *, source="primary", observed_at=None):
        now = float(observed_at if observed_at is not None else time.time())
        if float(annual_pct) <= -45.0:
            if not self.funding_sticky: self.triggered_at = now
            self.funding_sticky = True; self.source = str(source); self.confirm_count = max(1, self.confirm_count); self._persist()
        elif self.funding_sticky: self._persist()
        return {"allow_entry": not self.funding_sticky, "funding_sticky": self.funding_sticky, "triggered_at": self.triggered_at, "source": self.source, "confirm_count": self.confirm_count}
    def confirm_recovery(self, source, *, observed_at=None):
        now = float(observed_at if observed_at is not None else time.time())
        if not self.funding_sticky or now - self.triggered_at < self.cooldown_seconds: return False
        self._fresh_sources.add(str(source)); self.confirm_count = len(self._fresh_sources); self._persist(); return self.confirm_count >= 2
    def reset(self, *, sources=None, explicit=False, observed_at=None):
        if not explicit or len({str(x) for x in (sources or ())}) < 2 or self.confirm_count < 2: return False
        self.funding_sticky = False; self.source = ",".join(sorted({str(x) for x in sources or ()})); self._fresh_sources.clear(); self._persist(); return True


class LeaseUnavailable(FailoverError):
    pass


class LeaseLock:
    """主节点租约与单调 fencing token。"""
    def __init__(self, path: os.PathLike[str] | str, *, ttl_seconds=30.0, holder=None):
        self.path = Path(path); self.ttl_seconds = max(1.0, float(ttl_seconds)); self.holder = holder or (socket.gethostname() + ":" + str(os.getpid()) + ":" + secrets.token_hex(4)); self.fencing_token = 0
    def acquire(self, *, now=None):
        current = float(now if now is not None else time.time()); self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileMutex(self.path.with_name(self.path.name + ".acquire.lock")):
            state = recover_json(self.path, {}); expires = float(state.get("expires_at", 0.0) or 0.0)
            if expires > current and str(state.get("holder", "")) not in {"", self.holder}: raise LeaseUnavailable("trading lease held")
            token = int(state.get("fencing_token", 0) or 0) + 1; atomic_write_json(self.path, {"holder": self.holder, "fencing_token": token, "acquired_at": current, "expires_at": current + self.ttl_seconds}); self.fencing_token = token; return token
    def valid(self, *, now=None):
        current = float(now if now is not None else time.time()); state = recover_json(self.path, {}); return bool(self.fencing_token and state.get("holder") == self.holder and int(state.get("fencing_token", 0) or 0) == self.fencing_token and float(state.get("expires_at", 0.0) or 0.0) > current)
    def renew(self, *, now=None):
        if not self.valid(now=now): return False
        state = recover_json(self.path, {}); current = float(now if now is not None else time.time()); atomic_write_json(self.path, {**state, "expires_at": current + self.ttl_seconds}); return True
    def release(self):
        if not self.valid(): return False
        state = recover_json(self.path, {}); state["expires_at"] = 0.0; atomic_write_json(self.path, state); return True



ProxyFailoverRouter=AutoFailoverRouter
FailoverRouter=AutoFailoverRouter
GatewayPool=AutoFailoverRouter
RequestGuard=AutoFailoverRouter
MarketRiskGuard=RiskGate
__all__=["atomic_write_json","recover_json","AutoFailoverRouter","CircuitOpen","DEFAULT_GATEWAYS","FailoverError","FailoverRouter","GatewayPool","ProxyFailover","ProxyFailoverRouter","TRANSIENT_CODES","UnknownSideEffect","detect_proxy","parse_retry_after","FileMutex","CashflowLedger","RiskGate","MarketRiskGuard","RequestGuard","LeaseLock","LeaseUnavailable"]
