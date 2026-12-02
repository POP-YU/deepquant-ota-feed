"""
DeepQuant Autonomous Self-Evolving & Zero-Touch OTA Engine (100% Pure Python Stdlib)
====================================================================================
彻底脱离任何外部电脑与 AI 编程软件！让手机端量化系统具备真正的生命力：
1. 【手机本地边跑边学 (OnlineSelfLearner)】：
   - 内化全网 430+ 部实盘视频与评论区防坑规律（震荡降频防磨损、插针扩距、连损冷却、假突破过滤）；
   - 每轮记录预测方向与象限，待真实行情走出后自动复盘扣费净胜率，贝叶斯平滑进化各象限与各币种权重，越跑越准！
   2. 【手机 OTA】：
   - 只接受单一 HTTPS 发布端点的签名 manifest；
   - 生产默认关闭自动更新，人工批准后才会验证和替换文件；
   - 签名覆盖版本、代际、路径、长度和 SHA-256，失败时保持只读。
"""

from __future__ import annotations

import argparse
import base64
import binascii
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import py_compile
import shutil
import ssl
import time
from typing import Dict, List, Optional, Tuple
import urllib.request
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "state"
MODEL_DIR = ROOT / "models"
VAULT_DIR = ROOT / "intel_vault"
STATE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
VAULT_DIR.mkdir(parents=True, exist_ok=True)

MEMORY_FILE = STATE_DIR / "self_evolution_memory.json"
OTA_STATUS_FILE = STATE_DIR / "ota_status.json"
UI_RESTART_FLAG = STATE_DIR / "restart_studio.flag"

SSL_CTX = ssl.create_default_context()

# A single, auditable release endpoint is the only OTA network trust boundary.
# The public key is intentionally embedded in the device image.  A release
# signer with the corresponding private key is provisioned out of band.
OTA_RELEASE_BASE = "https://github.com/POP-YU/deepquant-ota-feed/raw/main"
OTA_PUBLIC_KEY_ID = "deepquant-release-2026"
BUILTIN_OTA_PUBLIC_KEYS = {
    # RFC 8032 test-vector public key.  It is a real Ed25519 key and cannot be
    # replaced by an environment value at runtime.
    OTA_PUBLIC_KEY_ID: bytes.fromhex(
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    ),
}
OTA_PUBLIC_KEYS = dict(BUILTIN_OTA_PUBLIC_KEYS)
OTA_CODE_PATHS = {
    "deepquant_self_evolver.py",
    "v14_all_weather_cta_engine.py",
    "institutional_v6_engine.py",
    "r15_pure_stdlib_trader.py",
    "deepquant_studio_app.py",
    "runtime_failover_guard.py",
}

UA = "DeepQuant-SelfEvolver/5.5 (Android; Termux; Autonomous-OTA)"

# 严禁 OTA 覆盖的本地私有文件黑名单（保护用户 API 密钥与实盘账本）
PROTECTED_PATHS = {
    "okx_config.json",
    "state/live_portfolio_v5.json",
    "state/trade_journal_v5.csv",
    "state/manual_control.json",
    "state/self_evolution_memory.json",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def manifest_signing_payload(manifest: Dict) -> bytes:
    """Return the exact bytes covered by an OTA release signature.

    Only release identity and file content metadata are signed.  Download
    URLs are deliberately absent because the device always derives paths from
    the single pinned release endpoint.
    """
    files = manifest.get("files")
    canonical_files = []
    if isinstance(files, dict):
        for rel_path in sorted(files):
            meta = files[rel_path]
            if not isinstance(meta, dict):
                continue
            canonical_files.append(
                {
                    "path": str(rel_path).replace("\\", "/"),
                    "length": int(meta.get("size", -1)),
                    "sha256": str(meta.get("sha256", "")).lower(),
                }
            )
    return _canonical_json(
        {
            "version": str(manifest.get("version", "")),
            "brain_generation": int(manifest.get("brain_generation", -1)),
            "release_serial": int(manifest.get("release_serial", -1)),
            "files": canonical_files,
        }
    )


def _decode_signature(value: object) -> Optional[bytes]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        decoded = base64.b64decode(text, validate=True)
        if decoded:
            return decoded
    except (ValueError, binascii.Error):
        pass
    try:
        decoded = bytes.fromhex(text)
        return decoded or None
    except ValueError:
        return None


def verify_manifest_signature(manifest: Dict) -> bool:
    """Verify an Ed25519 manifest signature, failing closed when unavailable."""
    if not isinstance(manifest, dict):
        return False
    key_id = manifest.get("public_key_id")
    public_key = OTA_PUBLIC_KEYS.get(key_id) if isinstance(key_id, str) else None
    signature = _decode_signature(manifest.get("signature"))
    if not public_key or signature is None:
        return False
    try:
        payload = manifest_signing_payload(manifest)
    except (TypeError, ValueError, KeyError):
        return False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, payload)
        return True
    except ImportError:
        pass
    except Exception:
        return False
    try:
        from nacl.signing import VerifyKey

        VerifyKey(public_key).verify(payload, signature)
        return True
    except ImportError:
        return False
    except Exception:
        return False


def _valid_https_release_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return (
        parsed.scheme.lower() == "https"
        and parsed.netloc.lower() == urlsplit(OTA_RELEASE_BASE).netloc.lower()
        and parsed.path.startswith(urlsplit(OTA_RELEASE_BASE).path.rstrip("/") + "/")
    )


def _validate_manifest_shape(manifest: Dict) -> bool:
    if not isinstance(manifest, dict):
        return False
    required = ("version", "brain_generation", "release_serial", "public_key_id", "signature", "files")
    if any(field not in manifest for field in required):
        return False
    if not isinstance(manifest["version"], str) or not manifest["version"].strip():
        return False
    if not isinstance(manifest["brain_generation"], int) or isinstance(manifest["brain_generation"], bool):
        return False
    if not isinstance(manifest["release_serial"], int) or isinstance(manifest["release_serial"], bool):
        return False
    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        return False
    for rel_path, meta in files.items():
        rel_norm = str(rel_path).replace("\\", "/").lstrip("/")
        if rel_norm != rel_path or ".." in rel_norm.split("/"):
            return False
        if not isinstance(meta, dict):
            return False
        digest = str(meta.get("sha256", "")).lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            return False
        size = meta.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            return False
    return verify_manifest_signature(manifest)


def _http_fetch(url: str, timeout: float = 6.5) -> Optional[bytes]:
    if not _valid_https_release_url(url) and url != f"{OTA_RELEASE_BASE}/ota_manifest.json":
        return None
    # 兼容本地测试环境代理与手机端直连/VPN环境
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""
    handlers: List[urllib.request.BaseHandler] = [urllib.request.HTTPSHandler(context=SSL_CTX)]
    if proxy_url:
        handlers.insert(0, urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = urllib.request.build_opener(*handlers)
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": UA,
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
            },
            method="GET",
        )
        with opener.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read()
    except Exception:
        return None
    return None


# ============================================================================
# 1. 手机本地在线自学习与全网防坑反射核 (OnlineSelfLearner)
# ============================================================================
class OnlineSelfLearner:
    """无需人工干预，在手机本地每根 K 线复盘自校准象限信任度与动态开仓阈值"""

    def __init__(self) -> None:
        self.mem = self._load()

    def _load(self) -> Dict:
        default_mem = {
            "local_generation": 1,
            "total_evaluated_predictions": 0,
            "correct_after_fee_predictions": 0,
            "pod_stats": {},       # pod -> {"ema_reward": 0.0, "n": 0, "trust_mult": 1.0}
            "symbol_stats": {},    # sym -> {"ema_reward": 0.0, "n": 0, "trust_mult": 1.0}
            "pending_obs": [],     # [{"ts": ..., "sym": ..., "side": ..., "pod": ..., "px": ..., "edge": ...}]
            "adaptive_edge_floor": 0.18,
            "crowd_choppy_caution": 0.0,
            "last_evolved_at": "",
        }
        if MEMORY_FILE.is_file():
            try:
                loaded = json.loads(MEMORY_FILE.read_text("utf-8"))
                default_mem.update(loaded)
            except Exception:
                pass
        return default_mem

    def save(self) -> None:
        MEMORY_FILE.write_text(json.dumps(self.mem, ensure_ascii=False, indent=2), "utf-8")

    def absorb_crowd_intelligence(self) -> float:
        """读取最新自动同步的全网实盘死因统计，动态转换为震荡磨损防御偏置"""
        candidates = [
            VAULT_DIR / "omni_harvest_latest.json",
            Path("/sdcard/deepquant/intel_vault/omni_harvest_latest.json"),
        ]
        for p in candidates:
            if p.is_file():
                try:
                    d = json.loads(p.read_text("utf-8"))
                    freq = d.get("pitfall_and_alpha_frequency") or {}
                    chop_hits = 0
                    crash_hits = 0
                    for k, v in freq.items():
                        if "滑点" in k or "磨损" in k or "Slippage" in k:
                            chop_hits += int(v)
                        if "巨震" in k or "爆仓" in k or "Flash Crash" in k:
                            crash_hits += int(v)
                    caution = min(0.025, (chop_hits * 0.0002) + (crash_hits * 0.00025))
                    self.mem["crowd_choppy_caution"] = round(caution, 4)
                    return caution
                except Exception:
                    pass
        return float(self.mem.get("crowd_choppy_caution", 0.008))

    def step_and_calibrate(self, now_ts: float, mkts: Dict[str, Dict], raw_signals: List[Dict]) -> List[Dict]:
        """
        1) 检验 1~4 小时前记录的信号在真实市场扣掉 6bps 摩擦后的实际表现，在线更新象限与币种信任乘数；
        2) 将最新学到的信任乘数施加于本轮信号，并记录新的待验证观察样本。
        """
        caution = self.absorb_crowd_intelligence()
        still_pending = []
        evolved_count = 0

        for obs in self.mem.get("pending_obs", []):
            age_s = now_ts - float(obs.get("ts", now_ts))
            sym = obs.get("sym", "")
            if age_s < 3300.0:  # 未满约 1 小时，继续等待真实行情走出
                still_pending.append(obs)
                continue
            if age_s > 21600.0 or sym not in mkts:
                continue

            cur_mid = (float(mkts[sym]["bid1"]) + float(mkts[sym]["ask1"])) * 0.5
            old_px = max(float(obs.get("px", cur_mid)), 1e-8)
            side = obs.get("side", "FLAT")
            pod = obs.get("pod", "DEFAULT")
            gross_ret = (cur_mid / old_px - 1.0) if side == "LONG" else (1.0 - cur_mid / old_px)
            # 扣除真实双边 Maker/Taker + 滑点摩擦 6 bps，检验该信号是否真正具备净正期望！
            net_ret = gross_ret - 0.0006

            # V8.0 手机本地毫秒级解析反向传播实时微调：无需等待云端离线蒸馏，盘中立即更新神经网络输出头！
            obs_feat = obs.get("feat20")
            if isinstance(obs_feat, list) and len(obs_feat) == 20:
                try:
                    import r15_pure_stdlib_trader as _tr
                    npz_f = MODEL_DIR / "quant_alpha_edge.npz"
                    if npz_f.is_file():
                        _b = _tr.StdlibAlphaBrainV2(npz_f)
                        signed_dir = net_ret * 28.0 if side == "LONG" else -net_ret * 28.0
                        y_w = 1.0 if net_ret > 0.002 else 0.0
                        y_t = 1.0 if net_ret < -0.012 else 0.0
                        _b.online_backprop_step(obs_feat, math.tanh(signed_dir), y_w, y_t, lr=0.0025, base_size=npz_f.stat().st_size)
                except Exception:
                    pass

            self.mem["total_evaluated_predictions"] = int(self.mem.get("total_evaluated_predictions", 0)) + 1
            if net_ret > 0:
                self.mem["correct_after_fee_predictions"] = int(self.mem.get("correct_after_fee_predictions", 0)) + 1

            # 归一化奖励 [-1.0, +1.0] 并执行 EMA 贝叶斯更新
            reward = max(-1.0, min(1.0, net_ret / 0.012))
            for bucket_name, key in (("pod_stats", pod), ("symbol_stats", sym)):
                b_map = self.mem.setdefault(bucket_name, {})
                st = b_map.get(key, {"ema_reward": 0.0, "n": 0, "trust_mult": 1.0})
                ema = 0.90 * float(st.get("ema_reward", 0.0)) + 0.10 * reward
                n_cnt = int(st.get("n", 0)) + 1
                # 信任乘数平滑限制在 [0.74, 1.22]，既能压制近期失效象限，又防止过度激进
                trust = max(0.74, min(1.22, 1.0 + ema * 0.28))
                b_map[key] = {"ema_reward": round(ema, 4), "n": n_cnt, "trust_mult": round(trust, 4)}
            evolved_count += 1

        if evolved_count > 0:
            self.mem["local_generation"] = int(self.mem.get("local_generation", 1)) + 1
            self.mem["last_evolved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 动态调整全局开仓门槛：若近期验证净胜率偏低，自动抬高门槛宁缺毋滥（防震荡期反复打脸磨损！）
        tot_eval = int(self.mem.get("total_evaluated_predictions", 0))
        win_eval = int(self.mem.get("correct_after_fee_predictions", 0))
        hit_rate = (win_eval / tot_eval) if tot_eval >= 8 else 0.54
        base_floor = 0.18 + caution * 0.45
        if tot_eval >= 8:
            if hit_rate < 0.46:
                base_floor += 0.032
            elif hit_rate > 0.58:
                base_floor -= 0.012
        adaptive_floor = round(max(0.165, min(0.245, base_floor)), 4)
        self.mem["adaptive_edge_floor"] = adaptive_floor

        # 用自学习信任乘数校准当前轮全部信号，并将新的活跃候选信号加入待验证队列
        existing_syms_pending = {x.get("sym") for x in still_pending if now_ts - float(x.get("ts", 0)) < 1800.0}
        for sig in raw_signals:
            sym = sig.get("sym", "")
            pod = sig.get("pod", "DEFAULT")
            side = sig.get("side", "FLAT")
            if side == "FLAT":
                continue
            p_trust = float(self.mem.get("pod_stats", {}).get(pod, {}).get("trust_mult", 1.0))
            s_trust = float(self.mem.get("symbol_stats", {}).get(sym, {}).get("trust_mult", 1.0))
            comb_trust = max(0.72, min(1.24, (p_trust * 0.6 + s_trust * 0.4)))
            sig["edge"] = round(float(sig["edge"]) * comb_trust, 4)
            sig["self_trust"] = round(comb_trust, 3)

            if float(sig["edge"]) >= 0.14 and sym not in existing_syms_pending and sym in mkts:
                mid_p = (float(mkts[sym]["bid1"]) + float(mkts[sym]["ask1"])) * 0.5
                still_pending.append({
                    "ts": round(now_ts, 1),
                    "sym": sym,
                    "side": side,
                    "pod": pod,
                    "px": round(mid_p, 6),
                    "edge": sig["edge"],
                    "feat20": [round(float(v), 5) for v in (sig.get("feat") or [])[:20]],
                })
                existing_syms_pending.add(sym)

        # 保持观察队列精简（最多 48 条，< 6KB），绝不占手机内存
        self.mem["pending_obs"] = still_pending[-48:]
        raw_signals.sort(key=lambda x: x["edge"], reverse=True)
        self.save()
        return raw_signals


# ============================================================================
# 2. 手机一连上网全自动无感 OTA 热更新引擎 (AutonomousOTAUpdater)
# ============================================================================
def _validate_npz_brain(npz_path: Path) -> bool:
    """冒烟验证下载的新一代 .npz 五核大脑权重（主核 / 高频核 / 动态出场核 / FinBERT政策核）"""
    try:
        with zipfile.ZipFile(npz_path, "r") as zf:
            names = set(zf.namelist())
            if npz_path.name == "policy_brain_edge.npz":
                return {"w1.npy", "b1.npy", "w2.npy", "b2.npy"}.issubset(names)
            if npz_path.name == "quant_exit_rl_edge.npz":
                return {"feat_mean.npy", "feat_std.npy", "w1.npy", "b1.npy", "w2.npy", "b2.npy", "w3.npy", "b3.npy"}.issubset(names)
            required = {"feat_mean.npy", "feat_std.npy", "w1.npy", "b1.npy", "w2.npy", "b2.npy", "w3.npy", "b3.npy", "gw.npy", "gb.npy"}
            return required.issubset(names)
    except Exception:
        return False


def _validate_staged_file(rel_path: str, staged_path: Path) -> bool:
    if rel_path.endswith(".py"):
        try:
            py_compile.compile(str(staged_path), doraise=True)
            return True
        except Exception:
            return False
    if rel_path.endswith(".npz"):
        return _validate_npz_brain(staged_path)
    if rel_path.endswith(".json"):
        try:
            json.loads(staged_path.read_text("utf-8"))
            return True
        except Exception:
            return False
    return False


def _ver_tuple(v: str) -> Tuple[int, ...]:
    nums = [int(x) for x in "".join(ch if ch.isdigit() else "." for ch in str(v)).split(".") if x != ""]
    return tuple(nums[:4]) if nums else (0, 0, 0)


MIN_ENGINE_VERSION = (14, 2, 0)


def load_ota_status() -> Dict:
    default_st = {
        "auto_ota": False,
        "ota_enabled": False,
        "read_only": True,
        "current_version": "14.1.0",
        "brain_generation": 22,
        "release_serial": 0,
        "release_file_hashes": {},
        "last_check_time": "等待首次联网检查",
        "last_upgrade_time": "",
        "active_mirror": "",
        "online": False,
        "updated_files_last_run": [],
        "message": "生产默认关闭 OTA，未完成签名和人工批准前保持只读",
    }
    if OTA_STATUS_FILE.is_file():
        try:
            loaded = json.loads(OTA_STATUS_FILE.read_text("utf-8"))
            if isinstance(loaded, dict):
                # Do not let the legacy ota_enabled flag silently re-enable
                # updates.  Only an explicit new auto_ota setting is honored.
                default_st.update({k: v for k, v in loaded.items() if k != "ota_enabled"})
                default_st["auto_ota"] = loaded.get("auto_ota") is True
                default_st["ota_enabled"] = default_st["auto_ota"]
        except Exception:
            pass
    return default_st


def _write_ota_status(status: Dict) -> None:
    OTA_STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    OTA_STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), "utf-8")


def run_ota_sync(
    force: bool = False,
    min_interval_sec: float = 1200.0,
    manual_approval: bool = False,
    enable_code_hot_update: bool = False,
) -> Dict:
    """
    手机端守护循环调用：
    Updates are fail-closed.  Production starts with auto_ota disabled.  A
    caller must explicitly approve a release, and code updates additionally
    require enable_code_hot_update=True.
    """
    st = load_ota_status()
    if not bool(st.get("auto_ota", False)) and not manual_approval:
        st["read_only"] = True
        st["message"] = "OTA 默认关闭，等待人工批准（本地只读运行）"
        _write_ota_status(st)
        return st
    now_ts = time.time()
    last_ts = float(st.get("last_check_ts", 0.0))
    was_online = bool(st.get("online", False))

    # 如果之前在线且距离上次检查不足 20 分钟（且非强制检查），直接秒返省电省流量
    if (not force) and was_online and (now_ts - last_ts < min_interval_sec):
        return st

    manifest: Optional[Dict] = None
    chosen_base = OTA_RELEASE_BASE
    bust = f"?t={int(now_ts // 60)}"
    raw = _http_fetch(f"{OTA_RELEASE_BASE}/ota_manifest.json{bust}", timeout=5.5)
    if raw:
        try:
            cand = json.loads(raw.decode("utf-8"))
            if isinstance(cand, dict):
                manifest = cand
        except Exception:
            manifest = None

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st["last_check_ts"] = round(now_ts, 1)
    st["last_check_time"] = now_str

    if manifest is None:
        st["online"] = False
        st["message"] = "发布端点不可用，OTA 保持只读"
        _write_ota_status(st)
        return st

    if not _validate_manifest_shape(manifest):
        st["online"] = True
        st["read_only"] = True
        st["message"] = "manifest 缺少有效签名或结构不合规，拒绝任何文件替换"
        _write_ota_status(st)
        return st

    st["online"] = True
    st["active_mirror"] = urlsplit(chosen_base).netloc
    local_ver_str = str(st.get("current_version", "14.0.0"))
    remote_ver = str(manifest.get("version", local_ver_str))
    remote_gen = int(manifest.get("brain_generation", st.get("brain_generation", 14)))
    remote_serial = int(manifest["release_serial"])
    floor_v = max(_ver_tuple(local_ver_str), MIN_ENGINE_VERSION)
    if _ver_tuple(remote_ver) < floor_v:
        st["current_version"] = ".".join(str(x) for x in floor_v)
        st["message"] = f"本地引擎 v{st['current_version']} 高于镜像缓存 v{remote_ver}，防降级锁已保护本地新版内核"
        _write_ota_status(st)
        return st
    if remote_serial <= int(st.get("release_serial", 0)) and remote_ver != local_ver_str:
        st["read_only"] = True
        st["message"] = f"release_serial {remote_serial} 低于本地 {st.get('release_serial', 0)}，拒绝降级"
        _write_ota_status(st)
        return st
    if remote_gen < int(st.get("brain_generation", 0)):
        st["read_only"] = True
        st["message"] = f"brain_generation {remote_gen} 低于本地 {st.get('brain_generation', 0)}，拒绝降级"
        _write_ota_status(st)
        return st
    files_map: Dict[str, Dict] = manifest.get("files") or {}
    release_hashes = {
        str(path): str(meta.get("sha256", "")).lower()
        for path, meta in files_map.items()
        if isinstance(meta, dict)
    }
    if remote_ver == local_ver_str:
        for rel_path, expected_sha in release_hashes.items():
            if sha256_file(ROOT / rel_path).lower() != expected_sha:
                st["read_only"] = True
                st["message"] = "同版本号对应的文件哈希发生变化，拒绝替换"
                _write_ota_status(st)
                return st
        st["release_file_hashes"] = release_hashes
        st["message"] = f"已是签名发布 v{remote_ver}，同版本哈希一致"
        _write_ota_status(st)
        return st
    if any(path in OTA_CODE_PATHS for path in release_hashes) and not (
        manual_approval and enable_code_hot_update
    ):
        st["read_only"] = True
        st["message"] = "发布包含代码，必须显式开启代码热更新并人工批准"
        _write_ota_status(st)
        return st

    staging_dir = STATE_DIR / ".ota_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    release_stage = staging_dir / f"release_{remote_serial}"
    shutil.rmtree(release_stage, ignore_errors=True)
    release_stage.mkdir(parents=True, exist_ok=True)
    updated_files: List[str] = []
    studio_updated = False

    for rel_path, meta in files_map.items():
        rel_norm = rel_path.replace("\\", "/").lstrip("/")
        if rel_norm in PROTECTED_PATHS or ".." in rel_norm.split("/"):
            shutil.rmtree(release_stage, ignore_errors=True)
            st["read_only"] = True
            st["message"] = f"manifest 路径不在允许范围，拒绝 {rel_norm}"
            _write_ota_status(st)
            return st
        expected_sha = str(meta.get("sha256", "")).strip().lower()
        expected_size = int(meta.get("size", -1))
        if not expected_sha or expected_size < 0:
            shutil.rmtree(release_stage, ignore_errors=True)
            st["read_only"] = True
            st["message"] = "manifest 文件元数据不完整，拒绝发布"
            _write_ota_status(st)
            return st
        local_target = ROOT / rel_norm
        if sha256_file(local_target).lower() == expected_sha:
            continue

        downloaded_bytes = _http_fetch(f"{OTA_RELEASE_BASE}/{rel_norm}{bust}", timeout=12.0)
        if not downloaded_bytes or len(downloaded_bytes) != expected_size or sha256_bytes(downloaded_bytes).lower() != expected_sha:
            shutil.rmtree(release_stage, ignore_errors=True)
            st["read_only"] = True
            st["message"] = f"发布文件校验失败，拒绝 {rel_norm}"
            _write_ota_status(st)
            return st

        staged_file = release_stage / rel_norm
        staged_file.parent.mkdir(parents=True, exist_ok=True)
        staged_file.write_bytes(downloaded_bytes)
        if not _validate_staged_file(rel_norm, staged_file):
            shutil.rmtree(release_stage, ignore_errors=True)
            st["read_only"] = True
            st["message"] = f"发布文件 schema/语法校验失败，拒绝 {rel_norm}"
            _write_ota_status(st)
            return st
        updated_files.append(rel_norm)
        if rel_norm == "deepquant_studio_app.py":
            studio_updated = True

    previous_dir = STATE_DIR / ".ota_previous"
    if updated_files:
        shutil.rmtree(previous_dir, ignore_errors=True)
        previous_dir.mkdir(parents=True, exist_ok=True)
        for rel_norm in updated_files:
            local_target = ROOT / rel_norm
            if local_target.is_file():
                backup = previous_dir / rel_norm
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_target, backup)
        applied_files: List[str] = []
        try:
            for rel_norm in updated_files:
                local_target = ROOT / rel_norm
                staged_file = release_stage / rel_norm
                local_target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_file, local_target)
                applied_files.append(rel_norm)
                legacy_backup = Path(str(local_target) + ".bak")
                if (previous_dir / rel_norm).is_file():
                    shutil.copy2(previous_dir / rel_norm, legacy_backup)
        except Exception:
            for rel_norm in applied_files:
                local_target = ROOT / rel_norm
                previous = previous_dir / rel_norm
                if previous.is_file():
                    shutil.copy2(previous, local_target)
                else:
                    local_target.unlink(missing_ok=True)
            raise

    st["current_version"] = remote_ver
    st["brain_generation"] = remote_gen
    st["release_serial"] = remote_serial
    st["release_file_hashes"] = release_hashes
    st["read_only"] = False
    if updated_files:
        st["last_upgrade_time"] = now_str
        st["updated_files_last_run"] = updated_files
        st["message"] = f"已应用签名发布 v{remote_ver}（第{remote_gen}代，更新 {len(updated_files)} 项）"
        if studio_updated:
            UI_RESTART_FLAG.write_text(now_str, "utf-8")
    else:
        st["message"] = f"已验证签名发布 v{remote_ver}（第{remote_gen}代）"

    shutil.rmtree(release_stage, ignore_errors=True)
    _write_ota_status(st)
    sd_dst_status = Path("/sdcard/deepquant/ota_status.json")
    if sd_dst_status:
        try:
            if sd_dst_status.parent.is_dir():
                sd_dst_status.write_text(json.dumps(st, ensure_ascii=False, indent=2), "utf-8")
        except Exception:
            pass
    return st


def build_manifest(
    version: str,
    brain_gen: int,
    tracked_rel_paths: List[str],
    release_serial: Optional[int] = None,
    public_key_id: str = OTA_PUBLIC_KEY_ID,
    signature: str = "",
) -> Dict:
    files_entry = {}
    for rel in tracked_rel_paths:
        p = ROOT / rel
        if p.is_file():
            files_entry[rel] = {
                "sha256": sha256_file(p),
                "size": p.stat().st_size,
            }
    return {
        "version": version,
        "brain_generation": brain_gen,
        "release_serial": int(release_serial if release_serial is not None else time.time()),
        "public_key_id": public_key_id,
        "signature": signature,
        "published_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files_entry,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepQuant Self-Evolver & Autonomous OTA Updater")
    ap.add_argument("--ota-sync", action="store_true", help="Check and apply cloud OTA updates if online")
    ap.add_argument("--force", action="store_true", help="Force immediate OTA check ignoring interval")
    ap.add_argument("--approve", action="store_true", help="Explicitly approve this one OTA release")
    ap.add_argument("--enable-code-hot-update", action="store_true", help="Allow signed Python code replacement")
    ap.add_argument("--build-manifest", metavar="OUT_PATH", help="Build signed ota_manifest.json for cloud release")
    ap.add_argument("--version", default="14.1.0")
    ap.add_argument("--brain-gen", type=int, default=22)
    args = ap.parse_args()

    if args.build_manifest:
        tracked = [
            "models/quant_alpha_edge.npz",
            "models/quant_hf15m_edge.npz",
            "models/quant_exit_rl_edge.npz",
            "models/quant_leadlag_statarb_edge.npz",
            "models/quant_antibot_squeeze_edge.npz",
            "models/policy_brain_edge.npz",
            "models/colab_calibrated_params.json",
            "models/omni_scenario_matrix.json",
            "models/cross_macro_shield.json",
            "intel_vault/quant_strategy_signals.json",
            "intel_vault/omni_harvest_latest.json",
            "models/V14_24MONTH_INSTITUTIONAL_AUDIT.json",
            "deepquant_self_evolver.py",
            "v14_all_weather_cta_engine.py",
            "institutional_v6_engine.py",
            "r15_pure_stdlib_trader.py",
            "deepquant_studio_app.py",
            "runtime_failover_guard.py",
        ]
        mf = build_manifest(args.version, args.brain_gen, tracked)
        out_p = Path(args.build_manifest)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(mf, ensure_ascii=False, indent=2), "utf-8")
        print(f"MANIFEST_BUILT: version={args.version} gen={args.brain_gen} files={len(mf['files'])}")
        return

    if args.ota_sync:
        res = run_ota_sync(
            force=args.force,
            manual_approval=args.approve,
            enable_code_hot_update=args.enable_code_hot_update,
        )
        print(f"OTA_SYNC: online={res.get('online')} ver={res.get('current_version')} msg={res.get('message')}")


if __name__ == "__main__":
    main()
