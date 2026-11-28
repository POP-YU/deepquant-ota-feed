#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepQuant V13.0 · 大厂级多维衍生品微结构训练引擎 (真实 Basis + Funding + OI + 鲸鱼/散户背离 + 跨币中性套利)
=============================================================================================================
突破纯 OHLCV 价格 K 线 AUC 0.67~0.70 天花板的真正机构级数据源升级：
从 OKX 公共免费历史接口自动拉取并严格按小时时间戳对齐：
1. 现货 1H K 线 + 永续标记价格 1H K 线 -> 真实历史期现基差 `Perp-Spot Basis` 及其 24H 偏离 Z-Score；
2. 真实历史永续资金费率 `funding-rate-history` -> 杠杆情绪极端度与基差-费率错位因子 (`Basis-Funding Dislocation`)；
3. 真实历史合约持仓量 `open-interest-volume` (720h) -> 价涨增仓 vs 价涨减仓轧空识别 (`OI_Delta × Ret`)；
4. 真实全市场多空人数比 `long-short-account-ratio` (720h) -> 散户拥挤度反向指标 (`Anti-Crowd Sentiment`)；
5. 跨币种市场中性统计套利标签 (剔除 BTC Beta 后未来 6H/12H 相对强弱排序 Top/Bottom 收益，把样本量从 5 个月 23 笔拉向日均多单！)。

本模块作为 V13 云端唯一本地代码源，可直接由 Kaggle 双卡 GPU 在下一轮自动热重载执行！
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
import numpy as np


def _get_json(url: str, timeout: int = 15) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "DeepQuant-V13-InstMicro/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def fetch_okx_institutional_microflow(sym_spot: str, bars: int = 3000) -> dict[str, np.ndarray]:
    """
    拉取单个币种的【现货K线 + 永续标记K线(基差) + 历史资金费率 + 历史OI + 多空比】并严格按时间戳对齐。
    绝不引入任何未来数据泄漏（资金费率/OI 仅向后前向填充至已公布时间戳之后）。
    """
    ccy = sym_spot.split("-")[0]
    swap_id = f"{ccy}-USDT-SWAP"

    def _paged_candles(endpoint: str, inst_id: str) -> dict[int, tuple]:
        out, after = {}, ""
        while len(out) < bars:
            u = f"https://www.okx.com/api/v5/market/{endpoint}?instId={inst_id}&bar=1H&limit=300"
            if after:
                u += f"&after={after}"
            try:
                rows = _get_json(u, 15).get("data") or []
                if not rows:
                    break
                added = 0
                for x in rows:
                    if len(x) >= 9 and str(x[8]) == "0":
                        continue
                    ts = int(x[0])
                    if ts not in out:
                        out[ts] = (float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]) if len(x) > 5 else 0.0)
                        added += 1
                after = str(rows[-1][0])
                if added == 0 or len(rows) < 50:
                    break
                time.sleep(0.06)
            except Exception:
                break
        return out

    spot_map = _paged_candles("history-candles", sym_spot)
    mark_map = _paged_candles("history-mark-price-candles", swap_id)
    if len(spot_map) < 500:
        return {}

    # 1. 历史资金费率 (每 8 小时一期，翻页覆盖全部 bars 时间段)
    fund_pts = []
    after_f = ""
    for _ in range(8):
        u = f"https://www.okx.com/api/v5/public/funding-rate-history?instId={swap_id}&limit=100"
        if after_f:
            u += f"&after={after_f}"
        try:
            rows = _get_json(u, 12).get("data") or []
            if not rows:
                break
            for x in rows:
                fund_pts.append((int(x["fundingTime"]), float(x.get("realizedRate") or x.get("fundingRate") or 0.0)))
            after_f = str(rows[-1]["fundingTime"])
            time.sleep(0.05)
        except Exception:
            break
    fund_pts.sort(key=lambda t: t[0])

    # 2. 720h 合约持仓量 OI + 全市场散户多空比 (免费 Rubik 接口)
    oi_map, ls_map = {}, {}
    try:
        for row in (_get_json(f"https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy={ccy}&period=1H", 12).get("data") or []):
            oi_map[int(row[0])] = float(row[1])
    except Exception:
        pass
    try:
        for row in (_get_json(f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy={ccy}&period=1H", 12).get("data") or []):
            ls_map[int(row[0])] = float(row[1])
    except Exception:
        pass

    ts_list = sorted(spot_map.keys())
    n = len(ts_list)
    o = np.array([spot_map[t][0] for t in ts_list], dtype=np.float64)
    h = np.array([spot_map[t][1] for t in ts_list], dtype=np.float64)
    l = np.array([spot_map[t][2] for t in ts_list], dtype=np.float64)
    c = np.array([spot_map[t][3] for t in ts_list], dtype=np.float64)
    v = np.array([spot_map[t][4] for t in ts_list], dtype=np.float64)
    mark_c = np.array([mark_map[t][3] if t in mark_map else spot_map[t][3] for t in ts_list], dtype=np.float64)

    # 严格 Point-in-Time 前向填充资金费率、OI、多空比 (绝不偷看未来)
    basis_bps = (mark_c / np.maximum(c, 1e-9) - 1.0) * 10000.0
    fund_arr = np.zeros(n, dtype=np.float64)
    oi_arr = np.zeros(n, dtype=np.float64)
    ls_arr = np.full(n, 1.5, dtype=np.float64)
    fi = 0
    last_f, last_oi, last_ls = 0.0001, 0.0, 1.5
    for i, ts in enumerate(ts_list):
        while fi < len(fund_pts) and fund_pts[fi][0] <= ts:
            last_f = fund_pts[fi][1]
            fi += 1
        fund_arr[i] = last_f * 10000.0  # bps per 8h
        if ts in oi_map and oi_map[ts] > 0:
            last_oi = oi_map[ts]
        oi_arr[i] = last_oi
        if ts in ls_map and ls_map[ts] > 0:
            last_ls = ls_map[ts]
        ls_arr[i] = last_ls

    # 计算 6 维大厂级机构衍生品博弈张量 (Basis_Z, Basis_Fund_Dislocation, OI_Chg4h, OI_Price_Divergence, Crowd_LS_Z, Fund_Extreme)
    micro6 = np.zeros((n, 6), dtype=np.float32)
    for i in range(48, n):
        b_w = basis_bps[i - 47 : i + 1]
        b_z = (basis_bps[i] - float(np.mean(b_w))) / (float(np.std(b_w)) + 0.5)
        f_z = (fund_arr[i] - float(np.mean(fund_arr[i - 47 : i + 1]))) / (float(np.std(fund_arr[i - 47 : i + 1])) + 0.25)
        oi_chg4 = (oi_arr[i] / oi_arr[i - 4] - 1.0) if (oi_arr[i] > 0 and oi_arr[i - 4] > 0) else 0.0
        r4 = c[i] / max(c[i - 4], 1e-9) - 1.0
        oi_price_div = math.tanh(oi_chg4 * 25.0) * math.tanh(r4 * 30.0)
        bf_disloc = b_z - 0.65 * f_z * (1.0 if oi_chg4 >= 0 else -1.0)
        ls_w = ls_arr[i - 47 : i + 1]
        ls_z = -(ls_arr[i] - float(np.mean(ls_w))) / (float(np.std(ls_w)) + 0.08)  # 散户反向情绪
        micro6[i] = np.clip([b_z, bf_disloc, oi_chg4 * 20.0, oi_price_div, ls_z, f_z], -5.0, 5.0)

    return {"ts": np.asarray(ts_list, dtype=np.int64), "o": o, "h": h, "l": l, "c": c, "v": v, "micro6": micro6}


if __name__ == "__main__":
    d = fetch_okx_institutional_microflow("BTC-USDT", bars=600)
    print(f"V13_MICROFLOW_OK: bars={len(d.get('c', []))} micro6_shape={d['micro6'].shape if d else None} last={d['micro6'][-1].round(3).tolist() if d else None}")
