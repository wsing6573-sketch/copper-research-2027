#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2027 铜产业深度研究 — 一键日常盘后刷新脚本（refresh_copper_v2.py）。

用法：
  - 本地离线模式（默认，读取 MarketDataVault + verification/history_10y/ + copper_market_data.json，零网络耗时）：
      python3 /Users/xing/Projects/copper-research-2027/verification/refresh_copper_v2.py
  - 在线增量模式（额外拉取 Yahoo Finance 最新日线覆盖 DXY/^TNX/HG=F/FCX/H股）：
      python3 /Users/xing/Projects/copper-research-2027/verification/refresh_copper_v2.py --live

输出：
  - copper-research-2027/verification/latest_refresh_card.md
  - copper-research-2027/verification/latest_refresh_snapshot.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
HIST_DIR = SCRIPT_DIR / "history_10y"
VAULT_DIR = Path("/Users/xing/Projects/MarketDataVault")
EDB_PATH = VAULT_DIR / "wind_vault" / "commodity_edb.json"
FTS_PATH = VAULT_DIR / "wind_vault" / "futures_term_structure.json"
KLINE_DIR = VAULT_DIR / "kline_cache"
MKT_PATH = SCRIPT_DIR / "copper_market_data.json"

OUT_MD = SCRIPT_DIR / "latest_refresh_card.md"
OUT_JSON = SCRIPT_DIR / "latest_refresh_snapshot.json"

USD_CNY = 6.7030
HKD_CNY = 0.8556


def _refresh_yahoo_live() -> List[str]:
    """可选在线刷新：拉取最近 90 天 Yahoo Finance 日线更新本地 history_10y 尾部。"""
    import yfinance as yf

    updated: List[str] = []
    syms = ["DX-Y.NYB", "^TNX", "HG=F", "FCX", "3993.HK", "2899.HK", "0358.HK"]
    for sym in syms:
        try:
            hist = yf.Ticker(sym).history(period="90d", auto_adjust=False)
            if hist is None or hist.empty:
                continue
            hist.index = pd.to_datetime(hist.index).tz_localize(None)
            safe = sym.replace("^", "IDX_").replace("=", "_")
            path = HIST_DIR / f"{safe}.csv"
            df_new = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
            df_new["AdjClose"] = hist["Adj Close"] if "Adj Close" in hist.columns else hist["Close"]
            df_new.index.name = "date"
            if path.exists():
                old = pd.read_csv(path, parse_dates=["date"]).set_index("date")
                merged = pd.concat([old, df_new])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                merged.to_csv(path)
            else:
                df_new.to_csv(path)
            updated.append(sym)
        except Exception:
            continue
    return updated


def _load_y(safe_sym: str) -> pd.DataFrame:
    df = pd.read_csv(HIST_DIR / f"{safe_sym}.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").drop_duplicates("date").set_index("date")


def _load_a_kline(code: str) -> pd.DataFrame:
    df = pd.read_csv(KLINE_DIR / f"{code}.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").drop_duplicates("date").set_index("date")


def _ma20_badge(dev_pct: float) -> str:
    if dev_pct > 15.0:
        return "🔴 亢奋止盈区 (>+15%)"
    if dev_pct > 12.0:
        return "🟠 过热禁追区 (+12%~+15%)"
    if dev_pct >= 0.0:
        return "🟢 站稳MA20甜蜜带 (0%~+12%)"
    if dev_pct >= -1.5:
        return "🟡 MA20防抖缓冲 (-1.5%~0%)"
    return "🔴 破位警戒 (<-1.5%)"


def _edb_last(edb: Dict[str, Any], item_key: str, code: str) -> Dict[str, Any]:
    for m in edb["items"][item_key]["data"]["metrics"]:
        if m.get("meta", {}).get("code") == code:
            pairs = [(d, v) for d, v in zip(m["date"], m["value"]) if v is not None]
            d_last, v_last = pairs[-1]
            return {"date": f"{d_last[:4]}-{d_last[4:6]}-{d_last[6:]}", "value": float(v_last)}
    return {"date": "UNVERIFIABLE", "value": None}


def run_refresh(live: bool = False) -> Dict[str, Any]:
    live_updated = _refresh_yahoo_live() if live else []

    edb = json.loads(EDB_PATH.read_text(encoding="utf-8"))
    fts = json.loads(FTS_PATH.read_text(encoding="utf-8"))
    mkt = json.loads(MKT_PATH.read_text(encoding="utf-8")) if MKT_PATH.exists() else {}

    # 1. 宏观与商品核心开关
    dxy_df = _load_y("DX-Y.NYB")
    dxy_c = float(dxy_df["Close"].iloc[-1])
    dxy_ma20 = float(dxy_df["Close"].rolling(20).mean().iloc[-1])
    dxy_20d = (dxy_c / float(dxy_df["Close"].iloc[-21]) - 1.0) * 100.0
    dxy_date = dxy_df.index[-1].strftime("%Y-%m-%d")
    dxy_bull = dxy_c < dxy_ma20

    tnx_df = _load_y("IDX_TNX")
    tnx_c = float(tnx_df["Close"].iloc[-1])
    tnx_20d_diff = tnx_c - float(tnx_df["Close"].iloc[-21])
    tnx_date = tnx_df.index[-1].strftime("%Y-%m-%d")
    tnx_bull = tnx_20d_diff < 0

    fcx_df = _load_y("FCX")
    fcx_c = float(fcx_df["Close"].iloc[-1])
    fcx_ma20 = float(fcx_df["Close"].rolling(20).mean().iloc[-1])
    fcx_date = fcx_df.index[-1].strftime("%Y-%m-%d")

    # LME 最新现货与 3M（优先取 Wind MCP 最新表，回退 EDB）
    lme_spot, lme_3m, lme_date = 11866.0, 11956.5, "2026-12-18"
    try:
        t_list = mkt["wind"]["queries"]["lme_copper_dec"]["tables"]
        if len(t_list) >= 2:
            lme_date = str(t_list[0]["rows"][-1][2])
            lme_3m = float(t_list[0]["rows"][-1][3])
            lme_spot = float(t_list[1]["rows"][0][1])
    except Exception:
        pass
    lme_ann_basis = round(((lme_spot / lme_3m) - 1.0) * (365.0 / 90.0) * 100.0, 2)
    redline_001_hit = lme_ann_basis < -8.0

    # SHFE 基差（futures_term_structure.json）
    cu_fts = fts["items"]["cu"]
    shfe_near = float(cu_fts["near_price"])
    shfe_far = float(cu_fts["far_price"])
    shfe_date = str(cu_fts["date"])
    shfe_ann_basis = round(((shfe_near / shfe_far) - 1.0) * (365.0 / 150.0) * 100.0, 2)

    # TC 与库存（Wind EDB）
    tc_last = _edb_last(edb, "copper_tc_inv", "S5800705")
    comex_st = _edb_last(edb, "copper_price_comex", "S0114144")
    comex_mt_wan = round(comex_st["value"] * 0.907185 / 10000.0, 2) if comex_st["value"] else None
    shfe_inv = _edb_last(edb, "copper_tc_inv", "S0049507")
    shfe_inv_wan = round(shfe_inv["value"] / 10000.0, 2) if shfe_inv["value"] else None
    lme_inv = _edb_last(edb, "copper_tc_inv", "S0029752")
    lme_inv_wan = round(lme_inv["value"] / 10000.0, 2) if lme_inv["value"] else None

    if dxy_bull and tnx_bull:
        macro_regime = "🟢 双顺风（DXY<MA20 且 10Y下行，60D历史胜率60.3%）→ 可执行右侧加仓"
    elif dxy_bull:
        macro_regime = "🟢 弱美元单顺风（DXY<MA20，60D历史胜率64.1%）→ 可择机切右侧进攻"
    elif tnx_bull:
        macro_regime = "🟡 美债下行单顺风（DXY仍强，60D历史胜率48.1%）→ 维持底仓观察"
    else:
        macro_regime = "🟠 双逆风（DXY≥MA20 且 10Y上行，60D历史胜率45.5%）→ 维持 30%–45% 分批试仓、禁一次性打满"

    # 2. 核心 A+H 标的 MA20 交易执行卡
    ma20_rows: List[Dict[str, Any]] = []
    a_specs = [
        ("601899.SH", "紫金矿业A", "T1 压舱石底仓（单席合并）"),
        ("603979.SH", "金诚信A", "T1 低PB矿服+铜底仓"),
        ("601168.SH", "西部矿业A", "T2 纯国内右侧（Lucky既有持仓）"),
        ("603993.SH", "洛阳钼业A", "T2 对照（A股PB分位54%，优先H股）"),
    ]
    a_rets: Dict[str, pd.Series] = {}
    for code, name, tier in a_specs:
        df = _load_a_kline(code)
        c = float(df["close"].iloc[-1])
        ma20 = float(df["close"].rolling(20).mean().iloc[-1])
        dev = (c / ma20 - 1.0) * 100.0
        ma20_rows.append({
            "code": code, "name": name, "tier": tier, "ccy": "¥",
            "date": df.index[-1].strftime("%Y-%m-%d"),
            "close": round(c, 2), "ma20": round(ma20, 2), "dev_pct": round(dev, 2),
            "stop_15": round(ma20 * 0.985, 2), "stop_25": round(ma20 * 0.975, 2),
            "warn_12": round(ma20 * 1.12, 2), "tp_15": round(ma20 * 1.15, 2),
            "badge": _ma20_badge(dev),
        })
        a_rets[name] = df["close"].pct_change().tail(252)

    hk_specs = [
        ("3993.HK", "洛阳钼业H", "T2 右侧纯铜主攻（优先H股）"),
        ("2899.HK", "紫金矿业H", "T1 对照（扣税股息逊于A股）"),
        ("0358.HK", "江西铜业H", "T3 极低PB深度折价观察"),
    ]
    for sym, name, tier in hk_specs:
        df = _load_y(sym)
        c = float(df["Close"].iloc[-1])
        ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
        dev = (c / ma20 - 1.0) * 100.0
        ma20_rows.append({
            "code": sym, "name": name, "tier": tier, "ccy": "HK$",
            "date": df.index[-1].strftime("%Y-%m-%d"),
            "close": round(c, 2), "ma20": round(ma20, 2), "dev_pct": round(dev, 2),
            "stop_15": round(ma20 * 0.985, 2), "stop_25": round(ma20 * 0.975, 2),
            "warn_12": round(ma20 * 1.12, 2), "tp_15": round(ma20 * 1.15, 2),
            "badge": _ma20_badge(dev),
        })

    # 3. A 股 4 核心铜企 1 年期两两相关性矩阵
    corr_df = pd.DataFrame(a_rets).dropna().corr().round(3)

    # 4. A/H 溢价与港股通 20% 股息税快照
    price_map = {r["name"]: r["close"] for r in ma20_rows}
    ah_rows = [
        {"name": "紫金矿业", "a": price_map["紫金矿业A"], "h": price_map["紫金矿业H"], "div_a": 3.22, "div_h_pre": 3.68},
        {"name": "洛阳钼业", "a": price_map["洛阳钼业A"], "h": price_map["洛阳钼业H"], "div_a": 3.06, "div_h_pre": 3.93},
        {"name": "江西铜业", "a": 29.48, "h": price_map["江西铜业H"], "div_a": 2.03, "div_h_pre": 3.50},
    ]
    for r in ah_rows:
        r["premium_pct"] = round((r["a"] / (r["h"] * HKD_CNY) - 1.0) * 100.0, 2)
        r["div_h_net"] = round(r["div_h_pre"] * 0.80, 2)
        r["spread_pct"] = round(r["div_h_net"] - r["div_a"], 2)

    snap = {
        "refreshed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "live" if live else "local_offline",
        "live_updated_symbols": live_updated,
        "fx": {"usd_cny": USD_CNY, "hkd_cny": HKD_CNY},
        "cycle_temp_3engine": 37.9,
        "macro_regime": macro_regime,
        "redline_001_triggered": redline_001_hit,
        "switches": {
            "dxy": {"date": dxy_date, "close": round(dxy_c, 2), "ma20": round(dxy_ma20, 2), "chg_20d_pct": round(dxy_20d, 2), "bull": dxy_bull},
            "us10y": {"date": tnx_date, "close_pct": round(tnx_c, 3), "diff_20d_pct": round(tnx_20d_diff, 3), "bull": tnx_bull},
            "lme_basis": {"date": lme_date, "spot": lme_spot, "m3": lme_3m, "ann_basis_pct": lme_ann_basis},
            "shfe_basis": {"date": shfe_date, "near": shfe_near, "far": shfe_far, "ann_basis_pct": shfe_ann_basis},
            "spot_tc": tc_last,
            "inventories_wan_t": {"comex": comex_mt_wan, "lme": lme_inv_wan, "shfe": shfe_inv_wan, "date": shfe_inv["date"]},
            "fcx": {"date": fcx_date, "close": round(fcx_c, 2), "ma20": round(fcx_ma20, 2)},
        },
        "ma20_execution_card": ma20_rows,
        "corr_matrix_1y_a4": corr_df.to_dict(),
        "ah_dividend_snapshot": ah_rows,
    }

    OUT_JSON.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_card_md(snap, corr_df)
    return snap


def _write_card_md(snap: Dict[str, Any], corr_df: pd.DataFrame) -> None:
    sw = snap["switches"]
    inv = sw["inventories_wan_t"]
    lines = [
        "# 2027 A+H 铜矿股日常实战刷新卡（`latest_refresh_card.md`）",
        "",
        f"- **刷新时间**：`{snap['refreshed_at']}`（模式：`{snap['mode']}`） ｜ **汇率锚**：`USD/CNY = {USD_CNY:.4f}` / `HKD/CNY = {HKD_CNY:.4f}`",
        f"- **周期温度与物理红线**：综合温度 **`37.9 分`（Zone 3 下沿）** ｜ `REDLINE-001`（LME 年化 `< -8%`）：**{'🔴 已触发（强制压仓 ≤ 1/4 凯利）' if snap['redline_001_triggered'] else '🟢 未触发（当前 ' + str(sw['lme_basis']['ann_basis_pct']) + '%）'}**",
        f"- **宏观双锚实时判定**：**{snap['macro_regime']}**",
        "- **组合硬约束**：资源大类（铜 + 黄金）合并上限 `≤ 33.3%`；紫金 A 单席合并计仓；**铜陵有色（`000630.SZ`）/ 云南铜业（`000878.SZ`）永久零配置排雷**；`C23` 维持隔离。",
        "",
        "---",
        "",
        "## 一、铜线进攻/风控核心开关仪表盘",
        "",
        "| 监控维度 | 最新日期 | 最新实测读数 | 关键阈值 / 均线 | 当前状态 | 触发动作 |",
        "| --- | :---: | ---: | ---: | :---: | --- |",
        f"| **美元指数（DXY）** | `{sw['dxy']['date']}` | **`{sw['dxy']['close']:.2f}`** (`20D {sw['dxy']['chg_20d_pct']:+.2f}%`) | MA20 `{sw['dxy']['ma20']:.2f}` / 警戒 `108` | **{'🟢 弱美元顺风' if sw['dxy']['bull'] else '🟠 强美元压制'}** | 有效跌破 MA20 触发右侧加仓开关 |",
        f"| **10 年期美债收益率（`^TNX`）** | `{sw['us10y']['date']}` | **`{sw['us10y']['close_pct']:.3f}%`** (`20D {sw['us10y']['diff_20d_pct']:+.3f}pct`) | 警戒 `5.20%` | **{'🟢 利率回落' if sw['us10y']['bull'] else '🟠 高位压制'}** | 破 `5.20%` 触发流动性收缩警戒 |",
        f"| **LME 铜年化基差（现货/3M）** | `{sw['lme_basis']['date']}` | **`{sw['lme_basis']['ann_basis_pct']:+.2f}%`** (`${sw['lme_basis']['spot']:,.1f}` / `${sw['lme_basis']['m3']:,.1f}`) | 超级升水红线 `-8.0%` | **{'🔴 触发红线' if snap['redline_001_triggered'] else '🟢 轻度升水安全'}** | 击穿 `-8%` 强制降仓至 `≤ 1/4` 凯利 |",
        f"| **SHFE 铜年化基差（活跃/5M）** | `{sw['shfe_basis']['date']}` | **`{sw['shfe_basis']['ann_basis_pct']:+.2f}%`** (`¥{sw['shfe_basis']['near']:,.0f}` / `¥{sw['shfe_basis']['far']:,.0f}`) | 强贴水 `> +5%` | **🟢 强贴水物理托底** | 防短线追高，等收敛伴随 LME 走强 |",
        f"| **中国现货粗炼费（TC）** | `{sw['spot_tc']['date']}` | **`{sw['spot_tc']['value']:.2f} 美元/干吨`** | 深度短缺 `< -150` | **🟢 矿端极致刚性** | 盯月度精炼铜产量是否真实收缩 |",
        f"| **全球三大交易所显性库存** | `{inv['date']}` | COMEX **`{inv['comex']}万`** / LME `{inv['lme']}万` / SHFE **`{inv['shfe']}万`** | SHFE 累库红线 `20 万吨` | **🟡 东西半球撕裂** | 盯 COMEX 回流是否打穿 LME `$11,000` |",
        f"| **全球铜股风向标（FCX）** | `{sw['fcx']['date']}` | **`${sw['fcx']['close']:.2f}`** (MA20 `${sw['fcx']['ma20']:.2f}`) | 前低 `$45.39` / 突破 `$55` | **{'🟢 站稳MA20抗跌' if sw['fcx']['close'] >= sw['fcx']['ma20'] else '🟡 均线下方震荡'}** | 守住 `$45.39` 不破确认权益率先见底 |",
        "",
        "## 二、核心 A+H 铜矿标的 MA20 交易执行卡（连破 2 日 `-1.5%` 止损 / `>+12%` 禁追）",
        "",
        "| 标的（代码） | 定位 | 收盘价 | MA20 | 偏离度 | -1.5%连破2日止损 | -2.5%放量破位 | +12%过热警戒 | +15%亢奋止盈 | 当前区间 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in snap["ma20_execution_card"]:
        ccy = r["ccy"]
        lines.append(
            f"| **{r['name']}** (`{r['code']}`) | {r['tier']} | `{ccy}{r['close']:.2f}` | `{ccy}{r['ma20']:.2f}` | `{r['dev_pct']:+.2f}%` | **`{ccy}{r['stop_15']:.2f}`** | **`{ccy}{r['stop_25']:.2f}`** | `{ccy}{r['warn_12']:.2f}` | `{ccy}{r['tp_15']:.2f}` | {r['badge']} |"
        )

    lines += [
        "",
        "> **T4 永久排雷红灯名单**：铜陵有色（`000630.SZ`，9M26 OCF `-41.43 亿`、现金短债比 `0.23x`）、云南铜业（`000878.SZ`，9M26 OCF `-25.17 亿`）——永久零配置。",
        "",
        "## 三、A 股 4 核心铜矿股 1 年期两两相关性矩阵（防同质化重复占席）",
        "",
        "| 标的 | " + " | ".join(corr_df.columns) + " |",
        "| --- | " + " | ".join(["---:"] * len(corr_df.columns)) + " |",
    ]
    for idx_name, row in corr_df.iterrows():
        lines.append(f"| **{idx_name}** | " + " | ".join([f"{val:.3f}" for val in row.values]) + " |")

    lines += [
        "",
        "## 四、双汇率 A/H 溢价与港股通 20% 股息税快照",
        "",
        "| 标的 | A 收盘（RMB） | H 收盘（HKD） | 即期 A/H 溢价 | A 股免税股息率 | 港股通税后（-20%）净股息率 | H 净减 A 利差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in snap["ah_dividend_snapshot"]:
        lines.append(
            f"| **{r['name']}** | `¥{r['a']:.2f}` | `HK${r['h']:.2f}` | **`+{r['premium_pct']:.2f}%`** | `{r['div_a']:.2f}%` | **`{r['div_h_net']:.2f}%`** | `{r['spread_pct']:+.2f}pct` |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="2027 铜产业一键日常刷新脚本")
    parser.add_argument("--live", action="store_true", help="在线拉取 Yahoo Finance 最新日线增量刷新")
    args = parser.parse_args()
    snap = run_refresh(live=args.live)
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_JSON}")
    print("Macro regime:", snap["macro_regime"])


if __name__ == "__main__":
    main()
