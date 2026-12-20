#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2027 铜产业深度研究 v2.0 升级 — 10 年（2015–2026）跨市场日线与宏观/期限结构数据拉取脚本。
覆盖：
  1. Yahoo Finance 10 年日线：COMEX 铜(HG=F)、FCX、SCCO、COPX、DXY(DX-Y.NYB)、10Y美债(^TNX)、
     港股(03993.HK 洛阳钼业H、02899.HK 紫金H、0358.HK 江西铜业H、1208.HK 五矿资源H)、
     A股(601899.SS、603993.SS、601168.SS、603979.SS、000630.SZ、600362.SS)；
  2. Wind MCP 长周期补采：LME 铜现货/3M 10 年周频或日频（若受限则显式记录，不编造）。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
LUCKY_DIR = Path("/Users/xing/Projects/Lucky")
if str(LUCKY_DIR) not in sys.path:
    sys.path.insert(0, str(LUCKY_DIR))

OUT_DIR = SCRIPT_DIR / "history_10y"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = SCRIPT_DIR / "copper_10y_manifest.json"


YAHOO_SYMBOLS = {
    # 商品与宏观
    "HG=F": "COMEX铜连续",
    "DX-Y.NYB": "美元指数DXY",
    "^TNX": "美国10年期国债收益率",
    # 美股铜矿标杆
    "FCX": "自由港迈克墨伦",
    "SCCO": "南方铜业",
    "COPX": "全球铜矿股ETF",
    # 港股铜矿
    "3993.HK": "洛阳钼业H",
    "2899.HK": "紫金矿业H",
    "0358.HK": "江西铜业H",
    "1208.HK": "五矿资源H",
    # A股铜矿（Yahoo 复权日线，供 2015–2026 十年长周期回测与 A/H 溢价序列）
    "601899.SS": "紫金矿业A",
    "603993.SS": "洛阳钼业A",
    "601168.SS": "西部矿业A",
    "603979.SS": "金诚信A",
    "000630.SZ": "铜陵有色A",
    "600362.SS": "江西铜业A",
}


def fetch_yahoo_10y() -> Dict[str, Any]:
    import yfinance as yf

    summary: Dict[str, Any] = {"ok": {}, "errors": []}
    for sym, label in YAHOO_SYMBOLS.items():
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(start="2015-01-01", end="2026-12-21", auto_adjust=False)
            if hist is None or hist.empty:
                summary["errors"].append(f"{sym}: empty")
                continue
            hist.index = pd.to_datetime(hist.index).tz_localize(None)
            df = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
            if "Adj Close" in hist.columns:
                df["AdjClose"] = hist["Adj Close"]
            else:
                df["AdjClose"] = hist["Close"]
            df.index.name = "date"
            safe_name = sym.replace("^", "IDX_").replace("=", "_")
            csv_path = OUT_DIR / f"{safe_name}.csv"
            df.to_csv(csv_path)
            summary["ok"][sym] = {
                "label": label,
                "file": str(csv_path),
                "rows": len(df),
                "start": df.index[0].strftime("%Y-%m-%d"),
                "end": df.index[-1].strftime("%Y-%m-%d"),
                "last_close": round(float(df["Close"].iloc[-1]), 4),
            }
        except Exception as exc:
            summary["errors"].append(f"{sym}: {exc}")
    return summary


def fetch_wind_lme_long() -> Dict[str, Any]:
    """尝试通过 Wind MCP 补采 2015–2024 LME 铜现货与 3M 期货月频/周频基差（仅作长周期补充，失败则标 GAP）。"""
    out: Dict[str, Any] = {"ok": False, "tables": [], "error": None}
    try:
        from wind_client import call_wind  # type: ignore

        q = "查询2015年1月1日至2024年3月18日LME铜现货收盘价(S0029749)和LME3个月铜场内收盘价(S5808579)的月末或周度数据"
        resp = call_wind("general", "general_query_data", {"question": q}, timeout=45)

        def _collect(node: Any, acc: List[Dict[str, Any]]) -> None:
            if isinstance(node, dict):
                if "columns" in node and "rows" in node and node.get("rows"):
                    cols = [c.get("name") if isinstance(c, dict) else str(c) for c in node["columns"]]
                    acc.append({"columns": cols, "rows": node["rows"]})
                for v in node.values():
                    _collect(v, acc)
            elif isinstance(node, list):
                for it in node:
                    _collect(it, acc)

        tables: List[Dict[str, Any]] = []
        _collect(resp, tables)
        out["tables"] = tables
        out["ok"] = len(tables) > 0
        if tables:
            (OUT_DIR / "wind_lme_long.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        out["error"] = str(exc)
    return out


def main() -> None:
    payload = {
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "yahoo": fetch_yahoo_10y(),
        "wind_lme_long": fetch_wind_lme_long(),
    }
    MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")
    print(f"Yahoo OK: {len(payload['yahoo']['ok'])}/{len(YAHOO_SYMBOLS)}, errors: {payload['yahoo']['errors']}")
    print(f"Wind LME long OK: {payload['wind_lme_long']['ok']}, tables: {len(payload['wind_lme_long']['tables'])}, err: {payload['wind_lme_long']['error']}")


if __name__ == "__main__":
    main()
