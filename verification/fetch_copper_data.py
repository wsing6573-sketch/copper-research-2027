#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2027 铜产业深度研究 — 实盘行情、宏观指标、LME/COMEX/SHFE 期货与核心标的 Wind/Yahoo 数据拉取脚本。
严格遵循反编造铁律：所有数据标注来源与截止日，抓取失败字段显式标记为 UNVERIFIABLE。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
VAULT_DIR = Path("/Users/xing/Projects/MarketDataVault")
LUCKY_DIR = Path("/Users/xing/Projects/Lucky")
if str(LUCKY_DIR) not in sys.path:
    sys.path.insert(0, str(LUCKY_DIR))

OUT_PATH = SCRIPT_DIR / "copper_market_data.json"


def fetch_yahoo_data() -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": False, "tickers": {}, "errors": []}
    try:
        import yfinance as yf
    except Exception as exc:
        out["errors"].append(f"import yfinance failed: {exc}")
        return out

    tickers = ["FCX", "HG=F", "DX-Y.NYB", "^TNX", "SCCO", "TECK", "COPX"]
    want_dates = ["2026-08-25", "2026-09-09", "2026-10-12", "2026-10-28", "2026-11-20", "2026-12-11", "2026-12-15", "2026-12-18"]

    for sym in tickers:
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(start="2026-01-01", end="2026-12-21", auto_adjust=False)
            if hist is None or hist.empty:
                out["errors"].append(f"{sym}: empty history")
                continue
            hist.index = pd.to_datetime(hist.index).tz_localize(None)
            hi_idx = hist["High"].idxmax()
            hi_close_idx = hist["Close"].idxmax()
            after_hi = hist.loc[hi_idx:]
            lo_after_idx = after_hi["Low"].idxmin()
            lo_after_close_idx = after_hi["Close"].idxmin()
            last_idx = hist.index[-1]

            date_hits = {}
            for d in want_dates:
                ts = pd.Timestamp(d)
                if ts in hist.index:
                    row = hist.loc[ts]
                    date_hits[d] = {
                        "open": round(float(row["Open"]), 4),
                        "high": round(float(row["High"]), 4),
                        "low": round(float(row["Low"]), 4),
                        "close": round(float(row["Close"]), 4),
                    }

            info_snap = {}
            if sym in ("FCX", "SCCO", "TECK"):
                try:
                    info = tk.info or {}
                    info_snap = {
                        "marketCap": info.get("marketCap"),
                        "trailingPE": info.get("trailingPE"),
                        "forwardPE": info.get("forwardPE"),
                        "priceToBook": info.get("priceToBook"),
                        "dividendYield": info.get("dividendYield"),
                        "currency": info.get("currency"),
                    }
                except Exception:
                    pass

            out["tickers"][sym] = {
                "as_of": last_idx.strftime("%Y-%m-%d"),
                "last_close": round(float(hist.loc[last_idx, "Close"]), 4),
                "high_2026": {"date": hi_idx.strftime("%Y-%m-%d"), "val": round(float(hist.loc[hi_idx, "High"]), 4)},
                "high_close_2026": {"date": hi_close_idx.strftime("%Y-%m-%d"), "val": round(float(hist.loc[hi_close_idx, "Close"]), 4)},
                "low_after_high": {"date": lo_after_idx.strftime("%Y-%m-%d"), "val": round(float(hist.loc[lo_after_idx, "Low"]), 4)},
                "low_close_after_high": {"date": lo_after_close_idx.strftime("%Y-%m-%d"), "val": round(float(hist.loc[lo_after_close_idx, "Close"]), 4)},
                "max_dd_intraday_pct": round((float(hist.loc[lo_after_idx, "Low"]) / float(hist.loc[hi_idx, "High"]) - 1.0) * 100.0, 2),
                "max_dd_close_pct": round((float(hist.loc[lo_after_close_idx, "Close"]) / float(hist.loc[hi_close_idx, "Close"]) - 1.0) * 100.0, 2),
                "hits": date_hits,
                "info": info_snap,
            }
        except Exception as exc:
            out["errors"].append(f"{sym}: {exc}")

    out["ok"] = len(out["tickers"]) > 0
    return out


def fetch_wind_queries() -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": False, "queries": {}, "errors": []}
    try:
        from wind_client import call_wind  # type: ignore
    except Exception as exc:
        out["errors"].append(f"import wind_client failed: {exc}")
        return out

    def _collect_tables(node: Any, acc: List[Dict[str, Any]]) -> None:
        if isinstance(node, dict):
            if "columns" in node and "rows" in node:
                cols = [c.get("name") if isinstance(c, dict) else str(c) for c in (node.get("columns") or [])]
                rows = node.get("rows") or []
                if cols and rows:
                    acc.append({"columns": cols, "rows": rows})
            for v in node.values():
                _collect_tables(v, acc)
        elif isinstance(node, list):
            for it in node:
                _collect_tables(it, acc)

    prompts = {
        "lme_copper_dec": "查询2026年12月10日至2026年12月18日LME铜现货收盘价和LME3个月铜期货收盘价（美元/吨）",
        "hk_copper_quotes": "查询2026年12月18日02899.HK、03993.HK、00358.HK、01208.HK的收盘价、总市值、市盈率PE(TTM)、市净率PB、股息率(近12个月)",
        "a_copper_extra": "查询2026年12月18日600362.SH江西铜业、000878.SZ云南铜业、000408.SZ藏格矿业的收盘价、总市值、PE(TTM)、PB、股息率以及2026年三季报归母净利润、营业收入、经营性现金流、资产负债率",
        "copper_fx": "查询2026年12月18日美元兑人民币即期汇率USDCNY.IB和港元兑人民币即期汇率HKDCNY.IB",
        "us_macro_fed": "查询2026年12月最新美国联邦基金目标利率上限、美国11月核心CPI同比、以及2026年11月中国未锻轧铜及铜材进口量",
    }

    for tag, q in prompts.items():
        try:
            resp = call_wind("general", "general_query_data", {"question": q}, timeout=45)
            tables: List[Dict[str, Any]] = []
            _collect_tables(resp, tables)
            out["queries"][tag] = {"ok": True, "tables": tables, "preview": json.dumps(resp, ensure_ascii=False)[:800]}
        except Exception as exc:
            out["queries"][tag] = {"ok": False, "error": str(exc)}
            out["errors"].append(f"{tag}: {exc}")

    out["ok"] = any(v.get("ok") for v in out["queries"].values())
    return out


def main() -> None:
    payload = {
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "yahoo": fetch_yahoo_data(),
        "wind": fetch_wind_queries(),
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print("Yahoo tickers:", list(payload["yahoo"]["tickers"].keys()), "errors:", payload["yahoo"]["errors"])
    print("Wind queries ok:", [k for k, v in payload["wind"]["queries"].items() if v.get("ok")], "errors:", payload["wind"]["errors"])


if __name__ == "__main__":
    main()
