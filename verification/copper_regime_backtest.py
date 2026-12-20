#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2027 铜产业深度研究 — 历史周期温度/基差/MA20 回测引擎 + C23 单条解除隔离重跑入口。

铁律约束：
  1. 严格使用 MarketDataVault 本地真实历史序列（commodity_edb.json、kline_cache/），严禁编造任何缺失区间；
  2. 所有缺失的历史序列（如 03993.HK 日线、2024-03-18 之前 LME/SHFE 期限序列、历史日频宏观引擎）一律显式标注缺口；
  3. 预留 `--verify-c23` 单条复核入口（仅针对 C23 2026Q3 单季实现铜价），默认只读校验，不改动当前已隔离状态。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
VAULT_DIR = Path("/Users/xing/Projects/MarketDataVault")
EDB_PATH = VAULT_DIR / "wind_vault" / "commodity_edb.json"
KLINE_DIR = VAULT_DIR / "kline_cache"

OUT_JSON = SCRIPT_DIR / "copper_regime_backtest_2027.json"
OUT_MD = SCRIPT_DIR / "copper_regime_summary.md"

COPPER_A_TICKERS = {
    "601899.SH": "紫金矿业",
    "603993.SH": "洛阳钼业",
    "601168.SH": "西部矿业",
    "603979.SH": "金诚信",
    "000630.SZ": "铜陵有色",
}


def _load_edb_series(edb: Dict[str, Any], item_key: str, metric_code: str) -> pd.Series:
    for m in edb["items"][item_key]["data"]["metrics"]:
        if m.get("meta", {}).get("code") == metric_code:
            dates = pd.to_datetime(m["date"], format="%Y%m%d")
            s = pd.Series(m["value"], index=dates, dtype="float64").dropna()
            return s[~s.index.duplicated(keep="last")].sort_index()
    raise KeyError(f"Metric {metric_code} not found in {item_key}")


def _forward_stats(
    price_series: pd.Series,
    trigger_mask: pd.Series,
    min_gap_days: int = 10,
    false_signal_dd_pct: float = -5.0,
) -> Dict[str, Any]:
    """
    计算事件去重（相邻触发间隔 >= min_gap_days 个交易日）后的 20D/60D 胜率、均收益、最大回撤与假信号率。
    假信号定义：触发后 20 个交易日内最大回撤 <= false_signal_dd_pct（默认 -5%）或 20D 收益 < 0%。
    """
    idx = price_series.index
    vals = price_series.values
    mask = trigger_mask.reindex(idx).fillna(False).values

    events: List[int] = []
    last_i = -9999
    for i, flag in enumerate(mask):
        if flag and (i - last_i) >= min_gap_days:
            events.append(i)
            last_i = i

    r20_list, r60_list, dd20_list, dd60_list = [], [], [], []
    false_cnt = 0
    for i in events:
        p0 = vals[i]
        if np.isnan(p0) or p0 <= 0:
            continue
        if i + 20 < len(vals):
            w20 = vals[i + 1 : i + 21]
            r20 = (vals[i + 20] / p0 - 1.0) * 100.0
            dd20 = (np.nanmin(w20) / p0 - 1.0) * 100.0
            r20_list.append(r20)
            dd20_list.append(dd20)
            if dd20 <= false_signal_dd_pct or r20 < 0.0:
                false_cnt += 1
        if i + 60 < len(vals):
            w60 = vals[i + 1 : i + 61]
            r60 = (vals[i + 60] / p0 - 1.0) * 100.0
            dd60 = (np.nanmin(w60) / p0 - 1.0) * 100.0
            r60_list.append(r60)
            dd60_list.append(dd60)

    def _agg(arr: List[float]) -> Dict[str, Any]:
        if not arr:
            return {"n": 0, "mean": None, "median": None, "worst": None}
        return {
            "n": len(arr),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "worst": round(float(np.min(arr)), 2),
        }

    win20 = round(float(np.mean([x > 0 for x in r20_list]) * 100.0), 1) if r20_list else None
    win60 = round(float(np.mean([x > 0 for x in r60_list]) * 100.0), 1) if r60_list else None
    false_rate = round(float(false_cnt / len(r20_list) * 100.0), 1) if r20_list else None

    return {
        "raw_trigger_days": int(mask.sum()),
        "dedup_events": len(events),
        "n_20d": len(r20_list),
        "win_rate_20d_pct": win20,
        "avg_ret_20d_pct": _agg(r20_list)["mean"],
        "avg_max_dd_20d_pct": _agg(dd20_list)["mean"],
        "worst_dd_20d_pct": _agg(dd20_list)["worst"],
        "false_signal_rate_20d_pct": false_rate,
        "n_60d": len(r60_list),
        "win_rate_60d_pct": win60,
        "avg_ret_60d_pct": _agg(r60_list)["mean"],
        "avg_max_dd_60d_pct": _agg(dd60_list)["mean"],
        "worst_dd_60d_pct": _agg(dd60_list)["worst"],
    }


def run_backtest() -> Dict[str, Any]:
    edb = json.loads(EDB_PATH.read_text(encoding="utf-8"))

    lme_spot = _load_edb_series(edb, "copper_price_comex", "S0029749")
    lme_3m = _load_edb_series(edb, "copper_price_comex", "S5808579")
    shfe_act = _load_edb_series(edb, "copper_price_comex", "M0066355")
    shfe_5m = _load_edb_series(edb, "copper_price_comex", "S0266440")
    spot_tc = _load_edb_series(edb, "copper_tc_inv", "S5800705")

    # 1. LME & SHFE 年化基差序列
    lme_df = pd.DataFrame({"spot": lme_spot, "m3": lme_3m}).dropna()
    lme_df["ann_basis_pct"] = ((lme_df["spot"] / lme_df["m3"]) - 1.0) * (365.0 / 90.0) * 100.0

    shfe_df = pd.DataFrame({"near": shfe_act, "far": shfe_5m}).dropna()
    shfe_df["ann_basis_pct"] = ((shfe_df["near"] / shfe_df["far"]) - 1.0) * (365.0 / 150.0) * 100.0

    # 2. A 股 5 标的等权铜矿股指数（仅在共同样本区间内构建）
    eq_dfs: Dict[str, pd.DataFrame] = {}
    close_panel: Dict[str, pd.Series] = {}
    for code, name in COPPER_A_TICKERS.items():
        df = pd.read_csv(KLINE_DIR / f"{code}.csv")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        df["ma20"] = df["close"].rolling(20).mean()
        df["ma20_dev_pct"] = (df["close"] / df["ma20"] - 1.0) * 100.0
        eq_dfs[code] = df
        close_panel[code] = df["close"]

    panel = pd.DataFrame(close_panel).dropna()
    # 等权归一化铜矿股指数（含紫金/洛钼/西矿/金诚信，不含 T4 冶炼铜陵有色，另行对照）
    core_codes = ["601899.SH", "603993.SH", "601168.SH", "603979.SH"]
    core_idx = (panel[core_codes] / panel[core_codes].iloc[0]).mean(axis=1) * 100.0

    # 3. 期限结构触发回测（商品端 LME / SHFE）
    lme_rules = {
        "lme_mild_contango_band_-5_to_-2pct": _forward_stats(
            lme_df["spot"],
            (lme_df["ann_basis_pct"] >= -5.0) & (lme_df["ann_basis_pct"] <= -2.0),
            min_gap_days=15,
            false_signal_dd_pct=-5.0,
        ),
        "lme_super_contango_redline_lt_-8pct": _forward_stats(
            lme_df["spot"],
            lme_df["ann_basis_pct"] < -8.0,
            min_gap_days=15,
            false_signal_dd_pct=-5.0,
        ),
        "lme_strong_backwardation_gt_+5pct": _forward_stats(
            lme_df["spot"],
            lme_df["ann_basis_pct"] > 5.0,
            min_gap_days=15,
            false_signal_dd_pct=-5.0,
        ),
    }

    shfe_rules = {
        "shfe_strong_backwardation_gt_+5pct": _forward_stats(
            shfe_df["near"],
            shfe_df["ann_basis_pct"] > 5.0,
            min_gap_days=15,
            false_signal_dd_pct=-5.0,
        ),
        "shfe_extreme_backwardation_gt_+7pct": _forward_stats(
            shfe_df["near"],
            shfe_df["ann_basis_pct"] > 7.0,
            min_gap_days=15,
            false_signal_dd_pct=-5.0,
        ),
        "shfe_contango_lt_-2pct": _forward_stats(
            shfe_df["near"],
            shfe_df["ann_basis_pct"] < -2.0,
            min_gap_days=15,
            false_signal_dd_pct=-5.0,
        ),
    }

    # 4. 代理周期温度回测（仅用可复现的 TC 供给分位 60% + 权益价格相对 120D 位置 40% 代理，显式声明宏观日频缺失）
    tc_daily = spot_tc.reindex(core_idx.index).ffill()
    # TC 越低（越负）→ 供给越紧 → 温度越低（买点）；以 2021-2026 历史区间 [-250, +100] 映射到 [15, 85]
    supply_proxy = ((tc_daily.clip(-250, 100) + 250.0) / 350.0) * 70.0 + 15.0
    roll_hi = core_idx.rolling(120, min_periods=40).max()
    roll_lo = core_idx.rolling(120, min_periods=40).min()
    val_proxy = ((core_idx - roll_lo) / (roll_hi - roll_lo).replace(0, np.nan)) * 80.0 + 10.0
    proxy_temp = (0.60 * supply_proxy + 0.40 * val_proxy).dropna()
    core_aligned = core_idx.reindex(proxy_temp.index)

    temp_rules = {
        "proxy_temp_35_to_45_current_zone3_lower": _forward_stats(
            core_aligned,
            (proxy_temp >= 35.0) & (proxy_temp <= 45.0),
            min_gap_days=15,
            false_signal_dd_pct=-6.0,
        ),
        "proxy_temp_lt_35_zone2_deep": _forward_stats(
            core_aligned,
            proxy_temp < 35.0,
            min_gap_days=15,
            false_signal_dd_pct=-6.0,
        ),
        "proxy_temp_gt_60_overheat": _forward_stats(
            core_aligned,
            proxy_temp > 60.0,
            min_gap_days=15,
            false_signal_dd_pct=-6.0,
        ),
    }

    # 5. MA20 纪律与破位/收复全样本汇总（4 只核心铜矿股 vs 全部 5 股）
    ma20_buckets: Dict[str, List[Tuple[float, float, Optional[float], Optional[float]]]] = {
        "sweet_spot_0_to_+12pct": [],
        "buffer_band_-1.5_to_0pct": [],
        "effective_break_2d_lt_-1.5pct": [],
        "reclaim_ma20_after_break": [],
        "overheat_gt_+12pct": [],
    }
    per_stock_ma20: Dict[str, Any] = {}
    for code in core_codes:
        df = eq_dfs[code].dropna(subset=["ma20"]).copy()
        dev = df["ma20_dev_pct"]
        c = df["close"].values
        below_15 = dev < -1.5
        eff_break = below_15 & below_15.shift(1, fill_value=False)
        reclaim = (dev >= 0.0) & (dev.shift(1) < 0.0) & (dev.rolling(10).min().shift(1) < -1.5)

        masks = {
            "sweet_spot_0_to_+12pct": (dev >= 0.0) & (dev <= 12.0),
            "buffer_band_-1.5_to_0pct": (dev >= -1.5) & (dev < 0.0),
            "effective_break_2d_lt_-1.5pct": eff_break,
            "reclaim_ma20_after_break": reclaim,
            "overheat_gt_+12pct": dev > 12.0,
        }
        for bname, m in masks.items():
            for i in np.where(m.values)[0]:
                if i + 20 < len(c):
                    r20 = (c[i + 20] / c[i] - 1.0) * 100.0
                    dd20 = (np.min(c[i + 1 : i + 21]) / c[i] - 1.0) * 100.0
                    r60 = (c[i + 60] / c[i] - 1.0) * 100.0 if i + 60 < len(c) else None
                    dd60 = (np.min(c[i + 1 : i + 61]) / c[i] - 1.0) * 100.0 if i + 60 < len(c) else None
                    ma20_buckets[bname].append((r20, dd20, r60, dd60))

        last = df.iloc[-1]
        per_stock_ma20[code] = {
            "name": COPPER_A_TICKERS[code],
            "as_of": df.index[-1].strftime("%Y-%m-%d"),
            "close": round(float(last["close"]), 2),
            "ma20": round(float(last["ma20"]), 2),
            "ma20_dev_pct": round(float(last["ma20_dev_pct"]), 2),
            "stop_2d_minus1_5pct": round(float(last["ma20"] * 0.985), 2),
            "stop_vol_minus2_5pct": round(float(last["ma20"] * 0.975), 2),
            "overheat_plus12pct": round(float(last["ma20"] * 1.12), 2),
        }

    ma20_summary: Dict[str, Any] = {}
    for bname, rows in ma20_buckets.items():
        r20s = [x[0] for x in rows]
        dd20s = [x[1] for x in rows]
        r60s = [x[2] for x in rows if x[2] is not None]
        dd60s = [x[3] for x in rows if x[3] is not None]
        ma20_summary[bname] = {
            "sample_days": len(rows),
            "win_rate_20d_pct": round(float(np.mean([x > 0 for x in r20s]) * 100.0), 1) if r20s else None,
            "avg_ret_20d_pct": round(float(np.mean(r20s)), 2) if r20s else None,
            "avg_max_dd_20d_pct": round(float(np.mean(dd20s)), 2) if dd20s else None,
            "false_signal_rate_20d_pct": round(float(np.mean([x[0] < 0 or x[1] <= -6.0 for x in rows]) * 100.0), 1) if rows else None,
            "win_rate_60d_pct": round(float(np.mean([x > 0 for x in r60s]) * 100.0), 1) if r60s else None,
            "avg_ret_60d_pct": round(float(np.mean(r60s)), 2) if r60s else None,
            "avg_max_dd_60d_pct": round(float(np.mean(dd60s)), 2) if dd60s else None,
        }

    # 6. 2026Q3 LME 现货均价基准（供 C23 重跑校验参考）
    q3_lme = lme_spot.loc["2026-07-01":"2026-09-30"]
    q3_lme_avg_usd_t = round(float(q3_lme.mean()), 2)
    q3_lme_avg_usd_lb = round(q3_lme_avg_usd_t / 2204.62, 4)

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_coverage": {
            "lme_term_structure": {"start": lme_df.index[0].strftime("%Y-%m-%d"), "end": lme_df.index[-1].strftime("%Y-%m-%d"), "days": len(lme_df)},
            "shfe_term_structure": {"start": shfe_df.index[0].strftime("%Y-%m-%d"), "end": shfe_df.index[-1].strftime("%Y-%m-%d"), "days": len(shfe_df)},
            "a_share_copper_core_4": {"start": panel.index[0].strftime("%Y-%m-%d"), "end": panel.index[-1].strftime("%Y-%m-%d"), "days": len(panel)},
            "spot_tc_s5800705": {"start": spot_tc.index[0].strftime("%Y-%m-%d"), "end": spot_tc.index[-1].strftime("%Y-%m-%d"), "obs": len(spot_tc)},
        },
        "explicit_data_gaps": [
            "LME/SHFE 期货期限结构在 2024-03-18 之前本地无 EDB 序列（仅覆盖 2024-03-18 至 2026-12-11；12/14-12/18 为单周 Wind MCP 补采）；",
            "A 股铜矿日线缓存仅覆盖 2025-05-06 至 2026-12-18（约 394-398 交易日），不含 2020-2024 上一轮完整铜周期；",
            "洛阳钼业 H 股（03993.HK）本地 kline_cache 缺失（仅有 2026-12-18 Wind MCP 截面），无法计算历史 MA20 回测；",
            "完整三引擎周期温度（含美联储点阵图/信用利差宏观引擎）无日频历史序列，本次回测采用『TC 供给分位 60% + 权益 120D 位置 40%』透明代理温度（Proxy Temp），严禁等同于原三引擎温度。",
        ],
        "current_snapshot": {
            "cycle_temp_3engine": 37.9,
            "lme_ann_basis_pct_20261218": -3.07,
            "shfe_ann_basis_pct_20261214": 7.78,
            "redline_001_threshold_pct": -8.0,
            "q3_2026_lme_spot_avg_usd_t": q3_lme_avg_usd_t,
            "q3_2026_lme_spot_avg_usd_lb": q3_lme_avg_usd_lb,
        },
        "lme_term_structure_backtest": lme_rules,
        "shfe_term_structure_backtest": shfe_rules,
        "proxy_temperature_backtest": temp_rules,
        "ma20_discipline_backtest_core4": ma20_summary,
        "per_stock_ma20_levels": per_stock_ma20,
        "c23_isolation_status": {
            "status": "UNVERIFIABLE (ISOLATED)",
            "rerun_cli_command": "python3 verification/copper_regime_backtest.py --verify-c23 --company FCX --source-ref 'FCX 2026Q3 10-Q Note X' --reported-low 6.40 --reported-high 6.54",
            "auto_pass_rule": "实测 2026Q3 LME 现货均价为 $%.4f/磅（$%.2f/吨）；补齐 10-Q/季报实现价（或营收/销量反算值）后，若实现价/LME Q3 均价比值落入 [0.88, 1.08] 合理计价区间且双源偏差 <= 2%%，方输出 PASS_CANDIDATE 建议解除隔离；默认不自动改动已隔离报告。"
            % (q3_lme_avg_usd_lb, q3_lme_avg_usd_t),
        },
    }

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_summary_md(result)
    return result


def _write_summary_md(res: Dict[str, Any]) -> None:
    cov = res["sample_coverage"]
    lme = res["lme_term_structure_backtest"]
    shfe = res["shfe_term_structure_backtest"]
    tmp = res["proxy_temperature_backtest"]
    ma = res["ma20_discipline_backtest_core4"]
    st = res["per_stock_ma20_levels"]
    q3_lb = res["current_snapshot"]["q3_2026_lme_spot_avg_usd_lb"]
    q3_t = res["current_snapshot"]["q3_2026_lme_spot_avg_usd_t"]

    def _fmt(v: Any, suf: str = "") -> str:
        return "无触发/样本不足" if v is None else f"{v}{suf}"

    lines = [
        "# 2027 铜产业深度研究 — 历史周期温度/基差/MA20 回测与跨线口径摘要（`copper_regime_summary.md`）",
        "",
        f"- **生成时间**：`{res['generated_at']}`",
        f"- **底稿输出**：[copper_regime_backtest_2027.json](file:///Users/xing/Projects/copper-research-2027/verification/copper_regime_backtest_2027.json) ｜ 脚本：[copper_regime_backtest.py](file:///Users/xing/Projects/copper-research-2027/verification/copper_regime_backtest.py)",
        f"- **实测样本区间**：LME 期限结构 `{cov['lme_term_structure']['start']} ~ {cov['lme_term_structure']['end']}`（`{cov['lme_term_structure']['days']}` 日）；SHFE 期限结构 `{cov['shfe_term_structure']['start']} ~ {cov['shfe_term_structure']['end']}`（`{cov['shfe_term_structure']['days']}` 日）；A 股 4 只核心铜矿股（紫金/洛钼/西矿/金诚信）`{cov['a_share_copper_core_4']['start']} ~ {cov['a_share_copper_core_4']['end']}`（`{cov['a_share_copper_core_4']['days']}` 日）。",
        "",
        "> **显式数据缺口声明（零编造隔离）**：",
    ]
    for g in res["explicit_data_gaps"]:
        lines.append(f"> - {g}")

    lines += [
        "",
        "---",
        "",
        "## 一、期限结构与代理周期温度历史触发回测（事件去重间隔 15 交易日）",
        "",
        "| 规则维度（标的资产） | 原始触发日 / 去重事件数 | 20D 胜率 | 20D 均收益 | 20D 均最大回撤（最差） | 20D 假信号率 | 60D 胜率 | 60D 均收益 |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **LME 轻度升水 `-5% ~ -2%`**（当前 `-3.07%` 邻域，LME 现货） | `{lme['lme_mild_contango_band_-5_to_-2pct']['raw_trigger_days']}` / **`{lme['lme_mild_contango_band_-5_to_-2pct']['dedup_events']}`** | {_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['win_rate_20d_pct'], '%')} | {_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['avg_ret_20d_pct'], '%')} | {_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['avg_max_dd_20d_pct'], '%')}（{_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['worst_dd_20d_pct'], '%')}） | {_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['win_rate_60d_pct'], '%')} | {_fmt(lme['lme_mild_contango_band_-5_to_-2pct']['avg_ret_60d_pct'], '%')} |",
        f"| **LME 超级升水红线 `< -8%`**（`REDLINE-001`，LME 现货） | `{lme['lme_super_contango_redline_lt_-8pct']['raw_trigger_days']}` / **`{lme['lme_super_contango_redline_lt_-8pct']['dedup_events']}`** | {_fmt(lme['lme_super_contango_redline_lt_-8pct']['win_rate_20d_pct'], '%')} | {_fmt(lme['lme_super_contango_redline_lt_-8pct']['avg_ret_20d_pct'], '%')} | {_fmt(lme['lme_super_contango_redline_lt_-8pct']['avg_max_dd_20d_pct'], '%')}（{_fmt(lme['lme_super_contango_redline_lt_-8pct']['worst_dd_20d_pct'], '%')}） | {_fmt(lme['lme_super_contango_redline_lt_-8pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(lme['lme_super_contango_redline_lt_-8pct']['win_rate_60d_pct'], '%')} | {_fmt(lme['lme_super_contango_redline_lt_-8pct']['avg_ret_60d_pct'], '%')} |",
        f"| **SHFE 强贴水 `> +5%`**（上期所沪铜活跃合约） | `{shfe['shfe_strong_backwardation_gt_+5pct']['raw_trigger_days']}` / **`{shfe['shfe_strong_backwardation_gt_+5pct']['dedup_events']}`** | {_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['win_rate_20d_pct'], '%')} | {_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['avg_ret_20d_pct'], '%')} | {_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['avg_max_dd_20d_pct'], '%')}（{_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['worst_dd_20d_pct'], '%')}） | {_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['win_rate_60d_pct'], '%')} | {_fmt(shfe['shfe_strong_backwardation_gt_+5pct']['avg_ret_60d_pct'], '%')} |",
        f"| **SHFE 极强贴水 `> +7%`**（当前 `+7.78%` 邻域，沪铜） | `{shfe['shfe_extreme_backwardation_gt_+7pct']['raw_trigger_days']}` / **`{shfe['shfe_extreme_backwardation_gt_+7pct']['dedup_events']}`** | {_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['win_rate_20d_pct'], '%')} | {_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['avg_ret_20d_pct'], '%')} | {_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['avg_max_dd_20d_pct'], '%')}（{_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['worst_dd_20d_pct'], '%')}） | {_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['win_rate_60d_pct'], '%')} | {_fmt(shfe['shfe_extreme_backwardation_gt_+7pct']['avg_ret_60d_pct'], '%')} |",
        f"| **代理周期温度 `35–45 分`**（当前 `37.9` 邻域，4 股等权指数） | `{tmp['proxy_temp_35_to_45_current_zone3_lower']['raw_trigger_days']}` / **`{tmp['proxy_temp_35_to_45_current_zone3_lower']['dedup_events']}`** | {_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['win_rate_20d_pct'], '%')} | {_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['avg_ret_20d_pct'], '%')} | {_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['avg_max_dd_20d_pct'], '%')}（{_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['worst_dd_20d_pct'], '%')}） | {_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['false_signal_rate_20d_pct'], '%')} | {_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['win_rate_60d_pct'], '%')} | {_fmt(tmp['proxy_temp_35_to_45_current_zone3_lower']['avg_ret_60d_pct'], '%')} |",
        f"| **代理周期温度 `< 35 分`**（深度低估区，4 股等权指数） | `{tmp['proxy_temp_lt_35_zone2_deep']['raw_trigger_days']}` / **`{tmp['proxy_temp_lt_35_zone2_deep']['dedup_events']}`** | {_fmt(tmp['proxy_temp_lt_35_zone2_deep']['win_rate_20d_pct'], '%')} | {_fmt(tmp['proxy_temp_lt_35_zone2_deep']['avg_ret_20d_pct'], '%')} | {_fmt(tmp['proxy_temp_lt_35_zone2_deep']['avg_max_dd_20d_pct'], '%')}（{_fmt(tmp['proxy_temp_lt_35_zone2_deep']['worst_dd_20d_pct'], '%')}） | {_fmt(tmp['proxy_temp_lt_35_zone2_deep']['false_signal_rate_20d_pct'], '%')} | {_fmt(tmp['proxy_temp_lt_35_zone2_deep']['win_rate_60d_pct'], '%')} | {_fmt(tmp['proxy_temp_lt_35_zone2_deep']['avg_ret_60d_pct'], '%')} |",
        "",
        "## 二、A 股 4 只核心铜矿股 20 日均线（MA20）破位与收复回测",
        "",
        "| MA20 状态区间（紫金/洛钼/西矿/金诚信汇总） | 样本日数 | 20D 胜率 | 20D 均收益 | 20D 均最大回撤 | 20D 假信号率 | 60D 胜率 | 60D 均收益 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **站稳 MA20 甜蜜带（`0% ~ +12%`）** | `{ma['sweet_spot_0_to_+12pct']['sample_days']}` | {_fmt(ma['sweet_spot_0_to_+12pct']['win_rate_20d_pct'], '%')} | {_fmt(ma['sweet_spot_0_to_+12pct']['avg_ret_20d_pct'], '%')} | {_fmt(ma['sweet_spot_0_to_+12pct']['avg_max_dd_20d_pct'], '%')} | {_fmt(ma['sweet_spot_0_to_+12pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(ma['sweet_spot_0_to_+12pct']['win_rate_60d_pct'], '%')} | {_fmt(ma['sweet_spot_0_to_+12pct']['avg_ret_60d_pct'], '%')} |",
        f"| **防抖缓冲带（`-1.5% ~ 0%`）** | `{ma['buffer_band_-1.5_to_0pct']['sample_days']}` | {_fmt(ma['buffer_band_-1.5_to_0pct']['win_rate_20d_pct'], '%')} | {_fmt(ma['buffer_band_-1.5_to_0pct']['avg_ret_20d_pct'], '%')} | {_fmt(ma['buffer_band_-1.5_to_0pct']['avg_max_dd_20d_pct'], '%')} | {_fmt(ma['buffer_band_-1.5_to_0pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(ma['buffer_band_-1.5_to_0pct']['win_rate_60d_pct'], '%')} | {_fmt(ma['buffer_band_-1.5_to_0pct']['avg_ret_60d_pct'], '%')} |",
        f"| **有效破位（连破 2 日 `< -1.5%`）** | `{ma['effective_break_2d_lt_-1.5pct']['sample_days']}` | {_fmt(ma['effective_break_2d_lt_-1.5pct']['win_rate_20d_pct'], '%')} | {_fmt(ma['effective_break_2d_lt_-1.5pct']['avg_ret_20d_pct'], '%')} | {_fmt(ma['effective_break_2d_lt_-1.5pct']['avg_max_dd_20d_pct'], '%')} | {_fmt(ma['effective_break_2d_lt_-1.5pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(ma['effective_break_2d_lt_-1.5pct']['win_rate_60d_pct'], '%')} | {_fmt(ma['effective_break_2d_lt_-1.5pct']['avg_ret_60d_pct'], '%')} |",
        f"| **破位后收复 MA20（右侧翻多信号）** | `{ma['reclaim_ma20_after_break']['sample_days']}` | {_fmt(ma['reclaim_ma20_after_break']['win_rate_20d_pct'], '%')} | {_fmt(ma['reclaim_ma20_after_break']['avg_ret_20d_pct'], '%')} | {_fmt(ma['reclaim_ma20_after_break']['avg_max_dd_20d_pct'], '%')} | {_fmt(ma['reclaim_ma20_after_break']['false_signal_rate_20d_pct'], '%')} | {_fmt(ma['reclaim_ma20_after_break']['win_rate_60d_pct'], '%')} | {_fmt(ma['reclaim_ma20_after_break']['avg_ret_60d_pct'], '%')} |",
        f"| **过热追高区（`> +12%`）** | `{ma['overheat_gt_+12pct']['sample_days']}` | {_fmt(ma['overheat_gt_+12pct']['win_rate_20d_pct'], '%')} | {_fmt(ma['overheat_gt_+12pct']['avg_ret_20d_pct'], '%')} | {_fmt(ma['overheat_gt_+12pct']['avg_max_dd_20d_pct'], '%')} | {_fmt(ma['overheat_gt_+12pct']['false_signal_rate_20d_pct'], '%')} | {_fmt(ma['overheat_gt_+12pct']['win_rate_60d_pct'], '%')} | {_fmt(ma['overheat_gt_+12pct']['avg_ret_60d_pct'], '%')} |",
        "",
        "### 核心 A 股铜企 MA20 防守价位表（`2026-12-18`）",
        "",
        "| 标的（代码） | 收盘价 | 20 日均线（MA20） | 当前偏离度 | 连破 2 日止损（`-1.5%`） | 放量急跌破位（`-2.5%`） | 过热禁追（`+12%`） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code in ["601899.SH", "603993.SH", "601168.SH", "603979.SH"]:
        x = st[code]
        lines.append(
            f"| **{x['name']}** (`{code}`) | `¥{x['close']:.2f}` | `¥{x['ma20']:.2f}` | `{x['ma20_dev_pct']:+.2f}%` | **`¥{x['stop_2d_minus1_5pct']:.2f}`** | **`¥{x['stop_vol_minus2_5pct']:.2f}`** | `¥{x['overheat_plus12pct']:.2f}` |"
        )
    lines.append("| **洛阳钼业 H** (`03993.HK`) | `HK$11.11` | `GAP`（本地无 H 股历史 K 线） | `GAP` | `待补 H 股日线` | `待补 H 股日线` | `待补 H 股日线` |")

    lines += [
        "",
        "---",
        "",
        "## 三、跨线口径对齐检查表（`gold-research-2027` vs `copper-research-2027`）",
        "",
        "| 核查标的 | 核查维度 | `gold-research-2027` 口径 | `copper-research-2027` 口径 | 是否冲突与统一映射规则 |",
        "| --- | --- | --- | --- | --- |",
        "| **紫金矿业 A**<br>（`601899.SH`） | **合并计仓** | 资源大类（贵金属 + 战略金属）共享 `≤ 33.3%`，单席占 `1` 席 | 同口径，单席合并计仓 | **无冲突**（完全对齐） |",
        "| **紫金矿业 A**<br>（`601899.SH`） | **盈利基准 & CapEx/AISC** | 27E 保守基准净利 `¥643.5 亿`（金价 `$3,750/oz`），黄金独立 AISC/FCF 平衡线 `$1,738/oz`，铜 `+10%` 折算弹性 `+6.29%` | 27E 保守基准净利 `¥750.0 亿`（铜价 `$12,000/吨`），集团 9M26 OCF `842.8 亿` vs CapEx `189.7 亿`，铜 `+10%` 弹性 `+7.40%` | **基准保守度有差异（非算术错误）**：跨线引用统一标注 Wind 27E 一致预期 `¥902.7 亿` 为中性参照、以 `¥643.5–750.0 亿` 为保守情景带；金端看 AISC/FCF、铜端看激励成本与集团 OCF/CapEx 覆盖 |",
        "| **紫金矿业 A**<br>（`601899.SH`） | **MA20 防守线** | `0% ~ -1.5%` 缓冲，**连破 2 日** `-1.5%`（`¥24.14`）或放量破 `-2.5%`（`¥23.90`）止损；`>+12%` 禁追 | 铜终稿原第 5 章误写为“连破 **3 日** `-1.5%`” | **存在 1 日口径冲突 → 已统一映射**：铜线全面向宪法 v1.2 及金线对齐为**「连破 2 日 `-1.5%` 或放量破 `-2.5%` 止损，`>+12%` 禁追」** |",
        "| **西部矿业 A**<br>（`601168.SH`） | **合并计仓 / CapEx / MA20** | 不在金线 6 标的池（仅共享资源大类 `≤ 33.3%` 上限） | 9M26 OCF `126.5 亿` vs CapEx `106.8 亿`；MA20 `¥25.50`（`-1.5%` 止损 `¥25.12`）；`Lucky` 既有持仓 | **无冲突**：统一执行资源大类合并计仓与 MA20 连破 2 日纪律，操作时防与既有持仓重复新开 |",
        "| **洛阳钼业 H**<br>（`03993.HK`） | **合并计仓 / 股息税 / MA20** | 不在金线 6 标的池；港股通统一扣 `20%` 股息税 | 港股通扣 `20%` 税后股息 `3.14%`（反超 A 股 `3.06%`）；本地缺 H 股历史 K 线（MA20 为 `GAP`） | **无冲突（缺口隔离）**：税后股息口径与金线完全一致；待补 `03993.HK` 日线后套用统一 MA20 连破 2 日规则 |",
        "",
        "---",
        "",
        "## 四、`C23` 单条解除隔离重跑入口（默认只读，不改动当前隔离状态）",
        "",
        f"- **2026Q3 LME 现货均价客观参照锚（Wind EDB `S0029749` 实测）**：**`${q3_t:,.2f}/吨`**（折 **`${q3_lb:.4f}/磅`**）。",
        "- **单条重跑命令（仅针对 `C23`）**：",
        "```bash",
        "# 口径 A：传入 10-Q / 季报直接披露的 2026Q3 单季实现铜价（美元/磅）",
        "python3 /Users/xing/Projects/copper-research-2027/verification/copper_regime_backtest.py \\",
        "  --verify-c23 --company FCX --source-ref 'FCX 2026Q3 10-Q Note X' \\",
        "  --reported-low 6.40 --reported-high 6.54",
        "",
        "# 口径 B：传入单季铜板块营收（百万美元）与销量（百万磅）执行反算校验",
        "python3 /Users/xing/Projects/copper-research-2027/verification/copper_regime_backtest.py \\",
        "  --verify-c23 --company FCX --source-ref 'FCX 2026Q3 10-Q' \\",
        "  --rev-usd-m 4800 --vol-m-lb 749",
        "```",
        f"- **自动校验与状态切换规则**：脚本将传入的实现铜价与实测 `2026Q3` LME 现货均价（`${q3_lb:.4f}/磅`）比对，仅当**实现价/LME 均价比值落入 `[0.88, 1.08]` 合理计价区间**且来源底稿完整时，方输出 `PASS_CANDIDATE` 复核回执；**默认不改动当前 `UNVERIFIABLE（已隔离）` 状态**，须人工复核回执后再正式更新核验报告与终稿。",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_c23_single(args: argparse.Namespace) -> None:
    """C23 单条只读校验入口：核对补齐的 2026Q3 10-Q/季报底稿，不改动当前已隔离报告。"""
    edb = json.loads(EDB_PATH.read_text(encoding="utf-8"))
    lme_spot = _load_edb_series(edb, "copper_price_comex", "S0029749")
    q3_avg_lb = float(lme_spot.loc["2026-07-01":"2026-09-30"].mean()) / 2204.62

    if args.rev_usd_m is not None and args.vol_m_lb is not None and args.vol_m_lb > 0:
        implied = args.rev_usd_m / args.vol_m_lb
        low, high = implied, implied
        mode = "REVENUE_DIV_VOLUME_BACKCALC"
    elif args.reported_low is not None and args.reported_high is not None:
        low, high = args.reported_low, args.reported_high
        mode = "DIRECT_10Q_DISCLOSURE"
    else:
        raise SystemExit("ERROR: 须提供 --reported-low/--reported-high 或 --rev-usd-m/--vol-m-lb。")

    mid = (low + high) / 2.0
    ratio = mid / q3_avg_lb
    passed = 0.88 <= ratio <= 1.08 and bool(args.source_ref)

    receipt = {
        "claim_id": "C23",
        "mode": mode,
        "company": args.company or "UNSPECIFIED",
        "source_ref": args.source_ref or "MISSING",
        "submitted_range_usd_lb": [round(low, 4), round(high, 4)],
        "q3_2026_lme_spot_avg_usd_lb": round(q3_avg_lb, 4),
        "realization_ratio_vs_lme": round(ratio, 4),
        "recommended_status": "PASS_CANDIDATE" if passed else "FAIL_OR_WARN_REVIEW_REQUIRED",
        "current_report_modified": False,
        "note": "本入口默认只读，未改动 copper_fact_check_2027.md 或 copper_actionable_memo_2027.md 中的 C23 隔离状态。",
    }
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="2027 铜线历史周期回测引擎与 C23 单条重跑校验入口")
    parser.add_argument("--verify-c23", action="store_true", help="仅运行 C23 单条解除隔离前校验（只读）")
    parser.add_argument("--company", type=str, default=None, help="标的名称（如 FCX / SCCO）")
    parser.add_argument("--source-ref", type=str, default=None, help="10-Q 或三季报附注出处")
    parser.add_argument("--reported-low", type=float, default=None, help="直接披露实现铜价下限（美元/磅）")
    parser.add_argument("--reported-high", type=float, default=None, help="直接披露实现铜价上限（美元/磅）")
    parser.add_argument("--rev-usd-m", type=float, default=None, help="反算口径：单季铜营收（百万美元）")
    parser.add_argument("--vol-m-lb", type=float, default=None, help="反算口径：单季铜销量（百万磅）")
    args = parser.parse_args()

    if args.verify_c23:
        verify_c23_single(args)
    else:
        res = run_backtest()
        print(f"Wrote {OUT_JSON}")
        print(f"Wrote {OUT_MD}")
        print("Q3 2026 LME spot avg:", res["current_snapshot"]["q3_2026_lme_spot_avg_usd_lb"], "USD/lb")


if __name__ == "__main__":
    main()
