#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2027 铜产业深度研究 v2.0 升级主计算引擎：
  1. 12 年（2015–2026）跨周期 MA20 纪律与多轮熊市压力测试（含 03993.HK 洛阳钼业 H 股缺口补齐）；
  2. 12 年跨市场领先-滞后检验（FCX vs COMEX 铜 vs A 股铜矿股指数）；
  3. 12 年 A/H 溢价均值回归分位带（紫金矿业、洛阳钼业、江西铜业）；
  4. 12 年宏观双锚（DXY 相对 MA20 × 10Y 美债趋势）对铜矿股胜率与回撤的实证分流；
  5. 6 标的 2027E 隐含铜价（Implied Copper Price）与自由现金流（FCF）盈亏平衡铜价矩阵（严格隔离 ACTUAL 与 FORECAST_ASSUMPTION）。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
HIST_DIR = SCRIPT_DIR / "history_10y"
SENS_PATH = SCRIPT_DIR / "copper_sensitivity_results.json"
VAULT_DIR = Path("/Users/xing/Projects/MarketDataVault")

OUT_JSON = SCRIPT_DIR / "copper_v2_upgrade_results.json"
OUT_MD = SCRIPT_DIR / "copper_v2_upgrade_report.md"

USD_CNY = 6.7030
HKD_CNY = 0.8556
LB_PER_TONNE = 2204.62


def _load_ycsv(safe_sym: str) -> pd.DataFrame:
    df = pd.read_csv(HIST_DIR / f"{safe_sym}.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    return df


def run_ma20_12y() -> Dict[str, Any]:
    """12 年（2015–2026）跨周期 MA20 纪律回测：A 股 4 核心 + 洛阳钼业 H 股 + FCX。"""
    groups = {
        "a_core4_12y": ["601899.SS", "603993.SS", "601168.SS", "603979.SS"],
        "hk_cmoc_12y": ["3993.HK"],
        "us_fcx_12y": ["FCX"],
    }
    sub_periods = [
        ("full_2015_2026", "2015-01-01", "2026-12-31"),
        ("bear_2015_2016", "2015-06-01", "2016-12-31"),
        ("tradewar_2018_2019", "2018-01-01", "2019-12-31"),
        ("fed_hike_2022_2023", "2022-01-01", "2023-12-31"),
        ("bull_2024_2026", "2024-01-01", "2026-12-31"),
    ]

    out: Dict[str, Any] = {"groups": {}, "hk_ma20_levels": {}}

    for gname, syms in groups.items():
        buckets: Dict[str, List[Tuple[float, float, Optional[float], Optional[float]]]] = {
            "sweet_spot_0_to_+12pct": [],
            "buffer_band_-1.5_to_0pct": [],
            "effective_break_2d_lt_-1.5pct": [],
            "reclaim_ma20_after_break": [],
            "overheat_gt_+12pct": [],
        }
        period_sweet_vs_break: Dict[str, Dict[str, Any]] = {}

        for sym in syms:
            df = _load_ycsv(sym)
            # 使用 AdjClose 计算收益率与 MA20 偏离度，消除分红送转跳空干扰
            px = df["AdjClose"].dropna()
            ma20 = px.rolling(20).mean()
            dev = (px / ma20 - 1.0) * 100.0
            valid = pd.DataFrame({"px": px, "dev": dev}).dropna()
            c = valid["px"].values
            d = valid["dev"]
            below_15 = d < -1.5
            eff_break = below_15 & below_15.shift(1, fill_value=False)
            reclaim = (d >= 0.0) & (d.shift(1) < 0.0) & (d.rolling(10).min().shift(1) < -1.5)

            masks = {
                "sweet_spot_0_to_+12pct": (d >= 0.0) & (d <= 12.0),
                "buffer_band_-1.5_to_0pct": (d >= -1.5) & (d < 0.0),
                "effective_break_2d_lt_-1.5pct": eff_break,
                "reclaim_ma20_after_break": reclaim,
                "overheat_gt_+12pct": d > 12.0,
            }
            for bname, m in masks.items():
                for i in np.where(m.values)[0]:
                    if i + 20 < len(c):
                        r20 = (c[i + 20] / c[i] - 1.0) * 100.0
                        dd20 = (np.min(c[i + 1 : i + 21]) / c[i] - 1.0) * 100.0
                        r60 = (c[i + 60] / c[i] - 1.0) * 100.0 if i + 60 < len(c) else None
                        dd60 = (np.min(c[i + 1 : i + 61]) / c[i] - 1.0) * 100.0 if i + 60 < len(c) else None
                        buckets[bname].append((r20, dd20, r60, dd60))

            # 分阶段统计（仅对 A 股 4 核心）
            if gname == "a_core4_12y":
                for pname, ps, pe in sub_periods:
                    sub = valid.loc[ps:pe]
                    if len(sub) < 40:
                        continue
                    sc = sub["px"].values
                    sd = sub["dev"]
                    sb = (sd < -1.5) & (sd < -1.5).shift(1, fill_value=False)
                    ss = (sd >= 0.0) & (sd <= 12.0)
                    slot = period_sweet_vs_break.setdefault(pname, {"sweet_r20": [], "break_r20": [], "break_dd20": []})
                    for i in np.where(ss.values)[0]:
                        if i + 20 < len(sc):
                            slot["sweet_r20"].append((sc[i + 20] / sc[i] - 1.0) * 100.0)
                    for i in np.where(sb.values)[0]:
                        if i + 20 < len(sc):
                            slot["break_r20"].append((sc[i + 20] / sc[i] - 1.0) * 100.0)
                            slot["break_dd20"].append((np.min(sc[i + 1 : i + 21]) / sc[i] - 1.0) * 100.0)

        g_res: Dict[str, Any] = {}
        for bname, rows in buckets.items():
            r20s = [x[0] for x in rows]
            dd20s = [x[1] for x in rows]
            r60s = [x[2] for x in rows if x[2] is not None]
            g_res[bname] = {
                "sample_days": len(rows),
                "win_rate_20d_pct": round(float(np.mean([x > 0 for x in r20s]) * 100.0), 1) if r20s else None,
                "avg_ret_20d_pct": round(float(np.mean(r20s)), 2) if r20s else None,
                "avg_max_dd_20d_pct": round(float(np.mean(dd20s)), 2) if dd20s else None,
                "win_rate_60d_pct": round(float(np.mean([x > 0 for x in r60s]) * 100.0), 1) if r60s else None,
                "avg_ret_60d_pct": round(float(np.mean(r60s)), 2) if r60s else None,
            }
        if period_sweet_vs_break:
            g_res["by_cycle_regime"] = {
                pname: {
                    "sweet_n": len(v["sweet_r20"]),
                    "sweet_win20_pct": round(float(np.mean([x > 0 for x in v["sweet_r20"]]) * 100.0), 1) if v["sweet_r20"] else None,
                    "sweet_avg20_pct": round(float(np.mean(v["sweet_r20"])), 2) if v["sweet_r20"] else None,
                    "break_n": len(v["break_r20"]),
                    "break_win20_pct": round(float(np.mean([x > 0 for x in v["break_r20"]]) * 100.0), 1) if v["break_r20"] else None,
                    "break_avg20_pct": round(float(np.mean(v["break_r20"])), 2) if v["break_r20"] else None,
                    "break_avg_dd20_pct": round(float(np.mean(v["break_dd20"])), 2) if v["break_dd20"] else None,
                }
                for pname, v in period_sweet_vs_break.items()
            }
        out["groups"][gname] = g_res

    # 补齐港股实时 MA20 防守价（彻底关闭 03993.HK 缺口）
    for sym, label in [("3993.HK", "洛阳钼业H"), ("2899.HK", "紫金矿业H"), ("0358.HK", "江西铜业H")]:
        df = _load_ycsv(sym)
        c = df["Close"].dropna()
        ma20 = float(c.rolling(20).mean().iloc[-1])
        last = float(c.iloc[-1])
        out["hk_ma20_levels"][sym] = {
            "name": label,
            "as_of": c.index[-1].strftime("%Y-%m-%d"),
            "close_hkd": round(last, 2),
            "ma20_hkd": round(ma20, 2),
            "ma20_dev_pct": round((last / ma20 - 1.0) * 100.0, 2),
            "stop_2d_minus1_5pct_hkd": round(ma20 * 0.985, 2),
            "stop_vol_minus2_5pct_hkd": round(ma20 * 0.975, 2),
            "overheat_plus12pct_hkd": round(ma20 * 1.12, 2),
        }

    return out


def run_ah_premium_12y() -> Dict[str, Any]:
    """12 年（2015–2026）A/H 溢价历史分位带（以固定最新即期汇率 0.8556 近似，显式注明历史汇率波动误差）。"""
    pairs = [
        ("紫金矿业", "601899.SS", "2899.HK"),
        ("洛阳钼业", "603993.SS", "3993.HK"),
        ("江西铜业", "600362.SS", "0358.HK"),
    ]
    res: Dict[str, Any] = {"fx_assumption": HKD_CNY, "note": "使用未复权收盘价与统一参考汇率 0.8556 估算 12 年溢价分布（历史汇率区间约 0.80–0.93，仅作长期分位参考）", "pairs": {}}
    for name, a_sym, h_sym in pairs:
        a_c = _load_ycsv(a_sym)["Close"].dropna()
        h_c = _load_ycsv(h_sym)["Close"].dropna()
        joined = pd.DataFrame({"a": a_c, "h": h_c}).dropna()
        prem = (joined["a"] / (joined["h"] * HKD_CNY) - 1.0) * 100.0
        cur = float(prem.iloc[-1])
        pct_rank = float((prem <= cur).mean() * 100.0)
        res["pairs"][name] = {
            "start": joined.index[0].strftime("%Y-%m-%d"),
            "end": joined.index[-1].strftime("%Y-%m-%d"),
            "days": len(joined),
            "current_premium_pct": round(cur, 2),
            "pct_rank_12y": round(pct_rank, 1),
            "p25_pct": round(float(prem.quantile(0.25)), 2),
            "median_pct": round(float(prem.median()), 2),
            "p75_pct": round(float(prem.quantile(0.75)), 2),
            "min_pct": round(float(prem.min()), 2),
            "max_pct": round(float(prem.max()), 2),
        }
    return res


def run_lead_lag_and_macro_12y() -> Dict[str, Any]:
    """12 年跨市场领先-滞后相关性（FCX vs COMEX 铜 vs A 股铜矿）+ 宏观双锚（DXY × 10Y美债）分流回测。"""
    fcx = _load_ycsv("FCX")["AdjClose"].dropna()
    hg = _load_ycsv("HG_F")["Close"].dropna()
    dxy = _load_ycsv("DX-Y.NYB")["Close"].dropna()
    tnx = _load_ycsv("IDX_TNX")["Close"].dropna()
    zijin = _load_ycsv("601899.SS")["AdjClose"].dropna()
    cmoc = _load_ycsv("603993.SS")["AdjClose"].dropna()
    west = _load_ycsv("601168.SS")["AdjClose"].dropna()
    jchx = _load_ycsv("603979.SS")["AdjClose"].dropna()

    # 1. Lead-Lag: 20日滚动收益率相关性，检验 FCX 领先 HG=F / A股铜矿的 lag = -20..+40 日
    df = pd.DataFrame({"fcx": fcx, "hg": hg, "zijin": zijin, "cmoc": cmoc}).ffill().dropna()
    r_fcx = df["fcx"].pct_change(20)
    r_hg = df["hg"].pct_change(20)
    r_ac = (df["zijin"].pct_change(20) + df["cmoc"].pct_change(20)) / 2.0

    lead_lag = {}
    for lag in [-20, 0, 10, 20, 30, 40]:
        # lag > 0 表示 FCX(t) 领先 目标(t + lag)
        c_hg = r_fcx.corr(r_hg.shift(-lag))
        c_ac = r_fcx.corr(r_ac.shift(-lag))
        lead_lag[f"fcx_leads_{lag}d"] = {
            "corr_with_comex_cu": round(float(c_hg), 3),
            "corr_with_ashare_cu": round(float(c_ac), 3),
        }

    # 2. 12 年宏观双锚分流（DXY 相对 MA20 × 10Y 美债 20D 变化）对 A 股 4 铜矿等权指数 20D/60D 表现
    a_panel = pd.DataFrame({"z": zijin, "c": cmoc, "w": west, "j": jchx}).dropna()
    a_idx = (a_panel / a_panel.iloc[0]).mean(axis=1) * 100.0
    m_df = pd.DataFrame({"a_idx": a_idx, "dxy": dxy, "tnx": tnx, "hg": hg}).ffill().dropna()
    m_df["dxy_below_ma20"] = m_df["dxy"] < m_df["dxy"].rolling(20).mean()
    m_df["tnx_down_20d"] = m_df["tnx"].diff(20) < 0
    m_df["r20"] = (m_df["a_idx"].shift(-20) / m_df["a_idx"] - 1.0) * 100.0
    m_df["r60"] = (m_df["a_idx"].shift(-60) / m_df["a_idx"] - 1.0) * 100.0

    regimes = {
        "both_tailwind_dxy_down_tnx_down": m_df["dxy_below_ma20"] & m_df["tnx_down_20d"],
        "dxy_weak_only": m_df["dxy_below_ma20"] & (~m_df["tnx_down_20d"]),
        "tnx_down_only": (~m_df["dxy_below_ma20"]) & m_df["tnx_down_20d"],
        "both_headwind_dxy_strong_tnx_up_CURRENT": (~m_df["dxy_below_ma20"]) & (~m_df["tnx_down_20d"]),
    }
    macro_res = {}
    for rname, mask in regimes.items():
        sub = m_df[mask].dropna(subset=["r20"])
        sub60 = m_df[mask].dropna(subset=["r60"])
        macro_res[rname] = {
            "days": len(sub),
            "win20_pct": round(float((sub["r20"] > 0).mean() * 100.0), 1),
            "avg_r20_pct": round(float(sub["r20"].mean()), 2),
            "win60_pct": round(float((sub60["r60"] > 0).mean() * 100.0), 1),
            "avg_r60_pct": round(float(sub60["r60"].mean()), 2),
        }

    # 3. 20D / 60D / YTD 铜价剪刀差（相对 COMEX 铜 HG=F）
    ytd_start = "2026-01-01"
    hg_ytd = (hg.iloc[-1] / hg.loc[ytd_start:].iloc[0] - 1.0) * 100.0
    hg_20d = (hg.iloc[-1] / hg.iloc[-21] - 1.0) * 100.0
    hg_60d = (hg.iloc[-1] / hg.iloc[-61] - 1.0) * 100.0

    scissors = {"benchmark_comex_hg": {"chg_20d_pct": round(float(hg_20d), 2), "chg_60d_pct": round(float(hg_60d), 2), "chg_ytd_pct": round(float(hg_ytd), 2)}, "equities": {}}
    for sym, label in [
        ("601899.SS", "紫金矿业A"), ("2899.HK", "紫金矿业H"),
        ("603993.SS", "洛阳钼业A"), ("3993.HK", "洛阳钼业H"),
        ("601168.SS", "西部矿业A"), ("603979.SS", "金诚信A"),
        ("000630.SZ", "铜陵有色A"), ("FCX", "自由港FCX"),
    ]:
        s = _load_ycsv(sym)["AdjClose"].dropna()
        c20 = (s.iloc[-1] / s.iloc[-21] - 1.0) * 100.0
        c60 = (s.iloc[-1] / s.iloc[-61] - 1.0) * 100.0
        cytd = (s.iloc[-1] / s.loc[ytd_start:].iloc[0] - 1.0) * 100.0
        scissors["equities"][label] = {
            "chg_20d_pct": round(float(c20), 2),
            "scissor_20d_pct": round(float(c20 - hg_20d), 2),
            "chg_60d_pct": round(float(c60), 2),
            "scissor_60d_pct": round(float(c60 - hg_60d), 2),
            "chg_ytd_pct": round(float(cytd), 2),
            "scissor_ytd_pct": round(float(cytd - hg_ytd), 2),
        }

    return {"lead_lag": lead_lag, "macro_dual_anchor_12y": macro_res, "scissors_vs_comex": scissors}


def run_implied_copper_and_fcf_model() -> Dict[str, Any]:
    """
    6 标的 2027E 隐含铜价（Implied Copper Price）与自由现金流（FCF）盈亏平衡铜价矩阵（FORECAST_ASSUMPTION）。
    数学模型（与 copper_sensitivity.py 100% 参数同源）：
      - 基准铜价 P0 = $12,000/吨（不含税 RMB 80,436 元/吨）；
      - 每变动 ΔP（美元/吨），单家公司归母净利增量：
          ΔNP(亿元) = equity_cu_kt * (ΔP * USD_CNY) / 10000 * realization_factor * (1 - eff_tax_rate)
      - 给定合理目标 PE（target_pe），当前市值（mktcap_yi）隐含目标净利 NP_req = mktcap_yi / target_pe；
      - 反解 2027E 隐含铜价：P_implied = P0 + (NP_req - base_np_2027e_yi) / slope_np_per_usd_t；
      - 自由现金流（FCF）盈亏平衡铜价：
          锚定 9M26 年化经营现金流（OCF_ann）与年化资本开支（CapEx_ann），在基准铜价 P0 下，
          FCF_base = OCF_ann - CapEx_ann（亿元），当铜价变动 ΔP 时，税后经营现金流近似变动 ΔOCF ≈ ΔNP / parent_share（保守取 ΔOCF ≈ ΔNP，不放大少数股东现金流），
          故 FCF = 0 对应的盈亏平衡铜价：P_fcf_be = P0 - FCF_base / slope_np_per_usd_t。
    """
    sens = json.loads(SENS_PATH.read_text(encoding="utf-8"))
    f220 = json.loads((VAULT_DIR / "wind_vault" / "fundamentals_220.json").read_text(encoding="utf-8"))
    f220_items = f220.get("items", f220.get("data", f220))

    p0 = sens["assumptions"]["base_lme_copper_usd_t"]  # 12000.0
    realization = sens["assumptions"]["realization_factor"]  # 0.92

    # 目标合理周期中枢 PE（显式标注为买方模型假设）与纯 H 股折算总市值（总股本 × H 股价 × HKDCNY，剔除 Wind 混合市值口径偏差）
    model_specs = {
        "紫金矿业": {"target_pe_a": 12.0, "target_pe_h": 10.0, "h_mktcap_rmb_yi": round(6655.1 / 1.1688, 1), "code_f220": "601899.SH"},
        "洛阳钼业": {"target_pe_a": 11.0, "target_pe_h": 9.0, "h_mktcap_rmb_yi": round(2681.3 / 1.3182, 1), "code_f220": "603993.SH"},
        "西部矿业": {"target_pe_a": 11.0, "target_pe_h": None, "h_mktcap_rmb_yi": None, "code_f220": "601168.SH"},
        "金诚信": {"target_pe_a": 12.0, "target_pe_h": None, "h_mktcap_rmb_yi": None, "code_f220": "603979.SH"},
        "铜陵有色": {"target_pe_a": 11.0, "target_pe_h": None, "h_mktcap_rmb_yi": None, "code_f220": "000630.SZ"},
        "自由港迈克墨伦 (FCX)": {"target_pe_a": 14.0, "target_pe_h": None, "h_mktcap_rmb_yi": None, "code_f220": None},
    }

    rows = []
    for c in sens["companies"]:
        name = c["name"]
        sp = model_specs[name]
        # 铜价每涨 $1,000/吨 对归母净利增量（亿元）
        slope_per_1000 = c["equity_cu_kt_2027e"] * (1000.0 * USD_CNY) / 10000.0 * realization * (1.0 - c["eff_tax_rate"])
        slope_per_1 = slope_per_1000 / 1000.0

        # A 股（或美股）隐含铜价
        np_req_a = c["a_mktcap_yi"] / sp["target_pe_a"]
        implied_a_t = p0 + (np_req_a - c["base_np_2027e_yi"]) / slope_per_1
        implied_a_lb = implied_a_t / LB_PER_TONNE

        # H 股隐含铜价（若有）
        implied_h_t = None
        implied_h_lb = None
        if sp["target_pe_h"] and sp["h_mktcap_rmb_yi"]:
            np_req_h = sp["h_mktcap_rmb_yi"] / sp["target_pe_h"]
            implied_h_t = p0 + (np_req_h - c["base_np_2027e_yi"]) / slope_per_1
            implied_h_lb = implied_h_t / LB_PER_TONNE

        # FCF 盈亏平衡铜价（锚定 9M26 年化 OCF & CapEx）
        fcf_be_t = None
        fcf_be_lb = None
        ocf_ann = None
        capex_ann = None
        fcf_note = "锚定9M26年化OCF与CapEx"
        if sp["code_f220"] and sp["code_f220"] in f220_items:
            fi = f220_items[sp["code_f220"]]
            ocf_9m = fi.get("ocf_26q3_yi")
            capex_9m = fi.get("capex_26q3_yi")
            if ocf_9m is not None and capex_9m is not None:
                ocf_ann = round(ocf_9m * 4.0 / 3.0, 1)
                capex_ann = round(capex_9m * 4.0 / 3.0, 1)
                fcf_base = ocf_ann - capex_ann
                # 注：9M26 铜价均价高于 $12,000，若保守下修基准 FCF 15% 以反映铜价从 2026 高点回落至 $12,000
                fcf_adj = fcf_base * 0.85 if fcf_base > 0 else fcf_base
                raw_be = p0 - fcf_adj / slope_per_1
                if ocf_9m < 0:
                    fcf_be_t = round(raw_be, 0)
                    fcf_be_lb = round(raw_be / LB_PER_TONNE, 2)
                    fcf_note = "9M26 OCF已为负，负TC下冶炼失血推高FCF平衡线远超现价"
                else:
                    # 最低物理底限不低于 $3,500（多金属紫金由黄金现金流覆盖全集团CapEx，标注“多金属覆盖”）
                    if raw_be < 3500:
                        fcf_be_t = None
                        fcf_be_lb = None
                        fcf_note = f"极安全（9M26年化FCF≈¥{fcf_base:.0f}亿，黄金等非铜现金流已足以覆盖全集团CapEx）"
                    else:
                        fcf_be_t = round(raw_be, 0)
                        fcf_be_lb = round(raw_be / LB_PER_TONNE, 2)
        else:
            fcf_note = "UNVERIFIABLE（本地无FCX 9M26结构化OCF/CapEx明细）"

        rows.append({
            "name": name,
            "code_a": c["code_a"],
            "code_h": c["code_h"],
            "base_np_2027e_yi": c["base_np_2027e_yi"],
            "slope_np_per_1000usd_yi": round(slope_per_1000, 2),
            "target_pe_a": sp["target_pe_a"],
            "implied_copper_a_usd_t": round(implied_a_t, 0),
            "implied_copper_a_usd_lb": round(implied_a_lb, 2),
            "vs_spot_a_pct": round((implied_a_t / 11866.0 - 1.0) * 100.0, 1),
            "target_pe_h": sp["target_pe_h"],
            "implied_copper_h_usd_t": round(implied_h_t, 0) if implied_h_t is not None else None,
            "implied_copper_h_usd_lb": round(implied_h_lb, 2) if implied_h_lb is not None else None,
            "vs_spot_h_pct": round((implied_h_t / 11866.0 - 1.0) * 100.0, 1) if implied_h_t is not None else None,
            "ocf_9m26_ann_yi": ocf_ann,
            "capex_9m26_ann_yi": capex_ann,
            "fcf_breakeven_usd_t": fcf_be_t,
            "fcf_breakeven_usd_lb": fcf_be_lb,
            "fcf_note": fcf_note,
        })

    return {
        "base_lme_copper_usd_t": p0,
        "spot_lme_20261218_usd_t": 11866.0,
        "companies": rows,
    }


def write_report(res: Dict[str, Any]) -> None:
    ma_a = res["ma20_12y"]["groups"]["a_core4_12y"]
    ma_hk = res["ma20_12y"]["groups"]["hk_cmoc_12y"]
    hk_lv = res["ma20_12y"]["hk_ma20_levels"]
    ah = res["ah_premium_12y"]["pairs"]
    ll = res["lead_lag_and_macro_12y"]["lead_lag"]
    mac = res["lead_lag_and_macro_12y"]["macro_dual_anchor_12y"]
    imp = res["implied_copper_and_fcf"]["companies"]

    lines = [
        "# 2027 铜产业深度研究 v2.0 — 12 年跨周期回测与隐含铜价定价核验报告（`copper_v2_upgrade_report.md`）",
        "",
        f"- **运行时间**：`{res['generated_at']}`",
        f"- **数据覆盖**：Yahoo Finance `2015-01-01 ~ 2026-12-18`（16 个跨市场核心标的，近 12 年日线）+ `MarketDataVault` 9M26 Wind 财报；",
        "- **剩余缺口显式隔离**：Wind `2015–2024-03` LME/SHFE 长周期期限结构接口超时返回空，保持标 `GAP` 严禁编造；`C23` 维持 `UNVERIFIABLE（已隔离）` 未改动。",
        "",
        "## 一、12 年（2015–2026）跨周期 MA20 纪律大样本验证（含 03993.HK 缺口补齐）",
        "",
        "| MA20 状态区间（A 股 4 核心铜矿股 12 年汇总） | 样本日数 | 20D 胜率 | 20D 均收益 | 20D 均最大回撤 | 60D 胜率 | 60D 均收益 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **站稳 MA20 甜蜜带（`0% ~ +12%`）** | `{ma_a['sweet_spot_0_to_+12pct']['sample_days']}` | **{ma_a['sweet_spot_0_to_+12pct']['win_rate_20d_pct']}%** | `+{ma_a['sweet_spot_0_to_+12pct']['avg_ret_20d_pct']}%` | `{ma_a['sweet_spot_0_to_+12pct']['avg_max_dd_20d_pct']}%` | **{ma_a['sweet_spot_0_to_+12pct']['win_rate_60d_pct']}%** | `+{ma_a['sweet_spot_0_to_+12pct']['avg_ret_60d_pct']}%` |",
        f"| **防抖缓冲带（`-1.5% ~ 0%`）** | `{ma_a['buffer_band_-1.5_to_0pct']['sample_days']}` | **{ma_a['buffer_band_-1.5_to_0pct']['win_rate_20d_pct']}%** | `{ma_a['buffer_band_-1.5_to_0pct']['avg_ret_20d_pct']:+.2f}%` | `{ma_a['buffer_band_-1.5_to_0pct']['avg_max_dd_20d_pct']}%` | {ma_a['buffer_band_-1.5_to_0pct']['win_rate_60d_pct']}% | `{ma_a['buffer_band_-1.5_to_0pct']['avg_ret_60d_pct']:+.2f}%` |",
        f"| **有效破位（连破 2 日 `< -1.5%`）** | `{ma_a['effective_break_2d_lt_-1.5pct']['sample_days']}` | **{ma_a['effective_break_2d_lt_-1.5pct']['win_rate_20d_pct']}%** | `{ma_a['effective_break_2d_lt_-1.5pct']['avg_ret_20d_pct']:+.2f}%` | `{ma_a['effective_break_2d_lt_-1.5pct']['avg_max_dd_20d_pct']}%` | {ma_a['effective_break_2d_lt_-1.5pct']['win_rate_60d_pct']}% | `{ma_a['effective_break_2d_lt_-1.5pct']['avg_ret_60d_pct']:+.2f}%` |",
        f"| **破位后收复 MA20（右侧翻多）** | `{ma_a['reclaim_ma20_after_break']['sample_days']}` | {ma_a['reclaim_ma20_after_break']['win_rate_20d_pct']}% | `{ma_a['reclaim_ma20_after_break']['avg_ret_20d_pct']:+.2f}%` | `{ma_a['reclaim_ma20_after_break']['avg_max_dd_20d_pct']}%` | {ma_a['reclaim_ma20_after_break']['win_rate_60d_pct']}% | `{ma_a['reclaim_ma20_after_break']['avg_ret_60d_pct']:+.2f}%` |",
        f"| **过热追高区（`> +12%`）** | `{ma_a['overheat_gt_+12pct']['sample_days']}` | {ma_a['overheat_gt_+12pct']['win_rate_20d_pct']}% | `{ma_a['overheat_gt_+12pct']['avg_ret_20d_pct']:+.2f}%` | `{ma_a['overheat_gt_+12pct']['avg_max_dd_20d_pct']}%` | {ma_a['overheat_gt_+12pct']['win_rate_60d_pct']}% | `{ma_a['overheat_gt_+12pct']['avg_ret_60d_pct']:+.2f}%` |",
        "",
        "### 港股实时 MA20 防守价（已彻底补齐 `03993.HK` 缺口，`2026-12-18`）",
        "",
        "| 港股标的（代码） | 收盘价（HKD） | 20 日均线（MA20） | 当前偏离度 | 连破 2 日止损（`-1.5%`） | 放量急跌（`-2.5%`） | 过热禁追（`+12%`） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sym in ["3993.HK", "2899.HK", "0358.HK"]:
        x = hk_lv[sym]
        lines.append(
            f"| **{x['name']}** (`{sym}`) | `HK${x['close_hkd']:.2f}` | `HK${x['ma20_hkd']:.2f}` | `{x['ma20_dev_pct']:+.2f}%` | **`HK${x['stop_2d_minus1_5pct_hkd']:.2f}`** | **`HK${x['stop_vol_minus2_5pct_hkd']:.2f}`** | `HK${x['overheat_plus12pct_hkd']:.2f}` |"
        )

    lines += [
        "",
        "## 二、12 年 A/H 溢价分位带 & 宏观双锚分流（DXY × 10Y 美债）",
        "",
        "| 标的 | 样本区间（交易日） | 当前 A/H 溢价 | 12 年历史分位 | 12 年 P25 / 中位数 / P75 | 买方定性 |",
        "| --- | :---: | ---: | ---: | :---: | --- |",
    ]
    for name, v in ah.items():
        lines.append(
            f"| **{name}** | `{v['start']} ~ {v['end']}` (`{v['days']}`) | **`+{v['current_premium_pct']}%`** | **`{v['pct_rank_12y']}%`** | `{v['p25_pct']}%` / `{v['median_pct']}%` / `{v['p75_pct']}%` | {'H股折价处于历史低位（A股相对占优）' if v['pct_rank_12y'] < 35 else 'H股折价具性价比'} |"
        )

    lines += [
        "",
        "### 12 年宏观双锚分流（A 股 4 核心铜矿股等权指数）",
        "",
        "| 宏观双锚象限（DXY 相对 MA20 × 10Y 美债 20D 趋势） | 样本日数 | 20D 胜率 | 20D 均收益 | 60D 胜率 | 60D 均收益 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **双顺风（DXY < MA20 且 10Y 下行）** | `{mac['both_tailwind_dxy_down_tnx_down']['days']}` | **{mac['both_tailwind_dxy_down_tnx_down']['win20_pct']}%** | `{mac['both_tailwind_dxy_down_tnx_down']['avg_r20_pct']:+.2f}%` | **{mac['both_tailwind_dxy_down_tnx_down']['win60_pct']}%** | `{mac['both_tailwind_dxy_down_tnx_down']['avg_r60_pct']:+.2f}%` |",
        f"| **弱美元单顺风（DXY < MA20，10Y 上行）** | `{mac['dxy_weak_only']['days']}` | **{mac['dxy_weak_only']['win20_pct']}%** | `{mac['dxy_weak_only']['avg_r20_pct']:+.2f}%` | **{mac['dxy_weak_only']['win60_pct']}%** | `{mac['dxy_weak_only']['avg_r60_pct']:+.2f}%` |",
        f"| **美债下行单顺风（DXY ≥ MA20，10Y 下行）** | `{mac['tnx_down_only']['days']}` | {mac['tnx_down_only']['win20_pct']}% | `{mac['tnx_down_only']['avg_r20_pct']:+.2f}%` | {mac['tnx_down_only']['win60_pct']}% | `{mac['tnx_down_only']['avg_r60_pct']:+.2f}%` |",
        f"| **双逆风（当前状态：DXY ≥ MA20 且 10Y 上行）** | `{mac['both_headwind_dxy_strong_tnx_up_CURRENT']['days']}` | **{mac['both_headwind_dxy_strong_tnx_up_CURRENT']['win20_pct']}%** | `{mac['both_headwind_dxy_strong_tnx_up_CURRENT']['avg_r20_pct']:+.2f}%` | {mac['both_headwind_dxy_strong_tnx_up_CURRENT']['win60_pct']}% | `{mac['both_headwind_dxy_strong_tnx_up_CURRENT']['avg_r60_pct']:+.2f}%` |",
        "",
        "## 三、6 标的 2027E 隐含铜价（Implied Copper Price）与 FCF 盈亏平衡线矩阵（`FORECAST_ASSUMPTION`）",
        "",
        "> 现价锚：`2026-12-18` LME 现货结算价 **`$11,866/吨`**（`$5.38/磅`）；模型基准铜价 `$12,000/吨`（`USD/CNY = 6.7030`）。",
        "",
        "| 标的 | 目标 PE (A/H) | A 股隐含铜价（相对现价溢折价） | H 股隐含铜价（相对现价溢折价） | 9M26 年化 OCF / CapEx（亿元） | 2027E FCF 盈亏平衡铜价（安全垫说明） |",
        "| --- | :---: | ---: | ---: | :---: | --- |",
    ]
    for r in imp:
        pe_str = f"{int(r['target_pe_a'])}x" + (f" / {int(r['target_pe_h'])}x" if r["target_pe_h"] else "")
        a_str = f"**`${r['implied_copper_a_usd_t']:,.0f}/吨`** (`${r['implied_copper_a_usd_lb']:.2f}/磅`, `{r['vs_spot_a_pct']:+.1f}%`)"
        h_str = f"**`${r['implied_copper_h_usd_t']:,.0f}/吨`** (`${r['implied_copper_h_usd_lb']:.2f}/磅`, `{r['vs_spot_h_pct']:+.1f}%`)" if r["implied_copper_h_usd_t"] else "—"
        ocf_str = f"`¥{r['ocf_9m26_ann_yi']:.0f}` / `¥{r['capex_9m26_ann_yi']:.0f}`" if r["ocf_9m26_ann_yi"] is not None else "`UNVERIFIABLE`"
        fcf_str = f"**`${r['fcf_breakeven_usd_t']:,.0f}/吨`** (`${r['fcf_breakeven_usd_lb']:.2f}/磅`) — {r['fcf_note']}" if r["fcf_breakeven_usd_t"] else r["fcf_note"]
        lines.append(f"| **{r['name']}** | `{pe_str}` | {a_str} | {h_str} | {ocf_str} | {fcf_str} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    res = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ma20_12y": run_ma20_12y(),
        "ah_premium_12y": run_ah_premium_12y(),
        "lead_lag_and_macro_12y": run_lead_lag_and_macro_12y(),
        "implied_copper_and_fcf": run_implied_copper_and_fcf_model(),
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(res)
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
