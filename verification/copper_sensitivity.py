#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2027 铜产业深度研究 — 核心标的 +10% 铜价净利润弹性、估值对比与 A/H 税后股息测算脚本。

口径铁律：
  - ACTUAL（客观已发生基准）：2026-12-18 Wind / MarketDataVault / Yahoo Finance 实测行情与 9M26 财报数据；
  - FORECAST_ASSUMPTION（买方前瞻参数模型）：2027E 权益矿产铜产量与归母基准净利，基于公开产量指引与 Wind 一致预期交叉校准，
    并明确标注有效所得税率、少数股东权益归属比例与副产品对冲效应，严禁将模型假设冒充公司官方指引。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = SCRIPT_DIR / "copper_sensitivity_results.json"

USD_CNY = 6.7030
HKD_CNY = 0.8556
BASE_COPPER_USD_T = 12000.0  # 2027E 基准 LME 铜价假设（美元/吨），约 $5.44/磅，贴近 2026-12-18 现价 $11,866–11,956/吨
BASE_COPPER_RMB_T = BASE_COPPER_USD_T * USD_CNY  # 不含增值税人民币基准价：80,436 元/吨


def run_model() -> Dict[str, Any]:
    """
    弹性公式（矿产铜增厚口径，扣除企业所得税与少数股东权益）：
      税前增利（亿元） = 2027E 权益矿产铜产量（万吨） × (基准铜价 RMB/吨 × 10%) / 10000 × 价格实现系数
      归母净利增量（亿元） = 税前增利 × (1 - 综合有效税率)
      +10% 铜价净利弹性（%） = 归母净利增量 / 2027E 基准归母净利（亿元） × 100%
    注：
      - 价格实现系数取 0.92（反映铜精矿计价系数/副产品折算/运输折价及资源税从价计征约 6%–8% 的边际漏损）；
      - 紫金矿业（多金属：金+铜+锂）与西部矿业（铜+铅锌+铁）存在非铜利润基数，故铜价弹性显著低于纯铜矿股；
      - 铜陵有色虽有米拉多铜矿（权益产量约 12 万吨），但冶炼端受负 TC/RC 挤压且短债高企，单看铜价弹性易低估冶炼亏损拖累。
    """
    realization_factor = 0.92  # 扣除计价系数与从价资源税/权利金边际漏损

    # 基准参数（均为显式标注的 FORECAST_ASSUMPTION）
    companies: List[Dict[str, Any]] = [
        {
            "name": "紫金矿业",
            "code_a": "601899.SH",
            "code_h": "02899.HK",
            "region_exposure": "刚果(金)卡莫阿+塞尔维亚+西藏巨龙+南美（全球分散）",
            "equity_cu_kt_2027e": 100.0,   # 2026规划120万吨(含权益)，2027E随卡莫阿复产及巨龙二期，按权益/归母口径保守取100万吨
            "base_np_2027e_yi": 750.0,     # 保守于 Wind 一致预期 902.7亿（因 2027E 基准铜价取 $12,000 低于 2026 均价）
            "wind_cons_2027e_yi": 902.70,
            "eff_tax_rate": 0.25,
            "a_price_rmb": 25.04,
            "h_price_hkd": 25.04,
            "a_mktcap_yi": 6655.1,
            "pe_ttm_a": 9.22,
            "pb_lf_a": 3.16,
            "pb_pct_5y": 18.58,
            "div_a_pct": 3.22,
            "div_h_pretax_pct": 3.68,
            "note": "金铜双轮驱动（9M26矿产金毛利40.5%、矿产铜37.6%），低PB分位+高现金流安全垫",
        },
        {
            "name": "洛阳钼业",
            "code_a": "603993.SH",
            "code_h": "03993.HK",
            "region_exposure": "刚果(金)TFM+KFM高度集中（铜钴主力）+巴西铌磷",
            "equity_cu_kt_2027e": 68.0,    # 2027E 合并铜产量预期~85万吨（KFM二期投产），按约80%权益归母折算约68万吨
            "base_np_2027e_yi": 310.0,     # 保守于 Wind 一致预期 356.1亿（反映铜价回落至$12,000）
            "wind_cons_2027e_yi": 356.13,
            "eff_tax_rate": 0.30,          # 刚果(金)矿业税负偏高（含超额利润税/权利金综合影响）
            "a_price_rmb": 12.53,
            "h_price_hkd": 11.11,
            "a_mktcap_yi": 2681.3,         # 213.99亿总股本×12.53（A口径）；H市值 HK$2,993.2亿
            "pe_ttm_a": 8.86,
            "pb_lf_a": 2.82,
            "pb_pct_5y": 54.01,
            "div_a_pct": 3.06,
            "div_h_pretax_pct": 3.93,
            "note": "纯度与成长性极强（KFM二期），但刚果(金)地缘/税费集中度高；H股PB 2.16x且税后股息反超A股",
        },
        {
            "name": "西部矿业",
            "code_a": "601168.SH",
            "code_h": None,
            "region_exposure": "中国本土（西藏玉龙铜矿为核心，低地缘风险）",
            "equity_cu_kt_2027e": 11.5,    # 玉龙三期2027Q2试生产，合并产能向18-20万吨迈进，公司持股玉龙铜业58%→权益约11.5万吨
            "base_np_2027e_yi": 75.0,      # 9M26已实现67.89亿，2027E以量补价基准取75亿
            "wind_cons_2027e_yi": None,    # MarketDataVault consensus 为空，标 UNVERIFIABLE
            "eff_tax_rate": 0.15,          # 西部大开发 15% 优惠税率
            "a_price_rmb": 25.75,
            "h_price_hkd": None,
            "a_mktcap_yi": 613.6,
            "pe_ttm_a": 8.17,
            "pb_lf_a": 2.44,
            "pb_pct_5y": 50.45,
            "div_a_pct": 0.23,             # 注：Wind TTM 读数受分红除权窗口影响，需核对年度分红方案
            "div_h_pretax_pct": None,
            "note": "纯国内资产免受海外国有化/汇率冲击，但玉龙少数股东权益占42%摊薄归母弹性",
        },
        {
            "name": "金诚信",
            "code_a": "603979.SH",
            "code_h": None,
            "region_exposure": "赞比亚Lubambe+刚果(金)Dikulushi/Lonshi+哥伦比亚San Matias（非洲+南美）",
            "equity_cu_kt_2027e": 7.5,     # 自有矿山（Lonshi+Dikulushi+Lubambe技改）2027E权益铜产量保守取7.5万吨
            "base_np_2027e_yi": 36.0,      # 矿服稳健底盘+矿产放量，保守于 Wind 一致预期 40.7亿
            "wind_cons_2027e_yi": 40.73,
            "eff_tax_rate": 0.25,
            "a_price_rmb": 46.95,
            "h_price_hkd": None,
            "a_mktcap_yi": 292.9,
            "pe_ttm_a": 10.07,
            "pb_lf_a": 2.42,
            "pb_pct_5y": 10.82,
            "div_a_pct": 1.33,
            "div_h_pretax_pct": None,
            "note": "PB 5年分位仅10.8%（板块最低），现金短债比2.68x最稳健，矿服底盘对冲周期波动",
        },
        {
            "name": "铜陵有色",
            "code_a": "000630.SZ",
            "code_h": None,
            "region_exposure": "厄瓜多尔米拉多铜矿（南美高税费/社区风险）+ 国内大型冶炼产能",
            "equity_cu_kt_2027e": 14.0,    # 厄瓜多尔米拉多一期+二期权益铜矿（按70%权益口径保守估算）
            "base_np_2027e_yi": 60.0,      # 显著低于 Wind 一致预期 84.4亿（扣除负TC/RC对冶炼端潜在减值/亏损拖累）
            "wind_cons_2027e_yi": 84.37,
            "eff_tax_rate": 0.25,
            "a_price_rmb": 4.46,
            "h_price_hkd": None,
            "a_mktcap_yi": 567.6,
            "pe_ttm_a": 10.37,
            "pb_lf_a": 1.50,
            "pb_pct_5y": 60.61,
            "div_a_pct": 2.50,
            "div_h_pretax_pct": None,
            "note": "名义矿产弹性高，但9M26经营现金流-41.4亿、现金短债比仅0.23x、负TC压制冶炼，防静态低PE陷阱",
        },
        {
            "name": "自由港迈克墨伦 (FCX)",
            "code_a": "FCX.N (美股)",
            "code_h": None,
            "region_exposure": "印尼Grasberg（东南亚核心，48.76%权益）+美洲（美国/秘鲁/智利）",
            "equity_cu_kt_2027e": 122.0,   # 2027E合并销量指引37亿磅≈167.8万吨，剔除印尼PTFI约51.2%少数股东及秘鲁Cerro Verde少数股东，权益约122万吨
            "base_np_2027e_yi": 391.0,     # 对应约 $58.3亿（以 Yahoo Forward PE 12.52x 及市值 $730.2亿反推）
            "wind_cons_2027e_yi": None,
            "eff_tax_rate": 0.32,          # 印尼及美洲综合有效税率偏高
            "a_price_rmb": 50.89,          # 美元价格（标注币种 USD）
            "h_price_hkd": None,
            "a_mktcap_yi": 4894.8,         # $730.24亿 × 6.7030 = ¥4,894.8亿
            "pe_ttm_a": 21.20,
            "pb_lf_a": 3.48,
            "pb_pct_5y": None,
            "div_a_pct": 1.19,
            "div_h_pretax_pct": None,
            "note": "全球铜股流动性锚；2027年Grasberg复产驱动合并销量+23%，但增量中印尼少数股东分成比例高",
        },
    ]

    results = []
    for c in companies:
        # 铜价 +10% 即 +$1,200/吨 = +8,043.6 元/吨
        delta_rev_yi = c["equity_cu_kt_2027e"] * (BASE_COPPER_RMB_T * 0.10) / 10000.0 * realization_factor
        delta_np_yi = delta_rev_yi * (1.0 - c["eff_tax_rate"])
        elasticity_pct = (delta_np_yi / c["base_np_2027e_yi"]) * 100.0
        elasticity_coeff = elasticity_pct / 10.0

        ah_premium = None
        h_div_after_tax = None
        if c["h_price_hkd"]:
            ah_premium = round((c["a_price_rmb"] / (c["h_price_hkd"] * HKD_CNY) - 1.0) * 100.0, 2)
        if c["div_h_pretax_pct"] is not None:
            h_div_after_tax = round(c["div_h_pretax_pct"] * 0.80, 2)

        results.append({
            **c,
            "delta_np_10pct_yi": round(delta_np_yi, 2),
            "elasticity_10pct_pct": round(elasticity_pct, 2),
            "elasticity_coeff": round(elasticity_coeff, 2),
            "ah_premium_pct": ah_premium,
            "h_div_after_tax_pct": h_div_after_tax,
        })

    payload = {
        "assumptions": {
            "usd_cny": USD_CNY,
            "hkd_cny": HKD_CNY,
            "base_lme_copper_usd_t": BASE_COPPER_USD_T,
            "base_copper_rmb_t_ex_vat": round(BASE_COPPER_RMB_T, 2),
            "realization_factor": realization_factor,
        },
        "companies": results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    for r in results:
        print(
            f"{r['name']:16s} | 权益铜={r['equity_cu_kt_2027e']:5.1f}kt | 27E基准净利=¥{r['base_np_2027e_yi']:5.1f}亿 "
            f"| +10%铜价增利=+¥{r['delta_np_10pct_yi']:5.2f}亿 | 弹性=+{r['elasticity_10pct_pct']:5.2f}% ({r['elasticity_coeff']:.2f}x) "
            f"| A/H溢价={r['ah_premium_pct']} | H税后息={r['h_div_after_tax_pct']}"
        )


if __name__ == "__main__":
    run_model()
