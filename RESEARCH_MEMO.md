# QUANTITATIVE RESEARCH MEMO

**Title:** Physical NWP Model Selection vs. Blind Ensembling for Alberta (AESO) BESS Energy Arbitrage  
**Author:** Emir Yasin Kılıç  
**Date:** December 2026  
**Scope:** 10 MW / 20 MWh Price-Taker BESS | Out-of-Sample Walk-Forward: Jul 2025 – Nov 2026 (518 Days)

---

### 1. Executive Thesis & Verdict
Public battery arbitrage studies routinely rely on price-only time-series models or leak future weather via reanalysis datasets. This study tests whether archived, look-ahead-free Numerical Weather Prediction (NWP) forecasts across Southern Alberta's wind corridor (**Pincher Creek, Medicine Hat, Brooks**) generate post-cost net P&L alpha for a 10 MW / 20 MWh BESS under realistic Alberta tariffs.

**Core Verdict:** Physical weather signals add **+$164,864 CAD (+45.0%, p < 0.0001)** in 17-month out-of-sample net P&L over a price-only baseline (`$531.6k` vs. `$366.7k`, or `$37.5k/MW-yr` vs. `$25.8k/MW-yr`). Critically, **model selection dominates blind ensembling**: Environment Canada's **GEM** drives nearly all physical alpha (`+$156.5k`, `p < 0.0001`), whereas US **GFS** is statistically insignificant standalone (`p = 0.0717`) and **destroys $16.6k** when added to `ECMWF + GEM`.

---

### 2. Experimental Design & Anti-Leakage Architecture
* **Market Data:** 25,583 contiguous UTC hours (`2024-01-01` – `2026-12-01`) of AESO Pool Price, Internal Load, and Wind Actual/Forecast (`0` duplicates, `0%` missing price/load; accurately reflecting 25h fall DST in 2024/2025 and Alberta's 24h permanent Alberta Time transition on `2026-11-01`).
* **Archived Forecasts (`d1`/`d2`):** Open-Meteo `previous-runs-api` for `ecmwf_ifs025` (100m), `gfs_seamless` (100m), and `gem_seamless` (80m scaled to 100m via Hellmann shear). Common clean window begins `2024-03-06` (23,972 hours).
* **Strict Walk-Forward:** Ridge log-price models calibrated on `2024-03` – `2025-06` (11,550 hours) using only `t-24h`/`t-168h` market lags and `d1` weather; tested untouched on `2025-07` – `2026-11` (12,456 hours).
* **BESS Economics (`configs/alberta.yaml`):** 10 MW / 20 MWh (SoC 10%–95%), **86% RTE**, Alberta **Rate DOS ($7.80/MWh)**, **6.87% Operating Reserve** charge, and **$15.0/MWh** degradation ($24.07/MWh zero-price breakeven). Rolling-horizon HiGHS LP solved daily at 00:00 local time with continuous SoC carryover and settled against realized AESO Pool Price (`0` simultaneous charge/discharge violations).

---

### 3. Empirical Results & Statistical Stress Tests

| Strategy | Net P&L (CAD) | CAD/MW-yr | Alpha vs. Base | Oracle % | Max DD | Cycles/Yr | *p*-val vs. Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Price-Only Baseline | $366,734 | $25,841 | — | 33.6% | -$5,718 | 188 | — |
| GFS Only (US) | $433,867 | $30,572 | +$67,133 | 39.7% | -$5,396 | 200 | 0.0717 |
| ECMWF Only (EU) | $482,254 | $33,981 | +$115,520 | 44.2% | -$6,224 | 208 | 0.0024 |
| GEM Only (Canada) | $523,201 | $36,866 | +$156,467 | 47.9% | **-$2,799** | 214 | <0.0001 |
| **ECMWF + GEM (No GFS)** | **$531,598** | **$37,458** | **+$164,864** | **48.7%** | -$6,354 | 206 | **<0.0001** |
| All-3 Ensemble | $515,029 | $36,291 | +$148,295 | 47.2% | -$5,211 | 203 | 0.0001 |
| *Oracle Ceiling* | *$1,092,292* | *$76,967* | *+$725,558* | *100.0%* | *-$159* | *283* | — |

*Note: Annualized Sharpe ratios are intentionally omitted from primary ranking due to the right-skewed real-option payoff profile of physical storage.*

1. **GEM vs. ECMWF+GEM Honesty Check:** The `+$8,397` spread between `ECMWF+GEM` and `GEM Only` is statistically indistinguishable from zero (`t = 0.28`, `p = 0.7759`), while `GEM Only` cuts max drawdown in half (`-$2.8k` vs. `-$6.4k`) and outperforms at `$25/MWh` degradation (`$457.6k` vs. `$444.3k`).
2. **Selectivity Under Degradation Stress:** Increasing degradation from `$0` to `$25/MWh` expands `GEM Only`'s net advantage over Price-Only from `+$50.3k` to `+$192.7k`. Weather forecasts preserve battery life by filtering out low-spread days.
3. **Robustness Against Tail Concentration:** `ECMWF + GEM` beats the baseline in **15 of 17 months**. Top-5 days account for `30.3%` of total alpha; removing the **top 10 alpha days** still leaves `+$82,891` (`p = 0.0029`). On all top-5 alpha days (e.g., `2026-08-24` at `$12.7k`, `2026-09-17` capturing `98.8%` of Oracle), the price-only bot sat idle at `$0`.

---

### 4. Forensic Failure-Mode Audit & Model Defensibility
Auditing the 10 largest missed-opportunity days (`Oracle - ECMWF+GEM`) isolates four distinct physical failure modes:
* **Wind-Drop Forecast Misses (4/10):** e.g., `2026-03-25` (`-$6,354` cash loss; realized wind `-1,331 MW` below forecast, `GEM d1-d0 MAE = 3.3 m/s`).
* **Intraday Timing / Double-Cycle Whipsaw (3/10):** e.g., `2026-10-07` (`-$5,723` cash loss despite accurate `0.5 m/s` wind forecast; LP initiated a second charge at HE15 directly into an early `$628/MWh` spike).
* **Extreme-Temperature Non-Linear Spikes (2/10):** `2025-12-22` and `2025-08-28`; linear log-price models under-predict sharp convexity at `>25°C` summer peaks (which posted a `10.96%` `>=$150/MWh` spike rate vs. `4.09%` below `-15°C` in the Mar 2024–Dec 2026 window).
* **Pure Grid / Thermal Outage (1/10):** `2025-11-03` (`$962/MWh` peak despite `711 MW` wind and mild `6.9°C` weather) — structurally unobservable by meteorological models alone.

---

### 5. Limitations & Production Roadmap (V2)
1. **Risk Controls:** Impose a daily cycle cap (`<= 1.2` cycles/day) and intraday SMP guardrails to eliminate second-cycle whipsaws (`2026-10-07`).
2. **Supply-Stack Visibility:** Ingest AESO thermal outage feeds and Energy Merit Order supply cushions to detect non-weather scarcity shocks (`2025-11-03`).
3. **Revenue Stacking:** Co-optimize energy arbitrage alongside Alberta Operating Reserves (OR/FFR) and incorporate 5-minute SMP intra-hour dispatch rules.
