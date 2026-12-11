# Alberta BESS Arbitrage & Multi-NWP Weather Signal Engine

A deterministic, look-ahead-free quantitative research framework evaluating whether competing numerical weather prediction (NWP) models — **GEM (Canada)**, **ECMWF (Europe)**, and **GFS (US)** — generate statistically significant, post-cost arbitrage alpha for a price-taker **10 MW / 20 MWh** battery energy storage system (BESS) in the **AESO (Alberta)** electricity market.

Includes a config-driven linear programming (HiGHS) dispatch engine, forensic failure-mode auditing, and an optional **MCP / BYOK Research Copilot** that executes deterministic stress tests with zero numeric hallucination.

---

## Key Out-of-Sample Findings (Jul 2025 – Nov 2026 | 518 Days | 12,456 Hours)

All models are trained strictly in-sample (`2024-03` to `2025-06`, 11,550 hours) using **Open-Meteo Previous Runs (`d1` = 24h-prior archived forecasts)** and settled out-of-sample against realized hourly **AESO Pool Prices** after full Alberta storage economics (**86% RTE**, **Rate DOS $7.80/MWh**, **6.87% Operating Reserve charge**, **$15/MWh degradation**; $0-charge breakeven = $24.07/MWh).

| Strategy (Strict `d1` Walk-Forward) | 17-Mo Net P&L (CAD) | Annualized (CAD/MW-yr) | Alpha vs. Baseline | Oracle Capture | Active Win Rate | Max DD (CAD) | Cycles/Yr | Paired *p*-val vs. Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bot1: Price-Only Baseline** | $366,734 | $25,841 | — | 33.6% | 40.5% | -$5,718 | 188 | — |
| **Bot2: GFS Only (US)** | $433,867 | $30,572 | +$67,133 | 39.7% | 52.5% | -$5,396 | 200 | 0.0717 |
| **Bot3: ECMWF Only (EU)** | $482,254 | $33,981 | +$115,520 | 44.2% | 56.3% | -$6,224 | 208 | 0.0024 |
| **Bot4: GEM Only (Canada)** | $523,201 | $36,866 | +$156,467 | 47.9% | 53.4% | **-$2,799** | 214 | **<0.0001** |
| **Bot5: ECMWF + GEM (No GFS)** | **$531,598** | **$37,458** | **+$164,864 (+45.0%)** | **48.7%** | 57.1% | -$6,354 | 206 | **<0.0001** |
| **Bot6: All-3 Ensemble** | $515,029 | $36,291 | +$148,295 | 47.2% | 58.3% | -$5,211 | 203 | 0.0001 |
| *Oracle Ceiling (Perfect Foresight)* | *$1,092,292* | *$76,967* | *+$725,558* | *100.0%* | *99.7%* | *-$159* | *283* | — |

### Four Core Takeaways
1. **Model Selection Beats Blind Ensembling:** Environment Canada's **GEM** model is the primary physical alpha engine in Alberta (`+$156.5k`, `p < 0.0001`). Adding US **GFS** (`p = 0.0717` standalone) to `ECMWF + GEM` **destroys $16.6k** of OOS P&L by diluting tail-hour sharpness. Meanwhile, `ECMWF + GEM` vs. `GEM Only` (`+$8.4k`, `p = 0.7759`) is statistically indistinguishable, with `GEM Only` posting half the max drawdown (`-$2.8k` vs. `-$6.4k`).
2. **Selectivity Alpha Under Real Degradation:** As degradation rises from `$0` to `$25/MWh`, `GEM Only`'s edge over the price-only baseline expands from **`+$50.3k` to `+$192.7k`**. Physical weather forecasts act as a cycle-preservation filter, avoiding low-spread churn.
3. **Broad-Based, Not Lucky-Day Concentration:** `ECMWF + GEM` outperforms the baseline in **15 of 17 months**. Even after stripping out the **top 10 alpha days**, residual alpha remains **`+$82,891` (`p = 0.0029`)**.
4. **Honest Failure-Mode Anatomy:** Forensic auditing of the 10 worst missed-opportunity days attributes failures to 4 wind-drop forecast misses (e.g., `2026-03-25`, `-1,331 MW` wind error), 3 intraday timing/whipsaw misses (e.g., `2026-10-07`, charging at $628/MWh during HE15), 2 extreme-temperature non-linear spikes, and 1 pure grid/thermal outage (`2025-11-03`, `$962/MWh` spike with 711 MW wind) unobservable by weather models.

---

## Visual Diagnostics

### Out-of-Sample Cumulative Net P&L
![Cumulative Net P&L](outputs/charts/01_cumulative_pnl_oos.png)

### Model Ablation & Degradation Sensitivity
![Ablation and Sensitivity](outputs/charts/02_model_ablation_and_sensitivity.png)

### Monthly Alpha Stability (15/17 Positive Months)
![Monthly Alpha Stability](outputs/charts/03_monthly_alpha_stability.png)

### Forensic Case Study: Best Alpha Day vs. Largest Miss
![Forensic Case Study](outputs/charts/04_dispatch_case_study.png)

---

## Engineering & Data Hygiene Safeguards

* **Zero Look-Ahead Bias:** Uses Open-Meteo `previous-runs-api` archived `d1` (24h prior) and `d2` (48h prior) forecasts — never reanalysis data. Lagged market features strictly use `t - 24h` and `t - 168h`.
* **Canonical UTC Indexing & Alberta Time Change:** All 25,583 hours (`2024-01-01` – `2026-12-01`) are joined in timezone-aware UTC (`0` duplicates, `0.000%` missing price/load), accurately handling 25-hour fall DST transitions in 2024/2025 and Alberta's transition to permanent Alberta Time (24 hours on `2026-11-01`).
* **Curtailment Separation:** Explicitly distinguishes economic curtailment at `$0/MWh` (`9.0%` of hours, mean wind error `-331.8 MW`) from genuine scarcity shortfalls at `>$300/MWh` (`2.1%` of hours, mean wind error `-229.3 MW`).
* **Config-Driven Architecture:** All market, corridor site weights (Pincher Creek 45%, Medicine Hat 30%, Brooks 25%), and BESS tariff/efficiency parameters live in `configs/alberta.yaml`.
* **Zero-Violation LP Solver:** Rolling-horizon HiGHS LP (`scipy.optimize.linprog`) with continuous overnight SoC carryover and `0` simultaneous charge/discharge violations across all runs.

---

## Project Structure

```text
grid-alpha-bess/
├── configs/
│   └── alberta.yaml          # Market, wind corridor sites, and BESS cost parameters
├── src/
│   ├── fetch_aeso.py         # AESO Pool Price, Load API + Wind CSV ingestion & UTC audit
│   ├── fetch_weather.py      # Open-Meteo Previous Runs (ECMWF, GFS, GEM) ingestion
│   ├── signal_analysis.py    # Curtailment audit, OOS wind calibration & regime tests
│   ├── verify_edge.py        # Walk-forward daily ranking & raw spread capture validation
│   ├── bess_backtest.py      # 10 MW / 20 MWh HiGHS LP dispatch & degradation sensitivity
│   ├── error_audit.py        # Concentration tests, monthly stability & forensic day audit
│   ├── make_charts.py        # 300-DPI research visualizations
│   ├── research_tools.py     # Deterministic tool core for live LP stress tests & audits
│   ├── mcp_server.py         # Model Context Protocol (MCP) server wrapping verified tools
│   └── copilot_cli.py        # BYOK (Gemini / OpenAI) tool-calling research CLI
├── outputs/
│   ├── charts/               # Generated publication-grade PNG charts
│   └── daily_forensic_audit.csv
├── RESEARCH_MEMO.md          # 1-page institutional quant research memo
├── requirements.txt
└── .env.example
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add free AESO Public API primary key to .env and place AESO 2024–2026 Wind CSVs in data/raw/
```

Run the full deterministic pipeline end-to-end:

```bash
python src/fetch_aeso.py
python src/fetch_weather.py
python src/signal_analysis.py
python src/verify_edge.py
python src/bess_backtest.py
python src/error_audit.py
python -m src.make_charts
```

---

## Optional V3 Layer: Deterministic MCP Server & BYOK Research Copilot

AI models never touch raw scraping or fabricate P&L. Instead, the agent layer sits strictly *above* the verified Parquet store and HiGHS LP engine via four deterministic tools (`query_backtest_summary`, `stress_test_bess_costs`, `forensic_day_audit`, `list_extreme_days`).

* **Verify deterministic tools (no LLM key required):**
  ```bash
  python -m src.research_tools
  ```
* **Run BYOK Terminal Copilot** (after adding `GEMINI_API_KEY` or `OPENAI_API_KEY` to `.env`):
  ```bash
  python -m src.copilot_cli "Re-run the LP stress test at $20/MWh degradation and 82% RTE, and explain why we lost money on 2026-10-07."
  ```
* **Connect via MCP (Claude Desktop / Cursor):** Point your MCP client to `python -m src.mcp_server` inside the project's `.venv`.

---

## Scope Limitations & V2 Roadmap

* **Energy-Only Isolation:** Captures wholesale energy arbitrage only; Alberta Operating Reserve (OR) and Fast Frequency Response (FFR) ancillary revenues represent an additive monetization layer not modeled here.
* **Intraday Settlement Gap:** Dispatch optimizes on hourly Pool Price forecasts; incorporating 5-minute System Marginal Price (SMP) intra-hour execution and daily cycle caps directly addresses whipsaw events like `2026-10-07`.
* **Non-Weather Supply Shocks:** Integrating AESO thermal outage feeds and Energy Merit Order supply-curve cushions is the primary next step to capture non-weather scarcity events like `2025-11-03`.
