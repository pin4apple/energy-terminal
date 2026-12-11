import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.bess_backtest import (
    CONFIG_PATH,
    MASTER_PATH,
    TRAIN_END_UTC,
    build_features,
    fit_ridge,
    pred_ridge,
    run_strategy_backtest,
)


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tz = cfg["market"]["timezone"]
    bess_cfg = cfg["bess"]
    power_mw = float(bess_cfg["power_mw"])

    raw = pd.read_parquet(MASTER_PATH)
    df = build_features(raw)

    base_cols = [
        "hour_roll14_logp", "log_price_lag24", "log_price_lag168", "load_lag24",
        "sin_h", "cos_h", "sin_2h", "cos_2h", "sin_m", "cos_m", "is_weekend",
    ]
    model_sets = {
        "Bot1_PriceOnly": base_cols,
        "Bot4_GEM_Only": base_cols + ["gem_wind_d1_ms", "gem_w_sq", "gem_temp_d1_c", "gem_heat", "gem_cold"],
        "Bot5_ECMWF_GEM": base_cols + [
            "ecmwf_wind_d1_ms", "ecmwf_w_sq", "gem_wind_d1_ms", "gem_w_sq",
            "ecmwf_temp_d1_c", "ecmwf_heat", "ecmwf_cold",
            "gem_temp_d1_c", "gem_heat", "gem_cold",
            "eg_rev_24h", "eg_wind_ramp3h",
        ],
    }

    needed = sorted(
        {c for cols in model_sets.values() for c in cols}
        | {"log_price", "pool_price", "roll14_med_price"}
    )
    clean = df.dropna(subset=needed).reset_index(drop=True)
    train = clean[clean["timestamp_utc"] < TRAIN_END_UTC].copy()
    test = clean[clean["timestamp_utc"] >= TRAIN_END_UTC].copy()

    for name, cols in model_sets.items():
        m = fit_ridge(train[cols].to_numpy(), train["log_price"].to_numpy(), alpha=100.0)
        test[name] = np.maximum(np.expm1(pred_ridge(test[cols].to_numpy(), m)), 0.0)

    caps = [None, 1.2, 1.0]
    rows = []
    oct7_rows = []

    for cap in caps:
        cap_label = "V1_Uncapped" if cap is None else f"V2_Cap_{cap:.1f}/day"
        by_strat = {}
        for s_name in ("Bot1_PriceOnly", "Bot4_GEM_Only", "Bot5_ECMWF_GEM"):
            d_s, _ = run_strategy_backtest(test, s_name, bess_cfg, tz, max_daily_cycles=cap)
            by_strat[s_name] = d_s.set_index("local_date")

        n_days = len(by_strat["Bot5_ECMWF_GEM"])
        years = n_days / 365.0
        for s_name, g in by_strat.items():
            tot = float(g["net_pnl_cad"].sum())
            cum = g["net_pnl_cad"].cumsum()
            max_dd = float((cum - cum.cummax()).min())
            ann_cycles = float(g["cycles"].sum() / years)
            rows.append({
                "Regim": cap_label,
                "Strateji": s_name,
                "Net_PnL_CAD": round(tot, 0),
                "CAD/MW-yr": round((tot / years) / power_mw, 0),
                "MaxDD_CAD": round(max_dd, 0),
                "Çevrim/Yıl": round(ann_cycles, 1),
            })

        target_d = pd.Timestamp("2026-10-07").date()
        if target_d in by_strat["Bot5_ECMWF_GEM"].index:
            r5 = by_strat["Bot5_ECMWF_GEM"].loc[target_d]
            oct7_rows.append({
                "Regim": cap_label,
                "Oct07_PnL_CAD": round(float(r5["net_pnl_cad"]), 1),
                "Charge_MWh": round(float(r5["charge_mwh"]), 1),
                "Discharge_MWh": round(float(r5["discharge_mwh"]), 1),
            })

    print("=" * 88)
    print("V1 (SINIRSIZ ÇEVRİM) VS V2 (GÜNLÜK ÇEVRİM TAVANI) OUT-OF-SAMPLE ABLASYONU")
    print("=" * 88)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n--- 2026-10-07 Whipsaw Günü Etkisi (Bot5_ECMWF_GEM) ---")
    print(pd.DataFrame(oct7_rows).to_string(index=False))

    d_v1, _ = run_strategy_backtest(test, "Bot5_ECMWF_GEM", bess_cfg, tz, max_daily_cycles=None)
    d_v2, _ = run_strategy_backtest(test, "Bot5_ECMWF_GEM", bess_cfg, tz, max_daily_cycles=1.0)
    diff = (d_v2.set_index("local_date")["net_pnl_cad"] - d_v1.set_index("local_date")["net_pnl_cad"]).dropna()
    t_s, p_v = stats.ttest_1samp(diff, 0.0)
    print(f"\nBot5 V2 (1.0/day) - V1 (Uncapped): Toplam Fark = {diff.sum():+,.0f} CAD | t={t_s:.2f}, p={p_v:.4f}")


if __name__ == "__main__":
    main()
