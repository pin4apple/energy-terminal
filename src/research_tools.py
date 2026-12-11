from functools import lru_cache
from pathlib import Path
from typing import Any
import math

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.bess_backtest import (
    CONFIG_PATH,
    MASTER_PATH,
    DAILY_OUT_PATH,
    HOURLY_OUT_PATH,
    TRAIN_END_UTC,
    build_features,
    fit_ridge,
    pred_ridge,
    run_strategy_backtest,
)

AUDIT_CSV_PATH = Path("outputs/daily_forensic_audit.csv")

VALID_STRATEGIES = [
    "Bot1_PriceOnly",
    "Bot2_GFS_Only",
    "Bot3_ECMWF_Only",
    "Bot4_GEM_Only",
    "Bot5_ECMWF_GEM",
    "Bot6_All3_Ens",
    "Oracle_Ceiling",
]


def _clean_json(obj: Any) -> Any:
    """NumPy/Pandas tiplerini ve NaN değerlerini strict JSON uyumlu hale getirir."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 4)
    if pd.isna(obj) if not isinstance(obj, (str, bytes)) else False:
        return None
    return obj


@lru_cache(maxsize=1)
def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _load_oos_forecast_frame() -> pd.DataFrame:
    """
    OOS tahmin çerçevesini bir kez sızıntısız walk-forward olarak üretip bellekte önbellekler.
    Stress testlerinde LP motorunu yeni maliyetlerle 1-2 saniyede koşturmayı sağlar.
    """
    cfg = _load_cfg()
    tz = cfg["market"]["timezone"]
    raw = pd.read_parquet(MASTER_PATH)
    df = build_features(raw)

    base_cols = [
        "hour_roll14_logp", "log_price_lag24", "log_price_lag168", "load_lag24",
        "sin_h", "cos_h", "sin_2h", "cos_2h", "sin_m", "cos_m", "is_weekend",
    ]
    model_sets = {
        "Bot1_PriceOnly": base_cols,
        "Bot2_GFS_Only": base_cols + ["gfs_wind_d1_ms", "gfs_w_sq", "gfs_temp_d1_c", "gfs_heat", "gfs_cold"],
        "Bot3_ECMWF_Only": base_cols + ["ecmwf_wind_d1_ms", "ecmwf_w_sq", "ecmwf_temp_d1_c", "ecmwf_heat", "ecmwf_cold"],
        "Bot4_GEM_Only": base_cols + ["gem_wind_d1_ms", "gem_w_sq", "gem_temp_d1_c", "gem_heat", "gem_cold"],
        "Bot5_ECMWF_GEM": base_cols + [
            "ecmwf_wind_d1_ms", "ecmwf_w_sq", "gem_wind_d1_ms", "gem_w_sq",
            "ecmwf_temp_d1_c", "ecmwf_heat", "ecmwf_cold",
            "gem_temp_d1_c", "gem_heat", "gem_cold",
            "eg_rev_24h", "eg_wind_ramp3h",
        ],
        "Bot6_All3_Ens": base_cols + [
            "ecmwf_wind_d1_ms", "ecmwf_w_sq", "gfs_wind_d1_ms", "gfs_w_sq", "gem_wind_d1_ms", "gem_w_sq",
            "ecmwf_temp_d1_c", "ecmwf_heat", "ecmwf_cold", "gem_temp_d1_c", "gem_heat", "gem_cold",
            "ens_rev_24h", "model_wind_cv", "ens_wind_ramp3h",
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

    test["Oracle_Ceiling"] = test["pool_price"]
    test["local_date_str"] = test["timestamp_utc"].dt.tz_convert(tz).dt.strftime("%Y-%m-%d")
    return test


def _summarize_daily_frame(daily_df: pd.DataFrame, power_mw: float) -> list[dict]:
    oracle_pnl = float(daily_df.loc[daily_df["strategy"] == "Oracle_Ceiling", "net_pnl_cad"].sum())
    base_series = (
        daily_df.loc[daily_df["strategy"] == "Bot1_PriceOnly", ["local_date", "net_pnl_cad"]]
        .set_index("local_date")["net_pnl_cad"]
    )
    base_total = float(base_series.sum())

    rows = []
    for strat, g in daily_df.groupby("strategy", sort=False):
        g = g.sort_values("local_date")
        n_days = len(g)
        years = max(n_days / 365.0, 1e-6)
        tot = float(g["net_pnl_cad"].sum())
        ann_per_mw = (tot / years) / power_mw
        cum = g["net_pnl_cad"].cumsum()
        max_dd = float((cum - cum.cummax()).min())
        active = g[g["discharge_mwh"] > 0.1]
        win_rate = float((active["net_pnl_cad"] > 0).mean() * 100) if len(active) else 0.0
        ann_cycles = float(g["cycles"].sum() / years)

        p_val = None
        if strat not in ("Bot1_PriceOnly", "Oracle_Ceiling") and len(base_series) >= 5:
            diff = (g.set_index("local_date")["net_pnl_cad"] - base_series).dropna()
            if len(diff) >= 5 and diff.std() > 0:
                _, p_val = stats.ttest_1samp(diff, 0.0)

        rows.append({
            "strategy": strat,
            "days": n_days,
            "net_pnl_cad": round(tot, 1),
            "annualized_cad_per_mw": round(ann_per_mw, 1),
            "alpha_vs_baseline_cad": round(tot - base_total, 1),
            "alpha_vs_baseline_pct": round((tot - base_total) / abs(base_total) * 100, 1) if base_total != 0 else None,
            "oracle_capture_pct": round(tot / oracle_pnl * 100, 1) if oracle_pnl > 0 else None,
            "active_day_win_rate_pct": round(win_rate, 1),
            "max_drawdown_cad": round(max_dd, 1),
            "cycles_per_year": round(ann_cycles, 1),
            "paired_t_pvalue_vs_baseline": round(float(p_val), 5) if p_val is not None else None,
        })
    return rows


def get_strategy_summary(
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """
    Base-case maliyetlerle (configs/alberta.yaml) kaydedilmiş OOS backtest özetini döner.
    Opsiyonel start_date / end_date ('YYYY-MM-DD') ile belirli mevsim/ay filtrelenebilir.
    """
    cfg = _load_cfg()
    daily = pd.read_parquet(DAILY_OUT_PATH)
    daily["date_str"] = pd.to_datetime(daily["local_date"]).dt.strftime("%Y-%m-%d")

    if start_date:
        daily = daily[daily["date_str"] >= start_date]
    if end_date:
        daily = daily[daily["date_str"] <= end_date]

    if daily.empty:
        return {"error": "Seçilen tarih aralığında OOS verisi yok (geçerli aralık: 2025-07-01 -> 2026-11-30)."}

    res = {
        "period": {"start": str(daily["date_str"].min()), "end": str(daily["date_str"].max())},
        "assumptions": cfg["bess"],
        "results": _summarize_daily_frame(daily, float(cfg["bess"]["power_mw"])),
    }
    return _clean_json(res)


def run_bess_stress_test(
    degradation_cad_per_mwh: float = 15.0,
    rate_dos_cad_per_mwh: float = 7.80,
    round_trip_efficiency: float = 0.86,
    or_charge_pct: float = 0.0687,
    start_date: str | None = None,
    end_date: str | None = None,
    strategies: list[str] | None = None,
) -> dict:
    """
    Gerçek HiGHS LP batarya motorunu özel maliyet/verim parametreleriyle yeniden çalıştırır.
    Sıfır tahmin uydurması: gerçek OOS tahminleri ve gerçek AESO Pool Price ile yerleşim yapar.
    """
    if not (0.50 <= round_trip_efficiency <= 1.0):
        return {"error": "round_trip_efficiency 0.50 ile 1.00 arasında olmalı."}
    if degradation_cad_per_mwh < 0 or rate_dos_cad_per_mwh < 0 or or_charge_pct < 0:
        return {"error": "Maliyet parametreleri negatif olamaz."}

    cfg = _load_cfg()
    tz = cfg["market"]["timezone"]
    bess_cfg = dict(cfg["bess"])
    bess_cfg["degradation_cad_per_mwh"] = float(degradation_cad_per_mwh)
    bess_cfg["rate_dos_cad_per_mwh"] = float(rate_dos_cad_per_mwh)
    bess_cfg["round_trip_efficiency"] = float(round_trip_efficiency)
    bess_cfg["or_charge_pct"] = float(or_charge_pct)

    test_df = _load_oos_forecast_frame()
    if start_date:
        test_df = test_df[test_df["local_date_str"] >= start_date]
    if end_date:
        test_df = test_df[test_df["local_date_str"] <= end_date]

    if test_df.empty:
        return {"error": "Seçilen tarih aralığında OOS verisi yok (2025-07-01 -> 2026-11-30)."}

    req_strats = strategies or ["Bot1_PriceOnly", "Bot4_GEM_Only", "Bot5_ECMWF_GEM", "Oracle_Ceiling"]
    # Baseline ve Oracle karşılaştırma için daima dahil edilir
    run_list = []
    for s in ["Bot1_PriceOnly", *req_strats, "Oracle_Ceiling"]:
        if s in VALID_STRATEGIES and s not in run_list:
            run_list.append(s)

    frames = []
    for s in run_list:
        d_res, _ = run_strategy_backtest(test_df, s, bess_cfg, tz)
        frames.append(d_res)
    daily_all = pd.concat(frames, ignore_index=True)

    breakeven_0 = (rate_dos_cad_per_mwh / round_trip_efficiency) + degradation_cad_per_mwh
    res = {
        "period": {
            "start": str(test_df["local_date_str"].min()),
            "end": str(test_df["local_date_str"].max()),
        },
        "custom_assumptions": {
            "power_mw": bess_cfg["power_mw"],
            "energy_mwh": bess_cfg["energy_mwh"],
            "round_trip_efficiency": round_trip_efficiency,
            "rate_dos_cad_per_mwh": rate_dos_cad_per_mwh,
            "or_charge_pct": or_charge_pct,
            "degradation_cad_per_mwh": degradation_cad_per_mwh,
            "zero_price_charge_breakeven_discharge_cad": round(breakeven_0, 2),
        },
        "results": _summarize_daily_frame(daily_all, float(bess_cfg["power_mw"])),
    }
    return _clean_json(res)


def inspect_day_forensics(
    local_date: str,
    strategy: str = "Bot5_ECMWF_GEM",
) -> dict:
    """
    Tek bir günün ('YYYY-MM-DD') saatlik fiyat, tahmin, şarj/deşarj, SoC, rüzgar ve sıcaklık
    verilerini döndürür. Modelin o gün neden kazandığını veya kaybettiğini teşhis eder.
    """
    if strategy not in VALID_STRATEGIES:
        return {"error": f"Geçersiz strateji. Seçenekler: {VALID_STRATEGIES}"}

    cfg = _load_cfg()
    tz = cfg["market"]["timezone"]

    daily = pd.read_parquet(DAILY_OUT_PATH)
    daily["date_str"] = pd.to_datetime(daily["local_date"]).dt.strftime("%Y-%m-%d")
    day_all = daily[daily["date_str"] == local_date]
    if day_all.empty:
        return {"error": f"{local_date} tarihi OOS backtest aralığında bulunamadı."}

    hourly = pd.read_parquet(HOURLY_OUT_PATH)
    hourly["date_str"] = pd.to_datetime(hourly["local_date"]).dt.strftime("%Y-%m-%d")
    h_sub = hourly[(hourly["date_str"] == local_date) & (hourly["strategy"] == strategy)].copy()

    master = pd.read_parquet(MASTER_PATH)
    m_cols = [
        "timestamp_utc", "actual_wind_mw", "wind_forecast_opt_mw", "wind_forecast_error_mw",
        "actual_load_mw", "net_load_mw", "gem_wind_d1_ms", "ecmwf_wind_d1_ms", "temp_d1_mean_c",
    ]
    merged = h_sub.merge(master[m_cols], on="timestamp_utc", how="left")
    merged["hour_local"] = pd.to_datetime(merged["timestamp_utc"]).dt.tz_convert(tz).dt.hour
    merged = merged.sort_values("hour_local")

    pnl_by_strat = {
        row["strategy"]: round(float(row["net_pnl_cad"]), 1)
        for _, row in day_all.iterrows()
    }

    hourly_profile = []
    for _, r in merged.iterrows():
        hourly_profile.append({
            "hour": int(r["hour_local"]),
            "actual_price": round(float(r["pool_price"]), 1),
            "pred_price": round(float(r["pred_price"]), 1),
            "charge_mwh": round(float(r["charge_mwh"]), 2),
            "discharge_mwh": round(float(r["discharge_mwh"]), 2),
            "soc_end_mwh": round(float(r["soc_end_mwh"]), 2),
            "pnl_cad": round(float(r["net_pnl_cad"]), 1),
            "actual_wind_mw": round(float(r["actual_wind_mw"]), 0) if pd.notna(r["actual_wind_mw"]) else None,
            "wind_err_mw": round(float(r["wind_forecast_error_mw"]), 0) if pd.notna(r["wind_forecast_error_mw"]) else None,
            "gem_wind_d1_ms": round(float(r["gem_wind_d1_ms"]), 1) if pd.notna(r["gem_wind_d1_ms"]) else None,
            "temp_c": round(float(r["temp_d1_mean_c"]), 1) if pd.notna(r["temp_d1_mean_c"]) else None,
        })

    res = {
        "local_date": local_date,
        "inspected_strategy": strategy,
        "all_strategies_pnl_cad": pnl_by_strat,
        "day_stats": {
            "max_pool_price": round(float(merged["pool_price"].max()), 1),
            "min_pool_price": round(float(merged["pool_price"].min()), 1),
            "min_wind_mw": round(float(merged["actual_wind_mw"].min()), 0),
            "max_net_load_mw": round(float(merged["net_load_mw"].max()), 0),
            "mean_temp_c": round(float(merged["temp_d1_mean_c"].mean()), 1),
            "total_charge_mwh": round(float(merged["charge_mwh"].sum()), 2),
            "total_discharge_mwh": round(float(merged["discharge_mwh"].sum()), 2),
        },
        "hourly_dispatch": hourly_profile,
    }
    return _clean_json(res)


def get_extreme_days(
    metric: str = "worst_cash",
    top_n: int = 5,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """
    Bot5_ECMWF_GEM için en uç günleri döner.
    metric seçenekleri: 'worst_cash', 'largest_missed_oracle', 'best_alpha'
    """
    if not AUDIT_CSV_PATH.exists():
        return {"error": "outputs/daily_forensic_audit.csv bulunamadı. Önce src/error_audit.py çalıştırın."}

    df = pd.read_csv(AUDIT_CSV_PATH)
    if start_date:
        df = df[df["local_date"] >= start_date]
    if end_date:
        df = df[df["local_date"] <= end_date]

    top_n = max(1, min(int(top_n), 20))
    if metric == "worst_cash":
        sub = df.nsmallest(top_n, "net_pnl_cad")
    elif metric == "largest_missed_oracle":
        sub = df.nlargest(top_n, "missed_vs_oracle")
    elif metric == "best_alpha":
        sub = df.nlargest(top_n, "alpha_vs_base")
    else:
        return {"error": "metric sadece 'worst_cash', 'largest_missed_oracle' veya 'best_alpha' olabilir."}

    keep = [
        "local_date", "net_pnl_cad", "base_pnl_cad", "alpha_vs_base", "oracle_pnl_cad",
        "missed_vs_oracle", "max_price", "peak_hour", "min_wind_mw", "peak_wind_err_mw",
        "max_temp_c", "gem_d1_vs_d0_mae", "charge_mwh", "discharge_mwh",
    ]
    return _clean_json({
        "metric": metric,
        "count": len(sub),
        "days": sub[keep].to_dict(orient="records"),
    })


if __name__ == "__main__":
    import json

    print("=== DETERMINISTIK TOOL SMOKE TEST ===")
    print("\n1) Yaz 2026 Özeti (2026-06-01 -> 2026-08-31):")
    s = get_strategy_summary("2026-06-01", "2026-08-31")
    for r in s["results"]:
        if r["strategy"] in ("Bot1_PriceOnly", "Bot4_GEM_Only", "Bot5_ECMWF_GEM", "Oracle_Ceiling"):
            print(f"  {r['strategy']:16s} | Net: ${r['net_pnl_cad']:,.0f} | Fark: ${r['alpha_vs_baseline_cad']:+,.0f} | Oracle: {r['oracle_capture_pct']}%")

    print("\n2) Canlı LP Stress Testi (Degradasyon=$20/MWh, RTE=%82):")
    st = run_bess_stress_test(degradation_cad_per_mwh=20.0, round_trip_efficiency=0.82)
    for r in st["results"]:
        print(f"  {r['strategy']:16s} | Net: ${r['net_pnl_cad']:,.0f} | Fark: ${r['alpha_vs_baseline_cad']:+,.0f} | p={r['paired_t_pvalue_vs_baseline']}")

    print("\n3) Tek Gün Otopsi (2026-10-07):")
    day = inspect_day_forensics("2026-10-07", "Bot5_ECMWF_GEM")
    print("  Strateji P&L:", json.dumps(day["all_strategies_pnl_cad"]))
    print("  Saat 15-19 akışı:", json.dumps([h for h in day["hourly_dispatch"] if 15 <= h["hour"] <= 19]))
    print("\nSMOKE_TEST_OK")
