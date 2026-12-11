from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats

CONFIG_PATH = Path("configs/alberta.yaml")
MASTER_PATH = Path("data/processed/master_dataset.parquet")
DAILY_PATH = Path("data/processed/bess_backtest_daily.parquet")
HOURLY_PATH = Path("data/processed/bess_backtest_hourly.parquet")
AUDIT_OUT_DIR = Path("outputs")


def load_data():
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    daily = pd.read_parquet(DAILY_PATH)
    hourly = pd.read_parquet(HOURLY_PATH)
    master = pd.read_parquet(MASTER_PATH)

    daily["local_date"] = pd.to_datetime(daily["local_date"]).dt.date
    hourly["local_date"] = pd.to_datetime(hourly["local_date"]).dt.date
    tz = cfg["market"]["timezone"]
    master["local_date"] = master["timestamp_utc"].dt.tz_convert(tz).dt.date
    return cfg, daily, hourly, master


def build_daily_market_context(master: pd.DataFrame) -> pd.DataFrame:
    """Her gün için fiziksel şebeke ve hava durumu teşhis özetini çıkarır."""
    rows = []
    for d_val, g in master.groupby("local_date"):
        if len(g) < 23:
            continue
        p = g["pool_price"]
        w_act = g["actual_wind_mw"]
        w_err = g["wind_forecast_error_mw"]
        # Günlük rüzgar hızı tahmini (d1) vs aynı gün revizyonu (d0)
        gem_d1 = g["gem_wind_d1_ms"]
        gem_d0 = g["gem_wind_d0_ms"]
        ecmwf_d1 = g["ecmwf_wind_d1_ms"]
        ecmwf_d0 = g["ecmwf_wind_d0_ms"]

        peak_idx = p.idxmax()
        rows.append({
            "local_date": d_val,
            "max_price": float(p.max()),
            "min_price": float(p.min()),
            "mean_price": float(p.mean()),
            "peak_hour": int(g.loc[peak_idx, "hour_local"]),
            "max_net_load": float(g["net_load_mw"].max()),
            "min_wind_mw": float(w_act.min()),
            "mean_wind_err_mw": float(w_err.mean()),
            "peak_wind_err_mw": float(g.loc[peak_idx, "wind_forecast_error_mw"]),
            "mean_temp_c": float(g["temp_d1_mean_c"].mean()),
            "max_temp_c": float(g["temp_d1_mean_c"].max()),
            "min_temp_c": float(g["temp_d1_mean_c"].min()),
            "gem_d1_vs_d0_mae": float((gem_d1 - gem_d0).abs().mean()),
            "ecmwf_d1_vs_d0_mae": float((ecmwf_d1 - ecmwf_d0).abs().mean()),
            "eg_wind_bias_d1_minus_d0": float(
                0.5 * ((gem_d1 - gem_d0).mean() + (ecmwf_d1 - ecmwf_d0).mean())
            ),
        })
    return pd.DataFrame(rows)


def classify_failure(row: pd.Series, mode: str) -> str:
    """Kayıp veya kaçan fırsatın ana fiziksel kök nedenini sınıflandırır."""
    if mode == "cash_loss":
        # Gece geç saatte ucuz şarj edip ertesi güne devretme (nakit zamanlama kayması)
        if row["charge_mwh"] > row["discharge_mwh"] + 4.0 and row["soc_end_mwh"] >= 14.0:
            return "Overnight_Inventory_Carry"
        # Hava modeli rüzgarı belirgin yanlış görmüş (d1-d0 sapması > 2 m/s)
        if max(row["gem_d1_vs_d0_mae"], row["ecmwf_d1_vs_d0_mae"]) >= 2.0:
            return "Weather_Forecast_Miss"
        # Sıçrama gelmedi ama batarya yine de çevrim yaktı
        if row["max_price"] < 80.0:
            return "False_Alarm_Low_Spread"
        return "IntraDay_Timing_Shift"

    # mode == "missed_oracle"
    if row["eg_wind_bias_d1_minus_d0"] >= 1.5 or row["peak_wind_err_mw"] <= -400.0:
        return "Weather_Wind_Drop_Miss"
    if row["max_price"] >= 250.0 and row["min_wind_mw"] > 400.0 and abs(row["peak_wind_err_mw"]) < 300.0:
        return "Grid_Shock_or_Thermal_Outage"
    if row["max_temp_c"] >= 25.0 or row["min_temp_c"] <= -15.0:
        return "Extreme_Temp_NonLinear_Spike"
    return "Peak_Timing_or_Calibration"


def main() -> None:
    cfg, daily, hourly, master = load_data()
    ctx = build_daily_market_context(master)

    piv = daily.pivot(index="local_date", columns="strategy", values="net_pnl_cad").sort_index()

    print("=" * 88)
    print("1. İSTATİSTİKSEL SAĞLAMLIK: GEM vs ECMWF+GEM VE TOP-5 GÜN ÇIKARILINCA ALPHA")
    print("=" * 88)

    # Bot5 vs Bot4 eşli t-testi
    diff_5_4 = (piv["Bot5_ECMWF_GEM"] - piv["Bot4_GEM_Only"]).dropna()
    t54, p54 = stats.ttest_1samp(diff_5_4, 0.0)
    print(
        f"Bot5 (ECMWF+GEM) - Bot4 (GEM_Only): Toplam = {diff_5_4.sum():+,.0f} CAD | "
        f"Günlük Ort = {diff_5_4.mean():+.2f} CAD | t = {t54:.2f}, p = {p54:.4f}"
    )

    # Top-5 ve Top-10 alpha günleri çıkarıldığında kalan fark
    for strat in ("Bot4_GEM_Only", "Bot5_ECMWF_GEM"):
        alpha = (piv[strat] - piv["Bot1_PriceOnly"]).dropna()
        t_all, p_all = stats.ttest_1samp(alpha, 0.0)
        top5_sum = alpha.nlargest(5).sum()
        rem5 = alpha.drop(alpha.nlargest(5).index)
        t_r5, p_r5 = stats.ttest_1samp(rem5, 0.0)
        rem10 = alpha.drop(alpha.nlargest(10).index)
        t_r10, p_r10 = stats.ttest_1samp(rem10, 0.0)
        win_days_pct = (alpha > 0).mean() * 100
        print(
            f"\n[{strat} vs Bot1_PriceOnly]\n"
            f"  Tüm 518 Gün         : {alpha.sum():+10,.0f} CAD (p={p_all:.4f}) | Pozitif Gün: {win_days_pct:.1f}%\n"
            f"  En İyi 5 Gün Payı   : {top5_sum:+10,.0f} CAD ({top5_sum / alpha.sum() * 100:.1f}%)\n"
            f"  Top-5 Çıkarılınca   : {rem5.sum():+10,.0f} CAD (p={p_r5:.4f})\n"
            f"  Top-10 Çıkarılınca  : {rem10.sum():+10,.0f} CAD (p={p_r10:.4f})"
        )

    print("\n" + "=" * 88)
    print("2. AYLIK İSTİKRAR TABLOSU (2025-07 -> 2026-11, CAD)")
    print("=" * 88)
    piv_m = piv.copy()
    piv_m.index = pd.to_datetime(piv_m.index)
    monthly = piv_m.resample("ME").sum()
    m_table = pd.DataFrame({
        "Ay": monthly.index.strftime("%Y-%m"),
        "PriceOnly": monthly["Bot1_PriceOnly"].round(0).astype(int),
        "GEM_Only": monthly["Bot4_GEM_Only"].round(0).astype(int),
        "ECMWF_GEM": monthly["Bot5_ECMWF_GEM"].round(0).astype(int),
        "Alpha_EG": (monthly["Bot5_ECMWF_GEM"] - monthly["Bot1_PriceOnly"]).round(0).astype(int),
        "Oracle": monthly["Oracle_Ceiling"].round(0).astype(int),
        "EG_Oracle_%": (monthly["Bot5_ECMWF_GEM"] / monthly["Oracle_Ceiling"] * 100).round(1),
    })
    print(m_table.to_string(index=False))
    pos_months = int((m_table["Alpha_EG"] > 0).sum())
    print(f"\nPozitif Alpha Ay Sayısı (ECMWF+GEM > PriceOnly): {pos_months} / {len(m_table)}")

    # Bot5 için detaylı günlük teşhis tablosu
    bot5 = daily[daily["strategy"] == "Bot5_ECMWF_GEM"].copy()
    oracle = daily[daily["strategy"] == "Oracle_Ceiling"][["local_date", "net_pnl_cad"]].rename(
        columns={"net_pnl_cad": "oracle_pnl_cad"}
    )
    base = daily[daily["strategy"] == "Bot1_PriceOnly"][["local_date", "net_pnl_cad"]].rename(
        columns={"net_pnl_cad": "base_pnl_cad"}
    )
    audit = (
        bot5.merge(oracle, on="local_date", how="left")
        .merge(base, on="local_date", how="left")
        .merge(ctx, on="local_date", how="left")
    )
    audit["missed_vs_oracle"] = audit["oracle_pnl_cad"] - audit["net_pnl_cad"]
    audit["alpha_vs_base"] = audit["net_pnl_cad"] - audit["base_pnl_cad"]

    print("\n" + "=" * 88)
    print("3. OTOPSİ A: EN ÇOK NAKİT KAYBEDİLEN 10 GÜN (Bot5_ECMWF_GEM)")
    print("=" * 88)
    worst_cash = audit.nsmallest(10, "net_pnl_cad").copy()
    worst_cash["Kök_Neden"] = worst_cash.apply(lambda r: classify_failure(r, "cash_loss"), axis=1)
    cols_a = [
        "local_date", "net_pnl_cad", "base_pnl_cad", "max_price",
        "charge_mwh", "discharge_mwh", "soc_end_mwh", "gem_d1_vs_d0_mae", "Kök_Neden"
    ]
    print(worst_cash[cols_a].round(1).to_string(index=False))

    print("\n" + "=" * 88)
    print("4. OTOPSİ B: EN BÜYÜK FIRSAT KAYBI 10 GÜN (Oracle - Bot5_ECMWF_GEM)")
    print("=" * 88)
    worst_miss = audit.nlargest(10, "missed_vs_oracle").copy()
    worst_miss["Kök_Neden"] = worst_miss.apply(lambda r: classify_failure(r, "missed_oracle"), axis=1)
    cols_b = [
        "local_date", "net_pnl_cad", "oracle_pnl_cad", "missed_vs_oracle",
        "max_price", "peak_hour", "min_wind_mw", "peak_wind_err_mw", "max_temp_c", "Kök_Neden"
    ]
    print(worst_miss[cols_b].round(1).to_string(index=False))

    print("\n--- Kök Neden Dağılım Özeti (En Kötü 10 Fırsat Kaybı) ---")
    print(worst_miss["Kök_Neden"].value_counts().to_string())

    # En iyi 5 Alpha günü (Vaka çalışması seçimi için)
    print("\n" + "=" * 88)
    print("5. EN GÜÇLÜ 5 ALPHA GÜNÜ (Bot5_ECMWF_GEM - PriceOnly)")
    print("=" * 88)
    best_alpha = audit.nlargest(5, "alpha_vs_base")
    cols_c = [
        "local_date", "net_pnl_cad", "base_pnl_cad", "alpha_vs_base",
        "oracle_pnl_cad", "max_price", "peak_hour", "min_wind_mw", "max_temp_c"
    ]
    print(best_alpha[cols_c].round(1).to_string(index=False))

    # CSV olarak dışa aktar (Research Memo referansı için)
    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit.to_csv(AUDIT_OUT_DIR / "daily_forensic_audit.csv", index=False)
    print(f"\nDetaylı günlük teşhis kaydedildi: {AUDIT_OUT_DIR / 'daily_forensic_audit.csv'}")


if __name__ == "__main__":
    main()
