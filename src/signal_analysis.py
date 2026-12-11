from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats

CONFIG_PATH = Path("configs/alberta.yaml")
MASTER_PATH = Path("data/processed/master_dataset.parquet")

# Katı Walk-Forward ayrımı (Out-of-Sample doğrulama için)
TRAIN_END_UTC = pd.Timestamp("2025-07-01 00:00:00+00:00")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Saf NumPy Ridge regresyonu (intercept dahil, intercept cezalandırılmaz)."""
    X_aug = np.column_stack([np.ones(len(X)), X])
    reg = np.eye(X_aug.shape[1]) * alpha
    reg[0, 0] = 0.0
    return np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)


def predict_ridge(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    X_aug = np.column_stack([np.ones(len(X)), X])
    return X_aug @ beta


def section_1_curtailment_audit(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("TEST 1: AESO RÜZGAR HATASI GERÇEK Mİ, YOKSA 0$ CURTAILMENT İLLÜZYONU MU?")
    print("=" * 72)

    bins = [
        ("Fiyat = 0 $ (Curtailment riski)", df["pool_price"] <= 0.01),
        ("0 < Fiyat <= 20 $", (df["pool_price"] > 0.01) & (df["pool_price"] <= 20)),
        ("20 < Fiyat <= 100 $", (df["pool_price"] > 20) & (df["pool_price"] <= 100)),
        ("100 < Fiyat <= 300 $", (df["pool_price"] > 100) & (df["pool_price"] <= 300)),
        ("Fiyat > 300 $ (Sıçrama)", df["pool_price"] > 300),
    ]
    rows = []
    for label, mask in bins:
        sub = df.loc[mask]
        rows.append({
            "Rejim": label,
            "Saat": len(sub),
            "Oran_%": round(len(sub) / len(df) * 100, 1),
            "Ort_Wind_Err_MW": round(sub["wind_forecast_error_mw"].mean(), 1),
            "Med_Wind_Err_MW": round(sub["wind_forecast_error_mw"].median(), 1),
            "Ort_Price_Err_$": round(sub["price_forecast_error"].mean(), 1),
            "Ort_NetLoad_MW": round(sub["net_load_mw"].mean(), 0),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Aşırı soğukta (icing/freeze-off) rüzgar hatası & fiyat sıçraması
    print("\n--- Sıcaklık Rejimine Göre Rüzgar Hatası ve Sıçrama (Curtailment Hariç: Fiyat > 5$) ---")
    nc = df[df["pool_price"] > 5.0]
    temp_bins = [
        ("Aşırı Soğuk (< -15°C)", nc["temp_d1_mean_c"] < -15),
        ("Soğuk (-15°C .. 0°C)", (nc["temp_d1_mean_c"] >= -15) & (nc["temp_d1_mean_c"] < 0)),
        ("Ilıman (0°C .. 20°C)", (nc["temp_d1_mean_c"] >= 0) & (nc["temp_d1_mean_c"] <= 20)),
        ("Sıcak (> 20°C)", nc["temp_d1_mean_c"] > 20),
    ]
    t_rows = []
    for label, mask in temp_bins:
        sub = nc.loc[mask]
        t_rows.append({
            "Sıcaklık": label,
            "Saat": len(sub),
            "Ort_Wind_Err_MW": round(sub["wind_forecast_error_mw"].mean(), 1),
            "Ort_Pool_Price_$": round(sub["pool_price"].mean(), 1),
            "P95_Pool_Price_$": round(sub["pool_price"].quantile(0.95), 1),
            "Spike_>=150_%": round((sub["pool_price"] >= 150).mean() * 100, 2),
        })
    print(pd.DataFrame(t_rows).to_string(index=False))


def section_2_fleet_calibration(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("TEST 2: OUT-OF-SAMPLE EYALET RÜZGAR KALİBRASYONU (v^3 YERİNE VERİ BAZLI)")
    print("=" * 72)

    df = df.copy()
    # 24s önceki temiz 3-model hızı ve karesi (yumuşak doğrusal olmayan eyalet eğrisi)
    feat_cols = [
        "ecmwf_wind_d1_ms",
        "gfs_wind_d1_ms",
        "gem_wind_d1_ms",
    ]
    for c in feat_cols:
        df[f"{c}_sq"] = df[c] ** 2
    model_cols = feat_cols + [f"{c}_sq" for c in feat_cols]

    train = df[df["timestamp_utc"] < TRAIN_END_UTC]
    test = df[df["timestamp_utc"] >= TRAIN_END_UTC]

    beta = fit_ridge(train[model_cols].to_numpy(), train["wind_capacity_factor"].to_numpy(), alpha=25.0)
    df["nwp_cf_pred_d1"] = np.clip(predict_ridge(df[model_cols].to_numpy(), beta), 0.0, 0.90)
    df["nwp_wind_pred_mw"] = df["nwp_cf_pred_d1"] * df["wind_mcr_mw"]

    # 3-model ortalaması vs AESO OPT farkı (negatif = hava modelleri AESO'dan daha az rüzgar bekliyor)
    df["nwp_minus_aeso_mw"] = df["nwp_wind_pred_mw"] - df["wind_forecast_opt_mw"]
    # 24 saatlik toplu model revizyonu (d1 - d2): negatif = modeller son 24s'te rüzgarı aşağı çekti
    df["ens_rev_24h_ms"] = df[["ecmwf_rev_24h_ms", "gfs_rev_24h_ms", "gem_rev_24h_ms"]].mean(axis=1)

    for split_name, sub in [("IN-SAMPLE  (2024-03 -> 2025-06)", df[df["timestamp_utc"] < TRAIN_END_UTC]),
                            ("OUT-SAMPLE (2025-07 -> 2026-12)", df[df["timestamp_utc"] >= TRAIN_END_UTC])]:
        r_cf = sub["wind_capacity_factor"].corr(sub["nwp_cf_pred_d1"])
        mae_nwp = (sub["actual_wind_mw"] - sub["nwp_wind_pred_mw"]).abs().mean()
        mae_aeso = (sub["actual_wind_mw"] - sub["wind_forecast_opt_mw"]).abs().mean()
        r_err_signal = sub["wind_forecast_error_mw"].corr(sub["nwp_minus_aeso_mw"])
        print(
            f"  {split_name} | NWP CF r={r_cf:.4f} | NWP MAE={mae_nwp:.0f} MW "
            f"(AESO MAE={mae_aeso:.0f} MW) | corr(NWP-AESO, AESO_Err)={r_err_signal:.4f}"
        )

    return df


def section_3_signal_stress_test(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("TEST 3: SIZINTISIZ (d1 / d1-d2) SİNYALLERİN SPEARMAN & REJİM STRESS-TESTİ")
    print("=" * 72)

    signals = [
        "nwp_minus_aeso_mw",       # Hava modelleri AESO'dan düşük mü?
        "ens_rev_24h_ms",          # Son 24s'te modeller rüzgarı aşağı mı revize etti?
        "model_wind_std_d1_ms",    # ECMWF-GFS-GEM ne kadar kavga ediyor?
        "ecmwf_minus_gem_d1_ms",   # Avrupa vs Kanada ayrışması
        "ecmwf_minus_gfs_d1_ms",   # Avrupa vs ABD ayrışması
        "temp_d1_mean_c",          # Sıcaklık rejimi
        "forecast_net_load_mw",    # Beklenen net yük (arz yastığı proxy)
        "wind_band_width_mw",      # AESO'nun kendi belirsizlik bandı (MAX - MIN)
    ]

    targets = [
        ("wind_forecast_error_mw", "Wind_Err"),
        ("price_forecast_error", "Price_Surprise"),
        ("pool_price", "Pool_Price"),
    ]

    # Sadece Curtailment olmayan (pool_price > 5) saatlerde rüzgar hatası, tüm saatlerde fiyat
    for split_name, sub in [("IN-SAMPLE (2024-2025 H1)", df[df["timestamp_utc"] < TRAIN_END_UTC]),
                            ("OUT-OF-SAMPLE (2025 H2-2026)", df[df["timestamp_utc"] >= TRAIN_END_UTC])]:
        print(f"\n--- {split_name} (Spearman rho) ---")
        rows = []
        sub_nc = sub[sub["pool_price"] > 5.0]
        for sig in signals:
            row = {"Sinyal": sig}
            for t_col, t_label in targets:
                base = sub_nc if t_col == "wind_forecast_error_mw" else sub
                valid = base[[sig, t_col]].dropna()
                rho, pval = stats.spearmanr(valid[sig], valid[t_col])
                star = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else ""))
                row[t_label] = f"{rho:+.3f}{star}"
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))

    # Kilit Rejim Matrisi: Yüksek Net Yük + Modeller AESO'dan daha düşük rüzgar diyorsa?
    print("\n--- REJİM MATRİSİ (OUT-OF-SAMPLE: 2025-07 -> 2026-12) ---")
    oos = df[df["timestamp_utc"] >= TRAIN_END_UTC].copy()
    nl_q75 = df.loc[df["timestamp_utc"] < TRAIN_END_UTC, "forecast_net_load_mw"].quantile(0.75)
    std_q75 = df.loc[df["timestamp_utc"] < TRAIN_END_UTC, "model_wind_std_d1_ms"].quantile(0.75)

    regimes = [
        ("Tüm OOS Saatler (Baz)", pd.Series(True, index=oos.index)),
        ("Yüksek Net Yük (>IS P75)", oos["forecast_net_load_mw"] >= nl_q75),
        ("Yüksek Net Yük + NWP < AESO (-300 MW)", (oos["forecast_net_load_mw"] >= nl_q75) & (oos["nwp_minus_aeso_mw"] <= -300)),
        ("Yüksek Net Yük + NWP > AESO (+300 MW)", (oos["forecast_net_load_mw"] >= nl_q75) & (oos["nwp_minus_aeso_mw"] >= 300)),
        ("Yüksek Net Yük + 24s Aşağı Revizyon (<-1.5 m/s)", (oos["forecast_net_load_mw"] >= nl_q75) & (oos["ens_rev_24h_ms"] <= -1.5)),
        ("Yüksek Net Yük + Yüksek Model Kavgası (>IS P75)", (oos["forecast_net_load_mw"] >= nl_q75) & (oos["model_wind_std_d1_ms"] >= std_q75)),
        ("Yüksek Net Yük + Aşırı Soğuk (<-15°C)", (oos["forecast_net_load_mw"] >= nl_q75) & (oos["temp_d1_mean_c"] < -15)),
    ]
    r_rows = []
    for label, mask in regimes:
        s = oos.loc[mask]
        r_rows.append({
            "Rejim (OOS)": label,
            "Saat": len(s),
            "Ort_Fiyat_$": round(s["pool_price"].mean(), 1) if len(s) else np.nan,
            "Ort_Sürpriz_$": round(s["price_forecast_error"].mean(), 1) if len(s) else np.nan,
            "Spike_>=150_%": round((s["pool_price"] >= 150).mean() * 100, 1) if len(s) else np.nan,
            "Wind_Err_MW": round(s["wind_forecast_error_mw"].mean(), 0) if len(s) else np.nan,
        })
    print(pd.DataFrame(r_rows).to_string(index=False))


def section_4_bess_economic_ceiling(df: pd.DataFrame, cfg: dict) -> None:
    print("\n" + "=" * 72)
    print("TEST 4: BATARYA (BESS) GERÇEK MALİYET SONRASI GÜNLÜK SPREAD TAVANI")
    print("=" * 72)

    bess = cfg["bess"]
    eta = float(bess["round_trip_efficiency"])
    rate_dos = float(bess["rate_dos_cad_per_mwh"])
    or_pct = float(bess["or_charge_pct"])
    deg = float(bess["degradation_cad_per_mwh"])
    tz = cfg["market"]["timezone"]

    tmp = df.copy()
    tmp["local_date"] = tmp["timestamp_utc"].dt.tz_convert(tz).dt.date
    tmp["year"] = tmp["timestamp_utc"].dt.tz_convert(tz).dt.year

    daily_rows = []
    for d_val, g in tmp.groupby("local_date"):
        if len(g) < 23:
            continue
        prices = g["pool_price"].sort_values().to_numpy()
        p_bot2 = prices[:2].mean()
        p_top2 = prices[-2:].mean()
        raw_spread = p_top2 - p_bot2

        # 1 MWh deşarj için gerçek maliyetler sonrası net kâr (CAD/MWh)
        charge_cost_per_discharged = (p_bot2 * (1.0 + or_pct) + rate_dos) / eta
        net_margin_with_deg = p_top2 - charge_cost_per_discharged - deg
        net_margin_no_deg = p_top2 - charge_cost_per_discharged

        # 24 saatlik günlük sinyaller (tamamen d1 bazlı)
        daily_rows.append({
            "date": d_val,
            "year": int(g["year"].iloc[0]),
            "raw_spread": raw_spread,
            "net_margin_with_deg": net_margin_with_deg,
            "net_margin_no_deg": net_margin_no_deg,
            "max_fcst_net_load": g["forecast_net_load_mw"].max(),
            "mean_model_std": g["model_wind_std_d1_ms"].mean(),
            "min_rev_24h": g["ens_rev_24h_ms"].min(),
            "min_temp_d1": g["temp_d1_mean_c"].min(),
            "mean_nwp_minus_aeso": g["nwp_minus_aeso_mw"].mean(),
        })

    ddf = pd.DataFrame(daily_rows)
    print(
        f"Parametreler: RTE={eta:.0%}, Rate DOS={rate_dos:.2f} $/MWh, "
        f"OR={or_pct:.2%}, Degradasyon={deg:.1f} $/MWh"
    )
    print(f"0$ şarjda bile başabaş deşarj eşiği: {(rate_dos/eta + deg):.2f} $/MWh\n")

    y_rows = []
    for yr, g in ddf.groupby("year"):
        y_rows.append({
            "Yıl": yr,
            "Gün": len(g),
            "Med_Ham_Spread_$": round(g["raw_spread"].median(), 1),
            "Ort_Ham_Spread_$": round(g["raw_spread"].mean(), 1),
            "Kârlı_Gün_%(Deg_Dahil)": round((g["net_margin_with_deg"] > 0).mean() * 100, 1),
            "Kârlı_Gün_%(Deg_Hariç)": round((g["net_margin_no_deg"] > 0).mean() * 100, 1),
            "Ort_Pozitif_Marj_$": round(g["net_margin_with_deg"].clip(lower=0).mean(), 1),
        })
    print(pd.DataFrame(y_rows).to_string(index=False))

    print("\n--- Günlük Kârlı Spread ile d1 Sinyallerinin İlişkisi (Spearman rho) ---")
    for col in ["max_fcst_net_load", "mean_model_std", "min_rev_24h", "min_temp_d1", "mean_nwp_minus_aeso"]:
        valid = ddf[[col, "raw_spread"]].dropna()
        rho, pval = stats.spearmanr(valid[col], valid["raw_spread"])
        print(f"  {col:22s} vs Daily Raw Spread : rho = {rho:+.3f} (p = {pval:.2e})")


def main() -> None:
    cfg = load_config()
    raw = pd.read_parquet(MASTER_PATH)

    # Üç hava modeli ve AESO'nun tamamının dolu olduğu temiz ortak pencere
    req_cols = [
        "pool_price",
        "forecast_pool_price",
        "actual_load_mw",
        "forecast_load_mw",
        "actual_wind_mw",
        "wind_forecast_opt_mw",
        "wind_mcr_mw",
        "ecmwf_wind_d1_ms",
        "gfs_wind_d1_ms",
        "gem_wind_d1_ms",
        "temp_d1_mean_c",
    ]
    df = raw.dropna(subset=req_cols).sort_values("timestamp_utc").reset_index(drop=True)
    print(
        f"Temiz ortak analiz penceresi: {len(df):,} saat "
        f"({df['timestamp_utc'].min()} -> {df['timestamp_utc'].max()})"
    )

    section_1_curtailment_audit(df)
    df = section_2_fleet_calibration(df)
    section_3_signal_stress_test(df)
    section_4_bess_economic_ceiling(df, cfg)


if __name__ == "__main__":
    main()
