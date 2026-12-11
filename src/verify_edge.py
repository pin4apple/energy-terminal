from pathlib import Path
import numpy as np
import pandas as pd
import yaml

CONFIG_PATH = Path("configs/alberta.yaml")
MASTER_PATH = Path("data/processed/master_dataset.parquet")
TRAIN_END_UTC = pd.Timestamp("2025-07-01 00:00:00+00:00")


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    Xa = np.column_stack([np.ones(len(Xs)), Xs])
    reg = np.eye(Xa.shape[1]) * alpha
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
    return beta, mu, sd


def pred_ridge(X: np.ndarray, model) -> np.ndarray:
    beta, mu, sd = model
    Xs = (X - mu) / sd
    Xa = np.column_stack([np.ones(len(Xs)), Xs])
    return Xa @ beta


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Sadece dünün (24s öncesi) ve daha eski fiyat/yük bilgisi (SIFIR LOOK-AHEAD)
    d["price_lag24"] = d["pool_price"].shift(24)
    d["price_lag168"] = d["pool_price"].shift(168)
    d["log_price_lag24"] = np.log1p(d["price_lag24"].clip(lower=0))
    d["log_price_lag168"] = np.log1p(d["price_lag168"].clip(lower=0))
    # Son 14 günün aynı saatindeki ortalama log fiyat (24s gecikmeli -> sıfır sızıntı)
    d["log_price"] = np.log1p(d["pool_price"].clip(lower=0))
    d["hour_roll14_logp"] = (
        d.groupby("hour_local")["log_price"]
        .transform(lambda s: s.shift(1).rolling(14, min_periods=7).mean())
    )
    d["load_lag24"] = d["actual_load_mw"].shift(24)

    # Döngüsel saat/ay ve hafta sonu
    d["sin_h"] = np.sin(2 * np.pi * d["hour_local"] / 24.0)
    d["cos_h"] = np.cos(2 * np.pi * d["hour_local"] / 24.0)
    d["sin_2h"] = np.sin(4 * np.pi * d["hour_local"] / 24.0)
    d["cos_2h"] = np.cos(4 * np.pi * d["hour_local"] / 24.0)
    d["sin_m"] = np.sin(2 * np.pi * d["month_local"] / 12.0)
    d["cos_m"] = np.cos(2 * np.pi * d["month_local"] / 12.0)
    d["is_weekend"] = (d["dayofweek_local"] >= 5).astype(float)

    # Hava öznitelikleri (tamamı d1 veya d1-d2: 24s önceden belli)
    for m in ("ecmwf", "gfs", "gem"):
        d[f"{m}_w_sq"] = d[f"{m}_wind_d1_ms"] ** 2
        d[f"{m}_heat"] = np.maximum(d[f"{m}_temp_d1_c"] - 18.0, 0.0)
        d[f"{m}_cold"] = np.maximum(-10.0 - d[f"{m}_temp_d1_c"], 0.0)

    d["ens_rev_24h"] = d[["ecmwf_rev_24h_ms", "gfs_rev_24h_ms", "gem_rev_24h_ms"]].mean(axis=1)
    # Normalize model ayrışması (heteroskedasticity düzeltmeli CV)
    d["model_wind_cv"] = d["model_wind_std_d1_ms"] / (d["ens_wind_d1_mean_ms"] + 1.5)
    # Rüzgar rampası (d1 tahminindeki 3 saatlik düşüş/yükseliş — geleceği değil yarının tahmin eğimini kullanır)
    d["ens_wind_ramp3h"] = d["ens_wind_d1_mean_ms"] - d["ens_wind_d1_mean_ms"].shift(3)
    return d


def eval_daily_ranking(test_df: pd.DataFrame, pred_col: str, tz: str) -> dict:
    tmp = test_df.copy()
    tmp["local_date"] = tmp["timestamp_utc"].dt.tz_convert(tz).dt.date

    spearmans = []
    captured_spreads = []
    oracle_spreads = []

    for _, g in tmp.groupby("local_date"):
        if len(g) < 23:
            continue
        actual = g["pool_price"].to_numpy()
        pred = g[pred_col].to_numpy()

        # Gün içi sıralama korelasyonu
        if np.std(pred) > 1e-8 and np.std(actual) > 1e-8:
            spearmans.append(pd.Series(pred).corr(pd.Series(actual), method="spearman"))

        # Tahmine göre en ucuz 2 saatte al, en pahalı 2 saatte sat (ham spread yakalama testi)
        buy_idx = np.argsort(pred)[:2]
        sell_idx = np.argsort(pred)[-2:]
        captured_spreads.append(actual[sell_idx].mean() - actual[buy_idx].mean())

        # Oracle (mükemmel öngörü)
        s_act = np.sort(actual)
        oracle_spreads.append(s_act[-2:].mean() - s_act[:2].mean())

    mean_cap = float(np.mean(captured_spreads))
    mean_orc = float(np.mean(oracle_spreads))
    return {
        "Gün_İçi_Rank_r": round(float(np.nanmean(spearmans)), 3),
        "Yakalanan_Ham_Spread_$": round(mean_cap, 2),
        "Oracle_Spread_$": round(mean_orc, 2),
        "Yakalama_Oranı_%": round(mean_cap / mean_orc * 100, 1),
    }


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tz = cfg["market"]["timezone"]

    raw = pd.read_parquet(MASTER_PATH)
    df = build_features(raw)

    base_cols = [
        "hour_roll14_logp", "log_price_lag24", "log_price_lag168", "load_lag24",
        "sin_h", "cos_h", "sin_2h", "cos_2h", "sin_m", "cos_m", "is_weekend",
    ]
    model_sets = {
        "1. Fiyat-Geçmişi Baseline (Hava Yok)": base_cols,
        "2. Sadece GFS (ABD)": base_cols + ["gfs_wind_d1_ms", "gfs_w_sq", "gfs_temp_d1_c", "gfs_heat", "gfs_cold"],
        "3. Sadece ECMWF (Avrupa)": base_cols + ["ecmwf_wind_d1_ms", "ecmwf_w_sq", "ecmwf_temp_d1_c", "ecmwf_heat", "ecmwf_cold"],
        "4. Sadece GEM (Kanada)": base_cols + ["gem_wind_d1_ms", "gem_w_sq", "gem_temp_d1_c", "gem_heat", "gem_cold"],
        "5. 3-Model Ensemble + Rev + CV": base_cols + [
            "ecmwf_wind_d1_ms", "ecmwf_w_sq", "gfs_wind_d1_ms", "gfs_w_sq", "gem_wind_d1_ms", "gem_w_sq",
            "ecmwf_temp_d1_c", "ecmwf_heat", "ecmwf_cold", "gem_temp_d1_c", "gem_heat", "gem_cold",
            "ens_rev_24h", "model_wind_cv", "ens_wind_ramp3h",
        ],
    }

    all_needed = sorted({c for cols in model_sets.values() for c in cols} | {"log_price", "pool_price"})
    clean = df.dropna(subset=all_needed).reset_index(drop=True)
    train = clean[clean["timestamp_utc"] < TRAIN_END_UTC].copy()
    test = clean[clean["timestamp_utc"] >= TRAIN_END_UTC].copy()

    print(f"Walk-Forward | Eğitim: {len(train):,} saat | OOS Test: {len(test):,} saat (2025-07 -> 2026-12)\n")
    rows = []
    for name, cols in model_sets.items():
        m = fit_ridge(train[cols].to_numpy(), train["log_price"].to_numpy(), alpha=100.0)
        test[name] = np.expm1(pred_ridge(test[cols].to_numpy(), m))
        res = eval_daily_ranking(test, name, tz)
        rows.append({"Strateji (Tamamı Sızıntısız d1)": name, **res})

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
