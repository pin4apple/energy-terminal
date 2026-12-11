from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.optimize import linprog

CONFIG_PATH = Path("configs/alberta.yaml")
MASTER_PATH = Path("data/processed/master_dataset.parquet")
DAILY_OUT_PATH = Path("data/processed/bess_backtest_daily.parquet")
HOURLY_OUT_PATH = Path("data/processed/bess_backtest_hourly.parquet")

TRAIN_END_UTC = pd.Timestamp("2025-07-01 00:00:00+00:00")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 100.0):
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
    d["log_price"] = np.log1p(d["pool_price"].clip(lower=0))
    d["price_lag24"] = d["pool_price"].shift(24)
    d["price_lag168"] = d["pool_price"].shift(168)
    d["log_price_lag24"] = np.log1p(d["price_lag24"].clip(lower=0))
    d["log_price_lag168"] = np.log1p(d["price_lag168"].clip(lower=0))
    d["hour_roll14_logp"] = (
        d.groupby("hour_local")["log_price"]
        .transform(lambda s: s.shift(1).rolling(14, min_periods=7).mean())
    )
    # Terminal SoC değerlemesi için sızıntısız 14 günlük medyan fiyat (24s gecikmeli)
    d["roll14_med_price"] = d["pool_price"].shift(24).rolling(24 * 14, min_periods=48).median()
    d["load_lag24"] = d["actual_load_mw"].shift(24)

    d["sin_h"] = np.sin(2 * np.pi * d["hour_local"] / 24.0)
    d["cos_h"] = np.cos(2 * np.pi * d["hour_local"] / 24.0)
    d["sin_2h"] = np.sin(4 * np.pi * d["hour_local"] / 24.0)
    d["cos_2h"] = np.cos(4 * np.pi * d["hour_local"] / 24.0)
    d["sin_m"] = np.sin(2 * np.pi * d["month_local"] / 12.0)
    d["cos_m"] = np.cos(2 * np.pi * d["month_local"] / 12.0)
    d["is_weekend"] = (d["dayofweek_local"] >= 5).astype(float)

    for m in ("ecmwf", "gfs", "gem"):
        d[f"{m}_w_sq"] = d[f"{m}_wind_d1_ms"] ** 2
        d[f"{m}_heat"] = np.maximum(d[f"{m}_temp_d1_c"] - 18.0, 0.0)
        d[f"{m}_cold"] = np.maximum(-10.0 - d[f"{m}_temp_d1_c"], 0.0)

    d["ens_rev_24h"] = d[["ecmwf_rev_24h_ms", "gfs_rev_24h_ms", "gem_rev_24h_ms"]].mean(axis=1)
    d["eg_rev_24h"] = d[["ecmwf_rev_24h_ms", "gem_rev_24h_ms"]].mean(axis=1)
    d["model_wind_cv"] = d["model_wind_std_d1_ms"] / (d["ens_wind_d1_mean_ms"] + 1.5)
    d["ens_wind_ramp3h"] = d["ens_wind_d1_mean_ms"] - d["ens_wind_d1_mean_ms"].shift(3)
    d["eg_wind_mean"] = 0.5 * (d["ecmwf_wind_d1_ms"] + d["gem_wind_d1_ms"])
    d["eg_wind_ramp3h"] = d["eg_wind_mean"] - d["eg_wind_mean"].shift(3)
    return d


def solve_daily_bess_lp(
    forecast_prices: np.ndarray,
    soc_init: float,
    bess_cfg: dict,
    terminal_ref_price: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tek günlük (T=23/24/25 saat) optimal batarya şarj/deşarj LP çözücüsü.
    Değişkenler: [c_0..c_{T-1}, d_0..d_{T-1}, E_1..E_T]
    - c_t: Şebekeden çekilen enerji (MWh)
    - d_t: Şebekeye basılan enerji (MWh)
    - E_{t+1}: Saat sonu batarya içi enerji (MWh)
    """
    T = len(forecast_prices)
    p_hat = np.maximum(np.asarray(forecast_prices, dtype=float), 0.0)

    p_max = float(bess_cfg["power_mw"])
    e_cap = float(bess_cfg["energy_mwh"])
    eta_rt = float(bess_cfg["round_trip_efficiency"])
    eta_c = np.sqrt(eta_rt)
    eta_d = np.sqrt(eta_rt)
    e_min = float(bess_cfg["min_soc"]) * e_cap
    e_max = float(bess_cfg["max_soc"]) * e_cap
    rate_dos = float(bess_cfg["rate_dos_cad_per_mwh"])
    or_pct = float(bess_cfg["or_charge_pct"])
    deg = float(bess_cfg["degradation_cad_per_mwh"])

    # Amaç fonksiyonu (minimize: maliyet - gelir - gün sonu kalan enerji değeri)
    c_obj = np.zeros(3 * T, dtype=float)
    # Şarj maliyeti: p_hat*(1 + OR) + Rate_DOS
    c_obj[:T] = p_hat * (1.0 + or_pct) + rate_dos
    # Deşarj net geliri: -(p_hat - degradation)
    c_obj[T : 2 * T] = -(p_hat - deg)
    # Gün sonu E_T için muhafazakar devir değeri (gece yarısı zorla 0$'a boşaltmayı önler)
    v_term = max(0.0, (float(terminal_ref_price) - deg) * eta_d)
    c_obj[3 * T - 1] = -v_term

    # Eşitlik kısıtları (Enerji dengesi): E_{t+1} - E_t - eta_c*c_t + (1/eta_d)*d_t = 0
    A_eq = np.zeros((T, 3 * T), dtype=float)
    b_eq = np.zeros(T, dtype=float)
    for t in range(T):
        A_eq[t, t] = -eta_c                 # c_t
        A_eq[t, T + t] = 1.0 / eta_d        # d_t
        A_eq[t, 2 * T + t] = 1.0            # E_{t+1}
        if t == 0:
            b_eq[t] = soc_init
        else:
            A_eq[t, 2 * T + t - 1] = -1.0   # -E_t

    bounds = (
        [(0.0, p_max)] * T
        + [(0.0, p_max)] * T
        + [(e_min, e_max)] * T
    )

    res = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        # Çözücü hatası olursa güvenli bekleme (sıfır işlem)
        return np.zeros(T), np.zeros(T), np.full(T, soc_init)

    x = res.x
    return x[:T], x[T : 2 * T], x[2 * T : 3 * T]


def run_strategy_backtest(
    test_df: pd.DataFrame,
    signal_col: str,
    bess_cfg: dict,
    tz: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tüm OOS boyunca gün gün rolling-horizon LP çalıştırır,
    gerçekleşen pool_price üzerinden nakit P&L hesaplar.
    """
    e_cap = float(bess_cfg["energy_mwh"])
    soc = 0.50 * e_cap  # Başlangıç: %50 dolu
    rate_dos = float(bess_cfg["rate_dos_cad_per_mwh"])
    or_pct = float(bess_cfg["or_charge_pct"])
    deg = float(bess_cfg["degradation_cad_per_mwh"])
    usable_mwh = (float(bess_cfg["max_soc"]) - float(bess_cfg["min_soc"])) * e_cap

    df = test_df.copy()
    df["local_date"] = df["timestamp_utc"].dt.tz_convert(tz).dt.date

    hourly_records = []
    daily_records = []

    for d_val, g in df.groupby("local_date", sort=True):
        if len(g) < 23:
            continue

        fcst = g[signal_col].to_numpy(dtype=float)
        actual = g["pool_price"].to_numpy(dtype=float)
        ref_p = float(g["roll14_med_price"].iloc[0])

        c_mwh, d_mwh, soc_path = solve_daily_bess_lp(fcst, soc, bess_cfg, ref_p)

        # Eşzamanlı şarj/deşarj güvenlik kontrolü
        simul_viol = int(np.sum((c_mwh > 1e-4) & (d_mwh > 1e-4)))

        # Gerçekleşen AESO Pool Price ile nakit yerleşim (CAD)
        charge_cost = c_mwh * (actual * (1.0 + or_pct) + rate_dos)
        discharge_rev = d_mwh * actual
        deg_cost = d_mwh * deg
        net_pnl = discharge_rev - charge_cost - deg_cost

        soc = float(soc_path[-1])

        daily_records.append({
            "local_date": d_val,
            "strategy": signal_col,
            "hours": len(g),
            "charge_mwh": float(c_mwh.sum()),
            "discharge_mwh": float(d_mwh.sum()),
            "cycles": float(d_mwh.sum() / usable_mwh),
            "gross_rev_cad": float(discharge_rev.sum()),
            "charge_cost_cad": float(charge_cost.sum()),
            "deg_cost_cad": float(deg_cost.sum()),
            "net_pnl_cad": float(net_pnl.sum()),
            "soc_end_mwh": soc,
            "simul_violations": simul_viol,
        })

        h_df = pd.DataFrame({
            "timestamp_utc": g["timestamp_utc"].to_numpy(),
            "local_date": d_val,
            "strategy": signal_col,
            "pool_price": actual,
            "pred_price": fcst,
            "charge_mwh": c_mwh,
            "discharge_mwh": d_mwh,
            "soc_end_mwh": soc_path,
            "net_pnl_cad": net_pnl,
        })
        hourly_records.append(h_df)

    return pd.DataFrame(daily_records), pd.concat(hourly_records, ignore_index=True)


def summarize_results(
    daily_all: pd.DataFrame,
    baseline_name: str,
    oracle_name: str,
    power_mw: float,
) -> pd.DataFrame:
    oracle_pnl = daily_all.loc[daily_all["strategy"] == oracle_name, "net_pnl_cad"].sum()
    base_daily = (
        daily_all.loc[daily_all["strategy"] == baseline_name, ["local_date", "net_pnl_cad"]]
        .set_index("local_date")["net_pnl_cad"]
    )
    base_total = float(base_daily.sum())

    rows = []
    for strat, g in daily_all.groupby("strategy", sort=False):
        g = g.sort_values("local_date")
        n_days = len(g)
        years = n_days / 365.0
        total_pnl = float(g["net_pnl_cad"].sum())
        ann_pnl = total_pnl / years
        ann_per_mw = ann_pnl / power_mw

        cum = g["net_pnl_cad"].cumsum()
        max_dd = float((cum - cum.cummax()).min())
        active_days = g[g["discharge_mwh"] > 0.1]
        win_rate = float((active_days["net_pnl_cad"] > 0).mean() * 100) if len(active_days) else 0.0
        daily_std = float(g["net_pnl_cad"].std())
        sharpe = (float(g["net_pnl_cad"].mean()) / daily_std * np.sqrt(365)) if daily_std > 0 else 0.0
        ann_cycles = float(g["cycles"].sum() / years)
        viol = int(g["simul_violations"].sum())

        # Baseline'a göre eşli t-testi (istatistiksel anlamlılık)
        if strat not in (baseline_name, oracle_name):
            s_daily = g.set_index("local_date")["net_pnl_cad"]
            diff = (s_daily - base_daily).dropna()
            t_stat, p_val = stats.ttest_1samp(diff, 0.0)
            p_str = f"{p_val:.4f}"
        else:
            p_str = "-"

        rows.append({
            "Strateji": strat,
            "Net_PnL_CAD": round(total_pnl, 0),
            "Yıllık_CAD/MW": round(ann_per_mw, 0),
            "Fark_vs_Baz_CAD": round(total_pnl - base_total, 0),
            "Oracle_%": round(total_pnl / oracle_pnl * 100, 1) if oracle_pnl > 0 else np.nan,
            "Aktif_Win_%": round(win_rate, 1),
            "Sharpe": round(sharpe, 2),
            "MaxDD_CAD": round(max_dd, 0),
            "Çevrim/Yıl": round(ann_cycles, 0),
            "p_vs_Baz": p_str,
            "İhlal": viol,
        })

    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    tz = cfg["market"]["timezone"]
    bess_cfg = cfg["bess"]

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

    all_needed = sorted(
        {c for cols in model_sets.values() for c in cols}
        | {"log_price", "pool_price", "roll14_med_price"}
    )
    clean = df.dropna(subset=all_needed).reset_index(drop=True)
    train = clean[clean["timestamp_utc"] < TRAIN_END_UTC].copy()
    test = clean[clean["timestamp_utc"] >= TRAIN_END_UTC].copy()

    # Sızıntısız walk-forward fiyat eğrisi tahminleri
    for name, cols in model_sets.items():
        m = fit_ridge(train[cols].to_numpy(), train["log_price"].to_numpy(), alpha=100.0)
        test[name] = np.maximum(np.expm1(pred_ridge(test[cols].to_numpy(), m)), 0.0)

    test["Oracle_Ceiling"] = test["pool_price"]
    strategies = list(model_sets.keys()) + ["Oracle_Ceiling"]

    print(
        f"BESS Backtest Başlıyor | 10 MW / 20 MWh | RTE={bess_cfg['round_trip_efficiency']:.0%} | "
        f"DOS={bess_cfg['rate_dos_cad_per_mwh']} $ | OR={bess_cfg['or_charge_pct']:.2%} | "
        f"Deg={bess_cfg['degradation_cad_per_mwh']} $/MWh"
    )
    print(f"OOS Test Aralığı: {test['timestamp_utc'].min()} -> {test['timestamp_utc'].max()}\n")

    daily_frames = []
    hourly_frames = []
    for strat in strategies:
        d_res, h_res = run_strategy_backtest(test, strat, bess_cfg, tz)
        daily_frames.append(d_res)
        hourly_frames.append(h_res)

    daily_all = pd.concat(daily_frames, ignore_index=True)
    hourly_all = pd.concat(hourly_frames, ignore_index=True)

    daily_all.to_parquet(DAILY_OUT_PATH, index=False)
    hourly_all.to_parquet(HOURLY_OUT_PATH, index=False)

    print("=" * 112)
    print("ADIM 5 SONUÇ TABLOSU: 10 MW / 20 MWh BESS OUT-OF-SAMPLE NET P&L (2025-07 -> 2026-11, ~17 AY)")
    print("=" * 112)
    summary = summarize_results(
        daily_all, "Bot1_PriceOnly", "Oracle_Ceiling", float(bess_cfg["power_mw"])
    )
    print(summary.to_string(index=False))

    # Maliyet Hassasiyet Taraması (Sadece Baseline vs En İyi 2 Hava Stratejisi vs Oracle)
    print("\n" + "=" * 90)
    print("MALİYET HASSASİYET TARAMASI (DEGRADASYON $/MWh DEĞİŞTİKÇE NET P&L & FARK)")
    print("=" * 90)
    sens_rows = []
    for deg_val in (0.0, 10.0, 15.0, 25.0):
        cfg_s = dict(bess_cfg)
        cfg_s["degradation_cad_per_mwh"] = deg_val
        p_map = {}
        for s_name in ("Bot1_PriceOnly", "Bot4_GEM_Only", "Bot5_ECMWF_GEM", "Oracle_Ceiling"):
            d_s, _ = run_strategy_backtest(test, s_name, cfg_s, tz)
            p_map[s_name] = float(d_s["net_pnl_cad"].sum())
        sens_rows.append({
            "Deg_$/MWh": deg_val,
            "PriceOnly_CAD": round(p_map["Bot1_PriceOnly"], 0),
            "GEM_Only_CAD": round(p_map["Bot4_GEM_Only"], 0),
            "ECMWF_GEM_CAD": round(p_map["Bot5_ECMWF_GEM"], 0),
            "GEM_Fark_vs_Baz": round(p_map["Bot4_GEM_Only"] - p_map["Bot1_PriceOnly"], 0),
            "Oracle_CAD": round(p_map["Oracle_Ceiling"], 0),
        })
    print(pd.DataFrame(sens_rows).to_string(index=False))
    print(f"\nKaydedildi: {DAILY_OUT_PATH} ve {HOURLY_OUT_PATH}")


if __name__ == "__main__":
    main()
