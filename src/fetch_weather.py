import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yaml

CONFIG_PATH = Path("configs/alberta.yaml")
AESO_PATH = Path("data/processed/aeso_market.parquet")
WEATHER_OUT_PATH = Path("data/processed/weather_models.parquet")
MASTER_OUT_PATH = Path("data/processed/master_dataset.parquet")

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Kısa model takma adları
MODEL_ALIAS = {
    "ecmwf_ifs025": "ecmwf",
    "gfs_seamless": "gfs",
    "gem_seamless": "gem",
}

HOURLY_VARS = [
    "wind_speed_100m",
    "wind_speed_100m_previous_day1",
    "wind_speed_100m_previous_day2",
    "wind_speed_80m",
    "wind_speed_80m_previous_day1",
    "wind_speed_80m_previous_day2",
    "wind_speed_10m",
    "wind_speed_10m_previous_day1",
    "temperature_2m",
    "temperature_2m_previous_day1",
]

# Hellmann rüzgar kayması düzeltmesi (80m -> 100m, açık ova alpha=0.143)
SHEAR_80_TO_100 = (100.0 / 80.0) ** 0.143


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def iter_date_chunks(start: date, end: date, chunk_days: int = 120):
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def wind_speed_to_power_proxy(v_ms: pd.Series) -> pd.Series:
    """
    Standart rüzgar türbini fiziksel güç eğrisi yaklaşımı (0-1 kapasite faktörü proxy'si):
    - Cut-in: 3 m/s, Rated: 12 m/s, Cut-out: 25 m/s
    """
    v = v_ms.astype(float)
    scaled = ((v - 3.0) / (12.0 - 3.0)).clip(lower=0.0, upper=1.0) ** 3
    scaled = scaled.where(v <= 25.0, 0.0)
    return scaled.where(v.notna(), np.nan)


def fetch_site_model(
    client: httpx.Client,
    site: dict,
    model_name: str,
    start: date,
    end: date,
    chunk_days: int = 120,
) -> pd.DataFrame:
    frames = []
    chunks = list(iter_date_chunks(start, end, chunk_days=chunk_days))

    for idx, (c_start, c_end) in enumerate(chunks, 1):
        params = {
            "latitude": site["lat"],
            "longitude": site["lon"],
            "start_date": c_start.isoformat(),
            "end_date": c_end.isoformat(),
            "models": model_name,
            "hourly": ",".join(HOURLY_VARS),
            "wind_speed_unit": "ms",
            "timezone": "GMT",
        }
        for attempt in range(1, 5):
            try:
                resp = client.get(PREVIOUS_RUNS_URL, params=params)
                if resp.status_code == 200:
                    hourly = resp.json().get("hourly", {})
                    if not hourly or "time" not in hourly:
                        raise RuntimeError(f"Boş hourly yanıtı: {resp.text[:250]}")
                    chunk_df = pd.DataFrame(hourly)
                    chunk_df["timestamp_utc"] = pd.to_datetime(chunk_df["time"], utc=True)
                    chunk_df = chunk_df.drop(columns=["time"])
                    for col in HOURLY_VARS:
                        if col in chunk_df.columns:
                            chunk_df[col] = pd.to_numeric(chunk_df[col], errors="coerce")
                        else:
                            chunk_df[col] = np.nan
                    frames.append(chunk_df)
                    break
                elif resp.status_code in (429, 500, 502, 503, 504):
                    wait = 2.0 * attempt
                    print(f"    HTTP {resp.status_code}, {wait:.1f}s bekleniyor...")
                    time.sleep(wait)
                else:
                    raise RuntimeError(
                        f"Open-Meteo Hatası ({resp.status_code}) "
                        f"[{site['name']} / {model_name} / {c_start}->{c_end}]: {resp.text[:300]}"
                    )
            except httpx.RequestError as exc:
                wait = 2.0 * attempt
                print(f"    Bağlantı hatası ({exc}), {wait:.1f}s bekleniyor...")
                time.sleep(wait)
        else:
            raise RuntimeError(f"{site['name']}/{model_name} ({c_start}->{c_end}) çekilemedi.")

        time.sleep(0.45)

    out = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["timestamp_utc"])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    print(f"  [OK] {site['name']:14s} | {model_name:14s} | {len(out):,} saat")
    return out


def aggregate_model_across_sites(
    site_dfs: list[tuple[float, pd.DataFrame]],
    alias: str,
) -> tuple[pd.DataFrame, str]:
    """
    3 rüzgar sahasını configs/alberta.yaml ağırlıklarıyla birleştirir.
    Her model için mevcut en iyi türbin yüksekliğini (100m, yoksa 80m -> 100m ölçekli) seçer.
    """
    base_ts = site_dfs[0][1][["timestamp_utc"]].copy()

    def weighted_col(col_name: str) -> pd.Series:
        num = pd.Series(0.0, index=base_ts.index)
        den = pd.Series(0.0, index=base_ts.index)
        for weight, sdf in site_dfs:
            merged = base_ts.merge(sdf[["timestamp_utc", col_name]], on="timestamp_utc", how="left")
            vals = merged[col_name]
            valid = vals.notna()
            num = num + vals.fillna(0.0) * weight
            den = den + valid.astype(float) * weight
        return np.where(den > 0, num / den, np.nan)

    # Hangi yükseklik dolu? (100m öncelikli, yoksa 80m -> 100m shear düzeltmeli)
    w100_d1 = pd.Series(weighted_col("wind_speed_100m_previous_day1"))
    w80_d1 = pd.Series(weighted_col("wind_speed_80m_previous_day1"))

    if w100_d1.notna().mean() >= 0.10:
        height_used = "100m_native"
        scale = 1.0
        prefix = "wind_speed_100m"
    elif w80_d1.notna().mean() >= 0.10:
        height_used = "80m_scaled_to_100m"
        scale = SHEAR_80_TO_100
        prefix = "wind_speed_80m"
    else:
        height_used = "10m_fallback"
        scale = (100.0 / 10.0) ** 0.143
        prefix = "wind_speed_10m"

    res = base_ts.copy()
    res[f"{alias}_wind_d0_ms"] = pd.Series(weighted_col(f"{prefix}")) * scale
    res[f"{alias}_wind_d1_ms"] = pd.Series(weighted_col(f"{prefix}_previous_day1")) * scale

    if prefix != "wind_speed_10m":
        res[f"{alias}_wind_d2_ms"] = pd.Series(weighted_col(f"{prefix}_previous_day2")) * scale
    else:
        res[f"{alias}_wind_d2_ms"] = np.nan

    res[f"{alias}_temp_d0_c"] = weighted_col("temperature_2m")
    res[f"{alias}_temp_d1_c"] = weighted_col("temperature_2m_previous_day1")

    # Fiziksel güç eğrisi proxy'si ve model içi revizyon (d1 - d2: son 24 saatteki revizyon)
    res[f"{alias}_pwr_d0"] = wind_speed_to_power_proxy(res[f"{alias}_wind_d0_ms"])
    res[f"{alias}_pwr_d1"] = wind_speed_to_power_proxy(res[f"{alias}_wind_d1_ms"])
    res[f"{alias}_pwr_d2"] = wind_speed_to_power_proxy(res[f"{alias}_wind_d2_ms"])
    res[f"{alias}_rev_24h_ms"] = res[f"{alias}_wind_d1_ms"] - res[f"{alias}_wind_d2_ms"]

    return res, height_used


def run_audit(master: pd.DataFrame, height_log: dict[str, str]) -> None:
    print("\n" + "=" * 65)
    print("ADIM 3 DENETİM RAPORU (master_dataset.parquet)")
    print("=" * 65)
    print(f"Toplam satır: {len(master):,} | Tarih: {master['timestamp_utc'].min()} -> {master['timestamp_utc'].max()}")
    print("\n--- Seçilen Türbin Yüksekliği ---")
    for m, h in height_log.items():
        print(f"  {m:8s}: {h}")

    print("\n--- Yıllara Göre Model Kapsaması (% Dolu, 24s Önceki Tahmin = d1) ---")
    d1_cols = ["ecmwf_wind_d1_ms", "gfs_wind_d1_ms", "gem_wind_d1_ms"]
    cov = master.groupby(master["timestamp_utc"].dt.year)[d1_cols].apply(
        lambda g: g.notna().mean().mul(100).round(2)
    )
    print(cov.to_string())

    print("\n--- Her Modelin İlk Dolu Tarihi (d1, UTC) ---")
    for col in d1_cols:
        first_valid = master.loc[master[col].notna(), "timestamp_utc"].min()
        print(f"  {col:20s}: {first_valid}")

    print("\n--- Gerçek Rüzgar Kapasite Faktörü ile Korelasyon (d1, Look-Ahead Yok) ---")
    target = master["wind_capacity_factor"]
    for alias in ("ecmwf", "gfs", "gem"):
        r_ms = target.corr(master[f"{alias}_wind_d1_ms"])
        r_pwr = target.corr(master[f"{alias}_pwr_d1"])
        print(f"  {alias.upper():6s} | Hız (m/s) r = {r_ms:.4f} | Türbin Güç Proxy r = {r_pwr:.4f}")
    r_ens = target.corr(master["ens_pwr_d1_mean"])
    r_aeso = target.corr(master["wind_forecast_cf"])
    print(f"  {'ENS3':6s} | 3-Model Ortalama Güç Proxy r = {r_ens:.4f}")
    print(f"  {'AESO':6s} | AESO OPT Kapasite Faktörü  r = {r_aeso:.4f}")

    print("\n--- Modeller Arası Ayrışma (Spread) Özeti (d1) ---")
    spread_cols = [
        "ecmwf_minus_gfs_d1_ms",
        "ecmwf_minus_gem_d1_ms",
        "model_wind_std_d1_ms",
        "temp_d1_mean_c",
    ]
    st = master[spread_cols].agg(["min", "median", "mean", lambda s: s.quantile(0.95), "max"]).T
    st.columns = ["min", "p50", "mean", "p95", "max"]
    print(st.round(2).to_string())


def main() -> None:
    cfg = load_config()
    if not AESO_PATH.exists():
        raise FileNotFoundError(f"Önce Adım 2 çalıştırılmalı: {AESO_PATH} yok.")

    start = date.fromisoformat(cfg["market"]["start_date"])
    end = date.fromisoformat(cfg["market"]["end_date"])
    sites = cfg["weather_sites"]
    models = cfg["weather_models"]

    print(f"Open-Meteo Previous Runs çekimi başlıyor: {start} -> {end}")
    print(f"Sahalar: {[s['name'] for s in sites]} | Modeller: {models}\n")

    model_frames = []
    height_log = {}

    with httpx.Client(timeout=40.0) as client:
        for model_name in models:
            alias = MODEL_ALIAS.get(model_name, model_name)
            site_dfs = []
            for site in sites:
                sdf = fetch_site_model(client, site, model_name, start, end)
                site_dfs.append((float(site["weight"]), sdf))
            agg_df, height_used = aggregate_model_across_sites(site_dfs, alias)
            height_log[alias] = height_used
            model_frames.append(agg_df)

    # 3 modeli tek weather tablosunda birleştir
    weather = model_frames[0]
    for mf in model_frames[1:]:
        weather = weather.merge(mf, on="timestamp_utc", how="outer")
    weather = weather.sort_values("timestamp_utc").reset_index(drop=True)

    # Modeller arası ayrışma (divergence) ve ensemble özetleri (d1: 24 saat önceki temiz tahmin)
    wind_d1 = weather[["ecmwf_wind_d1_ms", "gfs_wind_d1_ms", "gem_wind_d1_ms"]]
    pwr_d1 = weather[["ecmwf_pwr_d1", "gfs_pwr_d1", "gem_pwr_d1"]]
    temp_d1 = weather[["ecmwf_temp_d1_c", "gfs_temp_d1_c", "gem_temp_d1_c"]]

    weather["ens_wind_d1_mean_ms"] = wind_d1.mean(axis=1)
    weather["model_wind_std_d1_ms"] = wind_d1.std(axis=1)
    weather["model_wind_range_d1_ms"] = wind_d1.max(axis=1) - wind_d1.min(axis=1)
    weather["ecmwf_minus_gfs_d1_ms"] = weather["ecmwf_wind_d1_ms"] - weather["gfs_wind_d1_ms"]
    weather["ecmwf_minus_gem_d1_ms"] = weather["ecmwf_wind_d1_ms"] - weather["gem_wind_d1_ms"]
    weather["ens_pwr_d1_mean"] = pwr_d1.mean(axis=1)
    weather["model_pwr_std_d1"] = pwr_d1.std(axis=1)
    weather["temp_d1_mean_c"] = temp_d1.mean(axis=1)

    WEATHER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(WEATHER_OUT_PATH, index=False)
    print(f"\nKaydedildi: {WEATHER_OUT_PATH} ({WEATHER_OUT_PATH.stat().st_size / 1024:.1f} KB)")

    # AESO ana tablosuyla UTC üzerinde birleştir
    aeso = pd.read_parquet(AESO_PATH)
    master = aeso.merge(weather, on="timestamp_utc", how="left")
    master.to_parquet(MASTER_OUT_PATH, index=False)
    print(f"Kaydedildi: {MASTER_OUT_PATH} ({MASTER_OUT_PATH.stat().st_size / 1024:.1f} KB)")

    run_audit(master, height_log)


if __name__ == "__main__":
    main()
