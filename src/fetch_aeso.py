import os
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

load_dotenv()

CONFIG_PATH = Path("configs/alberta.yaml")
RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/aeso_market.parquet")

POOL_PRICE_URL = "https://apimgw.aeso.ca/public/poolprice-api/v1.1/price/poolPrice"
LOAD_URL = "https://apimgw.aeso.ca/public/actualforecast-api/v1/load/albertaInternalLoad"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def iter_date_chunks(start: date, end: date, chunk_days: int = 60):
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def fetch_endpoint_range(
    client: httpx.Client,
    url: str,
    report_key: str,
    start: date,
    end: date,
    headers: dict,
    chunk_days: int = 60,
) -> pd.DataFrame:
    all_records = []
    chunks = list(iter_date_chunks(start, end, chunk_days=chunk_days))

    for idx, (c_start, c_end) in enumerate(chunks, 1):
        params = {
            "startDate": c_start.isoformat(),
            "endDate": c_end.isoformat(),
        }
        for attempt in range(1, 5):
            try:
                resp = client.get(url, headers=headers, params=params)
                if resp.status_code == 200:
                    payload = resp.json()
                    records = payload.get("return", {}).get(report_key, [])
                    all_records.extend(records)
                    print(
                        f"  [{report_key}] {idx}/{len(chunks)} "
                        f"({c_start} -> {c_end}): {len(records)} kayıt"
                    )
                    break
                elif resp.status_code in (429, 500, 502, 503, 504):
                    wait = 1.5 * attempt
                    print(f"  HTTP {resp.status_code}, {wait:.1f}s bekleniyor...")
                    time.sleep(wait)
                else:
                    raise RuntimeError(
                        f"API Hatası ({resp.status_code}) [{c_start}->{c_end}]: {resp.text[:300]}"
                    )
            except httpx.RequestError as exc:
                wait = 1.5 * attempt
                print(f"  Bağlantı hatası ({exc}), {wait:.1f}s bekleniyor...")
                time.sleep(wait)
        else:
            raise RuntimeError(f"{report_key} için {c_start}->{c_end} çekilemedi.")

        time.sleep(0.35)

    df = pd.DataFrame(all_records)
    if df.empty:
        raise RuntimeError(f"{report_key} boş döndü.")
    return df


def load_wind_csvs(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("Wind_Data_*.csv"))
    if not files:
        raise FileNotFoundError(f"{raw_dir} içinde Wind_Data_*.csv bulunamadı.")

    frames = []
    for path in files:
        tmp = pd.read_csv(path, encoding="utf-8-sig")
        tmp.columns = [c.strip().upper() for c in tmp.columns]
        tmp["timestamp_utc"] = pd.to_datetime(
            tmp["FORECAST_DATE_GMT"], format="mixed", utc=True
        )
        frames.append(tmp)
        print(
            f"  [Wind CSV] {path.name}: {len(tmp)} satır "
            f"({tmp['timestamp_utc'].min()} -> {tmp['timestamp_utc'].max()})"
        )

    wind = pd.concat(frames, ignore_index=True)

    # Numerik sütunları güvenli çevir
    rename_map = {
        "ACTUAL": "actual_wind_mw",
        "OPT": "wind_forecast_opt_mw",
        "MIN": "wind_forecast_min_mw",
        "MAX": "wind_forecast_max_mw",
        "MCR": "wind_mcr_mw",
    }
    wind = wind.rename(columns=rename_map)
    num_cols = list(rename_map.values())
    for col in num_cols:
        wind[col] = pd.to_numeric(wind[col], errors="coerce")

    dup_count = int(wind["timestamp_utc"].duplicated().sum())
    if dup_count > 0:
        print(f"  [Uyarı] Wind CSV birleşiminde {dup_count} duplicate UTC satırı temizleniyor.")
        wind = wind.sort_values("timestamp_utc").drop_duplicates(
            subset=["timestamp_utc"], keep="last"
        )

    keep_cols = ["timestamp_utc"] + num_cols
    return wind[keep_cols].sort_values("timestamp_utc").reset_index(drop=True)


def run_audit(df: pd.DataFrame, tz_name: str) -> None:
    print("\n" + "=" * 60)
    print("ADIM 2 DENETİM RAPORU (aeso_market.parquet)")
    print("=" * 60)

    t_min = df["timestamp_utc"].min()
    t_max = df["timestamp_utc"].max()
    expected_hours = int((t_max - t_min).total_seconds() // 3600) + 1
    dup_ts = int(df["timestamp_utc"].duplicated().sum())

    print(f"Tarih aralığı (UTC) : {t_min}  ->  {t_max}")
    print(f"Toplam satır        : {len(df):,}  (Beklenen saat: {expected_hours:,})")
    print(f"Eksik saat farkı    : {expected_hours - len(df)}")
    print(f"Duplicate UTC       : {dup_ts}")

    # DST 25 saat testi (Sonbahar geri alım günleri, Mountain Time)
    local_dates = df["timestamp_utc"].dt.tz_convert(tz_name).dt.date
    print("\n--- DST 25-Saat Kontrolü (Mountain Time) ---")
    for d_str in ("2024-11-03", "2025-11-02", "2026-11-01"):
        d_obj = date.fromisoformat(d_str)
        cnt = int((local_dates == d_obj).sum())
        print(f"  {d_str}: {cnt} saat (Beklenen: 25)")

    print("\n--- Sütun Bazlı Eksik Veri (NaN) ---")
    na_df = pd.DataFrame({
        "nan_count": df.isna().sum(),
        "nan_pct": (df.isna().mean() * 100).round(3),
    })
    print(na_df.to_string())

    print("\n--- Temel Dağılım Özeti ---")
    summary_cols = [
        "pool_price",
        "forecast_pool_price",
        "actual_load_mw",
        "forecast_load_mw",
        "actual_wind_mw",
        "wind_forecast_opt_mw",
        "wind_forecast_error_mw",
        "wind_mcr_mw",
        "wind_capacity_factor",
        "net_load_mw",
    ]
    stats = df[summary_cols].agg(["min", "median", "mean", lambda s: s.quantile(0.95), "max"]).T
    stats.columns = ["min", "p50", "mean", "p95", "max"]
    print(stats.round(2).to_string())


def main() -> None:
    cfg = load_config()
    api_key = os.getenv("AESO_API_KEY")
    if not api_key:
        raise SystemExit("HATA: .env içinde AESO_API_KEY bulunamadı.")

    start = date.fromisoformat(cfg["market"]["start_date"])
    end = date.fromisoformat(cfg["market"]["end_date"])
    tz_name = cfg["market"]["timezone"]

    headers = {
        "API-KEY": api_key.strip(),
        "Accept": "application/json",
    }

    print(f"AESO API çekimi başlıyor: {start} -> {end}")
    with httpx.Client(timeout=30.0) as client:
        price_raw = fetch_endpoint_range(
            client, POOL_PRICE_URL, "Pool Price Report", start, end, headers
        )
        load_raw = fetch_endpoint_range(
            client, LOAD_URL, "Actual Forecast Report", start, end, headers
        )

    # Pool Price temizleme
    price_df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(price_raw["begin_datetime_utc"], utc=True),
        "pool_price": pd.to_numeric(price_raw["pool_price"], errors="coerce"),
        "forecast_pool_price": pd.to_numeric(price_raw["forecast_pool_price"], errors="coerce"),
        "rolling_30day_avg_price": pd.to_numeric(price_raw["rolling_30day_avg"], errors="coerce"),
    }).drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc")

    # Load temizleme
    load_df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(load_raw["begin_datetime_utc"], utc=True),
        "actual_load_mw": pd.to_numeric(load_raw["alberta_internal_load"], errors="coerce"),
        "forecast_load_mw": pd.to_numeric(load_raw["forecast_alberta_internal_load"], errors="coerce"),
    }).drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc")

    # Wind CSV'lerini yükle
    print("\nWind CSV dosyaları okunuyor...")
    wind_df = load_wind_csvs(RAW_DIR)

    # UTC omurgasında birleştir (sessiz doldurma yok)
    master = (
        price_df
        .merge(load_df, on="timestamp_utc", how="outer")
        .merge(wind_df, on="timestamp_utc", how="left")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    # Yerel saat kolonları (analiz ve mevsimsellik için)
    local_ts = master["timestamp_utc"].dt.tz_convert(tz_name)
    master["hour_local"] = local_ts.dt.hour
    master["month_local"] = local_ts.dt.month
    master["dayofweek_local"] = local_ts.dt.dayofweek

    # Türetilen piyasa ve hata metrikleri (Actual - Forecast)
    master["price_forecast_error"] = master["pool_price"] - master["forecast_pool_price"]
    master["load_forecast_error_mw"] = master["actual_load_mw"] - master["forecast_load_mw"]
    master["wind_forecast_error_mw"] = master["actual_wind_mw"] - master["wind_forecast_opt_mw"]
    master["wind_band_width_mw"] = master["wind_forecast_max_mw"] - master["wind_forecast_min_mw"]

    master["net_load_mw"] = master["actual_load_mw"] - master["actual_wind_mw"]
    master["forecast_net_load_mw"] = master["forecast_load_mw"] - master["wind_forecast_opt_mw"]
    master["net_load_error_mw"] = master["net_load_mw"] - master["forecast_net_load_mw"]

    mcr_safe = master["wind_mcr_mw"].replace(0, np.nan)
    master["wind_capacity_factor"] = master["actual_wind_mw"] / mcr_safe
    master["wind_forecast_cf"] = master["wind_forecast_opt_mw"] / mcr_safe

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(OUT_PATH, index=False)
    print(f"\nKaydedildi: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")

    run_audit(master, tz_name)


if __name__ == "__main__":
    main()
