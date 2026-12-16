"""Download daily historical weather for the main vegetable-growing areas.

Source: Open-Meteo historical weather API (free, no key), ERA5 reanalysis
(about 25 km grid). ERA5-Land has a finer grid but returns no rainfall here.
This is *observed past* weather, rebuilt after the fact. It is not a forecast, so
it may only be used as a feature for dates up to the forecast origin.

Run once from the project root:
    python -m src.data.download_weather

Writes (raw data, never edited by hand afterwards):
    data/raw/weather_era5_daily.csv
    data/raw/weather_era5_daily.meta.json   (request, download time, SHA-256)
"""
import argparse, csv, hashlib, json, time, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://archive-api.open-meteo.com/v1/archive"
MODEL = "era5"   # fixed model; "best_match" may switch models over time
VARIABLES = ["precipitation_sum", "temperature_2m_max", "temperature_2m_min"]

# Main supply areas for the core vegetables sold at Dambulla.
LOCATIONS = {
    "NuwaraEliya":  (6.9497, 80.7891),  # up-country: carrot, cabbage, beans, potato
    "Welimada":     (6.9033, 80.9136),  # Badulla district: potato, beans, carrot
    "Dambulla":     (7.8600, 80.6517),  # Matale district: tomato, brinjal, snake gourd
    "Anuradhapura": (8.3114, 80.4037),  # dry zone: pumpkin, brinjal
}

# Starts 7 months before the prices do, so long rainfall windows (up to 6 months)
# are available from the first price week.
START, END = "2016-01-01", "2026-03-10"


def fetch(name, lat, lon, start, end, retries=3):
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "daily": ",".join(VARIABLES), "models": MODEL, "timezone": "Asia/Colombo",
    })
    url = f"{API}?{q}"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = json.load(r)
            break
        except Exception as e:
            if attempt == retries:
                raise RuntimeError(f"{name}: download failed: {e}") from e
            print(f"  {name}: attempt {attempt} failed ({e}); retrying")
            time.sleep(5 * attempt)
    d = data["daily"]
    rows = [{"date": t, "location": name, "lat": lat, "lon": lon,
             **{v: d[v][i] for v in VARIABLES}} for i, t in enumerate(d["time"])]
    return url, data.get("elevation"), rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END)
    p.add_argument("--outdir", default="data/raw")
    a = p.parse_args()

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "weather_era5_daily.csv"
    rows, requests = [], []
    for name, (lat, lon) in LOCATIONS.items():
        print(f"Downloading {name} {a.start} to {a.end} ...")
        url, elev, r = fetch(name, lat, lon, a.start, a.end)
        missing = sum(x["precipitation_sum"] is None for x in r)
        print(f"  {len(r)} days, grid elevation {elev} m, {missing} days missing rainfall")
        rows += r
        requests.append({"location": name, "url": url, "grid_elevation_m": elev,
                         "days": len(r), "missing_precipitation_days": missing})
        time.sleep(1)  # be polite to the free API

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "location", "lat", "lon", *VARIABLES])
        w.writeheader(); w.writerows(rows)

    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    meta = {"source": "Open-Meteo historical weather API", "model": MODEL,
            "units": {"precipitation_sum": "mm/day", "temperature_2m_max": "degC",
                      "temperature_2m_min": "degC"},
            "timezone": "Asia/Colombo",
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "file": csv_path.name, "sha256": sha, "rows": len(rows), "requests": requests}
    (out / "weather_era5_daily.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {csv_path} ({len(rows)} rows)\nSHA-256 {sha}")


if __name__ == "__main__":
    main()
