"""Write a synthetic data/historical_data.csv with the required columns, so the code runs without the real data.

The profiles are smooth daily / seasonal shapes plus noise. They have roughly the right magnitudes but are NOT the
measured data, so results obtained with this file will differ from the published ones.

    python scripts/make_synthetic_data.py [--out data/historical_data.csv] [--seed 0]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "historical_data.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    t = pd.date_range("2015-01-01 00:00", "2017-12-31 23:00", freq="h")
    h, doy = t.hour.to_numpy(), t.day_of_year.to_numpy()
    season = np.cos(2 * np.pi * (doy - 15) / 365.25)                  # +1 in winter, -1 in summer
    daily = 0.6 + 0.4 * np.exp(-((h - 19) / 3.0) ** 2) + 0.25 * np.exp(-((h - 9) / 2.0) ** 2)
    noise = lambda s: 1 + s * rng.standard_normal(len(t))              # noqa: E731

    inflexible = 360 * daily * (1 + 0.10 * season) * noise(0.05)
    flex1 = 80 * daily * noise(0.08)
    flex2 = 140 * daily * (1 - 0.10 * season) * noise(0.08)
    sun = np.clip(np.sin(np.pi * (h - 6 + 1.5 * season) / (12 - 3 * season)), 0, None)
    cloud = np.clip(rng.beta(4, 2, len(t) // 24 + 1).repeat(24)[: len(t)], 0, 1)
    pv = np.clip(230 * sun * (0.75 - 0.2 * season) * cloud, 0, 150)
    wind_speed = (9 + season) * np.convolve(rng.weibull(2.0, len(t) + 5), np.ones(6) / 6, "valid")
    wind = np.clip(132 * ((wind_speed - 3) / (11 - 3)) ** 3, 0, 132)

    df = pd.DataFrame({"DateTime": t.strftime("%Y-%m-%d %H:%M:%S"), "Inflexible Load": inflexible,
                       "Flexible Load 1": flex1, "Flexible Load 2": flex2, "PV Power": pv, "Wind Power": wind})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(df)} hours, {df['DateTime'].iloc[0]} .. {df['DateTime'].iloc[-1]} (synthetic)")


if __name__ == "__main__":
    main()
