"""Writes examples/regions.csv, the small three-class table of the README.

Standard library only, so the same seed gives the same file on any machine:
    python examples/make_regions.py
"""
import csv
import random
from pathlib import Path

ROWS = 600
SEED = 11
# class: (share, mean temperature, mean rainfall)
REGIONS = {"north": (0.45, 9.0, 80.0), "east": (0.35, 13.0, 55.0), "west": (0.20, 11.0, 120.0)}


def main():
    rng = random.Random(SEED)
    names = list(REGIONS)
    shares = [REGIONS[name][0] for name in names]
    path = Path(__file__).resolve().parent / "regions.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(["site_id", "temperature", "rainfall", "channel", "region"])
        for i in range(ROWS):
            region = rng.choices(names, weights=shares)[0]
            _, temp, rain = REGIONS[region]
            out.writerow([f"S{i + 1:04d}", round(rng.gauss(temp, 3.0), 1),
                          round(rng.gauss(rain, 30.0), 1), rng.choice(["post", "web", "phone"]),
                          region])


if __name__ == "__main__":
    main()
