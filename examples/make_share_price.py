"""Writes share_price.csv: about eight years of a made-up daily share price, for the README's
`predalpha` example.

The price has calm spells and stormy ones, each lasting a month or so. Which way a day
goes is a coin's toss; how far it goes depends on the spell it is in.

    python examples/make_share_price.py
"""
import csv
import datetime
import random
from pathlib import Path


def rows(seed=2026, days=2000):
    rng = random.Random(seed)
    day, price, stormy = datetime.date(2018, 1, 1), 100.0, False
    for _ in range(days):
        if rng.random() < 0.03:
            stormy = not stormy
        price *= 1 + rng.gauss(0, 0.02 if stormy else 0.004)
        yield [day.isoformat(), round(price, 2)]
        day += datetime.timedelta(days=3 if day.weekday() == 4 else 1)


if __name__ == "__main__":
    path = Path(__file__).with_name("share_price.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["day", "close"])
        writer.writerows(rows())
