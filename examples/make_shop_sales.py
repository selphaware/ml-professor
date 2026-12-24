"""Writes shop_sales.csv: ten years of monthly sales, made up, for the README's forecast.

Sales grow slowly, peak before Christmas and carry some of each month over into the next.
`adverts` is what was spent that month; a tenth of it comes back as sales the month after.

    python examples/make_shop_sales.py
"""
import csv
import random
from pathlib import Path

MONTHLY = [-14, -11, -4, 0, 3, 5, 2, -1, 1, 6, 15, 28]


def rows(seed=2026, years=10):
    rng = random.Random(seed)
    carry, spent = 0.0, 50.0
    for i in range(12 * years):
        carry = 0.5 * carry + rng.gauss(0, 3)
        sales = 120 + 0.6 * i + MONTHLY[i % 12] + carry + 0.1 * spent
        spent = max(0.0, rng.gauss(50, 25))
        yield [f"{2016 + i // 12}-{i % 12 + 1:02d}-01", round(sales, 1), round(spent, 1)]


if __name__ == "__main__":
    path = Path(__file__).with_name("shop_sales.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["month", "sales", "adverts"])
        writer.writerows(rows())
