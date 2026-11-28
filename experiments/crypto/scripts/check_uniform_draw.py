"""Independent check that backtest_swing.place draws uniformly: enumeration written from the rules only.

Usage: python check_uniform_draw.py scripts\\backtest_swing.py
"""
import importlib.util, itertools, sys
from collections import Counter
import numpy as np

spec = importlib.util.spec_from_file_location("bt", sys.argv[1])
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)

def valid(starts, lengths, n):
    blocks = []
    for s, L in zip(starts, lengths):
        if s < 0 or s > n - 2:            # no start on the last day
            return False
        blocks.append((s, min(s + L, n - 1)))
    blocks.sort()
    for (a0, a1), (b0, b1) in zip(blocks, blocks[1:]):
        if b0 <= a1:                     # blocks share no day
            return False
    return True

def enumerate_all(lengths, n):
    return [t for t in itertools.product(range(n - 1), repeat=len(lengths)) if valid(t, lengths, n)]

for lengths, n in (([2, 2], 10), ([1, 5], 10), ([3, 1, 4], 16), ([2, 6, 1], 15), ([4, 4, 4], 18)):
    allv = enumerate_all(lengths, n)
    plan = bt.layout(lengths, n)
    rng = np.random.default_rng(1)
    N = 200_000
    cnt = Counter(tuple(bt.place(lengths, plan, rng)) for _ in range(N))
    invalid = sum(v for k, v in cnt.items() if k not in set(allv))
    p = 1 / len(allv)
    se = (p * (1 - p) / N) ** 0.5
    dev = max(abs(cnt.get(a, 0) / N - p) for a in allv)
    chi2 = sum((cnt.get(a, 0) - N * p) ** 2 / (N * p) for a in allv)
    print(f"lengths {lengths} n={n}: {len(allv)} valid arrangements; invalid draws {invalid}; "
          f"max |share - 1/N| = {dev:.5f} = {dev/se:.1f} standard errors; chi2 {chi2:.0f} on {len(allv)-1} df")
