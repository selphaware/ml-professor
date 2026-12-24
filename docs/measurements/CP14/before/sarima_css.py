"""SARIMA by conditional sum of squares with scipy only: prototype for the comparison."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

def pacf_to_ar(r):
    a = np.array([])
    for k, rk in enumerate(r):
        a = np.concatenate([a - rk * a[::-1], [rk]]) if k else np.array([rk])
    return a
def seas(c, m):
    out = np.zeros(m * len(c) + 1); out[0] = 1
    for i, v in enumerate(c): out[m * (i + 1)] = v
    return out
class Sarima:
    def __init__(self, order, sorder, m, const=None):
        self.p, self.d, self.q = order; self.P, self.D, self.Q = sorder; self.m = max(1, m)
        self.const = (self.d + self.D == 0) if const is None else const
        self.diff = np.array([1.0])
        for _ in range(self.d): self.diff = np.convolve(self.diff, [1, -1])
        for _ in range(self.D): self.diff = np.convolve(self.diff, seas([-1.0], self.m))
    def polys(self, z):
        t = np.tanh(z); i = 0; parts = []
        for k in (self.p, self.P, self.q, self.Q): parts.append(pacf_to_ar(t[i:i+k]) if k else np.array([])); i += k
        ar = np.convolve(np.r_[1, -parts[0]], seas(-parts[1], self.m))
        ma = np.convolve(np.r_[1, parts[2]], seas(parts[3], self.m))
        return ar, ma
    def fit(self, y):
        y = np.asarray(y, float); nd = len(self.diff) - 1
        w = lfilter(self.diff, [1.0], y)[nd:]
        self.mu = float(w.mean()) if self.const else 0.0
        self.scale = float(w.std()) or 1.0
        x = (w - self.mu) / self.scale
        burn = self.p + self.P * self.m
        if len(x) - burn < 3 * (self.p + self.P + self.q + self.Q + 1): raise ValueError("too short")
        k = self.p + self.P + self.q + self.Q
        def res(z):
            ar, ma = self.polys(z); return np.clip(lfilter(ar, ma, x)[burn:], -1e6, 1e6)
        if k:
            best = None
            for start in (0.1, -0.3):
                s = least_squares(res, np.full(k, start), method="trf", max_nfev=60, bounds=(-3.8, 3.8))
                if best is None or s.cost < best.cost: best = s
            self.z = best.x; sse = 2 * best.cost
        else: self.z = np.zeros(0); sse = float((res(self.z) ** 2).sum())
        self.ar, self.ma = self.polys(self.z)
        n = len(x) - burn; self.aicc_n = n
        k1 = k + 1 + int(self.const)
        self.aicc = n * np.log(max(sse, 1e-300) * self.scale**2 / n) + 2 * k1 + 2 * k1 * (k1 + 1) / max(n - k1 - 1, 1)
        return self
    def forecast(self, y, origins, H):
        """yhat[o, h-1] for each origin o (the last observed position) from y[:o+1] alone."""
        y = np.asarray(y, float); nd = len(self.diff) - 1
        w = lfilter(self.diff, [1.0], y); w[:nd] = self.mu
        e = lfilter(self.ar, self.ma, w - self.mu)
        full = np.convolve(self.ar, self.diff); a = -full[1:]; c = self.mu * self.ar.sum()
        b = self.ma[1:]; o = np.asarray(origins); out = np.zeros((len(o), H))
        L, M = len(a), len(b)
        for h in range(1, H + 1):
            v = np.full(len(o), c)
            for i in np.nonzero(a)[0]:
                k = h - (i + 1)
                v += a[i] * (out[:, k - 1] if k >= 1 else y[o + k])
            for j in np.nonzero(b)[0]:
                k = h - (j + 1)
                if k <= 0: v += b[j] * e[o + k]
            out[:, h - 1] = v
        return out
def candidates(m):
    ns = [((1,0,0),(0,0,0)),((2,0,1),(0,0,0)),((0,1,1),(0,0,0)),((1,1,1),(0,0,0)),((2,1,2),(0,0,0)),((0,2,2),(0,0,0))]
    if m <= 1: return ns
    return ns[:1] + ns[2:4] + [((1,0,0),(0,1,1)),((2,0,1),(0,1,1)),((0,1,1),(0,1,1)),((1,1,1),(0,1,1)),((1,1,1),(1,0,1)),((1,0,1),(1,0,1))]
