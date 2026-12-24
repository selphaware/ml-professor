import time, warnings, numpy as np; warnings.filterwarnings("ignore")
from series import load; from sarima_css import Sarima
from statsmodels.tsa.statespace.sarimax import SARIMAX
S = load()
print("series, order, seconds css / statsmodels, mean sq error of 1..H forecasts css / statsmodels (same frozen fit protocol)")
for name in ["pm_airpassengers","pm_wineind","sm_co2","sm_elnino","sm_unemp","pm_ausbeer","sm_nile","sk_seatbelt_ksi","sm_elec_equip","sm_realgdp","pm_lynx"]:
    y, m = S[name]; n = len(y); cut = int(n * .75); H = 12
    for order, so in ([((1,1,1),(0,1,1))] if m > 1 else [((1,1,1),(0,0,0)),((2,0,1),(0,0,0))]):
        t = time.time(); a = Sarima(order, so, m).fit(y[:cut]); ta = time.time() - t
        o = np.arange(cut - 1, n - H); fa = a.forecast(y, o, H)
        t = time.time(); r = SARIMAX(y[:cut], order=order, seasonal_order=so + (m if m > 1 else 0,), trend="c" if order[1]+so[1]==0 else "n").fit(disp=0); tb = time.time() - t
        fb = np.empty_like(fa); rr = r.apply(y)
        Z = rr.model.ssm["design"][0]; T = rr.model.ssm["transition"]; c = rr.model.ssm["state_intercept"]; d0 = rr.model.ssm["obs_intercept"].ravel()[0]
        c = np.asarray(c).reshape(len(T), -1)[:, 0]
        st = rr.predicted_state[:, o + 1]
        for h in range(H): fb[:, h] = Z @ st + d0; st = T @ st + c[:, None]
        A = np.stack([y[o + h] for h in range(1, H + 1)], 1)
        print(f"{name:17s} {order}{so}{m:3d}  {ta:6.3f}s {tb:6.2f}s  {((fa-A)**2).mean():.5g}  {((fb-A)**2).mean():.5g}  ratio {((fa-A)**2).mean()/((fb-A)**2).mean():.3f}")
