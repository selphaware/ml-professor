"""Public series carried by installed or downloaded packages: name -> (values, season)."""
import gzip, io, json, tarfile, sys
import numpy as np, pandas as pd
DL = "downloads"
def load():
    import statsmodels.datasets as D
    out = {}
    pm = f"{DL}/x_pmdarima/pmdarima/datasets"
    sys.path.insert(0, f"{DL}/x_pmdarima")
    import importlib.util, re
    def pmset(mod, fn):
        src = open(f"{pm}/{mod}.py").read()
        m = re.search(r"np\.array\(\[(.*?)\]\)", src, re.S)
        return np.array([float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", m.group(1))])
    for mod, season in [("airpassengers",12),("ausbeer",4),("austres",4),("heartrate",1),("lynx",10),("taylor",48),("wineind",12),("woolyrnq",4)]:
        try: out["pm_"+mod] = (pmset(mod, None), season)
        except Exception as e: print("skip", mod, e)
    out["pm_sunspots_m"] = (np.loadtxt(io.StringIO(gzip.open(f"{pm}/data/sunspots.txt.gz","rt").read())).ravel(), 1)
    with tarfile.open(f"{pm}/data/msft.tar.gz") as t:
        for n in t.getnames():
            if n.endswith(".csv") and "._" not in n:
                out["pm_msft_close"] = (pd.read_csv(t.extractfile(n))["Close"].to_numpy(float), 1)
    co2 = D.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    out["sm_co2"] = (co2.to_numpy(), 12)
    out["sm_nile"] = (D.nile.load_pandas().data["volume"].to_numpy(float), 1)
    en = D.elnino.load_pandas().data
    out["sm_elnino"] = (en.set_index("YEAR").to_numpy(float).ravel(), 12)
    ma = D.macrodata.load_pandas().data
    for c in ["realgdp","unemp","infl","tbilrate","realinv"]: out["sm_"+c] = (ma[c].to_numpy(float), 1)
    out["sm_sunspots_y"] = (D.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float), 11)
    import statsmodels.datasets.elec_equip.data as _ee; ee = _ee.load().data
    out["sm_elec_equip"] = (ee.iloc[:,-1].to_numpy(float), 12)
    v = f"{DL}/x_vega_datasets/vega_datasets/_data"
    w = pd.read_csv(f"{v}/seattle-weather.csv")
    out["vg_temp_max"] = (w["temp_max"].to_numpy(float), 1); out["vg_wind"] = (w["wind"].to_numpy(float), 1)
    out["vg_temp_hourly"] = (pd.read_csv(f"{v}/sf-temps.csv")["temp"].to_numpy(float), 24)
    ue = pd.read_csv(f"{v}/us-employment.csv")
    out["vg_emp_retail"] = (ue["retail_trade"].to_numpy(float), 12)
    s = f"{DL}/x_sktime/sktime/datasets/data"
    out["sk_solar"] = (pd.read_csv(f"{s}/solar/solar.csv").iloc[:,-1].to_numpy(float), 48)
    out["sk_pbs"] = (pd.read_csv(f"{s}/PBS_dataset/PBS_dataset.csv").iloc[:,-1].to_numpy(float), 12)
    us = pd.read_csv(f"{s}/Uschange/Uschange.csv")
    for c in ["Consumption","Income"]: out["sk_us_"+c] = (us[c].to_numpy(float), 4)
    sb = pd.read_csv(f"{s}/seatbelts/seatbelts.csv")
    out["sk_seatbelt_ksi"] = (sb["KSI"].to_numpy(float) if "KSI" in sb else sb.iloc[:,2].to_numpy(float), 12)
    clean = {}
    for k,(y,m) in out.items():
        y = np.asarray(y,float); y = pd.Series(y).interpolate().dropna().to_numpy()
        if len(y) >= 80: clean[k] = (y[-3000:], m)
        else: print("short", k, len(y))
    return clean
if __name__ == "__main__":
    for k,(y,m) in load().items(): print(f"{k:18s} n={len(y):5d} m={m:3d} first={y[0]:.4g} last={y[-1]:.4g} sd={y.std():.4g}")
