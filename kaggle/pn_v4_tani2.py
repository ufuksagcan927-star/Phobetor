# Tani 2: kacirilan parlak test PN'lerinde model ne goruyor? Egitimde benzer (parlak, r'de de parlak) PN'ler A mi B mi?
import glob, json, os, subprocess, sys
import numpy as np, pandas as pd
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; sys.path.insert(0, K); sys.path.insert(0, K.replace("model", "data"))
import torch
from common import normalize
from evaluate import load_model
from train import predict_full
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
RUN = [d for d in glob.glob("/kaggle/input/**/pn_uzun/en_iyi.pt", recursive=True)][0]
TANI = [d for d in glob.glob("/kaggle/input/**/tani.csv", recursive=True)][0]
e = pd.read_csv(f"{V}/etiketler.csv"); al = pd.read_csv(f"{V}/hedefler.csv")
from astropy.coordinates import SkyCoord; import astropy.units as u
g = SkyCoord(al.ra.values * u.deg, al.dec.values * u.deg).galactic
al["l"] = g.l.wrap_at(180 * u.deg).deg; al["b"] = g.b.deg
e = e.merge(al[["alan", "l", "b"]], on="alan", how="left")
e["oran"] = e.snr / e.r_snr.clip(lower=1)
print("TANI2 egitim/dogrulama/test parlak (snr>100) katman ve B nedeni:")
P = e[e.snr > 100]
print(P.groupby(["bolum", "katman"]).size().unstack(fill_value=0).to_string())
print(P[P.katman == "B"].groupby(["bolum", "b_nedeni"]).size().unstack(fill_value=0).to_string())
print("TANI2 parlak A: r_snr ve snr/r_snr orani, bolume gore (medyan):")
print(P[P.katman == "A"].groupby("bolum")[["r_snr", "oran", "cap_px"]].median().round(2).to_string())
t = pd.read_csv(TANI); m = t[(t.bolum == "test") & (t.kacti == True) & (t.snr > 100)]
print("TANI2 kacan parlak testler (l, b, r_snr, oran):")
mm = m.merge(e[["alan", "ad", "l", "b", "r_snr", "oran", "katman"]], on=["alan", "ad"], how="left")
print(mm[["alan", "ad", "snr", "cap", "l", "b", "r_snr", "oran"]].round(2).to_string())
print("TANI2 test bolumu alanlarinin l dagilimi:", np.histogram(al[al.bolum == "test"].l.dropna(), bins=[-180, -60, -30, -10, 0, 10, 30, 60, 180])[0].tolist())
print("TANI2 egitim bolumu alanlarinin l dagilimi:", np.histogram(al[al.bolum == "egitim"].l.dropna(), bins=[-180, -60, -30, -10, 0, 10, 30, 60, 180])[0].tolist())
# model ciktisi
dev = torch.device("cpu"); model, cfg, s = load_model(RUN, dev)
for q in mm.itertuples():
    img = np.load(f"{V}/goruntu/{q.alan}.npz")["img"].astype(np.float32); img[~np.isfinite(img)] = np.nan
    x, valid, fl = normalize([img[0], img[1], img[2]], None, None, cfg)
    heat, off, _ = predict_full(model, x, dev)
    ee = e[(e.alan == q.alan) & (e.ad == q.ad)].iloc[0]
    X, Y = int(ee.x), int(ee.y)
    def mx(r):
        sl = (slice(max(0, Y - r), Y + r + 1), slice(max(0, X - r), X + r + 1)); h = heat[0][sl]
        j = np.unravel_index(np.argmax(h), h.shape); return round(float(h.max()), 3), (int(j[1] + sl[1].start - X), int(j[0] + sl[0].start - Y))
    print(f"TANI2 model {q.alan} {q.ad}: r5 {mx(5)} r15 {mx(15)} r40 {mx(40)} | goruntu genel en yuksek {heat[0].max():.3f}", flush=True)
