# Tani: kacirilan parlak PN'lerin merkezinde gecersiz (NaN / doymus) piksel var mi? Ham goruntu ve onbellek gecerlilik haritasi.
import glob, json, os, subprocess, sys
import numpy as np, pandas as pd
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; T = "/kaggle/temp"
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
H = [d for d in glob.glob("/kaggle/input/**/pn_uzun/test_hatalar.csv", recursive=True)][0]
C = f"{T}/cache"
r = subprocess.run([sys.executable, "-W", "ignore", "pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C,
                    "--workers", "4"], cwd=K, capture_output=True, text=True); print(r.stdout[-1500:], r.stderr[-1500:])
hat = pd.read_csv(H); kac = hat[hat.tur == "kacan"]
satir = []
for split in ("test", "val"):
    for it in json.load(open(f"{C}/{split}/index.json")):
        ad = it["name"]; e = pd.read_csv(f"{C}/{split}/etiket/{ad}.csv"); e = e[e.sinif == "pn"]
        if not len(e):
            continue
        v = np.load(f"{C}/{split}/{ad}_valid.npy"); raw = np.load(f"{V}/goruntu/{ad}.npz")["img"].astype(np.float32)
        for q in e.itertuples():
            x, y = int(round(q.x)), int(round(q.y)); rr = int(max(3, min(15, (q.cap_px or 6) / 2)))
            sl = (slice(max(0, y - rr), y + rr + 1), slice(max(0, x - rr), x + rr + 1))
            d = dict(bolum=split, alan=ad, ad=q.ad, snr=q.snr, cap=q.cap_px, gecersiz=float((v[sl] == 0).mean()), bayrakli=float((v[sl] == 2).mean()))
            for k, b in enumerate(("ha", "r", "i")):
                d[f"nan_{b}"] = float(np.isnan(raw[k][sl]).mean())
                fin = raw[k][np.isfinite(raw[k])]
                d[f"tepe_{b}"] = float(np.nanmax(raw[k][sl])) if np.isfinite(raw[k][sl]).any() else np.nan
                d[f"doyma_{b}"] = float((raw[k][sl] >= 0.98 * fin.max()).mean()) if len(fin) else np.nan
            d["kacti"] = bool(((kac.alan == ad) & (np.hypot(kac.x - q.x, kac.y - q.y) < 2)).any()) if split == "test" else None
            satir.append(d)
D = pd.DataFrame(satir); D.to_csv("/kaggle/working/tani.csv", index=False)
t = D[D.bolum == "test"]
for g, G in t.groupby("kacti"):
    print("TANI kacti=", g, len(G), G[["gecersiz", "bayrakli", "nan_ha", "nan_r", "nan_i", "doyma_ha", "doyma_r"]].mean().round(3).to_dict())
print("TANI parlak (snr>100):")
print(t[t.snr > 100].groupby("kacti")[["gecersiz", "bayrakli", "nan_ha", "nan_r", "doyma_ha", "doyma_r"]].mean().round(3).to_string())
print(t[t.kacti].sort_values("snr", ascending=False).head(15)[["alan", "ad", "snr", "cap", "gecersiz", "bayrakli", "nan_ha", "nan_r", "nan_i", "doyma_ha", "doyma_r", "tepe_ha"]].to_string())
