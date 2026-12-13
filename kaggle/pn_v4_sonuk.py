# Sonuk A etiketleri (5 <= SNR < 20) galerisi: her nesne icin renkli kesit (Ha, r, i) ve Ha fazlasi; model skoru.
import base64, glob, io, json, os, subprocess, sys
import numpy as np, pandas as pd
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; sys.path.insert(0, K); sys.path.insert(0, K.replace("model", "data"))
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
RUN = [d for d in glob.glob("/kaggle/input/**/pn_uzun2/en_iyi.pt", recursive=True)][0]
C = "/kaggle/temp/cache"
r = subprocess.run([sys.executable, "-W", "ignore", "pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C,
                    "--workers", "4"], cwd=K, capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-800:], flush=True)
import torch
from evaluate import load_model
from train import predict_full
from pn_pilot import ha_fazlasi
model, cfg, s = load_model(RUN, torch.device("cpu"))
esik = json.load(open(RUN.replace("en_iyi.pt", "dogrulama.json")))["ozet"]["esik"]["gezegenimsi_bulutsu"]
rows = []
for split in ("test", "val", "train"):
    for it in json.load(open(f"{C}/{split}/index.json")):
        e = pd.read_csv(f"{C}/{split}/etiket/{it['name']}.csv")
        e = e[(e.sinif == "pn") & (e.snr >= 5) & (e.snr < 20)]
        for q in e.itertuples():
            rows.append(dict(bolum=split, alan=it["name"], ad=q.ad, x=q.x, y=q.y, snr=q.snr, cap=q.cap_px))
D = pd.DataFrame(rows).sort_values(["bolum", "snr"]).reset_index(drop=True)
print("SONUK_SAYI", D.bolum.value_counts().to_dict(), flush=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
heat_cache = {}
def skor(split, alan, x, y, cap):
    if alan not in heat_cache:
        xx = np.load(f"{C}/{split}/{alan}.npy").astype(np.float32)
        heat_cache.clear(); heat_cache[alan] = predict_full(model, xx, torch.device("cpu"))[0][0]
    h = heat_cache[alan]; rr = int(max(5, 0.25 * (cap if cap == cap else 10)))
    X, Y = int(round(x)), int(round(y))
    return float(h[max(0, Y - rr):Y + rr + 1, max(0, X - rr):X + rr + 1].max())
D["skor"] = [skor(q.bolum, q.alan, q.x, q.y, q.cap) for q in D.itertuples()]
D["bulundu"] = D.skor >= esik
for q in D.itertuples():
    print("SONUK " + json.dumps(dict(no=int(q.Index), bolum=q.bolum, alan=q.alan, ad=str(q.ad), snr=round(q.snr, 1), cap=round(q.cap, 1),
                                     skor=round(q.skor, 3), bulundu=bool(q.bulundu), x=round(q.x, 1), y=round(q.y, 1)), ensure_ascii=False), flush=True)
def kes(a, x, y, h):
    x0, y0 = int(np.clip(x - h, 0, 512 - 2 * h)), int(np.clip(y - h, 0, 512 - 2 * h))
    return a[..., y0:y0 + 2 * h, x0:x0 + 2 * h], x - x0, y - y0
os.makedirs("/kaggle/working/sonuk", exist_ok=True)
for p0 in range(0, len(D), 16):
    fig, ax = plt.subplots(4, 8, figsize=(16, 9))
    for a in ax.flat:
        a.axis("off")
    for k, q in enumerate(D.iloc[p0:p0 + 16].itertuples()):
        img = np.nan_to_num(np.load(f"{V}/goruntu/{q.alan}.npz")["img"].astype(np.float32))
        h = int(max(40, 1.2 * (q.cap if q.cap == q.cap else 10)))
        c, px, py = kes(img, q.x, q.y, h); o = np.zeros(c.shape[1:] + (3,))
        for ch in range(3):
            lo, hi = np.percentile(c[ch], [5, 99.5]); o[..., ch] = np.clip((c[ch] - lo) / (hi - lo + 1e-6), 0, 1)
        ex, _, _ = kes(ha_fazlasi(img), q.x, q.y, h)
        lo, hi = np.percentile(ex, [5, 99.7])
        a1, a2 = ax.flat[2 * k], ax.flat[2 * k + 1]
        a1.imshow(o, origin="lower"); a2.imshow(ex, origin="lower", cmap="magma", vmin=lo, vmax=hi)
        r_ = (q.cap if q.cap == q.cap else 10) / 2 + 2
        for a in (a1, a2):
            a.add_patch(plt.Circle((px, py), r_, fill=False, color="c", lw=0.7))
        a1.set_title(f"#{q.Index} {q.bolum} {str(q.ad)[:18]}", fontsize=7)
        a2.set_title(f"snr {q.snr:.0f} skor {q.skor:.2f} {'BULDU' if q.bulundu else 'kacti'}", fontsize=7,
                     color="g" if q.bulundu else "r")
    fig.suptitle("Sonuk A etiketleri (SNR 5-20). Her cift: sol renkli (R=Ha, G=r, B=i), sag Ha fazlasi (yildizlar silinmis). Halka = etiket ve cap.", fontsize=9)
    fig.tight_layout(); fig.savefig(f"/kaggle/working/sonuk/sayfa_{p0 // 16:02d}.jpg", dpi=70); plt.close(fig)
from PIL import Image
for p in sorted(glob.glob("/kaggle/working/sonuk/*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1400, 1400))
    b = io.BytesIO(); im.save(b, "JPEG", quality=70)
    s_ = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s_), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s_[i:i + 4000]}", flush=True)
