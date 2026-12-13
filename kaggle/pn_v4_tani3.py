# Tani 3: uzun3 modelinin test/val hatalari. Her kacan etiket icin en yakin tespit (uzaklik, skor, baska etikete mi gitti),
# her yanlis alarm icin en yakin A / yok sayilan / ham katalog etiketi (uzaklik, cap). Genis kesitli galeri: butun etiketler + tespitler.
import base64, glob, io, json, os, subprocess, sys
import numpy as np, pandas as pd
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; sys.path.insert(0, K); W = "/kaggle/working"; T = "/kaggle/temp"
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
RUN = [d for d in glob.glob("/kaggle/input/**/pn_uzun3/en_iyi.pt", recursive=True)][0].rsplit("/", 1)[0]
C = f"{T}/cache"
r = subprocess.run([sys.executable, "-W", "ignore", "pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C,
                    "--workers", "4", "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"], cwd=K, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
os.chdir(K)
import torch
from evaluate import load_model, thresholds
from train import CacheSplit, evaluate_split
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg, s = load_model(f"{RUN}/en_iyi.pt", dev)
cc = json.load(open(f"{C}/config.json"))
for k in ("buyuk_nesne_esleme", "ignore_radius_px", "match_radius_px", "match_size_frac"):
    if k in cc: cfg[k] = cc[k]
thr = thresholds(RUN, cfg, s)[0]; print("ESIK", thr, flush=True)
ham = pd.read_csv(f"{V}/etiketler.csv"); ham = {k: g for k, g in ham.groupby("alan")}
kar = pd.read_csv(f"{V}/etiketler_karistirici.csv"); kar = {k: g for k, g in kar.groupby("alan")}
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for sp in ("test", "val"):
    split = CacheSplit(C, sp); res = evaluate_split(model, split, cfg, dev)
    rows = []; ciz = []
    for i, (it, (det, m, lab)) in enumerate(zip(split.items, res)):
        ad = it["name"]; et = pd.read_csv(f"{C}/{sp}/etiket/{ad}.csv")
        keep = det[:, 2] >= thr if len(det) else np.zeros(0, bool)
        A = np.nonzero(lab["cls"] == 1)[0]; Q = np.nonzero(lab["cls"] < 0)[0] if (lab["cls"] < 0).any() else np.nonzero(lab["cls"] == -1)[0]
        bul = set(m["tgt"][keep & (m["tgt"] >= 0)].tolist())
        hata = False
        for k in A:
            if k in bul: continue
            hata = True
            d = np.hypot(det[:, 0] - lab["x"][k], det[:, 1] - lab["y"][k]) if len(det) else np.zeros(0)
            j = int(np.argmin(np.where(keep, d, 1e9))) if keep.any() else -1
            jj = int(np.argmin(d)) if len(d) else -1
            sz = float(lab["size"][k]) if np.isfinite(lab["size"][k]) else np.nan
            rows.append(dict(tur="kacan", alan=ad, ad=str(et.ad.iloc[k])[:20], x=round(float(lab["x"][k])), y=round(float(lab["y"][k])),
                             cap=round(sz, 1), snr=round(float(lab["mag"][k])),
                             esik_ustu_en_yakin_d=round(float(d[j]), 1) if j >= 0 else None, o_skor=round(float(det[j, 2]), 2) if j >= 0 else None,
                             o_baska_etikete=(str(et.ad.iloc[m["tgt"][j]])[:16] if j >= 0 and m["tgt"][j] >= 0 else ("yoksay" if j >= 0 and m["ign"][j] else "-")),
                             her_skor_en_yakin_d=round(float(d[jj]), 1) if jj >= 0 else None, o_skor2=round(float(det[jj, 2]), 2) if jj >= 0 else None))
        for j in np.nonzero(keep & (m["tgt"] < 0) & ~m["ign"])[0]:
            hata = True; x, y = float(det[j, 0]), float(det[j, 1])
            def yakin(ix):
                if not len(ix): return None, None, None
                d = np.hypot(lab["x"][ix] - x, lab["y"][ix] - y); q = int(np.argmin(d))
                return round(float(d[q]), 1), (round(float(lab["size"][ix[q]]), 1) if np.isfinite(lab["size"][ix[q]]) else None), str(et.ad.iloc[ix[q]])[:16]
            a_d, a_c, a_ad = yakin(A); q_d, q_c, q_ad = yakin(np.nonzero(lab["cls"] != 1)[0])
            h = ham.get(ad); h_ = None
            if h is not None:
                dd = np.hypot(h.x - x, h.y - y); q = int(dd.argmin()); h_ = f"{h.iloc[q].ad[:14]}|{h.iloc[q].katman}|d{dd.min():.0f}|cap{h.iloc[q].cap_px:.0f}"
            g = kar.get(ad); k_ = None
            if g is not None:
                dd = np.hypot(g.x - x, g.y - y); q = int(dd.argmin()); k_ = f"{g.iloc[q].otype}|d{dd.min():.0f}"
            rows.append(dict(tur="yanlis", alan=ad, x=round(x), y=round(y), skor=round(float(det[j, 2]), 2), A_d=a_d, A_cap=a_c, A_ad=a_ad,
                             diger_d=q_d, diger_cap=q_c, diger_ad=q_ad, ham=h_, karistirici=k_))
        if hata: ciz.append(i)
    H = pd.DataFrame(rows)
    print(f"===== {sp} KACAN\n" + H[H.tur == "kacan"].dropna(axis=1, how="all").to_string(), flush=True)
    print(f"===== {sp} YANLIS\n" + H[H.tur == "yanlis"].dropna(axis=1, how="all").to_string(), flush=True)
    if sp != "test": continue
    # genis galeri: hata olan her alan, hatalarin cevresi 140 px; camgobegi = A etiketi (cap cemberi), sari = yok sayilan, kirmizi + = esik ustu tespit
    pan = []
    for r in rows: pan.append(r)
    n = len(pan); cols = 6; rr = int(np.ceil(n / cols))
    for parca in range(0, n, 24):
        sub = pan[parca:parca + 24]; fig, ax = plt.subplots(4, 6, figsize=(14, 10))
        for a in ax.flat: a.axis("off")
        for a, r in zip(ax.flat, sub):
            i = [it["name"] for it in split.items].index(r["alan"]); x, v, lab = split.get(i); det, m, _ = res[i]
            R = 70; x0, y0 = int(np.clip(r["x"] - R, 0, 512 - 2 * R)), int(np.clip(r["y"] - R, 0, 512 - 2 * R))
            c = np.asarray(x[:, y0:y0 + 2 * R, x0:x0 + 2 * R], np.float32); o = np.zeros((2 * R, 2 * R, 3))
            for ch in range(3):
                lo, hi = np.percentile(c[ch], [5, 99.5]); o[..., ch] = np.clip((c[ch] - lo) / (hi - lo + 1e-6), 0, 1)
            a.imshow(o, origin="lower")
            for k in range(len(lab["cls"])):
                cs = "c" if lab["cls"][k] == 1 else "y"; rad = (lab["size"][k] / 2 if np.isfinite(lab["size"][k]) else 3) + 2
                a.add_patch(plt.Circle((lab["x"][k] - x0, lab["y"][k] - y0), rad, fill=False, color=cs, lw=0.8))
            kk = det[:, 2] >= thr if len(det) else np.zeros(0, bool)
            a.plot(det[kk, 0] - x0, det[kk, 1] - y0, "r+", ms=9, mew=1.4)
            a.set_xlim(0, 2 * R); a.set_ylim(0, 2 * R)
            a.set_title(f"{r['tur']} {r['alan']} {r.get('ad', '') if isinstance(r.get('ad'), str) else ''}", fontsize=6.5)
        fig.suptitle("test hatalari, 56\" kare. camgobegi = A etiketi (cap), sari = yok sayilan, kirmizi + = esik ustu tespit", fontsize=9)
        fig.tight_layout(); p = f"{W}/tani3_{parca // 24}.jpg"; fig.savefig(p, dpi=75); plt.close(fig)
from PIL import Image
for p in sorted(glob.glob(f"{W}/tani3_*.jpg")):
    im = Image.open(p).convert("RGB"); b = io.BytesIO(); im.save(b, "JPEG", quality=72); s_ = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s_), 4000): print(f"IMG {os.path.basename(p)} {i // 4000} {s_[i:i + 4000]}", flush=True)
