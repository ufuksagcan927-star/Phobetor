# PN 5c: bant kaymasini yildiz oylamasiyla yeniden olc. Ham goruntulerden (4. tur + 5. tur zor alanlari) basla,
# eski capraz korelasyon olcumuyle karsilastir, gorsel kontrol uret, sonra temizle -> cakisma -> etiket -> denetim.
import base64, glob, io, json, os, shutil, subprocess, sys
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "astropy", "requests"], check=False)
import numpy as np, pandas as pd
K = "/kaggle/temp/Phobetor"; sys.path.insert(0, f"{K}/data")
import pn_pilot as P

def kok(ad, dosya):
    return [d for d in glob.glob(f"/kaggle/input/**/{ad}/pn_pilot/{dosya}", recursive=True)][0]
g4, g5 = kok("phobetor-pn-tur4", "goruntu"), kok("phobetor-pn-tur5", "goruntu")
c5b = kok("phobetor-pn-tur5b", "hedefler.csv").rsplit("/", 1)[0]
h5 = pd.read_csv(kok("phobetor-pn-tur5", "hedefler.csv"))
O = "/kaggle/working/pn_pilot"; os.makedirs(os.path.join(O, "goruntu"), exist_ok=True)
for f in os.listdir(c5b):
    if f.endswith((".csv", ".json")):
        shutil.copy(os.path.join(c5b, f), O)
al = pd.read_csv(os.path.join(O, "hedefler.csv"))
eski = dict(zip(h5.alan, h5.get("bant_kaymasi_px", pd.Series(dtype=float))))
eski2 = dict(zip(al.alan, al.get("bant_kaymasi_px", pd.Series(dtype=float))))
# ham goruntuleri topla; tarama npz'den geri yuklenir (eski 'bozuk' isareti silinir)
tar, kaynak = {}, {}
for s in al.itertuples():  # 4. tur dosyasi hamdir (5. turda bazilari kaydirildi); zor alanlar yalniz 5. turda, ham
    for gk, ad in ((g4, "tur4"), (g5, "tur5")):
        p = os.path.join(gk, s.alan + ".npz")
        if os.path.exists(p):
            shutil.copy(p, os.path.join(O, "goruntu", s.alan + ".npz")); kaynak[s.alan] = ad
            tar[s.alan] = str(np.load(p)["tarama"]); break
al["tarama"] = [tar.get(a, t if t != "bozuk" else "yok") for a, t in zip(al.alan, al.tarama)]
al.to_csv(os.path.join(O, "hedefler.csv"), index=False)
print("ham goruntu:", pd.Series(kaynak).value_counts().to_dict(), "| tarama:", al.tarama.value_counts().to_dict(), flush=True)

# eski (capraz korelasyon) ile yeni (yildiz oylamasi) olcumu karsilastir, inf duzeltmeden once/sonra fark etmez
rows = []
for s in al[al.tarama.isin(list(P.TARAMALAR))].itertuples():
    img = np.load(os.path.join(O, "goruntu", s.alan + ".npz"))["img"].astype(np.float32)
    img[np.isinf(img)] = np.nan
    (h_dy, h_dx), hg = P.bant_kaymasi(img, 1, 0); (i_dy, i_dx), ig = P.bant_kaymasi(img, 1, 2)
    e = np.nanmax([eski.get(s.alan, np.nan), eski2.get(s.alan, np.nan)])
    rows.append({"alan": s.alan, "tarama": s.tarama, "eski": e, "ha": float(np.hypot(h_dy, h_dx)), "ha_guc": hg,
                 "i": float(np.hypot(i_dy, i_dx)), "i_guc": ig, "ha_v": (h_dy, h_dx), "i_v": (i_dy, i_dx)})
D = pd.DataFrame(rows); D["yeni"] = D[["ha", "i"]].max(axis=1)
D.drop(columns=["ha_v", "i_v"]).to_csv(os.path.join(O, "kayma_karsilastirma.csv"), index=False)
def sinif(v):
    return "0" if v < 1 else ("1-10" if v <= 10 else ">10")
ozet = {"alan": len(D), "eski_x_yeni": pd.crosstab(D.eski.fillna(0).map(sinif), D.yeni.map(sinif)).to_dict(),
        "yeni_dagilim": D.yeni.describe().round(2).to_dict(), "belirsiz_(guc<0.3)": int((D[["ha_guc", "i_guc"]].min(axis=1) < 0.3).sum()),
        "yeni_tarama": D.groupby("tarama").yeni.apply(lambda v: (v >= 1).mean()).round(3).to_dict()}
print("KAYMA " + json.dumps(ozet, default=str), flush=True)

# gorsel kontrol: Ha kirmizi, r yesil (merkez 192 px), hizasizsa yildizlarda kirmizi/yesil saçak gorunur
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def rgb(img):
    c = img[:, 160:352, 160:352].copy(); out = np.zeros(c.shape[1:] + (3,))
    for ch, k in ((0, 0), (1, 1)):
        x = np.nan_to_num(c[k]); lo, hi = np.percentile(x, [50, 99.7]); out[..., ch] = np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
    return out
gruplar = {"eski>10_yeni<1": D[(D.eski > 10) & (D.yeni < 1)], "eski1-10_yeni<1": D[(D.eski.between(1, 10)) & (D.yeni < 1)],
           "yeni>=1": D[D.yeni >= 1].sort_values("yeni", ascending=False)}
os.makedirs(os.path.join(O, "onizleme"), exist_ok=True)
for ad, G in gruplar.items():
    G = G.head(12)
    if not len(G):
        continue
    fig, ax = plt.subplots(3, 4, figsize=(12, 9.6))
    for a in ax.flat:
        a.axis("off")
    for a, s in zip(ax.flat, G.itertuples()):
        img = np.load(os.path.join(O, "goruntu", s.alan + ".npz"))["img"].astype(np.float32); img[np.isinf(img)] = np.nan
        a.imshow(rgb(img), origin="lower"); a.set_title(f"{s.alan} eski {s.eski:.0f} yeni Ha{s.ha_v} i{s.i_v}", fontsize=7)
    fig.suptitle(f"{ad} ({len(gruplar[ad])} alan) - Ha kirmizi, r yesil; hizaliysa yildizlar sari", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(O, "onizleme", f"kayma_{ad}.jpg"), dpi=80); plt.close(fig)

ARG = ["--acker", f"{K}/data/katalog_v3/acker_pn.csv", "--out", O, "--ps1-yok", "--simbad-pn", "--konum-guncelle", "--isci", "8"]
for ad in ("temizle", "cakisma", "etiket", "karistirici_etiket", "onizle"):
    print(f"===== {ad}", flush=True)
    r = subprocess.run([sys.executable, "-u", "-W", "ignore", f"{K}/data/pn_pilot.py", ad] + ARG, capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
print("===== denetim", flush=True)
r = subprocess.run([sys.executable, "-W", "ignore", f"{K}/data/pn_denetim.py", "--veri", O, "--goruntu",
                    os.path.join(O, "goruntu")], capture_output=True, text=True)
print(r.stdout[-8000:], r.stderr[-2000:], flush=True)
from PIL import Image
for p in sorted(glob.glob(os.path.join(O, "onizleme", "*.jpg"))):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
