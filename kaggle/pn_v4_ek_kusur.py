# Phobetor v4 PN: ek goruntu hatasi isaretleme, yalniz dar serit (data/pn_pilot.ek_kusur; leke ve kayan nesne dedektorleri asiri isaretledigi icin kapali).
# Onbellek --ek-kusur ile kurulur, yakalananlar resimle denetlenir, uzun3 modeli (yeniden egitmeden) yeniden olculur.
import base64, glob, io, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
sys.path.insert(0, K.replace("model", "data"))
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
ES = [d for d in glob.glob("/kaggle/input/**/pn_uzun3/en_iyi.pt", recursive=True)][0].rsplit("/", 1)[0]

def calis(arg, kuyruk=4000):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore"] + arg, cwd=K, capture_output=True, text=True)
    print(r.stdout[-kuyruk:], r.stderr[-3000:], f"[{time.time() - t0:.0f} s]", flush=True)

C = f"{T}/cache"; R = f"{W}/pn_uzun3"
calis(["pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C, "--workers", "4", "--ek-kusur",
       "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"], kuyruk=3000)
E = pd.concat([pd.read_csv(f, keep_default_na=False) for f in glob.glob(f"{C}/*/ek_kusur.csv")])
E["oran"] = E.oran.astype(float)
print("EK_OZET " + json.dumps({"alan": len(E), "serit": int((E.serit.astype(int) > 0).sum()), "leke": int((E.leke_px.astype(int) > 0).sum()),
                               "kayan": int((E.kayan.astype(int) > 0).sum()), "herhangi": int((E.oran > 0).sum()),
                               "oran_ort": round(E.oran.mean(), 4), "oran_%99": round(E.oran.quantile(0.99), 3)}), flush=True)
Y = E[E.yok_sayilan != ""]
print("EK_YOKSAY\n" + Y[["alan", "bolum", "oran", "serit", "leke_px", "kayan", "yok_sayilan"]].to_string(), flush=True)
ONEMLI = ["zor01085", "neg01362", "zor01296", "zor00994", "zor00137", "pn01548", "pn02439", "pn01438", "zor01080", "zor00820"]
print("EK_ONEMLI\n" + E[E.alan.isin(ONEMLI)][["alan", "oran", "serit", "leke_px", "kayan", "yok_sayilan"]].to_string(), flush=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pn_pilot import ek_kusur
rng = np.random.default_rng(0)
def galeri(alanlar, ad, baslik):
    fig, ax = plt.subplots(4, 6, figsize=(14, 10))
    for a in ax.flat: a.axis("off")
    for a, al in zip(ax.flat, alanlar[:24]):
        img = np.load(f"{V}/goruntu/{al}.npz")["img"].astype(np.float32); m, c = ek_kusur(img)
        o = np.zeros(img.shape[1:] + (3,))
        for ch in range(3):
            x = np.nan_to_num(img[ch]); lo, hi = np.percentile(x, [5, 99.5]); o[..., ch] = np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)
        o[m] = 0.6 * o[m] + 0.4 * np.array([1, 0, 1])
        a.imshow(o[::2, ::2], origin="lower"); a.set_title(f"{al} s{c['serit']} l{c['leke_px'] // 1000}k k{c['kayan']}", fontsize=7)
    fig.suptitle(baslik + " (mor = yeni kusur maskesi, butun alan 205\")", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{W}/{ad}.jpg", dpi=70); plt.close(fig)
def ornek(m, n=24):
    a = E[m].alan.tolist(); return list(rng.choice(a, min(n, len(a)), replace=False)) if a else []
galeri([a for a in ONEMLI] + ornek(E.oran > 0, 14), "ek_onemli", "Bilinen hatali alanlar + rastgele isaretli")
galeri(ornek(E.serit.astype(int) > 0), "ek_serit2", "Serit bulunan alanlardan rastgele (2)")
galeri(ornek(E.serit.astype(int) > 0), "ek_serit", "Serit bulunan alanlardan rastgele")

galeri(Y.alan.tolist(), "ek_yoksay", "Yeni kusur ustune dustugu icin yok sayilan A etiketli alanlar")
shutil.copytree(ES, R, dirs_exist_ok=True)
for f in ("dogrulama.json", "test.json"):
    if os.path.exists(f"{R}/{f}"): os.remove(f"{R}/{f}")
calis(["pn_yeniden_olc.py", "--cache", C, "--run", R, "--test"])
for s in ("val", "test"):
    calis(["pn_hata_galerisi.py", "--cache", C, "--run", R, "--veri", V, "--split", s], kuyruk=2000)
from PIL import Image
for p in sorted(glob.glob(f"{W}/*.jpg") + glob.glob(f"{R}/*.jpg")):
    if "merkez" in p: continue
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
