# Phobetor v4 PN: uzun egitim 3. Elle incelemede gorunmeyen / goruntu hatali 54 sonuk etiket yok sayilir
# (data/pn_v4_elle_yoksay.csv). Once uzun2 modelini yeni etiketlerle olcer, sonra yeniden egitir. Onbellek: yinelenen etiketler birlestirilir, genis PN'lerde etiket
# halka/disk merkezine alinir. Sonra test olcumu ve hata galerisi. Girdi: ufuksacan/phobetor-pn-tur5c ciktisi.
import base64, glob, io, json, os, subprocess, sys, time
ADIM = os.environ.get("ADIM", "20000"); SURE = os.environ.get("SURE_SAAT", "4.5")
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]

def calis(arg, kuyruk=4000):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore"] + arg, cwd=K, capture_output=True, text=True)
    print(r.stdout[-kuyruk:], r.stderr[-3000:], f"[{time.time() - t0:.0f} s]", flush=True)

print("===== onbellek", flush=True)
C = f"{T}/cache"; R = f"{W}/pn_uzun3"; os.makedirs(R, exist_ok=True)
calis(["pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C, "--workers", "4",
       "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"])

# merkez duzeltmesi kontrol resmi: en cok kayan 24 etiket (kirmizi x = eski, camgobegi + = yeni)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = pd.concat([pd.read_csv(f) for f in glob.glob(f"{C}/*/merkez_duzeltme.csv") if os.path.getsize(f) > 5])
M = M[M.sinif == "pn"].sort_values("kayma_px", ascending=False)
print("MERKEZ " + json.dumps({"duzeltilen_A": int(len(M)), "kayma_px": M.kayma_px.describe().round(1).to_dict()}), flush=True)
fig, ax = plt.subplots(4, 6, figsize=(13, 9.4))
for a, r in zip(ax.flat, list(M.head(12).itertuples()) + list(M.iloc[len(M) // 2: len(M) // 2 + 12].itertuples())):
    img = np.load(f"{V}/goruntu/{r.alan}.npz")["img"].astype(np.float32)
    h = int(max(24, 0.8 * r.cap_px)); x0, y0 = int(np.clip(r.x - h, 0, 512 - 2 * h)), int(np.clip(r.y - h, 0, 512 - 2 * h))
    c = np.nan_to_num(img[:, y0:y0 + 2 * h, x0:x0 + 2 * h]); o = np.zeros(c.shape[1:] + (3,))
    for ch in range(3):
        lo, hi = np.percentile(c[ch], [5, 99.5]); o[..., ch] = np.clip((c[ch] - lo) / (hi - lo + 1e-6), 0, 1)
    a.imshow(o, origin="lower"); a.plot(r.x_eski - x0, r.y_eski - y0, "rx", ms=8, mew=1.5); a.plot(r.x - x0, r.y - y0, "c+", ms=10, mew=1.5)
    a.set_title(f"{r.alan} {str(r.ad)[:16]}\ncap {r.cap_px:.0f}px kayma {r.kayma_px:.0f}px", fontsize=6.5)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Genis PN merkez duzeltmesi: kirmizi x = eski etiket (en parlak nokta), camgobegi + = yeni (sekil merkezi). Ust 2 satir: en cok kayan, alt 2: orta", fontsize=9)
fig.tight_layout(); fig.savefig(f"{R}/merkez_duzeltme.jpg", dpi=80); plt.close(fig)

print("===== uzun2 modeli, yeni etiketlerle", flush=True)
import shutil
ES = [d for d in glob.glob("/kaggle/input/**/pn_uzun2/en_iyi.pt", recursive=True)][0].rsplit("/", 1)[0]
shutil.copytree(ES, f"{W}/pn_uzun_eski", dirs_exist_ok=True)
calis(["pn_yeniden_olc.py", "--cache", C, "--run", f"{W}/pn_uzun_eski", "--test"])
print("===== egitim", flush=True)
calis(["train.py", "--cache", C, "--out", R, "--steps", ADIM, "--batch", "16", "--crop", "384", "--val-every", "1000",
       "--val-images", "0", "--workers", "4", "--sure-saat", SURE, "--save-every", "1000"], kuyruk=5000)
print(open(f"{R}/log.csv").read()[-3000:] if os.path.exists(f"{R}/log.csv") else "log yok", flush=True)
print("===== test", flush=True)
calis(["evaluate.py", "--cache", C, "--run", R, "--figures", "0"], kuyruk=3000)
try:
    v = json.load(open(f"{R}/dogrulama.json")); t = json.load(open(f"{R}/test.json"))
    print("SONUC " + json.dumps({"val": v["ozet"]["sinif"], "test": t["ozet"]["sinif"], "esik": v["ozet"]["esik"], "adim": v["adim"]}), flush=True)
except Exception as e:
    print("SONUC hata", e)
print("===== hata galerisi", flush=True)
for s in ("val", "test"):
    calis(["pn_hata_galerisi.py", "--cache", C, "--run", R, "--veri", V, "--split", s], kuyruk=2000)
from PIL import Image
for p in sorted(glob.glob(f"{R}/*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
