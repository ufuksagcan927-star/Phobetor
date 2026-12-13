# Phobetor v4 PN, cok olcekli: (1) kisa duman testi (egitim kodu calisiyor mu), (2) uzun3 modeli egitimsiz, yalniz
# cok olcekli taramayla olculur (karsilastirma tabani).
import glob, json, os, shutil, subprocess, sys, time
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
subprocess.run("nvidia-smi --query-gpu=name --format=csv", shell=True)
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
ES = [d for d in glob.glob("/kaggle/input/**/pn_uzun3/en_iyi.pt", recursive=True)][0].rsplit("/", 1)[0]
def calis(arg, kuyruk=4000):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore"] + arg, cwd=K, capture_output=True, text=True)
    print(r.stdout[-kuyruk:], r.stderr[-3000:], f"[{time.time() - t0:.0f} s]", flush=True)
C = f"{T}/cache"
calis(["pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4_cok.json", "--cache", C, "--workers", "4",
       "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"], kuyruk=1500)
print("===== duman testi", flush=True)
calis(["train.py", "--cache", C, "--out", f"{T}/duman", "--steps", "40", "--batch", "4", "--crop", "384", "--val-every", "20",
       "--val-images", "6", "--workers", "2", "--save-every", "20", "--init", f"{ES}/en_iyi.pt"], kuyruk=2500)
print("===== uzun3, egitimsiz cok olcekli tarama", flush=True)
R = f"{W}/pn_uzun3_cok"; shutil.copytree(ES, R, dirs_exist_ok=True)
for f in ("dogrulama.json", "test.json"):
    if os.path.exists(f"{R}/{f}"): os.remove(f"{R}/{f}")
calis(["pn_yeniden_olc.py", "--cache", C, "--run", R, "--test"])
calis(["pn_hata_galerisi.py", "--cache", C, "--run", R, "--veri", V, "--split", "test"], kuyruk=2000)
import base64, io
from PIL import Image
for p in sorted(glob.glob(f"{R}/test_*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100)); b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000): print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
for p in glob.glob(f"{R}/*.pt"): os.remove(p)
