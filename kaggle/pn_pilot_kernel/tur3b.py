# PN 3b: 3. turun goruntuleri uzerinde Gaia merkez yildizi + SIMBAD konumlariyla yeniden etiketleme. (2. tur: 1. turun indirdigi goruntuler (kernel girdisi) uzerinde etiketleri yeniden kurar
# (Ha fazlasi puani, konum duzeltme, mozaik kusuru) ve onizlemeleri loglara base64 olarak yazar.
import base64, glob, io, os, shutil, subprocess, sys
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "astroquery", "pyvo", "astropy"], check=False)
src = glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)[0].rsplit("/", 1)[0]
O = "/kaggle/working/pn_pilot"
shutil.copytree(src, O, ignore=shutil.ignore_patterns("onizleme", "*_kusur.npy"))
K = "/kaggle/temp/Phobetor"
for ad in ("etiket", "onizle"):
    r = subprocess.run([sys.executable, "-W", "ignore", f"{K}/data/pn_pilot.py", ad, "--acker",
                        f"{K}/data/katalog_v3/acker_pn.csv", "--out", O, "--konum-guncelle", "--ps1-yok"], capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-3000:], flush=True)
shutil.rmtree(os.path.join(O, "goruntu"))  # cikti kucuk kalsin; goruntuler 1. turda
from PIL import Image
for p in sorted(glob.glob(os.path.join(O, "onizleme", "*.jpg"))):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
