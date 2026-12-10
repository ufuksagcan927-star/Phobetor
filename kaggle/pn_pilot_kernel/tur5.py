# PN 5. tur (temizlik): 4. tur goruntuleri + 4b bolumleri uzerinde inf/bant kaymasi duzeltme, zor negatif
# (PN olmayan Ha kaynaklari) indirme, yeniden etiketleme, karistirici etiketleri, onizleme ve denetim.
import base64, glob, io, os, shutil, subprocess, sys
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "astropy", "requests"], check=False)
g = glob.glob("/kaggle/input/**/phobetor-pn-tur4/pn_pilot/goruntu", recursive=True)[0]
c = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True) if "tur4b" in d][0].rsplit("/", 1)[0]
O = "/kaggle/working/pn_pilot"; os.makedirs(O, exist_ok=True)
for f in os.listdir(c):
    if f.endswith((".csv", ".json")):
        shutil.copy(os.path.join(c, f), O)
shutil.copytree(g, os.path.join(O, "goruntu"), ignore=shutil.ignore_patterns("*_kusur.npy"))
K = "/kaggle/temp/Phobetor"
ARG = ["--acker", f"{K}/data/katalog_v3/acker_pn.csv", "--out", O, "--ps1-yok", "--simbad-pn", "--konum-guncelle", "--isci", "8"]
for ad in ("temizle", "zor_negatif", "indir", "etiket", "karistirici_etiket", "onizle"):
    print(f"===== {ad}", flush=True)
    r = subprocess.run([sys.executable, "-u", "-W", "ignore", f"{K}/data/pn_pilot.py", ad] + ARG,
                       capture_output=True, text=True)
    out = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("  ") or ad != "indir")
    print(out[-6000:], r.stderr[-3000:], flush=True)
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
