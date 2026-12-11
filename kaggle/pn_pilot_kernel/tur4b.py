# PN 4b: 4. turun ciktisi uzerinde bolumleri buyut (test >= 320 gorunur PN), ozet + onizleme; goruntu indirmez.
import base64, glob, io, os, shutil, subprocess, sys
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
src = glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)[0].rsplit("/", 1)[0]
O = "/kaggle/working/pn_pilot"; os.makedirs(O, exist_ok=True)
for f in os.listdir(src):
    if f.endswith((".csv", ".json")):
        shutil.copy(os.path.join(src, f), O)
os.symlink(os.path.join(src, "goruntu"), os.path.join(O, "goruntu"))
K = "/kaggle/temp/Phobetor"
for ad in ("bolum", "onizle"):
    r = subprocess.run([sys.executable, "-W", "ignore", f"{K}/data/pn_pilot.py", ad, "--acker",
                        f"{K}/data/katalog_v3/acker_pn.csv", "--out", O, "--ps1-yok", "--simbad-pn"],
                       capture_output=True, text=True)
    print(r.stdout[-5000:], r.stderr[-3000:], flush=True)
os.unlink(os.path.join(O, "goruntu"))
from PIL import Image
for p in sorted(glob.glob(os.path.join(O, "onizleme", "*.jpg"))):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
