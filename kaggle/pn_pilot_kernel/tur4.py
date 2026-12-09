# PN 4. tur: Acker + SIMBAD PN listesi, Gaia/SIMBAD konumlari, yalnizca Halpha taramalari (IPHAS/VPHAS+), PS1 yok. Onizlemeler loglara base64.
import base64, glob, io, os, subprocess, sys
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
env = dict(os.environ, PYTHONUNBUFFERED="1", PN_EK_ARG="--ps1-yok --simbad-pn --konum-guncelle")
r = subprocess.run(["bash", "/kaggle/temp/Phobetor/kaggle/pn_pilot_veri.sh", "0"], env=env)
from PIL import Image
for p in sorted(glob.glob("/kaggle/working/pn_pilot/onizleme/*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
sys.exit(r.returncode)
