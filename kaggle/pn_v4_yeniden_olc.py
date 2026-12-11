# Phobetor v4 PN: ogrenme egrisi modellerini yeniden egitmeden yeniden olc. Duzeltmeler: ayni nesneye dusen
# yinelenen etiketler birlestirildi; buyuk bulutsuda ikinci tespit ve yok sayilan bulutsunun ustundeki tespit yanlis sayilmaz.
import base64, glob, io, json, os, shutil, subprocess, sys, time
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]

def calis(arg, kuyruk=4000):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore"] + arg, cwd=K, capture_output=True, text=True)
    print(r.stdout[-kuyruk:], r.stderr[-3000:], f"[{time.time() - t0:.0f} s]", flush=True)

print("===== onbellek", flush=True)
C = f"{T}/cache"
calis(["pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C, "--workers", "4"])
for f in (25, 50, 100):
    src = [d for d in glob.glob(f"/kaggle/input/**/pn_{f}/en_iyi.pt", recursive=True)][0].rsplit("/", 1)[0]
    R = f"{W}/pn_{f}"; shutil.copytree(src, R, dirs_exist_ok=True)
    print(f"===== %{f}", flush=True)
    calis(["pn_yeniden_olc.py", "--cache", C, "--run", R] + (["--test"] if f == 100 else []))
print("===== hata galerisi", flush=True)
for s in ("val", "test"):
    calis(["pn_hata_galerisi.py", "--cache", C, "--run", f"{W}/pn_100", "--veri", V, "--split", s], kuyruk=2000)
from PIL import Image
for p in sorted(glob.glob(f"{W}/pn_100/*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
