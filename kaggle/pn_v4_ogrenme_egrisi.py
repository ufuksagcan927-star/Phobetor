# Phobetor v4 PN: ogrenme egrisi testi. Egitim verisinin %25, %50 ve %100'u ile ayni adim sayisinda uc kisa egitim;
# dogrulama bolumunde F1 karsilastirilir. %100 kosusu testte de olculur ve hata galerisi cikarilir.
# Girdi: ufuksacan/phobetor-pn-tur5c ciktisi (pn_pilot/). Kaggle GPU, internet acik.
import base64, glob, io, json, os, random, shutil, subprocess, sys, time
ADIM = int(os.environ.get("ADIM", "3500"))
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
print("veri:", V, flush=True)

def calis(arg, kuyruk=4000):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore"] + arg, cwd=K, capture_output=True, text=True)
    print(r.stdout[-kuyruk:], r.stderr[-3000:], f"[{time.time() - t0:.0f} s]", flush=True)
    return r

print("===== onbellek", flush=True)
C = f"{T}/cache"
calis(["pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C, "--workers", "4"])

# alt kumeler: egitim goruntulerinin rastgele %25 / %50'si (dogrulama ve test ayni)
tum = json.load(open(f"{C}/train/index.json"))
random.Random(0).shuffle(tum)
for f in (25, 50):
    D = f"{T}/cache_{f}"; os.makedirs(f"{D}/train/etiket", exist_ok=True)
    shutil.copy(f"{C}/config.json", D)
    for s in ("val", "test"):
        if not os.path.exists(f"{D}/{s}"):
            os.symlink(f"{C}/{s}", f"{D}/{s}")
    alt = tum[: len(tum) * f // 100]
    for it in alt:
        for suf in (".npy", "_valid.npy", "_lab.npz"):
            p = f"{D}/train/{it['name']}{suf}"
            if not os.path.exists(p):
                os.symlink(f"{C}/train/{it['name']}{suf}", p)
    json.dump(alt, open(f"{D}/train/index.json", "w"))
    print(f"%{f}: {len(alt)} goruntu, {sum(i['n_pos'] for i in alt)} PN", flush=True)
print(f"%100: {len(tum)} goruntu, {sum(i['n_pos'] for i in tum)} PN", flush=True)

egri = {}
for f in (25, 50, 100):
    print(f"===== egitim %{f}", flush=True)
    D = C if f == 100 else f"{T}/cache_{f}"; R = f"{W}/pn_{f}"
    calis(["train.py", "--cache", D, "--out", R, "--steps", str(ADIM), "--batch", "16", "--crop", "384",
           "--val-every", "500", "--val-images", "0", "--workers", "4", "--save-every", "100000"], kuyruk=2500)
    try:
        v = json.load(open(f"{R}/dogrulama.json"))
        c = v["ozet"]["sinif"]["gezegenimsi_bulutsu"]
        egri[f] = dict(adim=v["adim"], f1=c["f1"], kesinlik=c["kesinlik"], duyarlilik=c["duyarlilik"], sayi=c["sayi"],
                       esik=v["ozet"]["esik"]["gezegenimsi_bulutsu"])
    except Exception as e:
        egri[f] = dict(hata=str(e))
    print("EGRI " + json.dumps({f: egri[f]}), flush=True)
    print(open(f"{R}/log.csv").read()[-1500:] if os.path.exists(f"{R}/log.csv") else "log yok", flush=True)

print("===== test (%100)", flush=True)
calis(["evaluate.py", "--cache", C, "--run", f"{W}/pn_100", "--figures", "0"], kuyruk=3000)
try:
    t = json.load(open(f"{W}/pn_100/test.json"))["ozet"]["sinif"]["gezegenimsi_bulutsu"]
    print("TEST " + json.dumps(t), flush=True)
except Exception as e:
    print("TEST hata", e)
print("===== hata galerisi", flush=True)
for s in ("val", "test"):
    calis(["pn_hata_galerisi.py", "--cache", C, "--run", f"{W}/pn_100", "--veri", V, "--split", s], kuyruk=2000)
print("EGRI_TUM " + json.dumps(egri), flush=True)
from PIL import Image
for p in sorted(glob.glob(f"{W}/pn_100/*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
