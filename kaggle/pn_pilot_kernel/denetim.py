# PN veri denetimi: 4. tur goruntuleri (tur4) + guncel bolumler (tur4b) uzerinde.
import glob, os, shutil, subprocess, sys
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "astropy"], check=False)
g = [d for d in glob.glob("/kaggle/input/**/pn_pilot/goruntu", recursive=True)][0]
c = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True) if "tur4b" in d][0].rsplit("/", 1)[0]
O = "/kaggle/working/pn_pilot"; os.makedirs(O, exist_ok=True)
for f in os.listdir(c):
    if f.endswith((".csv", ".json")):
        shutil.copy(os.path.join(c, f), O)
print("goruntu:", g, "csv:", c, flush=True)
sys.exit(subprocess.run([sys.executable, "-W", "ignore", "/kaggle/temp/Phobetor/data/pn_denetim.py",
                         "--veri", O, "--goruntu", g]).returncode)
