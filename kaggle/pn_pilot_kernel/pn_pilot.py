# Kaggle betik kerneli: PN pilot verisini kurar (CPU, internet acik). Claude bunu `kaggle kernels push` ile gonderir.
import subprocess, sys
dal = "claude/project-thread-mfa8jz"
subprocess.run(["git", "clone", "-q", "-b", dal, "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
sys.exit(subprocess.run(["bash", "/kaggle/temp/Phobetor/kaggle/pn_pilot_veri.sh", "400"]).returncode)
