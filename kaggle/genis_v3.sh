#!/usr/bin/env bash
# Phobetor genis alan v3: Kaggle'da (GPU T4 x2 ya da P100 + internet acik) egitim, test ve ONNX.
# Girdi: "phobetor-genis-v3" veri seti (colab/kaggle_yukle.ipynb ile Drive'dan yuklenir: veri_v3.tar ya da acilmis veri/).
# Istege bagli girdi: onceki kosunun ciktisi (genis_v3/son.pt) -> kaldigi yerden devam eder (Colab ciktisi da olur).
# Notebook'taki tek hucre:
#   !git clone -q -b main https://github.com/ufuksagcan927-star/Phobetor && bash Phobetor/kaggle/genis_v3.sh
set -euo pipefail
KOK="$(cd "$(dirname "$0")/.." && pwd)"
W=/kaggle/working/cikti; T=/kaggle/temp
mkdir -p "$W" "$T"
ADIM="${ADIM:-20000}"
SURE_SAAT="${SURE_SAAT:-9}"   # Kaggle oturumu 12 saat: hazirlik, test ve ONNX icin pay
exec > >(tee -a "$W/kaggle_kayit.txt") 2>&1
echo "== $(date -u) Phobetor genis alan v3, kod: $(git -C "$KOK" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
pip install -q onnx 2>&1 | tail -1 || true

echo "== 1/4 veri"
# girdi klasor yapisi Kaggle surumune gore degisebilir (/kaggle/input/<ad>/ ya da /kaggle/input/notebooks/<kul>/<ad>/)
V=$(find -L /kaggle/input -maxdepth 5 -type d -name genis_v2 2>/dev/null | head -1 || true); [ -n "$V" ] && V=$(dirname "$V")
if [ -z "$V" ]; then
  TAR=$(find -L /kaggle/input -maxdepth 5 -name veri_v3.tar 2>/dev/null | head -1 || true)
  [ -n "$TAR" ] || { echo "veri seti bulunamadi: phobetor-genis-v3 girdisini ekle"; exit 1; }
  tar -C "$T" -xf "$TAR"; V="$T/veri"
fi
echo "veri: $V, $(find "$V" -name '*.fits' | wc -l) goruntu"

echo "== 2/4 onbellek"
cd "$KOK/model"
python -W ignore prepare.py --config configs/genis_alan_v3.json --data "$V/genis_v2" "$V/v3" --cache "$T/cache" --workers 4

echo "== 3/4 egitim"
mkdir -p "$W/genis_v3"
ONCEKI=$(find -L /kaggle/input -maxdepth 6 -path "*genis_v3/son.pt" 2>/dev/null | head -1 || true)
R=""
if [ -n "$ONCEKI" ]; then cp "$ONCEKI" "$W/genis_v3/son.pt"; R="--resume"; echo "onceki kosudan devam: $ONCEKI"; fi
python train.py --cache "$T/cache" --out "$W/genis_v3" --steps "$ADIM" --batch 16 --crop 384 \
  --val-every 1000 --val-images 0 --workers 4 --sure-saat "$SURE_SAAT" $R

echo "== 4/4 test ve ONNX"
python evaluate.py --cache "$T/cache" --run "$W/genis_v3" --figures 16
python evaluate.py --cache "$T/cache" --run "$W/genis_v3" --kok 0 --tag _eski_alanlar --figures 0 || true
python "$KOK/export/export_phobetor_onnx.py" "$W/genis_v3/en_iyi.pt" "$W/phobetor_genis_v3.onnx" --check \
  --val "$W/genis_v3/dogrulama.json" || echo "ONNX aktarimi basarisiz (model yine de hazir)"
echo "== $(date -u) bitti"
W="$W" python - <<'PY'
import json, os
s = json.load(open(os.path.join(os.environ["W"], "genis_v3", "test.json")))["ozet"]
for n, v in s["sinif"].items():
    print(f"  test {n}: F1 {v['f1']:.3f} kesinlik {v['kesinlik']:.3f} duyarlilik {v['duyarlilik']:.3f}")
PY
