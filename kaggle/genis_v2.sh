#!/usr/bin/env bash
# Phobetor genis alan v2: Kaggle'da (GPU + internet acik) bastan sona egitim.
# Notebook'taki tek hucre:
#   !git clone -q -b main https://github.com/ufuksagcan927-star/Phobetor && bash Phobetor/kaggle/genis_v2.sh
# Ciktilar /kaggle/working/cikti altinda: en_iyi.pt, ONNX, test / dogrulama sonuclari, egitim kaydi, etiket ozetleri.
set -euo pipefail
KOK="$(cd "$(dirname "$0")/.." && pwd)"
W=/kaggle/working/cikti
T=/kaggle/temp
[ -d /kaggle ] || { W="$PWD/cikti"; T="$PWD/gecici"; }
mkdir -p "$W" "$T"
SURUM_URL="https://github.com/ufuksagcan927-star/Phobetor/releases/download/genis-v2-veri"
ADIM="${ADIM:-20000}"           # en fazla adim; sure yetmezse train.py --sure-saat kisaltir
SURE_SAAT="${SURE_SAAT:-8.5}"   # Kaggle oturumu 12 saat: indirme, hazirlik, test ve ONNX icin pay birakilir
exec > >(tee -a "$W/kaggle_kayit.txt") 2>&1
echo "== $(date -u) Phobetor genis alan v2, kod: $(git -C "$KOK" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

echo "== 1/6 paketler"
pip install -q astroquery onnx 2>&1 | tail -2 || true
python -c "import torch, astropy, astroquery; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== 2/6 DSS2 goruntuleri (GitHub surumu genis-v2-veri)"
if [ ! -f "$T/genis_v2/index.csv" ]; then
  curl -fsSL "$SURUM_URL/parcalar.txt" -o "$T/parcalar.txt"
  for p in $(cat "$T/parcalar.txt"); do
    echo "  $p"; curl -fsSL --retry 5 "$SURUM_URL/$p" -o "$T/$p"
  done
  (cd "$T" && sha256sum -c sha256.txt 2>/dev/null || true)
  cat $(sed 's|^|'"$T"'/|' "$T/parcalar.txt" | grep '\.tar\.part') | tar -x -C "$T"
  rm -f "$T"/*.tar.part*
fi
ls "$T/genis_v2"

echo "== 3/6 kataloglar: OpenNGC ve Hunt & Reffert (2024)"
curl -fsSL https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/NGC.csv -o "$W/NGC.csv"
curl -fsSL https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/addendum.csv -o "$W/addendum.csv"
[ -s "$W/hr24.csv" ] || python "$KOK/data/genis_v2.py" hr --out "$W/hr24.csv"

echo "== 4/6 v2 etiketleri"
python "$KOK/data/genis_v2.py" etiket --data "$T/genis_v2" --ngc "$W/NGC.csv" --addendum "$W/addendum.csv" --hr "$W/hr24.csv"
cp "$T/genis_v2/acik_kume_eslesme.csv" "$T/genis_v2/sinif_bolum_sayilari_v2.csv" "$T/genis_v2/kusur_ozet.csv" "$W/" || true

echo "== 5/6 onbellek ve egitim"
cd "$KOK/model"
python prepare.py --config configs/genis_alan_v2.json --data "$T/genis_v2" --cache "$T/cache" --workers 4
python train.py --cache "$T/cache" --out "$W/genis_v2" --steps "$ADIM" --batch 16 --crop 384 \
  --val-every 1000 --val-images 0 --workers 4 --sure-saat "$SURE_SAAT"

echo "== 6/6 test ve ONNX"
python evaluate.py --cache "$T/cache" --run "$W/genis_v2" --figures 16
python "$KOK/export/export_phobetor_onnx.py" "$W/genis_v2/en_iyi.pt" "$W/phobetor_genis_v2.onnx" --check \
  --val "$W/genis_v2/dogrulama.json" || echo "ONNX aktarimi basarisiz (model yine de hazir)"
rm -f "$W/genis_v2/son.pt"
echo "== $(date -u) bitti"
W="$W" python - <<'PY'
import json, os
s = json.load(open(os.path.join(os.environ["W"], "genis_v2", "test.json")))["ozet"]
for n, v in s["sinif"].items():
    print(f"  test {n}: F1 {v['f1']:.3f} kesinlik {v['kesinlik']:.3f} duyarlilik {v['duyarlilik']:.3f}")
PY
