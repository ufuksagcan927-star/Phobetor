#!/usr/bin/env bash
# Phobetor genis alan v2: Kaggle'da (GPU + internet acik) bastan sona egitim.
# Notebook'taki tek hucre:
#   !git clone -q -b claude/project-thread-6yub47 https://github.com/ufuksagcan927-star/Phobetor && bash Phobetor/kaggle/genis_v2.sh
# Ciktilar /kaggle/working/cikti altinda: en_iyi.pt, ONNX, test / dogrulama sonuclari, egitim kaydi, etiket ozetleri.
set -euo pipefail
KOK="$(cd "$(dirname "$0")/.." && pwd)"
W=/kaggle/working/cikti
T=/kaggle/temp
[ -d /kaggle ] || { W="$PWD/cikti"; T="$PWD/gecici"; }
mkdir -p "$W" "$T"
ADIM="${ADIM:-20000}"           # en fazla adim; sure yetmezse train.py --sure-saat kisaltir
SURE_SAAT="${SURE_SAAT:-8}"   # Kaggle oturumu 12 saat: indirme, hazirlik, test ve ONNX icin pay birakilir
exec > >(tee -a "$W/kaggle_kayit.txt") 2>&1
echo "== $(date -u) Phobetor genis alan v2, kod: $(git -C "$KOK" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

echo "== 1/6 paketler"
pip install -q astroquery onnx reproject 2>&1 | tail -2 || true
python -c "import torch, astropy, astroquery, reproject; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== 2/6 Hunt & Reffert (2024) acik kume katalogu (VizieR): sorun varsa hemen durur, saatler bosa gitmez"
[ -s "$W/hr24.csv" ] || python "$KOK/data/genis_v2.py" hr --out "$W/hr24.csv"

echo "== 3/6 DSS2 goruntuleri (IRSA, ~1 saat) ve plak kusuru maskesi"
curl -fsSL https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/NGC.csv -o "$W/NGC.csv"
curl -fsSL https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/addendum.csv -o "$W/addendum.csv"
python -W ignore "$KOK/data/genis_alan_dataset.py" --ngc "$W/NGC.csv" --addendum "$W/addendum.csv" --out "$T/genis_v2" \
  --workers 12 2>&1 | grep -v -i warning
[ -f "$T/genis_v2/hatalar.csv" ] && { echo "indirilemeyen alanlar:"; cat "$T/genis_v2/hatalar.csv"; }
python -W ignore "$KOK/data/genis_v2.py" kusur --data "$T/genis_v2" --workers 4

echo "== 4/6 v2 etiketleri"
python -W ignore "$KOK/data/genis_v2.py" etiket --data "$T/genis_v2" --ngc "$W/NGC.csv" --addendum "$W/addendum.csv" --hr "$W/hr24.csv"
cp "$T/genis_v2/acik_kume_eslesme.csv" "$T/genis_v2/sinif_bolum_sayilari_v2.csv" "$T/genis_v2/kusur_ozet.csv" "$W/" || true

echo "== 5/6 onbellek ve egitim"
cd "$KOK/model"
python -W ignore prepare.py --config configs/genis_alan_v2.json --data "$T/genis_v2" --cache "$T/cache" --workers 4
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
