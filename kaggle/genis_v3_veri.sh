#!/usr/bin/env bash
# Phobetor genis alan v3 verisi: Kaggle CPU notebook'unda (GPU kotasi harcamaz, internet acik) IRSA'dan indirir,
# plak kusuru ve v3 etiketlerini yazar, /kaggle/working/veri_v3.tar olarak birakir.
# Bu notebook'un ciktisi egitim notebook'una (kaggle/genis_v3.sh) girdi olarak eklenir.
#   !git clone -q -b main https://github.com/ufuksagcan927-star/Phobetor && bash Phobetor/kaggle/genis_v3_veri.sh
set -euo pipefail
K="$(cd "$(dirname "$0")/.." && pwd)"
V=/kaggle/temp/veri; W=/kaggle/working; KAT=$K/data/katalog_v3
[ -d /kaggle ] || { V="$PWD/veri"; W="$PWD"; }
mkdir -p "$V"
exec > >(tee -a "$W/veri_kayit.txt") 2>&1
echo "== $(date -u) kod: $(git -C "$K" rev-parse --short HEAD), $(nproc) cekirdek"
pip install -q astroquery reproject 2>&1 | tail -1 || true
export PYTHONUNBUFFERED=1
curl -fsSL https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/NGC.csv -o $V/NGC.csv
curl -fsSL https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/addendum.csv -o $V/addendum.csv
echo "== v2 alanlari (2.420)"
python -W ignore $K/data/genis_alan_dataset.py --ngc $V/NGC.csv --addendum $V/addendum.csv --out $V/genis_v2 --workers 12 2>&1 | grep --line-buffered -v -i warning || true
python -W ignore $K/data/genis_v2.py kusur --data $V/genis_v2 --workers 4 | tail -2
echo "== v3 nesne tablosu ve yeni alanlar (1.908)"
python -W ignore $K/data/genis_v3.py hedef --kat $KAT --ngc $V/NGC.csv --addendum $V/addendum.csv --hr $KAT/hr24.csv \
  --wise $KAT/wisehii.csv --out $V/v3 --eski-index $V/genis_v2/index.csv | tail -3
python -W ignore $K/data/genis_v3.py indir --out $V/v3 --ngc $V/NGC.csv --addendum $V/addendum.csv \
  --hedefler $KAT/yeni_hedefler.csv --workers 12 2>&1 | grep --line-buffered -v -i warning || true
python -W ignore $K/data/genis_v2.py kusur --data $V/v3 --workers 4 | tail -2
echo "== v3 etiketleri"
python -W ignore $K/data/genis_v3.py etiket --out $V/v3 --alanlar $V/genis_v2 $V/v3 --xsc $KAT/xsc_tum.parquet --workers 4 | tail -15
cp $V/v3/sinif_bolum_sayilari_v3.csv $W/
echo "goruntu: $(find $V -name '*.fits' | wc -l)"
tar -C "$(dirname $V)" -cf $W/veri_v3.tar veri
ls -lh $W
echo "== $(date -u) bitti"
