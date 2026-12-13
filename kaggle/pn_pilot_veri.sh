#!/usr/bin/env bash
# Phobetor v4 PN pilotu: Kaggle CPU notebook'unda (internet acik, GPU kotasi harcamaz) veri setini kurar.
# Cikti: /kaggle/working/pn_pilot/ (onizleme JPG'leri, etiketler.csv, ozet.json) + pn_pilot.tar
#   !git clone -q -b main https://github.com/ufuksagcan927-star/Phobetor && bash Phobetor/kaggle/pn_pilot_veri.sh 400
# Arguman: PN sayisi siniri (varsayilan 400; 0 = tum Acker katalogu, yaklasik 1.100)
set -euo pipefail
K="$(cd "$(dirname "$0")/.." && pwd)"
W=/kaggle/working; [ -d /kaggle ] || W="$PWD"
O=$W/pn_pilot; mkdir -p "$O"
exec > >(tee -a "$W/pn_pilot_kayit.txt") 2>&1
echo "== $(date -u) kod: $(git -C "$K" rev-parse --short HEAD)"
pip install -q -U astropy requests matplotlib astroquery pyvo 2>&1 | tail -1 || true
HASH_ARG=""; [ -f "$W/../input/hash/hash.csv" ] && HASH_ARG="--hash $W/../input/hash/hash.csv"
python -W ignore "$K/data/pn_pilot.py" hepsi --acker "$K/data/katalog_v3/acker_pn.csv" $HASH_ARG \
  --out "$O" --sinir "${1:-400}" --isci 8 ${PN_EK_ARG:-}
tar -C "$W" -cf "$W/pn_pilot.tar" pn_pilot
ls -lh "$W" "$O/onizleme"
echo "== $(date -u) bitti"
