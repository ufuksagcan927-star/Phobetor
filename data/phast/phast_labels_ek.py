#!/usr/bin/env python3
"""
LichSpec / Phobetor v2 - phast_tiles_ek.py ile kesilen yeni karolara PHAST katalog etiketleri.

phast_labels.py ile ayni katalog, ayni sutunlar, ayni koordinat donusumu ve ayni cift ayiklama (1 mas).
Tek fark birlestirme adimi: kaynak sayisi ilk turun ~2 kati oldugu icin hepsi bellege alinmaz;
her tuglanin parcasi karo basina bolunur, sonra her karo kendi icinde birlestirilip ayiklanir.
(Ayni kaynagin iki tugladaki kopyasi ayni gok konumunda oldugu icin ayni karoya duser.)

Kullanim:
  python phast_labels_ek.py --tiles "F:/LichSpec veri seti v2/phobetor_phast_ek" --tmp "F:/LichSpec veri seti v2/_gecici"
"""
import argparse
import gc
import gzip
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from phast_labels import CAT, KEEP, get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--bricks", default="24-36")
    a = ap.parse_args()
    root, tmp = Path(a.tiles), Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    stage = root / "labels_parca"
    stage.mkdir(exist_ok=True)
    hdr = fits.Header.fromstring((root / "mosaic_header.txt").read_text(), sep="\n")
    w = WCS(hdr)
    tiles = pd.read_csv(root / "tiles.csv")
    T = int(pd.read_json(root / "config.json", typ="series")["tile"])
    key = {(int(r.y0), int(r.x0)): r.ad for r in tiles.itertuples()}
    lo, hi = [int(x) for x in a.bricks.split("-")]
    donef = root / "labels_done.txt"
    done = set(donef.read_text().split()) if donef.exists() else set()
    for b in range(lo, hi + 1):
        if str(b) in done:
            continue
        t0 = time.time()
        gz, raw = tmp / f"brick{b}.fits.gz", tmp / f"brick{b}.fits"
        if not raw.exists():
            get(CAT.format(b), gz)
            with gzip.open(gz, "rb") as fi, open(raw, "wb") as fo:
                shutil.copyfileobj(fi, fo, 64 * 2 ** 20)
            gz.unlink()
        n_in = 0
        with fits.open(raw, memmap=False) as h:
            d = h[1].data
            ra, dec = np.asarray(d["ra"]), np.asarray(d["dec"])
            px, py = w.all_world2pix(ra, dec, 0)
            ty, tx = (np.floor(py / T) * T).astype(np.int64), (np.floor(px / T) * T).astype(np.int64)
            kk = pd.Series(key, dtype=object)
            kk.index = pd.MultiIndex.from_tuples(kk.index)
            names = kk.reindex(pd.MultiIndex.from_arrays([ty, tx])).fillna("").values.astype(str)
            m = names != ""
            n_in = int(m.sum())
            if n_in:
                cols = {}
                for c in KEEP:
                    if c in d.columns.names:
                        v = np.asarray(d[c])[m]
                        cols[c] = v.astype(v.dtype.newbyteorder("="))
                df = pd.DataFrame(cols)
                df.insert(0, "ad", names[m])
                df.insert(1, "x", (px[m] - tx[m]).astype(np.float32))
                df.insert(2, "y", (py[m] - ty[m]).astype(np.float32))
                for c in df.columns:
                    if df[c].dtype == np.float64 and c not in ("ra", "dec"):
                        df[c] = df[c].astype(np.float32)
                for ad, g in df.groupby("ad"):
                    g.to_parquet(stage / f"{ad}__b{b}.parquet", index=False)
                del df, cols
        del d, ra, dec, px, py, ty, tx, names, m
        gc.collect()
        raw.unlink()
        with open(donef, "a") as f:
            f.write(f"{b}\n")
        print(f"tugla {b}: {n_in} kaynak karolara dustu, {time.time() - t0:.0f} s", flush=True)

    (root / "labels").mkdir(exist_ok=True)
    groups = {}
    for p in stage.glob("*__b*.parquet"):
        groups.setdefault(p.name.split("__b")[0], []).append(p)
    stats, tot, good = [], 0, 0
    for ad, ps in sorted(groups.items()):
        g = pd.concat([pd.read_parquet(p) for p in sorted(ps)], ignore_index=True)
        k = (g.ra * 3.6e6).round().astype(np.int64).astype(str) + "_" + (g.dec * 3.6e6).round().astype(np.int64).astype(str)
        g = g[~k.duplicated()].reset_index(drop=True)
        g["renk_475_814"] = np.where((g.f475w_vega < 90) & (g.f814w_vega < 90),
                                     g.f475w_vega - g.f814w_vega, np.nan).astype(np.float32)
        g.drop(columns="ad").to_parquet(root / "labels" / f"{ad}.parquet", index=False)
        stats.append(dict(ad=ad, kaynak=len(g), iyi_yildiz=int(g.opt_gst.sum())))
        tot += len(g)
        good += int(g.opt_gst.sum())
    st = pd.DataFrame(stats)
    tiles = tiles.drop(columns=[c for c in ("kaynak", "iyi_yildiz") if c in tiles]).merge(st, on="ad", how="left") \
        .fillna({"kaynak": 0, "iyi_yildiz": 0})
    tiles.to_csv(root / "tiles.csv", index=False)
    print("Bitti:", tot, "kaynak,", good, "iyi yildiz,", len(st), "karo")


if __name__ == "__main__":
    main()
