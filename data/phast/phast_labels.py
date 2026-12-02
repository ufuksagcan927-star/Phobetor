#!/usr/bin/env python3
"""
LichSpec / Phobetor v2 - PHAST karolarina profesyonel katalog etiketleri.

Kaynak: PHAST tugla kataloglari (DOLPHOT PSF fotometrisi, Chen et al. 2025), Gaia DR2'ye hizali.
Her kaynak icin 4 filtre (F275W, F336W, F475W, F814W): Vega kadir, SNR, sharp, round, crowd, flag,
ve ekibin kendi "st" (yildiz) / "gst" (iyi yildiz) bayraklari. Hicbir etiket tarafimizdan uretilmez.

Etiket satiri = katalogdaki bir kaynak. Model icin onemli sutunlar:
  x, y            karodaki piksel konumu (0 tabanli, FITS yonu: y asagidan yukari)
  opt_gst         ekibin "iyi yildiz" karari (F475W ve F814W'de); False olanlar kirinim cizgisi,
                  doymus yildiz kenari, galaksi vb. "yildiz degil / guvenilmez" ornekleridir
  f475w_vega, f814w_vega, f275w_vega, f336w_vega   parlaklik (99.999 = olculmedi)
  renk_475_814    f475w_vega - f814w_vega (sicaklik gostergesi)

Kullanim:
  python phast_labels.py --tiles ../phobetor_phast --tmp ../_gecici
Her tugla bitince isaretlenir; kesilirse kaldigi tugladan devam eder.
"""
import argparse
import gzip
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

CAT = "https://archive.stsci.edu/hlsps/phast/hlsp_phast_hst_acs-wfc3_m31-south-brick{}_multi_v1.0_cat.fits.gz"
BANDS = ["f275w", "f336w", "f475w", "f814w"]
KEEP = ["ra", "dec"] + [f"{b}_{c}" for b in BANDS for c in ("vega", "err", "snr", "sharp", "round", "crowd", "flag")] \
       + ["f275w_gst", "f336w_gst", "f475w_gst", "f814w_gst", "opt_st", "opt_gst", "uv_gst", "brick"]


def get(url, dst, tries=5):
    for i in range(tries):
        try:
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dst)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  indirme hatasi {str(e)[:80]}, tekrar {i + 1}", flush=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError(url)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default="../phobetor_phast")
    ap.add_argument("--tmp", default="../_gecici")
    ap.add_argument("--bricks", default="24-36")
    a = ap.parse_args()
    root, tmp = Path(a.tiles), Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    (root / "labels_parca").mkdir(exist_ok=True)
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
        gz = tmp / f"brick{b}.fits.gz"
        raw = tmp / f"brick{b}.fits"
        if not raw.exists():
            get(CAT.format(b), gz)
            with gzip.open(gz, "rb") as fi, open(raw, "wb") as fo:
                shutil.copyfileobj(fi, fo, 64 * 2 ** 20)
            gz.unlink()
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
                        cols[c] = v.astype(v.dtype.newbyteorder("="))  # FITS big-endian -> yerel
                df = pd.DataFrame(cols)
                df.insert(0, "ad", names[m])
                df.insert(1, "x", (px[m] - tx[m]).astype(np.float32))
                df.insert(2, "y", (py[m] - ty[m]).astype(np.float32))
                for c in df.columns:
                    if df[c].dtype == np.float64 and c not in ("ra", "dec"):
                        df[c] = df[c].astype(np.float32)
                df.to_parquet(root / "labels_parca" / f"brick{b}.parquet", index=False)
        del d, ra, dec, px, py, ty, tx, names, m
        import gc; gc.collect()
        raw.unlink()
        with open(donef, "a") as f:
            f.write(f"{b}\n")
        print(f"tugla {b}: {n_in} kaynak karolara dustu, {time.time() - t0:.0f} s", flush=True)
    # karo basina birlestir (tugla sinirindaki ciftleri ayikla)
    parts = sorted((root / "labels_parca").glob("brick*.parquet"))
    if not parts:
        print("etiket yok")
        return
    allp = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    allp["_k"] = (allp.ra * 3.6e6).round().astype(np.int64).astype(str) + "_" + (allp.dec * 3.6e6).round().astype(np.int64).astype(str)
    allp = allp.drop_duplicates("_k").drop(columns="_k")
    allp["renk_475_814"] = np.where((allp.f475w_vega < 90) & (allp.f814w_vega < 90),
                                    allp.f475w_vega - allp.f814w_vega, np.nan).astype(np.float32)
    (root / "labels").mkdir(exist_ok=True)
    stats = []
    for ad, g in allp.groupby("ad"):
        g.drop(columns="ad").to_parquet(root / "labels" / f"{ad}.parquet", index=False)
        stats.append(dict(ad=ad, kaynak=len(g), iyi_yildiz=int(g.opt_gst.sum())))
    st = pd.DataFrame(stats)
    tiles = tiles.merge(st, on="ad", how="left").fillna({"kaynak": 0, "iyi_yildiz": 0})
    tiles.to_csv(root / "tiles.csv", index=False)
    print("Bitti:", len(allp), "kaynak,", int(allp.opt_gst.sum()), "iyi yildiz,", len(st), "karo")


if __name__ == "__main__":
    main()

