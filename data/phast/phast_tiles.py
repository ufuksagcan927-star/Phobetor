#!/usr/bin/env python3
"""
LichSpec / Phobetor v2 - PHAST (Hubble, Andromeda guney diski) mozaiginden karo kesme.

Kaynak: NASA/STScI PHAST HLSP (Chen et al. 2025), ACS/WFC F475W ve F814W tam cozunurluklu
yigilmis (drizzle) mozaikler, 0.05"/px, electrons/s. Tek teleskop, tek kamera, tek isleme hatti.
Mozaik indirilmez: HTTP aralik istegiyle her seferinde bir satir seridi okunur, karolar kesilir.

Cikis (<out>/):
  tiles/<ad>.fits.gz   (2, T, T) float32 kup: [F475W, F814W], e-/s, WCS'li
  preview/<ad>.png     8-bit renkli onizleme (TUM karolarda ayni sabit germe -> parlaklik karsilastirilabilir)
  tiles.csv            ad, serit, x0, y0, merkez ra/dec, kapsam, bolum (train/val/test)

Kullanim:
  python phast_tiles.py --out ../phobetor_phast --tile 1024 --step 3
Kesilirse ayni komutla kaldigi seritten devam eder.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

BASE = "https://archive.stsci.edu/hlsps/phast/hlsp_phast_hst_acs_m31-south-all_{}_v1.0_drz.fits"
BANDS = ["f475w", "f814w"]
# sabit germe (e-/s); butun karolarda ayni
LO, HI, SOFT = -0.02, 1.5, 40.0


def stretch(x):
    y = np.clip((np.nan_to_num(x, nan=LO) - LO) / (HI - LO), 0, 1)
    return np.arcsinh(y * SOFT) / np.arcsinh(SOFT)


_OFF = {}


def data_offset(url):
    if url not in _OFF:
        with fits.open(url, use_fsspec=True, lazy_load_hdus=True) as h:
            _OFF[url] = (h[0]._data_offset, h[0].header["NAXIS1"], h[0].header["BITPIX"])
    return _OFF[url]


def read_strip(url, y0, y1, tries=8):
    """Satir seridini tek bir HTTP aralik istegiyle okur (FITS: big-endian, satir satir)."""
    import requests
    off, nx, bitpix = data_offset(url)
    bpp = abs(bitpix) // 8
    a, b = off + y0 * nx * bpp, off + y1 * nx * bpp - 1
    dt = {-64: ">f8", -32: ">f4"}[bitpix]
    for i in range(tries):
        try:
            buf = bytearray()
            with requests.get(url, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                for ch in r.iter_content(8 * 2 ** 20):
                    buf.extend(ch)
            if len(buf) != b - a + 1:
                raise IOError(f"eksik veri {len(buf)}/{b - a + 1}")
            return np.frombuffer(bytes(buf), dtype=dt).reshape(y1 - y0, nx).astype(np.float32)
        except Exception as e:  # noqa: BLE001
            print(f"  okuma hatasi ({e.__class__.__name__}: {str(e)[:80]}), tekrar {i + 1}", flush=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError(f"serit okunamadi {y0}")


def split_of(k):
    return {5: "val", 6: "test"}.get(k % 7, "train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../phobetor_phast")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--step", type=int, default=3, help="her kacinci serit okunacak")
    ap.add_argument("--min-cov", type=float, default=0.98)
    a = ap.parse_args()
    out = Path(a.out)
    for s in ("tiles", "preview"):
        (out / s).mkdir(parents=True, exist_ok=True)
    T = a.tile
    with fits.open(BASE.format("f814w"), use_fsspec=True, lazy_load_hdus=True) as h:
        hdr = h[0].header.copy()
    w = WCS(hdr)
    ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
    (out / "mosaic_header.txt").write_text(hdr.tostring(sep="\n"))
    json.dump(dict(tile=T, step=a.step, lo=LO, hi=HI, soft=SOFT, ny=ny, nx=nx, bands=BANDS),
              open(out / "config.json", "w"), indent=1)
    rows_p = out / "tiles.csv"
    rows = pd.read_csv(rows_p).to_dict("records") if rows_p.exists() else []
    done = set(int(r["serit"]) for r in rows)
    donef = out / "done_strips.txt"
    if donef.exists():
        done |= set(int(x) for x in donef.read_text().split())
    strips = list(range(0, ny // T, a.step))
    for k, s in enumerate(strips):
        if s in done:
            continue
        y0 = s * T
        t0 = time.time()
        data = [read_strip(BASE.format(b), y0, y0 + T) for b in BANDS]
        n = 0
        for xi in range(nx // T):
            x0 = xi * T
            cube = np.stack([d[:, x0:x0 + T] for d in data])
            valid = np.all(np.isfinite(cube) & (cube != 0), axis=0)
            cov = float(valid.mean())
            if cov < a.min_cov:
                continue
            name = f"phast_s{s:03d}_x{xi:03d}"
            cube[:, ~valid] = np.nan
            tw = w[y0:y0 + T, x0:x0 + T]
            th = tw.to_header()
            for b, kk in zip(BANDS, ("BAND1", "BAND2")):
                th[kk] = b
            th["BUNIT"] = "ELECTRONS/S"
            th["SURVEY"] = "PHAST"
            th["LS_FLD"] = name
            fits.PrimaryHDU(cube, header=th).writeto(out / "tiles" / f"{name}.fits.gz", overwrite=True)
            b_, r_ = stretch(cube[0]), stretch(cube[1])
            rgb = np.dstack([r_, 0.5 * (r_ + b_), b_])
            Image.fromarray(np.flipud(np.round(rgb * 255).astype(np.uint8))).save(out / "preview" / f"{name}.png")
            c = tw.pixel_to_world(T / 2, T / 2)
            rows.append(dict(ad=name, serit=s, x0=x0, y0=y0, ra=c.ra.deg, dec=c.dec.deg,
                             kapsam=round(cov, 4), bolum=split_of(k)))
            n += 1
        pd.DataFrame(rows).to_csv(rows_p, index=False)
        with open(donef, "a") as f:
            f.write(f"{s}\n")
        print(f"[{k + 1}/{len(strips)}] serit {s}: {n} karo, {time.time() - t0:.0f} s, toplam {len(rows)}", flush=True)
    print("Bitti:", len(rows), "karo")


if __name__ == "__main__":
    main()
