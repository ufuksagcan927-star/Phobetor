#!/usr/bin/env python3
"""
LichSpec / Phobetor v2 - PHAST'in geri kalan seritleri (ilk turda --step 3 ile atlananlar).

phast_tiles.py ile ayni okuma, kesme, germe ve dosya bicimi; tek fark hangi seritlerin okundugu ve bolum kurali.
Mevcut klasore (--mevcut) dokunulmaz; yeni karolar ayri bir klasore (--out) yazilir.

Bolum kurali (gokyuzu seridine gore, mevcut bolumler degismez):
  ilk turda serit s = 3k, bolum = split_of(k)  (k % 7 == 5 -> val, 6 -> test, digerleri train)
  yeni serit s, en yakin ilk tur seridinin (k = round(s / 3)) bolumunu alir: 3k-1, 3k, 3k+1 ayni bolumde.
  Boylece test seritlerinin komsulari da test olur; egitim ile test arasinda bitisik serit kalmaz.

Kullanim:
  python phast_tiles_ek.py --mevcut ../phobetor_phast --out "F:/LichSpec veri seti v2/phobetor_phast_ek"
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

from phast_tiles import BANDS, BASE, HI, LO, SOFT, read_strip, split_of, stretch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mevcut", default="../phobetor_phast")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cov", type=float, default=0.98)
    a = ap.parse_args()
    old, out = Path(a.mevcut), Path(a.out)
    ocfg = json.loads((old / "config.json").read_text())
    T, step = int(ocfg["tile"]), int(ocfg["step"])
    old_done = set(int(x) for x in (old / "done_strips.txt").read_text().split())
    for s in ("tiles", "preview"):
        (out / s).mkdir(parents=True, exist_ok=True)
    with fits.open(BASE.format("f814w"), use_fsspec=True, lazy_load_hdus=True) as h:
        hdr = h[0].header.copy()
    w = WCS(hdr)
    ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
    assert (ny, nx) == (ocfg["ny"], ocfg["nx"]), "mozaik boyutu degismis"
    (out / "mosaic_header.txt").write_text(hdr.tostring(sep="\n"))
    json.dump(dict(tile=T, step=1, lo=LO, hi=HI, soft=SOFT, ny=ny, nx=nx, bands=BANDS,
                   aciklama="ilk turda okunmayan seritler; bolum = en yakin ilk tur seridinin bolumu"),
              open(out / "config.json", "w"), indent=1)
    rows_p = out / "tiles.csv"
    rows = pd.read_csv(rows_p).to_dict("records") if rows_p.exists() else []
    donef = out / "done_strips.txt"
    done = set(int(x) for x in donef.read_text().split()) if donef.exists() else set()
    strips = [s for s in range(0, ny // T) if s not in old_done and s % step != 0]
    for n_s, s in enumerate(strips):
        if s in done:
            continue
        k = int(np.floor(s / step + 0.5))
        bolum = split_of(k)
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
                             kapsam=round(cov, 4), bolum=bolum))
            n += 1
        pd.DataFrame(rows).to_csv(rows_p, index=False)
        with open(donef, "a") as f:
            f.write(f"{s}\n")
        print(f"[{n_s + 1}/{len(strips)}] serit {s} ({bolum}): {n} karo, {time.time() - t0:.0f} s, toplam {len(rows)}",
              flush=True)
    print("Bitti:", len(rows), "karo")


if __name__ == "__main__":
    main()
