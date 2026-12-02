"""PHAST karolari icin goruntuleme PNG'leri (yalnizca bakmak icin; egitim verisi FITS'tir).
Her bantta ayni yontemle buyuk olcekli Andromeda arka plan isigi cikarilir (sep, 64 px kutu),
sonra TUM karolarda ayni sabit asinh germe uygulanir. Renk: R=F814W, G=ortalama, B=F475W."""
import sys
from pathlib import Path

import numpy as np
import sep
from astropy.io import fits
from PIL import Image

root = Path(sys.argv[1])
HI, SOFT = 1.2, 25.0
out = root / "preview"
out.mkdir(exist_ok=True)


def band(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    m = ~np.isfinite(x)
    x[m] = 0
    bk = sep.Background(x, mask=m, bw=64, bh=64)
    y = np.clip((x - bk.back()) / HI, 0, 1)
    y[m] = 0
    return np.arcsinh(y * SOFT) / np.arcsinh(SOFT)


fs = sorted((root / "tiles").glob("*.fits.gz"))
for i, f in enumerate(fs):
    d = fits.getdata(f)
    b, r = band(d[0]), band(d[1])
    rgb = np.dstack([r, 0.5 * (r + b), b])
    Image.fromarray(np.flipud(np.round(rgb * 255).astype(np.uint8))).save(out / f.name.replace(".fits.gz", ".png"))
    if i % 100 == 0:
        print(i, len(fs), flush=True)
print("Bitti", len(fs))
