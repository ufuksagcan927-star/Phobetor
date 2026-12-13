#!/usr/bin/env python3
"""PN modelinin yanildigi ornekler: kacirilan A etiketli PN'ler ve katalogda olmayan tespitler (yanlis alarm).
Yanlis alarmlar SIMBAD Ha karistiricilarina (etiketler_karistirici.csv) gore siniflanir.

    python pn_hata_galerisi.py --cache cache/pn_v4 --run runs/pn_100 --veri <pn_pilot> --split val
Cikti: <run>/<split>_hatalar.csv, <run>/<split>_kacan.jpg, <run>/<split>_yanlis_alarm.jpg
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import class_names
from evaluate import load_model, thresholds
from train import CacheSplit, evaluate_split


def rgb(x, cx, cy, r=48):
    h, w = x.shape[1:]
    x0, y0 = int(np.clip(cx - r, 0, w - 2 * r)), int(np.clip(cy - r, 0, h - 2 * r))
    c = np.asarray(x[:, y0:y0 + 2 * r, x0:x0 + 2 * r], dtype=np.float32)
    out = np.zeros((2 * r, 2 * r, 3), np.float32)
    for ch in range(3):
        lo, hi = np.percentile(c[ch], [5, 99.5])
        out[..., ch] = np.clip((c[ch] - lo) / (hi - lo + 1e-6), 0, 1)
    return out, cx - x0, cy - y0


def izgara(rows, split, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(len(rows), 30)
    if not n:
        return
    fig, ax = plt.subplots(5, 6, figsize=(13, 11.5))
    for a in ax.flat:
        a.axis("off")
    for a, r in zip(ax.flat, rows[:n]):
        i = [it["name"] for it in split.items].index(r["alan"])
        x, _, _ = split.get(i)
        im, px, py = rgb(x, r["x"], r["y"])
        a.imshow(im, origin="lower")
        a.add_patch(plt.Circle((px, py), max(5, r.get("cap_px") or 5) / 2 + 3, fill=False, color="w", lw=0.8))
        a.set_title(f"{r['alan']} {r['etiket'][:22]}\nskor {r['skor']:.2f} snr {r['snr']:.0f}", fontsize=6.5)
    fig.suptitle(title + " (R=Ha, G=r, B=i, 38\" kare)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=75)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--veri", required=True)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    run = Path(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, s = load_model(run / "en_iyi.pt", device)
    cc = json.loads((Path(a.cache) / "config.json").read_text(encoding="utf-8"))
    for k in ("buyuk_nesne_esleme", "ignore_radius_px", "match_radius_px", "match_size_frac", "nms_px", "cok_olcek"):
        if k in cc:
            cfg[k] = cc[k]
    thr = thresholds(run, cfg, s)[0]
    split = CacheSplit(a.cache, a.split)
    res = evaluate_split(model, split, cfg, device)
    kar = pd.read_csv(Path(a.veri) / "etiketler_karistirici.csv")
    kar = {k: g for k, g in kar.groupby("alan")}
    satir = []
    for it, (det, m, lab) in zip(split.items, res):
        ad = it["name"]
        et = pd.read_csv(Path(a.cache) / a.split / "etiket" / f"{ad}.csv")
        keep = det[:, 2] >= thr if len(det) else np.zeros(0, bool)
        bulunan = set(m["tgt"][keep & (m["tgt"] >= 0)].tolist())
        for k in np.nonzero(lab["cls"] == 1)[0]:
            sk = det[m["tgt"] == k, 2].max() if (m["tgt"] == k).any() else 0.0
            if k not in bulunan:
                satir.append(dict(tur="kacan", alan=ad, x=float(lab["x"][k]), y=float(lab["y"][k]), skor=float(sk),
                                  snr=float(lab["mag"][k]), cap_px=float(lab["size"][k]) if np.isfinite(lab["size"][k]) else 5.0,
                                  etiket=str(et.ad.iloc[k])))
        for j in np.nonzero(keep & (m["tgt"] < 0) & ~m["ign"])[0]:
            x, y = float(det[j, 0]), float(det[j, 1])
            et_ = "katalogda yok"
            snr = np.nan
            g = kar.get(ad)
            if g is not None:
                d = np.hypot(g.x - x, g.y - y)
                if d.min() < 8:
                    q = g.iloc[int(d.argmin())]
                    et_, snr = f"{q.otype} {q.ad}", q.snr
            satir.append(dict(tur="yanlis_alarm", alan=ad, x=x, y=y, skor=float(det[j, 2]), snr=float(snr) if snr == snr else 0.0,
                              cap_px=5.0, etiket=et_))
    H = pd.DataFrame(satir)
    H.to_csv(run / f"{a.split}_hatalar.csv", index=False)
    if not len(H):
        print("HATA_OZET {}"); return
    yk = H[H.tur == "yanlis_alarm"]
    oz = {"esik": thr, "kacan": int((H.tur == "kacan").sum()), "yanlis_alarm": int(len(yk)),
          "yanlis_alarm_turu": yk.etiket.str.split(" ").str[0].replace({"katalogda": "katalogda_yok"}).value_counts().to_dict(),
          "kacan_snr": H[H.tur == "kacan"].snr.describe().round(1).to_dict()}
    print("HATA_OZET " + json.dumps(oz, ensure_ascii=False), flush=True)
    izgara(H[H.tur == "kacan"].sort_values("snr", ascending=False).to_dict("records"), split,
           run / f"{a.split}_kacan.jpg", f"{a.split}: kacirilan PN'ler (en parlaktan)")
    izgara(yk.sort_values("skor", ascending=False).to_dict("records"), split,
           run / f"{a.split}_yanlis_alarm.jpg", f"{a.split}: yanlis alarmlar (en emin olunandan)")


if __name__ == "__main__":
    main()
