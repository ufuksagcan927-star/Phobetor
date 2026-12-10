#!/usr/bin/env python3
"""v4 PN veri setini (data/pn_pilot.py ciktisi: goruntu/*.npz, etiketler.csv, etiketler_karistirici.csv, hedefler.csv)
dogrudan egitim onbellegine cevirir (FITS'e yazmadan). Bicim prepare.py ile ayni.

    python pn_hazirla.py --veri <pn_pilot klasoru> --config configs/pn_v4.json --cache cache/pn_v4

Ayni nesneye dusen yinelenen etiketler birlestirilir (data/pn_pilot.yinelenen_birlestir).
Etiket kurali: A katmani PN -> 'pn'; B/C katmani PN ve SIMBAD 'PN?' adaylari -> 'yok_say'.
PN olmayan Ha kaynaklari etiketlenmez (arka plan). Mozaik kusuru bloklari (32 px) KUSUR bayragi olur.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import IGN, load_config, mask_unseen_positives, normalize, read_labels

BOLUM = {"egitim": "train", "dogrulama": "val", "test": "test"}


def bir(job):
    alan, split, veri, cache, cfg, et = job
    out = Path(cache) / split
    g = Path(veri) / "goruntu"
    z = np.load(g / f"{alan}.npz")
    img = z["img"].astype(np.float32)
    img[~np.isfinite(img)] = np.nan
    kp = g / f"{alan}_kusur.npy"
    flag = None
    if kp.exists():
        kus = np.load(kp).astype(np.int64)
        b = img.shape[1] // kus.shape[0]
        flag = np.kron(kus, np.ones((b, b), np.int64))[: img.shape[1], : img.shape[2]]
    x, valid, flagged = normalize([img[0], img[1], img[2]], None, flag, cfg)
    lp = out / "etiket" / f"{alan}.csv"
    pd.DataFrame(et, columns=["x", "y", "sinif", "cap_px", "snr", "ad"]).to_csv(lp, index=False)
    lab, n_un = mask_unseen_positives(read_labels(lp, cfg), valid)
    lab["n_pos_unseen"] = np.int64(n_un)
    np.save(out / f"{alan}.npy", x.astype(np.float16))
    np.save(out / f"{alan}_valid.npy", valid.astype(np.uint8) + flagged.astype(np.uint8))
    np.savez(out / f"{alan}_lab.npz", **lab)
    return dict(name=alan, kok=0, h=int(x.shape[1]), w=int(x.shape[2]), n=int(len(lab["cls"])),
                n_pos=int((lab["cls"] > 0).sum()), n_ign=int((lab["cls"] == IGN).sum()), n_pos_unseen=int(n_un))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(a.config)
    v = Path(a.veri)
    al = pd.read_csv(v / "hedefler.csv")
    al = al[al.tarama.isin(["iphas", "vphas"]) & al.bolum.isin(list(BOLUM))]
    e = pd.read_csv(v / "etiketler.csv")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
    from pn_pilot import yinelenen_birlestir
    n0 = int((e.katman == "A").sum())
    e, n_yin = yinelenen_birlestir(e)
    print(f"yinelenen etiket atildi: {n_yin} (A: {n0} -> {int((e.katman == 'A').sum())})", flush=True)
    e["sinif"] = np.where(e.katman == "A", "pn", "yok_say")
    k = pd.read_csv(v / "etiketler_karistirici.csv")
    k = k[k.sinif == "pn_aday"].assign(sinif="yok_say", cap_px=np.nan)
    et = pd.concat([e[["alan", "x", "y", "sinif", "cap_px", "snr", "ad"]], k[["alan", "x", "y", "sinif", "cap_px", "snr", "ad"]]])
    grup = {a_: g[["x", "y", "sinif", "cap_px", "snr", "ad"]].values.tolist() for a_, g in et.groupby("alan")}
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    for b, split in BOLUM.items():
        (cache / split / "etiket").mkdir(parents=True, exist_ok=True)
        jobs = [(s.alan, split, str(v), str(cache), cfg, grup.get(s.alan, [])) for s in al[al.bolum == b].itertuples()]
        with ProcessPoolExecutor(a.workers) as ex:
            items = list(ex.map(bir, jobs, chunksize=8))
        (cache / split / "index.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
        print(f"{split}: {len(items)} goruntu, {sum(i['n_pos'] for i in items)} PN (A), "
              f"{sum(i['n_ign'] for i in items)} yok sayilan, {sum(i['n_pos_unseen'] for i in items)} verisiz pikselde", flush=True)


if __name__ == "__main__":
    main()
