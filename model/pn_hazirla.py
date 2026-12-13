#!/usr/bin/env python3
"""v4 PN veri setini (data/pn_pilot.py ciktisi: goruntu/*.npz, etiketler.csv, etiketler_karistirici.csv, hedefler.csv)
dogrudan egitim onbellegine cevirir (FITS'e yazmadan). Bicim prepare.py ile ayni.

    python pn_hazirla.py --veri <pn_pilot klasoru> --config configs/pn_v4.json --cache cache/pn_v4

Ayni nesneye dusen yinelenen etiketler birlestirilir (data/pn_pilot.yinelenen_birlestir).
Genis PN'lerde (cap >= 15 px) etiket Ha fazlasinin agirlik merkezine alinir (data/pn_pilot.merkez_bul).
Etiket kurali: A katmani PN -> 'pn'; B/C katmani PN ve SIMBAD 'PN?' adaylari -> 'yok_say'.
PN olmayan Ha kaynaklari etiketlenmez (arka plan). Mozaik kusuru bloklari (32 px) KUSUR bayragi olur.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import sys

from common import IGN, load_config, mask_unseen_positives, normalize, read_labels

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))

BOLUM = {"egitim": "train", "dogrulama": "val", "test": "test"}


def bir(job):
    alan, split, veri, cache, cfg, et, ek_ac = job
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
    d = pd.DataFrame(et, columns=["x", "y", "sinif", "cap_px", "snr", "ad", "x_kat", "y_kat"])
    ek = None
    if ek_ac:
        # serit, Ha dikdortgen lekesi, kayan nesne izi: KUSUR bayragina eklenir; ustundeki A etiketi yok sayilir
        from pn_pilot import ek_kusur
        em, say = ek_kusur(img)
        ek = dict(alan=alan, bolum=split, oran=float(em.mean()), **say, yok_sayilan="")
        if em.any():
            flag = (flag if flag is not None else np.zeros(img.shape[1:], np.int64)) | em.astype(np.int64)
            if len(d):
                iy = np.clip(np.round(d.y.astype(float)).astype(int), 0, img.shape[1] - 1)
                ix = np.clip(np.round(d.x.astype(float)).astype(int), 0, img.shape[2] - 1)
                q = (d.sinif == "pn").to_numpy() & em[iy, ix]
                if q.any():
                    ek["yok_sayilan"] = ";".join(d.ad[q].astype(str))
                    d.loc[q, "sinif"] = "yok_say"
    x, valid, flagged = normalize([img[0], img[1], img[2]], None, flag, cfg)
    lp = out / "etiket" / f"{alan}.csv"
    kay = []
    if len(d) and (d.sinif != "karistirici").any():
        from pn_pilot import ha_fazlasi, merkez_bul, yinelenen_birlestir
        ex = ha_fazlasi(img)
        for i, r in d.iterrows():
            nx, ny, ok = merkez_bul(ex, r.x, r.y, r.cap_px, r.x_kat, r.y_kat)
            if ok:
                kay.append(dict(alan=alan, ad=r.ad, sinif=r.sinif, cap_px=r.cap_px, x_eski=r.x, y_eski=r.y, x=nx, y=ny,
                                kayma_px=float(np.hypot(nx - r.x, ny - r.y))))
                d.loc[i, "x"], d.loc[i, "y"] = nx, ny
    if kay and len(d) > 1:
        # merkez duzeltmesi ayni nesnenin iki adini ayni merkeze toplayabilir: yeniden birlestir
        d = d.assign(katman=np.where(d.sinif == "pn", "A", "B"), alan=alan)
        d, n_yin2 = yinelenen_birlestir(d, oran=0.5)
        d = d.drop(columns=["katman", "alan"])
        if n_yin2:
            kay.append(dict(alan=alan, ad="", sinif="yinelenen_atildi", cap_px=np.nan, x_eski=np.nan, y_eski=np.nan,
                            x=np.nan, y=np.nan, kayma_px=float(n_yin2)))
    d.drop(columns=["x_kat", "y_kat"]).to_csv(lp, index=False)
    lab, n_un = mask_unseen_positives(read_labels(lp, cfg), valid)
    lab["n_pos_unseen"] = np.int64(n_un)
    np.save(out / f"{alan}.npy", x.astype(np.float16))
    np.save(out / f"{alan}_valid.npy", valid.astype(np.uint8) + flagged.astype(np.uint8))
    np.savez(out / f"{alan}_lab.npz", **lab)
    return dict(name=alan, kok=0, h=int(x.shape[1]), w=int(x.shape[2]), n=int(len(lab["cls"])),
                n_pos=int((lab["cls"] > 0).sum()), n_ign=int((lab["cls"] == IGN).sum()), n_pos_unseen=int(n_un)), kay, ek


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ek-kusur", action="store_true", help="dar yatay/dikey seritleri KUSUR say (pn_pilot.ek_kusur)")
    ap.add_argument("--yok-say", default="", help="elle incelemede gorunmeyen / goruntu hatali bulunan etiketler (alan, ad): B olur")
    a = ap.parse_args()
    cfg = load_config(a.config)
    v = Path(a.veri)
    al = pd.read_csv(v / "hedefler.csv")
    al = al[al.tarama.isin(["iphas", "vphas"]) & al.bolum.isin(list(BOLUM))]
    e = pd.read_csv(v / "etiketler.csv")
    from pn_pilot import yinelenen_birlestir
    n0 = int((e.katman == "A").sum())
    e, n_yin = yinelenen_birlestir(e, oran=0.5)
    print(f"yinelenen etiket atildi: {n_yin} (A: {n0} -> {int((e.katman == 'A').sum())})", flush=True)
    if a.yok_say:
        ys = pd.read_csv(a.yok_say)
        anah = set(zip(ys.alan, ys.ad.astype(str)))
        m = np.array([(al_, str(ad_)) in anah for al_, ad_ in zip(e.alan, e.ad)]) & (e.katman == "A").to_numpy()
        e.loc[m, "katman"] = "B"
        print(f"elle yok sayilan A etiketi: {int(m.sum())} / {len(ys)}", flush=True)
    e["sinif"] = np.where(e.katman == "A", "pn", "yok_say")
    k = pd.read_csv(v / "etiketler_karistirici.csv")
    k = k[k.sinif == "pn_aday"].assign(sinif="yok_say", cap_px=np.nan)
    k = k.assign(x_kat=np.nan, y_kat=np.nan)
    S = ["x", "y", "sinif", "cap_px", "snr", "ad", "x_kat", "y_kat"]
    et = pd.concat([e[["alan"] + S], k[["alan"] + S]])
    grup = {a_: g[S].values.tolist() for a_, g in et.groupby("alan")}
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    for b, split in BOLUM.items():
        (cache / split / "etiket").mkdir(parents=True, exist_ok=True)
        jobs = [(s.alan, split, str(v), str(cache), cfg, grup.get(s.alan, []), a.ek_kusur) for s in al[al.bolum == b].itertuples()]
        with ProcessPoolExecutor(a.workers) as ex:
            sonuc = list(ex.map(bir, jobs, chunksize=8))
        items = [r[0] for r in sonuc]
        if a.ek_kusur:
            E = pd.DataFrame([r[2] for r in sonuc])
            E.to_csv(cache / split / "ek_kusur.csv", index=False)
            print(f"{split}: ek kusur alan sayisi serit {int((E.serit > 0).sum())}, leke {int((E.leke_px > 0).sum())}, "
                  f"kayan nesne {int((E.kayan > 0).sum())}; kusurlu piksel orani ort {E.oran.mean():.4f}; "
                  f"ustune dustugu icin yok sayilan A etiketi {int((E.yok_sayilan != '').sum())}", flush=True)
        K_ = pd.DataFrame([k_ for r in sonuc for k_ in r[1]])
        K_.to_csv(cache / split / "merkez_duzeltme.csv", index=False)
        if len(K_) and (K_.sinif == "yinelenen_atildi").any():
            print(f"{split}: merkez duzeltmesinden sonra yinelenen etiket atildi: {int(K_[K_.sinif == 'yinelenen_atildi'].kayma_px.sum())}", flush=True)
            K_ = K_[K_.sinif != "yinelenen_atildi"]
        if len(K_):
            print(f"{split}: genis PN merkezi duzeltilen {len(K_)}, kayma px medyan {K_.kayma_px.median():.1f}, "
                  f"%90 {K_.kayma_px.quantile(0.9):.1f}", flush=True)
        (cache / split / "index.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
        print(f"{split}: {len(items)} goruntu, {sum(i['n_pos'] for i in items)} PN (A), "
              f"{sum(i['n_ign'] for i in items)} yok sayilan, {sum(i['n_pos_unseen'] for i in items)} verisiz pikselde", flush=True)


if __name__ == "__main__":
    main()
