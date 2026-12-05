#!/usr/bin/env python3
"""Genis alan v3: v2 alanlarina yeni bulutsu, gezegenimsi bulutsu ve Macellan kumesi alanlari eklenir, etiketler
birden cok resmi katalogdan birlestirilir. Hicbir etiket uretilmez: sinif, konum ve boyut kataloglardan aynen gelir.

Kataloglar (VizieR; CDS kapaliyken CfA aynasindan indirildi) ve kurallari:
  OpenNGC (NGC/IC)                  v2 kurallari (bulutsular tek sinif, acik kumeler Hunt & Reffert 2024 ile)
  Sharpless (VII/20), RCW (VII/216),
  LBN (VII/9), van den Bergh (VII/21)   -> bulutsu (Diam / MajAxis / Diam1-2 / 2 x RadMax yay dakikasi)
  Acker PN (V/84)                   -> gezegenimsi_bulutsu (cap >= 8 yay saniyesi; daha kucugu yok say)
  Bica 2008 Macellan (J/MNRAS/389/678)
      kume (C)                      -> acik_kume; aciklamasi "Glob" iceren -> kuresel_kume
      salma bulutsusu (NC, EN)      -> bulutsu
      dernek, SNR, HI kabugu ...    -> yok say
  Green SNR (VII/297)               -> yok say (cogu yalnizca radyoda gorunur)
  WISE HII (IRSA wisegalhii)        -> yok say (cogu yalnizca kizilotesinde gorunur)
  2MASS XSC (IRSA fp_xsc)           -> galaksi: |b| > 10, K <= 13, galaksi puani < 1.4, artefakt bayragi yok;
                                       Samanyolu duzleminde ya da kosullari saglamayan yok say
Ayni nesne birden cok katalogda ise oncelik sirasi: OpenNGC, Sharpless, RCW, LBN, van den Bergh, Bica, Acker.
Bir alanda boyutu 3 pikselden kucuk kalan nesne (gorulemez) yok sayilir.

    python genis_v3.py hedef  --kat kat --ngc NGC.csv --addendum addendum.csv --hr hr24.csv --wise wisehii.csv --out v3
    python genis_v3.py indir  --out v3 --workers 12          # yeni alanlarin DSS2 goruntuleri (IRSA)
    python genis_v3.py etiket --out v3 --alanlar v2_kok v3 --xsc xsc
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import genis_v2 as V2

ONCELIK = ["OpenNGC", "Sharpless", "RCW", "LBN", "vdB", "Bica2008", "Acker"]
AILE = {"bulutsu": "neb", "gezegenimsi_bulutsu": "pn", "acik_kume": "cl", "kuresel_kume": "cl", "galaksi": "gal"}


def _t(d, kaynak, ad, sinif, maj, mn=None, tur=""):
    return pd.DataFrame({"Name": ad, "sinif": sinif, "Type": tur, "kaynak": kaynak, "ra": d["_RAJ2000"].astype(float).values,
                         "dec": d["_DEJ2000"].astype(float).values, "MajAx": np.asarray(maj, float),
                         "MinAx": np.asarray(mn if mn is not None else maj, float), "pa": np.nan})


def load_extra(kat):
    k = Path(kat)
    out = []
    d = pd.read_csv(k / "sh2.csv")
    out.append(_t(d, "Sharpless", "Sh2-" + d.Sh2.astype(str), "bulutsu", d.Diam, tur="HII"))
    d = pd.read_csv(k / "rcw.csv")
    out.append(_t(d, "RCW", "RCW" + d.RCW.astype(str), "bulutsu", d.MajAxis, d.MinAxis, tur="HII"))
    d = pd.read_csv(k / "lbn.csv")
    out.append(_t(d, "LBN", "LBN" + d.Seq.astype(str), "bulutsu", d.Diam1, d.Diam2, tur="Neb"))
    d = pd.read_csv(k / "vdb.csv")
    r = d[["BRadMax", "RRadMax"]].max(axis=1)
    out.append(_t(d, "vdB", "vdB" + d.VdB.astype(str), "bulutsu", 2 * r, tur="RfN"))
    d = pd.read_csv(k / "acker_pn.csv")
    dia = d.oDiam.where(d.oDiam > 0) / 60.0
    out.append(_t(d, "Acker", "PN G" + d.PNG.astype(str), np.where(d.oDiam >= 8, "gezegenimsi_bulutsu", "yok_say"),
                  dia, tur="PN"))
    d = pd.read_csv(k / "bica_mc.csv", low_memory=False)
    typ = d.Type.astype(str).str.strip()
    cls = np.select([typ.eq("C") & d.Com.astype(str).str.contains("Glob", case=False),
                     typ.eq("C"), typ.isin(["NC", "EN"])], ["kuresel_kume", "acik_kume", "bulutsu"], "yok_say")
    out.append(_t(d, "Bica2008", "Bica:" + d.Names.astype(str).str.split(",").str[0], cls, d.amaj, d.amin, tur=typ.values))
    d = pd.read_csv(k / "green_snr.csv")
    out.append(_t(d, "GreenSNR", "SNR " + d.SNR.astype(str), "yok_say", d.MajDiam, d.MinDiam, tur="SNR"))
    return pd.concat(out, ignore_index=True)


def load_wise(path):
    d = pd.read_csv(path)
    return pd.DataFrame({"Name": "WISE " + d.wise_name.astype(str), "sinif": "yok_say", "Type": "HII:" + d["catalog"].astype(str),
                         "kaynak": "WISE_HII", "ra": d.ra, "dec": d.dec, "MajAx": 2 * d.radius / 60.0, "MinAx": 2 * d.radius / 60.0,
                         "pa": np.nan})


def dedupe(base, extra):
    """extra'daki nesne, base'de (ya da daha oncelikli bir ek katalogda) ayni aileden bir nesneyle cakisiyorsa atilir:
    ayrim <= max(2', 0.3 x buyuk boyut). Donus: tutulan ek satirlar ve atilanlarin hangi nesneyle cakistigi."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    keep_rows, dup = [], []
    pool = base[base.sinif.map(AILE).notna()][["Name", "sinif", "ra", "dec", "MajAx"]].copy()
    for src in ONCELIK[1:] + ["GreenSNR"]:
        e = extra[extra.kaynak.eq(src)].copy()
        if not len(e):
            continue
        fam = e.sinif.map(AILE)
        pc = SkyCoord(pool.ra.values * u.deg, pool.dec.values * u.deg)
        ec = SkyCoord(e.ra.values * u.deg, e.dec.values * u.deg)
        idx, d2, _ = ec.match_to_catalog_sky(pc, nthneighbor=1)
        # en yakin birkac komsuya bak (ayni aile sarti)
        hit = np.zeros(len(e), bool)
        who = np.full(len(e), None, object)
        for nth in (1, 2, 3):
            if len(pool) < nth:
                break
            idx, d2, _ = ec.match_to_catalog_sky(pc, nthneighbor=nth)
            sep = d2.arcmin
            pm = pool.MajAx.values[idx]
            lim = np.maximum(2.0, 0.3 * np.fmax(np.nan_to_num(pm), np.nan_to_num(e.MajAx.values)))
            same = (pool.sinif.map(AILE).values[idx] == fam.values) | e.sinif.eq("yok_say").values
            h = (sep <= lim) & same & ~hit
            who[h] = pool.Name.values[idx][h]
            hit |= h
        e["ayni"] = who
        dup.append(e[hit])
        k = e[~hit]
        keep_rows.append(k)
        pool = pd.concat([pool, k[k.sinif.map(AILE).notna()][["Name", "sinif", "ra", "dec", "MajAx"]]], ignore_index=True)
    return pd.concat(keep_rows, ignore_index=True), pd.concat(dup, ignore_index=True)


def cmd_hedef(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cat = V2.load_catalog(a.ngc, a.addendum)
    hr = V2.load_hr(a.hr)
    base = V2.v2_table(cat, hr)
    base["kaynak"] = base.kaynak.fillna("OpenNGC")
    # Macellan Bulutlari'ndaki OpenNGC acik kumeleri: Hunt & Reffert (yalnizca Samanyolu) eslesmesi yok; Bica 2008
    # kume listesinde (C) 1' icinde karsiligi varsa OpenNGC etiketi geri alinir
    extra = load_extra(a.kat)
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    bc = extra[extra.kaynak.eq("Bica2008") & extra.sinif.isin(["acik_kume", "kuresel_kume"])]
    mc = base.Type.eq("OCl") & base.hr_ad.isna()
    if mc.any():
        c1 = SkyCoord(base.loc[mc, "ra"].values * u.deg, base.loc[mc, "dec"].values * u.deg)
        _, d2, _ = c1.match_to_catalog_sky(SkyCoord(bc.ra.values * u.deg, bc.dec.values * u.deg))
        back = base.index[mc][d2.arcmin <= 1.0]
        base.loc[back, "sinif"] = "acik_kume"
        base.loc[back, "kaynak"] = "OpenNGC+Bica2008"
        print(f"Macellan acik kumesi geri alindi: {len(back)}")
    keep, dup = dedupe(base, extra)
    wise = load_wise(a.wise)
    table = pd.concat([base, keep, wise], ignore_index=True)
    table.to_parquet(out / "nesneler_v3.parquet")
    dup.to_csv(out / "ayni_nesne_atilan.csv", index=False)
    print("ek kataloglardan tutulan:\n" + pd.crosstab(keep.kaynak, keep.sinif).to_string())
    print(f"baska katalogda zaten olan (atilan): {len(dup)}")
    # yeni alan hedefleri: ek kataloglardan gelen pozitif nesneler (OpenNGC'de olmayanlar)
    t = keep[keep.sinif.isin(["bulutsu", "gezegenimsi_bulutsu", "acik_kume", "kuresel_kume"])].copy()
    t = t[t.MajAx.notna() & (t.MajAx > 0)]
    t = t[~(t.kaynak.eq("LBN") & t.MajAx.lt(3))]               # cok kucuk LBN lekeleri hedef olmasin (etiket kalir)
    bica = t[t.kaynak.eq("Bica2008")]
    t = pd.concat([t[~t.kaynak.eq("Bica2008")],
                   bica[bica.MajAx >= 1.0].sample(n=min(a.bica_max, int((bica.MajAx >= 1.0).sum())), random_state=a.seed)])
    t["fov"] = np.clip(3.5 * t.MajAx, 8.0, 60.0)
    # mevcut v2 alanlariyla ve birbirleriyle cakisma (genis_alan_dataset.choose_targets ile ayni kural)
    old = pd.read_csv(a.eski_index)
    centers = list(zip(old.ra, old.dec, old.alan_yaydk))
    t = t.sort_values("fov", ascending=False)
    rows = []
    for _, r in t.iterrows():
        dupf = any(abs(np.log(r.fov / f)) < np.log(2) and
                   np.hypot((r.ra - ra) * np.cos(np.radians(r.dec)), r.dec - de) * 60 < 0.3 * f for ra, de, f in centers)
        if not dupf:
            rows.append(r)
            centers.append((r.ra, r.dec, r.fov))
    t = pd.DataFrame(rows)
    rng = np.random.default_rng(a.seed)
    off = rng.uniform(-0.2, 0.2, size=(len(t), 2)) * t.fov.to_numpy()[:, None] / 60.0
    t["fra"] = t.ra + off[:, 0] / np.cos(np.radians(t.dec))
    t["fdec"] = np.clip(t.dec + off[:, 1], -89.9, 89.9)
    t["alan_ad"] = "ga_" + t.Name.str.replace(r"[^A-Za-z0-9+\-]+", "_", regex=True)
    t.to_csv(out / "yeni_hedefler.csv", index=False)
    print(f"yeni alan: {len(t)}\n" + pd.crosstab(t.kaynak, t.sinif).to_string())


def cmd_indir(a):
    import genis_alan_dataset as G
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(a.hedefler or out / "yeni_hedefler.csv")
    cat = V2.load_catalog(a.ngc, a.addendum)   # make_field'in v1 bicimi etiketleri icin; v3 etiketleri ayrica yazilir
    t["Name"] = t.alan_ad.str[3:]
    rows, errs = [], []
    idx = out / "index_yeni.csv"
    if idx.exists():  # yarida kalan indirmeden devam: onceki satirlar korunur, inmis alanlar atlanir
        rows = pd.read_csv(idx).to_dict("records")
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(G.make_field, r, cat, out, a.seed) for _, r in t.iterrows()]
        for i, f in enumerate(futs):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                res = dict(ad=t.alan_ad.iloc[i], hata=str(e)[:200])
            if res is None:
                continue
            (errs if "hata" in res else rows).append(res)
            if (i + 1) % 100 == 0:
                print(f"[{i + 1}/{len(futs)}] {len(errs)} hata", flush=True)
                pd.DataFrame(rows).drop_duplicates("ad", keep="last").to_csv(idx, index=False)
    pd.DataFrame(rows).drop_duplicates("ad", keep="last").to_csv(idx, index=False)
    if errs:
        pd.DataFrame(errs).to_csv(out / "hatalar.csv", index=False)
    print(f"{len(rows)} alan, {len(errs)} hata")


_XSC = {}


def _xsc_table(path, alan):
    """--xsc: alan basina CSV klasoru ya da hepsini tutan tek parquet (data/katalog_v3/xsc_tum.parquet)."""
    p = Path(path)
    if p.suffix == ".parquet":
        if str(p) not in _XSC:
            t = pd.read_parquet(p)
            t["cc_flg"] = t.cc_flg.astype(str).replace("nan", np.nan)
            _XSC[str(p)] = dict(tuple(t.groupby("alan")))
        return _XSC[str(p)].get(alan, pd.DataFrame(columns=["designation", "ra", "dec", "glat", "r_ext", "k_m_ext",
                                                            "sup_ba", "sup_phi", "cc_flg", "g_score"]))
    q = p / f"{alan}.csv"
    return pd.read_csv(q, dtype={"cc_flg": str}) if q.exists() else None


def xsc_rows(path, alan):
    """2MASS XSC -> galaksi / yok say."""
    d = _xsc_table(path, alan)
    if d is None:
        return None
    if not len(d):
        return d.assign(Name=[], sinif=[], Type=[], kaynak=[], MajAx=[], MinAx=[], pa=[])
    good = ((d.glat.abs() > 10) & (d.k_m_ext <= 13.0) & (d.g_score < 1.4) & d.cc_flg.fillna("0").isin(["0"])
            & d.r_ext.notna())
    return pd.DataFrame({"Name": "2MASX J" + d.designation.astype(str), "sinif": np.where(good, "galaksi", "yok_say"),
                         "Type": "XSC", "kaynak": "2MASS_XSC", "ra": d.ra, "dec": d.dec,
                         "MajAx": 2 * d.r_ext / 60.0, "MinAx": 2 * d.r_ext * d.sup_ba.fillna(1.0) / 60.0,
                         "pa": d.sup_phi % 180})


def label_field(job):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    img, table, xsc_path, target = job
    with fits.open(img) as h:
        hdr = h["DSS_KIRMIZI"].header
        n = int(hdr["NAXIS1"])
        w = WCS(hdr).celestial
    scale = abs(float(w.wcs.cdelt[0])) * 3600.0
    cra, cdec = w.wcs.crval
    rad = n * scale / 3600.0
    near = (np.abs(table.dec - cdec) < rad + 1.5) & (
        np.abs(((table.ra - cra + 180) % 360) - 180) * np.cos(np.radians(cdec)) < rad + 1.5)
    t = table[near].copy()
    g = None
    xs = xsc_rows(xsc_path, Path(img).stem)
    if xs is not None and len(xs):
        # OpenNGC / diger galaksi etiketiyle ayni (20" ya da 0.3 x boyut icinde) olan XSC kaydi atilir;
        # buyuk bir galaksinin (OpenNGC) elipsi icine dusen XSC parcasi yok sayilir
        gal = t[t.sinif.eq("galaksi")]
        if len(gal):
            gc = SkyCoord(gal.ra.values * u.deg, gal.dec.values * u.deg)
            xc = SkyCoord(xs.ra.values * u.deg, xs.dec.values * u.deg)
            j, d2, _ = xc.match_to_catalog_sky(gc)
            gm = gal.MajAx.values[j]
            same = d2.arcmin <= np.maximum(20 / 60, 0.3 * np.nan_to_num(gm))
            inside = (d2.arcmin <= 0.5 * np.nan_to_num(gm)) & ~same
            xs = xs[~same].copy()
            xs.loc[inside[~same], "sinif"] = "yok_say"
        t = pd.concat([t, xs], ignore_index=True)
    x, y = w.world_to_pixel(SkyCoord(t.ra.values * u.deg, t.dec.values * u.deg))
    m = (x >= -0.5) & (x < n - 0.5) & (y >= -0.5) & (y < n - 0.5)
    L = t[m].copy()
    L["x"], L["y"] = x[m], y[m]
    L["buyuk_eksen_px"] = L.MajAx * 60.0 / scale
    L["kucuk_eksen_px"] = L.MinAx * 60.0 / scale
    # gorulemeyecek kadar kucuk (3 pikselden kucuk) pozitif: yok say (galaksi ve gezegenimsi bulutsu haric: onlar
    # noktasal olsa da v1/v2'de oldugu gibi etiketli kalir, OpenNGC kurali)
    tiny = L.buyuk_eksen_px.lt(3) & L.sinif.isin(["bulutsu", "acik_kume"]) & ~L.kaynak.eq("OpenNGC")
    L.loc[tiny, "sinif"] = "yok_say"
    L["hedef"] = L.Name.eq(target)
    L["bolum"] = Path(img).parts[-3]
    L["alan"] = Path(img).stem
    return L


def cmd_etiket(a):
    out = Path(a.out)
    table = pd.read_parquet(out / "nesneler_v3.parquet")
    imgs = []
    for root in a.alanlar:
        imgs += sorted(Path(root).glob("*/goruntuler/*.fits"))
    tgt = {}
    for root in a.alanlar:
        for f in ("index.csv", "index_yeni.csv"):
            p = Path(root) / f
            if p.exists():
                d = pd.read_csv(p)
                tgt.update(dict(zip(d.ad, d.hedef)))
    jobs = [(p, table, a.xsc, tgt.get(p.stem, p.stem[3:])) for p in imgs]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, L in enumerate(ex.map(label_field, jobs, chunksize=8)):
            res.append(L)
            if (i + 1) % 500 == 0:
                print(f"[{i + 1}/{len(jobs)}]", flush=True)
    allL = pd.concat(res, ignore_index=True)
    nb = allL.groupby("Name").bolum.nunique()
    leak = set(nb.index[nb > 1])
    allL["baska_bolumde"] = allL.Name.isin(leak)
    cols = {"Name": "ad", "Type": "ngc_tur", "MajAx": "buyuk_eksen_yaydk", "MinAx": "kucuk_eksen_yaydk", "pa": "aci_derece",
            "mag": "parlaklik"}
    keepc = ["Name", "sinif", "Type", "kaynak", "x", "y", "ra", "dec", "MajAx", "MinAx", "pa", "buyuk_eksen_px",
             "kucuk_eksen_px", "mag", "hr_ad", "hr_tur", "hedef", "baska_bolumde"]
    for (alan, bolum), L in allL.groupby(["alan", "bolum"]):
        root = next(r for r in a.alanlar if (Path(r) / bolum / "goruntuler" / f"{alan}.fits").exists())
        p = Path(root) / bolum / a.label_dir / f"{alan}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        L[[c for c in keepc if c in L]].rename(columns=cols).to_csv(p, index=False, float_format="%.6g")
    # bos alanlar (hic nesne yok) icin de dosya
    for p in imgs:
        q = p.parent.parent / a.label_dir / f"{p.stem}.csv"
        if not q.exists():
            pd.DataFrame(columns=[cols.get(c, c) for c in keepc]).to_csv(q, index=False)
    allL.to_parquet(out / "tum_etiketler_v3.parquet")
    tab = pd.crosstab(allL.sinif, allL.bolum, margins=True, margins_name="toplam")
    tab.to_csv(out / "sinif_bolum_sayilari_v3.csv")
    print(f"{len(imgs)} alan; birden fazla bolumde gorunen nesne {len(leak)}\n{tab.to_string()}")
    print(pd.crosstab(allL.kaynak, allL.sinif).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hedef")
    for k in ("--kat", "--ngc", "--addendum", "--hr", "--wise", "--out", "--eski-index"):
        h.add_argument(k, required=True)
    h.add_argument("--bica-max", type=int, default=300)
    h.add_argument("--seed", type=int, default=7)
    i = sub.add_parser("indir")
    for k in ("--out", "--ngc", "--addendum"):
        i.add_argument(k, required=True)
    i.add_argument("--hedefler", default="", help="hazir hedef listesi (data/katalog_v3/yeni_hedefler.csv); verilmezse out icindeki")
    i.add_argument("--workers", type=int, default=12)
    i.add_argument("--seed", type=int, default=7)
    e = sub.add_parser("etiket")
    e.add_argument("--out", required=True)
    e.add_argument("--alanlar", nargs="+", required=True)
    e.add_argument("--xsc", required=True)
    e.add_argument("--label-dir", default="etiketler_v3")
    e.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dict(hedef=cmd_hedef, indir=cmd_indir, etiket=cmd_etiket)[a.cmd](a)


if __name__ == "__main__":
    main()
