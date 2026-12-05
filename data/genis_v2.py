#!/usr/bin/env python3
"""Genis alan v2: v1 goruntulerine plak kusuru maskesi ekler ve etiketleri temizlenmis kurallarla yeniden yazar.

v1'e gore degisenler (goruntuler ayni, `genis_alan_dataset.py` ile indirilir):
  1. Bulutsu siniflari birlesir: salma (HII, EmN), yansima (RfN), supernova kalintisi (SNR), genel bulutsu (Neb) ve
     kume + bulutsu (Cl+N) tek "bulutsu" sinifi olur. Gezegenimsi bulutsu (PN) ayri kalir.
  2. Acik kumeler Hunt & Reffert (2024, J/A+A/686/A42; 2023 katalogunun temizlenmis surumu) katalogundan gelir:
     OpenNGC'deki bir acik kume (OCl), Hunt & Reffert'te turu "o" (acik kume) olan bir kumeyle eslesirse
     konumu ve boyutu (2 x r50) Hunt & Reffert'ten alinir. Eslesmeyen OpenNGC acik kumeleri (cogu yildiz
     gruplasmasi ya da gercek olmayan kume) ve Gaia'da bulunup OpenNGC'de olmayan kumeler (cogu DSS
     plaginda gorunmez) yok sayilir: kayba girmez.
  3. Plak kusuru maskesi (KUSUR katmani): DSS bantlari farkli yillarda, farkli plaklarda cekildi. Gercek bir
     gok cismi her plakta vardir; tek bir plakta gorunen keskin, parlak iz (cizik, toz, emulsiyon hatasi,
     uydu / ucak izi, asteroit) kusurdur. Kusurlu pikseller ag girisinde aynen kalir, sadece kayipta ve
     olcumde yok sayilir (Euclid'deki bayrak katmanlari gibi).
Hicbir etiket uretilmez ya da degistirilmez: siniflar ve konumlar resmi kataloglardan aynen alinir.

    python genis_v2.py kusur  --data genis_v2                       # FITS dosyalarina KUSUR katmani ekler
    python genis_v2.py hr     --out hr24.csv                        # Hunt & Reffert kumelerini VizieR'den indirir
    python genis_v2.py etiket --data genis_v2 --ngc NGC.csv --addendum addendum.csv --hr hr24.csv
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ["DSS_MAVI", "DSS_KIRMIZI", "DSS_KIZILOTESI"]
SINIF_V2 = {
    "G": "galaksi", "GPair": "galaksi", "GTrpl": "galaksi", "GGroup": "galaksi",
    "OCl": "acik_kume", "GCl": "kuresel_kume", "PN": "gezegenimsi_bulutsu",
    "HII": "bulutsu", "EmN": "bulutsu", "RfN": "bulutsu", "SNR": "bulutsu", "Neb": "bulutsu", "Cl+N": "bulutsu",
    "*Ass": "yok_say", "DrkN": "yok_say", "Other": "yok_say", "*": "yok_say", "**": "yok_say", "Nova": "yok_say",
}

# ----------------------------------------------------------------------------------------------
# 1. Plak kusuru maskesi
# ----------------------------------------------------------------------------------------------
KUSUR_Z = 8.0        # kusur: bir bantta yerel arka plana gore en az bu kadar gurultu birimi parlak ...
DIGER_Z = 1.5        # ... ve diger butun bantlarda (5x5 cevrede) bundan sonuk
YEREL = 31           # yerel arka plan icin ortanca suzgec boyu (piksel): genis bulutsular kusur sayilmaz
BULUTSU_Z = 3.0      # yerel arka plani bundan parlak olan yer (bulutsu icinde) kusur sayilmaz: orada tek bantta
                     # gorunen keskin yapi gercek salma bulutsusu ipligi olabilir
GENISLET = 2         # maske kenar payi (piksel)


def _local_bg(f, ndimage):
    """Yerel arka plan: 4x kucultulmus goruntude ortanca suzgec (YEREL piksel), sonra eski boyuta."""
    k = 4
    h, w = f.shape
    H, W = -(-h // k) * k, -(-w // k) * k
    g = np.pad(f, ((0, H - h), (0, W - w)), mode="edge").reshape(H // k, k, W // k, k)
    g = np.median(g, axis=(1, 3))
    g = ndimage.median_filter(g, size=max(3, YEREL // k), mode="nearest")
    return ndimage.zoom(g, k, order=1, mode="nearest")[:h, :w]


def defect_mask(bands):
    """bands: (H,W) dizilerinin listesi (NaN = veri yok, butun bant NaN = bant yok). Donus: (H,W) bool."""
    from scipy import ndimage
    have = [b for b in bands if b is not None and np.isfinite(b).any()]
    shape = next(b.shape for b in bands if b is not None)
    if len(have) < 3:
        # uc plak gerekli: iki plakla (ornegin kirmizi + kizilotesi) salma bulutsusunun kirmizidaki ipligi
        # ile plak kusuru ayirt edilemiyor
        return np.zeros(shape, bool)
    z, calm = [], []
    for b in have:
        f = np.where(np.isfinite(b), b, np.nanmedian(b)).astype(np.float32)
        bg = _local_bg(f, ndimage)
        hp = f - bg
        mad = max(float(1.4826 * np.median(np.abs(hp - np.median(hp)))), 1e-12)
        z.append(hp / mad)
        calm.append((bg - np.median(bg)) / mad < BULUTSU_Z)
    zmax = [ndimage.maximum_filter(q, size=5, mode="nearest") for q in z]
    m = np.zeros(shape, bool)
    for i, q in enumerate(z):
        others = np.ones(shape, bool)
        for j, o in enumerate(zmax):
            if j != i:
                others &= o < DIGER_Z
        m |= (q > KUSUR_Z) & others & calm[i]
    if m.any() and GENISLET:
        m = ndimage.binary_dilation(m, iterations=GENISLET)
    valid = np.ones(shape, bool)
    for b in have:
        valid &= np.isfinite(b)
    return m & valid


def add_kusur(path):
    from astropy.io import fits
    with fits.open(path, mode="update") as h:
        if "KUSUR" in h:
            return dict(ad=Path(path).stem, kusur_orani=float(np.asarray(h["KUSUR"].data).astype(bool).mean()), yeni=False)
        bands = [np.asarray(h[b].data, np.float32) if b in h else None for b in BANDS]
        m = defect_mask(bands)
        hdr = fits.Header()
        hdr["ACIKLAMA"] = "1 = plak kusuru (tek plakta gorunen keskin parlak iz); kayipta yok sayilir"
        hdr["KUSUR_Z"], hdr["DIGER_Z"], hdr["YEREL"], hdr["BULUT_Z"] = KUSUR_Z, DIGER_Z, YEREL, BULUTSU_Z
        h.append(fits.CompImageHDU(m.astype(np.uint8), header=hdr, name="KUSUR", compression_type="RICE_1"))
        h.flush()
    return dict(ad=Path(path).stem, kusur_orani=float(m.mean()), yeni=True)


def cmd_kusur(a):
    files = sorted(Path(a.data).glob("*/goruntuler/*.fits"))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(add_kusur, files, chunksize=4)):
            rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"[{i + 1}/{len(files)}]", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(Path(a.data) / "kusur_ozet.csv", index=False)
    q = d.kusur_orani
    print(f"{len(d)} goruntu; kusurlu piksel orani: ortanca {q.median():.5f}, %95 {q.quantile(0.95):.5f}, en cok {q.max():.4f}; "
          f"kusuru olan goruntu {int((q > 0).sum())}")


# ----------------------------------------------------------------------------------------------
# 2. Hunt & Reffert (2024) acik kume katalogu
# ----------------------------------------------------------------------------------------------
HR_CATALOG = "J/A+A/686/A42/clusters"


def _col(d, *names):
    low = {c.lower(): c for c in d.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    raise KeyError(f"sutun bulunamadi: {names}; var olanlar: {list(d.columns)}")


def cmd_hr(a):
    from astroquery.vizier import Vizier
    # CDS Strasbourg (vizier.cds.unistra.fr) 404 donduruyordu; ayni katalog CfA aynasindan alinir
    v = Vizier(columns=["**"], row_limit=-1, vizier_server="vizier.cfa.harvard.edu")
    t = v.get_catalogs(HR_CATALOG)[0]
    d = t.to_pandas()
    print(f"{HR_CATALOG}: {len(d)} kume; sutunlar: {list(d.columns)}")
    d.to_csv(a.out, index=False)
    h = load_hr(a.out)   # sutunlar okunamiyorsa burada hata verir (uzun indirmeden once)
    print(f"okundu: {len(h)} kume, turler {h.hr_tur.value_counts().to_dict()}, ornek:\n{h.head(3).to_string()}")
    if len(h) < 1000 or not h.hr_tur.eq("o").any():
        raise SystemExit("Hunt & Reffert tablosu beklenenden farkli")


def load_hr(path):
    """Hunt & Reffert tablosu -> ad, tum_adlar, tur, ra, dec, r50_yaydk (sutun adlari VizieR'e gore esnek)."""
    d = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=[""]).reset_index(drop=True)
    out = pd.DataFrame({
        "hr_ad": d[_col(d, "Name", "name")].astype(str),
        "hr_tum_adlar": d[_col(d, "AllNames", "all_names", "Names")].astype(str) if any(
            c.lower() in ("allnames", "all_names", "names") for c in d.columns) else "",
        "hr_tur": d[_col(d, "Type", "kind")].astype(str).str.strip(),
        "ra": d[_col(d, "RA_ICRS", "RAdeg", "ra", "_RA")].astype(float),
        "dec": d[_col(d, "DE_ICRS", "DEdeg", "dec", "_DE")].astype(float),
        "r50_derece": d[_col(d, "r50", "r_50")].astype(float),
    })
    out["hr_tum_adlar"] = out.hr_tum_adlar.replace("nan", "")
    return out.dropna(subset=["ra", "dec"]).reset_index(drop=True)


_NUM = re.compile(r"^(NGC|IC)[\s_]*0*(\d+)\s*([A-Z]?)$")


def norm_name(s):
    s = str(s).strip().upper().replace("_", " ")
    m = _NUM.match(s)
    return f"{m.group(1)}{int(m.group(2))}{m.group(3)}" if m else re.sub(r"\s+", "", s)


def match_open_clusters(cat, hr):
    """OpenNGC acik kumelerini Hunt & Reffert kumeleriyle eslestirir (once adla, olmazsa konumla).
    Donus: cat'e hr_ad, hr_tur, hr_ra, hr_dec, hr_r50_yaydk sutunlari eklenmis kopya."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    # once kumenin kendi adi, sonra diger adlari: "NGC 2168" baska bir kumenin diger adlari arasinda da
    # gecebiliyor (ornegin Kharchenko_1), kendi adini tasiyan kume oncelikli
    names = {}
    for i, r in hr.iterrows():
        names.setdefault(norm_name(r.hr_ad), i)
    for i, r in hr.iterrows():
        for n in re.split(r"[,;]", str(r.hr_tum_adlar)):
            if n.strip():
                names.setdefault(norm_name(n), i)
    cat = cat.copy()
    for c in ("hr_ad", "hr_tur", "eslesme"):
        cat[c] = None
    for c in ("hr_ra", "hr_dec", "hr_r50_yaydk"):
        cat[c] = np.nan
    oc = cat.index[cat.Type.eq("OCl")]
    hc = SkyCoord(hr.ra.values * u.deg, hr.dec.values * u.deg)
    for i in oc:
        r = cat.loc[i]
        j = names.get(norm_name(r.Name))
        how = "ad"
        if j is None:
            # konumla: OpenNGC boyutunun yarisi (en az 3 yay dakikasi) icinde en yakin, boyutu da benzer olan kume.
            # (Eski surum Hunt & Reffert kumesinin kendi yaricapini kullaniyordu: derecelerce genis hareketli
            # gruplar icindeki her NGC kumesini "eslesti" sayip yok sayiyor ya da kumeyi 3 dereceye tasiyordu.)
            sep = SkyCoord(r.ra * u.deg, r.dec * u.deg).separation(hc).arcmin
            maj = r.MajAx if np.isfinite(r.MajAx) and r.MajAx > 0 else 5.0
            cap = 120.0 * hr.r50_derece.values
            ok = np.nonzero((sep <= max(3.0, 0.5 * maj)) & (cap <= 4.0 * max(maj, 5.0)) & (cap >= 0.25 * maj))[0]
            j = hr.index[ok[np.argmin(sep[ok])]] if len(ok) else None
            how = "konum"
        if j is None:
            continue
        h = hr.loc[j]
        cat.loc[i, ["hr_ad", "hr_tur", "eslesme"]] = [h.hr_ad, h.hr_tur, how]
        cat.loc[i, ["hr_ra", "hr_dec", "hr_r50_yaydk"]] = [h.ra, h.dec, 60.0 * h.r50_derece]
    return cat


# ----------------------------------------------------------------------------------------------
# 3. v2 etiketleri
# ----------------------------------------------------------------------------------------------
def load_catalog(ngc, addendum):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    d = pd.concat([pd.read_csv(ngc, sep=";", low_memory=False), pd.read_csv(addendum, sep=";", low_memory=False)])
    d = d[d.Type.isin(SINIF_V2)].copy()
    c = SkyCoord(d.RA.values, d.Dec.values, unit=(u.hourangle, u.deg))
    d["ra"], d["dec"] = c.ra.deg, c.dec.deg
    d["sinif"] = d.Type.map(SINIF_V2)
    d["pa"] = d.PosAng.where((d.PosAng >= 0) & (d.PosAng <= 180))
    d["mag"] = d["V-Mag"].fillna(d["B-Mag"])
    return d.reset_index(drop=True)


def v2_table(cat, hr):
    """Bir alan icin kullanilacak nesne listesi (gok koordinatinda): OpenNGC + Hunt & Reffert kurallari."""
    cat = match_open_clusters(cat, hr)
    t = cat.copy()
    t["kaynak"] = "OpenNGC"
    oc = t.Type.eq("OCl")
    good = oc & t.hr_tur.eq("o")
    # eslesen acik kume: konum ve boyut Hunt & Reffert'ten (cap = 2 x r50); eslesmeyen: yok say
    t.loc[good, "ra"] = t.loc[good, "hr_ra"]
    t.loc[good, "dec"] = t.loc[good, "hr_dec"]
    t.loc[good, "MajAx"] = 2.0 * t.loc[good, "hr_r50_yaydk"]
    t.loc[good, "MinAx"] = 2.0 * t.loc[good, "hr_r50_yaydk"]
    t.loc[good, "pa"] = np.nan
    t.loc[good, "kaynak"] = "Hunt&Reffert2024"
    t.loc[oc & ~good, "sinif"] = "yok_say"
    # OpenNGC'de karsiligi olmayan Hunt & Reffert kumeleri: yok say (cogu DSS'te gorunmez, ama orada bir kume var)
    used = set(t.loc[oc, "hr_ad"].dropna())
    extra = hr[~hr.hr_ad.isin(used)]
    e = pd.DataFrame({"Name": "HR:" + extra.hr_ad, "Type": "HR:" + extra.hr_tur, "sinif": "yok_say",
                      "ra": extra.ra.values, "dec": extra.dec.values,
                      "MajAx": 2.0 * 60 * extra.r50_derece.values, "MinAx": 2.0 * 60 * extra.r50_derece.values,
                      "kaynak": "Hunt&Reffert2024", "hr_ad": extra.hr_ad.values, "hr_tur": extra.hr_tur.values})
    return pd.concat([t, e], ignore_index=True)


def label_one(job):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    img, out_p, table, target = job
    with fits.open(img) as h:
        hdr = h["DSS_KIRMIZI"].header
        n = int(hdr["NAXIS1"]) if "NAXIS1" in hdr else int(h["DSS_KIRMIZI"].data.shape[1])
        w = WCS(hdr).celestial
    scale = abs(float(w.wcs.cdelt[0])) * 3600.0
    # sadece alana yakin nesneler (hizli): merkezden alan kosegeni kadar
    cra, cdec = w.wcs.crval
    rad = n * scale / 3600.0
    near = (np.abs(table.dec - cdec) < rad + 1) & (
        np.abs(((table.ra - cra + 180) % 360) - 180) * np.cos(np.radians(cdec)) < rad + 1)
    t = table[near]
    x, y = w.world_to_pixel(SkyCoord(t.ra.values * u.deg, t.dec.values * u.deg))
    m = (x >= -0.5) & (x < n - 0.5) & (y >= -0.5) & (y < n - 0.5)
    L = t[m].copy()
    L["x"], L["y"] = x[m], y[m]
    L["buyuk_eksen_px"] = L.MajAx * 60.0 / scale
    L["kucuk_eksen_px"] = L.MinAx * 60.0 / scale
    L["hedef"] = L.Name.eq(target)
    cols = ["Name", "sinif", "Type", "kaynak", "x", "y", "ra", "dec", "MajAx", "MinAx", "pa", "buyuk_eksen_px",
            "kucuk_eksen_px", "mag", "B-Mag", "V-Mag", "SurfBr", "Hubble", "M", "Common names", "hr_ad", "hr_tur",
            "eslesme", "hedef"]
    L = L[[c for c in cols if c in L]].rename(columns={
        "Name": "ad", "Type": "ngc_tur", "MajAx": "buyuk_eksen_yaydk", "MinAx": "kucuk_eksen_yaydk", "pa": "aci_derece",
        "mag": "parlaklik", "B-Mag": "b_mag", "V-Mag": "v_mag", "SurfBr": "yuzey_parlakligi", "Hubble": "hubble_tipi",
        "M": "messier", "Common names": "yaygin_ad"})
    L["bolum"] = Path(img).parts[-3]
    return out_p, L


def cmd_etiket(a):
    data = Path(a.data)
    cat = load_catalog(a.ngc, a.addendum)
    hr = load_hr(a.hr)
    print(f"Hunt & Reffert: {len(hr)} kume, turler: {hr.hr_tur.value_counts().to_dict()}")
    table = v2_table(cat, hr)
    oc = table[table.Type.eq("OCl")]
    print(f"OpenNGC acik kume {len(oc)}: Hunt & Reffert ile eslesen {oc.hr_ad.notna().sum()} "
          f"(ad {int(oc.eslesme.eq('ad').sum())}, konum {int(oc.eslesme.eq('konum').sum())}), "
          f"turu 'o' olan {int(oc.hr_tur.eq('o').sum())}; digerleri yok sayilir")
    table[table.Type.eq("OCl")][["Name", "hr_ad", "hr_tur", "eslesme", "ra", "dec", "MajAx"]].to_csv(
        data / "acik_kume_eslesme.csv", index=False)
    idx = pd.read_csv(data / "index.csv")
    target = dict(zip(idx.ad, idx.hedef))
    jobs = []
    for img in sorted(data.glob("*/goruntuler/*.fits")):
        jobs.append((img, img.parent.parent / a.label_dir / f"{img.stem}.csv", table, target.get(img.stem, "")))
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(label_one, jobs, chunksize=8)):
            res.append(r)
            if (i + 1) % 500 == 0:
                print(f"[{i + 1}/{len(jobs)}]", flush=True)
    # birden fazla bolumun alanina dusen nesne (bolumler gok bolgesine gore): v1'deki gibi kayipta yok sayilir
    allL = pd.concat([L for _, L in res], ignore_index=True)
    nb = allL.groupby("ad").bolum.nunique()
    leak = set(nb.index[nb > 1])
    for p, L in res:
        L["baska_bolumde"] = L.ad.isin(leak)
        p.parent.mkdir(parents=True, exist_ok=True)
        L.drop(columns=["bolum"]).to_csv(p, index=False, float_format="%.6g")
    allL["baska_bolumde"] = allL.ad.isin(leak)
    tab = pd.crosstab(allL.sinif, allL.bolum, margins=True, margins_name="toplam")
    tab.to_csv(data / "sinif_bolum_sayilari_v2.csv")
    print(f"{len(jobs)} alan etiketlendi; birden fazla bolumde gorunen nesne {len(leak)}\n{tab.to_string()}")
    (data / "siniflar_v2.json").write_text(json.dumps(SINIF_V2, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kusur")
    k.add_argument("--data", required=True)
    k.add_argument("--workers", type=int, default=4)
    h = sub.add_parser("hr")
    h.add_argument("--out", required=True)
    e = sub.add_parser("etiket")
    e.add_argument("--data", required=True)
    e.add_argument("--ngc", required=True)
    e.add_argument("--addendum", required=True)
    e.add_argument("--hr", required=True)
    e.add_argument("--label-dir", default="etiketler_v2")
    e.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dict(kusur=cmd_kusur, hr=cmd_hr, etiket=cmd_etiket)[a.cmd](a)


if __name__ == "__main__":
    main()
