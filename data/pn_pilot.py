"""Phobetor v4 PN pilotu: gezegenimsi bulutsu veri seti (IPHAS/VPHAS+ Halpha, r, i; yedek Pan-STARRS g, r, i).

Adimlar (her biri ayri calistirilabilir):
  hedef   : katalogdan (Acker, istege bagli HASH) PN tablosu + negatif alanlar -> hedefler.csv
  indir   : CDS hips2fits ile her alan icin 3 bant -> goruntu/<ad>.npz (float16)
  etiket  : her PN icin gorunurluk puani (halka fotometrisi, SNR) ve katman A/B/C -> etiketler.csv
  onizle  : etiket cemberleriyle izgara JPG'ler + ozet.json

Kullanim (Kaggle CPU, internet acik):
  python data/pn_pilot.py hepsi --acker data/katalog_v3/acker_pn.csv --out /kaggle/working/pn_pilot --sinir 400
"""
import argparse, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

PIX = 0.4          # yay saniyesi / piksel (IPHAS 0.33", VPHAS 0.21", PS1 0.25"; 0.4 hepsine ortak)
NPIX = 512         # 512 * 0.4" = 205" alan
MIN_DIAM = 4.0     # yildiz gibi gorunen PN'ler icin en kucuk cap (")
MAX_DIAM_FRAC = 0.6
PS1_KULLAN = True  # --ps1-yok ile kapatilir (PN icin Halpha'siz PS1 dogrulanamiyor)
API = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
TARAMALAR = {  # kanal sirasi: [Halpha ya da g, r, i]
    "iphas": ["CDS/P/IPHAS/DR2/halpha", "CDS/P/IPHAS/DR2/r", "CDS/P/IPHAS/DR2/i"],
    "vphas": ["CDS/P/VPHAS/DR4/Halpha", "CDS/P/VPHAS/DR4/r", "CDS/P/VPHAS/DR4/i"],
    "ps1": ["CDS/P/PanSTARRS/DR1/g", "CDS/P/PanSTARRS/DR1/r", "CDS/P/PanSTARRS/DR1/i"],
}


def galaktik(ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    g = SkyCoord(ra * u.deg, dec * u.deg).galactic
    return g.l.deg, g.b.deg


def tarama_sec(l, b, dec):
    """Kapsama gore tercih sirasi. Kapsama disi bos donerse indir adimi siradakine gecer."""
    s = []
    if abs(b) <= 5.5 and (29 <= l <= 215):
        s.append("iphas")
    if abs(b) <= 10.5 and (l >= 205 or l <= 42):
        s.append("vphas")
    if dec > -30 and PS1_KULLAN:
        s.append("ps1")
    return s


# ---------------------------------------------------------------- hedef
def katalog_oku(a):
    ak = pd.read_csv(a.acker)
    pn = pd.DataFrame({"ad": ak["Name"].astype(str).str.strip(), "png": ak["PNG"].astype(str),
                       "ra": ak["_RAJ2000"], "dec": ak["_DEJ2000"],
                       "cap": pd.to_numeric(ak["oDiam"], errors="coerce").fillna(0.0),
                       "durum": "acker", "kaynak": "acker"})
    if a.hash:  # HASH disa aktarimi: RAJ2000/DECJ2000 derece, MajDiam ("), PNstat (T/L/P)
        h = pd.read_csv(a.hash)
        hd = pd.DataFrame({"ad": h["Name"].astype(str), "png": h.get("PNG", ""), "ra": h["DRAJ2000"],
                           "dec": h["DDECJ2000"], "cap": pd.to_numeric(h["MajDiam"], errors="coerce").fillna(0.0),
                           "durum": h["PNstat"].astype(str), "kaynak": "hash"})
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        c1 = SkyCoord(pn.ra.values * u.deg, pn.dec.values * u.deg)
        c2 = SkyCoord(hd.ra.values * u.deg, hd.dec.values * u.deg)
        _, d, _ = c1.match_to_catalog_sky(c2)
        pn = pd.concat([pn[d.arcsec > 10], hd], ignore_index=True)  # HASH oncelikli
    pn = pn.dropna(subset=["ra", "dec"]).reset_index(drop=True)
    pn["konum_kaynagi"] = pn.kaynak
    if getattr(a, "simbad_pn", False):
        pn = simbad_birlestir(pn, a.out)
    if getattr(a, "konum_guncelle", False):
        pn = konum_guncelle(pn, a.out)
    pn["l"], pn["b"] = galaktik(pn.ra.values, pn.dec.values)
    return pn


SIMBAD_TAP = ["https://simbad.harvard.edu/simbad/sim-tap/sync", "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
              "https://simbad.u-strasbg.fr/simbad/sim-tap/sync"]
VIZIER_TAP = ["https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync", "http://tapvizier.u-strasbg.fr/TAPVizieR/tap/sync"]


def tap_sorgu(adresler, adql):
    """ADQL sorgusunu sirayla aynalara gonder, ilk basarili CSV'yi DataFrame olarak dondur."""
    import requests
    for u in adresler:
        try:
            r = requests.post(u, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                              timeout=300)
            if r.status_code == 200 and len(r.content) > 20:
                print("TAP:", u, flush=True)
                return pd.read_csv(io.StringIO(r.text))
            print("TAP", u, "->", r.status_code, r.text[:150].replace("\n", " "), flush=True)
        except Exception as e:
            print("TAP", u, "olmadi:", repr(e)[:150], flush=True)
    return None


def simbad_birlestir(pn, out):
    """SIMBAD'daki tum dogrulanmis PN'ler (otype PN ve alt turleri; adaylar 'PN?' haric). Acker ile 10" icinde
    eslesenlerin konumu SIMBAD'dan alinir (cap Acker'dan), eslesmeyen SIMBAD PN'leri yeni etiket olarak eklenir."""
    yol = os.path.join(out, "simbad_pn.csv")
    if os.path.exists(yol):
        sp = pd.read_csv(yol)
    else:
        sp = tap_sorgu(SIMBAD_TAP, "SELECT main_id, ra, dec, galdim_majaxis, otype FROM basic "
                                   "WHERE otype = 'PN..' AND ra IS NOT NULL")
        if sp is None:
            print("SIMBAD PN listesi alinamadi; yalnizca Acker kullaniliyor")
            return pn
        sp.to_csv(yol, index=False)
    print(f"SIMBAD PN: {len(sp)} nesne; otype: {sp.otype.value_counts().head(5).to_dict()}")
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c1 = SkyCoord(pn.ra.values * u.deg, pn.dec.values * u.deg)
    c2 = SkyCoord(sp.ra.values * u.deg, sp.dec.values * u.deg)
    i, d, _ = c1.match_to_catalog_sky(c2)
    es = d.arcsec < 10
    pn = pn.copy()
    pn.loc[es, "ra"] = sp.ra.values[i[es]]; pn.loc[es, "dec"] = sp.dec.values[i[es]]
    pn.loc[es, "konum_kaynagi"] = "simbad"
    capsp = pd.to_numeric(sp.galdim_majaxis, errors="coerce").fillna(0).values * 60.0
    bos = es & (pn.cap.values <= 0)
    pn.loc[bos, "cap"] = capsp[i[bos]]
    kullanildi = np.zeros(len(sp), bool); kullanildi[i[es]] = True
    j, d2, _ = c2.match_to_catalog_sky(c1)
    yeni = sp[~kullanildi & (d2.arcsec >= 10)]
    ek = pd.DataFrame({"ad": yeni.main_id.astype(str).str.replace("PN ", "", regex=False).str.strip(),
                       "png": "", "ra": yeni.ra.values, "dec": yeni.dec.values, "cap": capsp[yeni.index],
                       "durum": "simbad", "kaynak": "simbad", "konum_kaynagi": "simbad"})
    print(f"Acker eslesen: {int(es.sum())} / {len(pn)}; SIMBAD'dan yeni PN: {len(ek)}")
    return pd.concat([pn, ek], ignore_index=True)


def _sutun(t, adaylar):
    for c in t.colnames:
        if c.lower() in [x.lower() for x in adaylar]:
            return c
    return None


def konum_guncelle(pn, out):
    """Katalog konumlarini iyilestir. 1) Chornay & Walton 2021 Gaia EDR3 merkez yildizlari (VizieR J/A+A/656/A110):
    PNG adiyla, yoksa 30" icindeki en yakin eslesme. 2) Kalanlar icin SIMBAD konumu (60" icindeyse).
    Sonuc onbellege yazilir (out/konum_guncel.csv); kapsam raporu yazdirilir."""
    yol = os.path.join(out, "konum_guncel.csv")
    if os.path.exists(yol):
        g = pd.read_csv(yol)
        if len(g) == len(pn):
            for c in ("ra", "dec", "konum_kaynagi", "konum_farki_yaysn"):
                pn[c] = g[c].values
            return pn
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    pn = pn.copy(); pn["konum_farki_yaysn"] = 0.0
    c0 = SkyCoord(pn.ra.values * u.deg, pn.dec.values * u.deg)
    # 1) Gaia merkez yildizlari: once TAPVizieR, olmazsa astroquery
    gt = tap_sorgu(VIZIER_TAP, "SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE 'J/A+A/656/A110%'")
    if gt is not None and len(gt):
        print("Gaia CS tablolari:", list(gt.table_name))
        for tn in gt.table_name:
            g = tap_sorgu(VIZIER_TAP, f'SELECT * FROM "{tn}"')
            if g is not None and len(g) > 100:
                print("Gaia CS:", tn, len(g), "satir; sutunlar:", list(g.columns)[:25])
                cra = next((c for c in g.columns if c.lower() in ("ra_icrs", "raj2000", "radeg", "ra")), None)
                cde = next((c for c in g.columns if c.lower() in ("de_icrs", "dej2000", "dedeg", "dec", "de")), None)
                if cra and cde:
                    cs = SkyCoord(g[cra].values * u.deg, g[cde].values * u.deg)
                    i, d, _ = c0.match_to_catalog_sky(cs)
                    m = d.arcsec < 30
                    pn.loc[m, "ra"] = cs.ra.deg[i[m]]; pn.loc[m, "dec"] = cs.dec.deg[i[m]]
                    pn.loc[m, "konum_kaynagi"] = "gaia_cs"; pn.loc[m, "konum_farki_yaysn"] = d.arcsec[m]
                    print(f"Gaia merkez yildizi (TAP): {int(m.sum())} / {len(pn)}")
                break
    try:
        if (pn.konum_kaynagi == "gaia_cs").any():
            raise StopIteration
        from astroquery.vizier import Vizier, conf as vconf
        tl = None
        for sv in ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.iucaa.in", "vizier.nao.ac.jp"):
            try:
                vconf.server = sv
                tl = Vizier(row_limit=-1, columns=["**"]).get_catalogs("J/A+A/656/A110")
                if tl is not None and len(tl):
                    print("VizieR sunucusu:", sv); break
            except Exception as e:
                print("VizieR", sv, "olmadi:", repr(e)[:120])
        if not tl:
            raise RuntimeError("hicbir VizieR sunucusu yanit vermedi")
        t = max(tl, key=len)
        print("Gaia CS tablosu:", len(t), "satir; sutunlar:", t.colnames[:30])
        cra = _sutun(t, ["RA_ICRS", "RAJ2000", "RAdeg", "_RA"]); cde = _sutun(t, ["DE_ICRS", "DEJ2000", "DEdeg", "_DE"])
        cpng = _sutun(t, ["PNG", "PN_G", "Name"])
        crel = _sutun(t, ["Rel", "Reliability", "Rel1"])
        cs = SkyCoord(np.asarray(t[cra], float) * u.deg, np.asarray(t[cde], float) * u.deg)
        if crel is not None:
            print("guvenilirlik sutunu:", crel, "ornek:", list(t[crel][:5]))
        png_idx = {}
        if cpng is not None:
            for i, v in enumerate(t[cpng]):
                png_idx.setdefault(str(v).replace("PN G", "").replace("G", "").strip(), i)
        n_png = n_yak = 0
        for k in range(len(pn)):
            i = png_idx.get(str(pn.png[k]).replace("PN G", "").strip())
            if i is not None and c0[k].separation(cs[i]).arcsec < 60:
                n_png += 1
            else:
                i, d, _ = c0[k].match_to_catalog_sky(cs)
                if d.arcsec[0] > 30:
                    continue
                i = int(i); n_yak += 1
            pn.loc[k, ["ra", "dec"]] = [cs[i].ra.deg, cs[i].dec.deg]
            pn.loc[k, "konum_kaynagi"] = "gaia_cs"
            pn.loc[k, "konum_farki_yaysn"] = c0[k].separation(cs[i]).arcsec
        print(f"Gaia merkez yildizi: {n_png} PNG adiyla + {n_yak} yakinlikla = {n_png + n_yak} / {len(pn)}")
    except StopIteration:
        pass
    except Exception as e:
        print("Gaia CS sorgusu basarisiz:", repr(e)[:300])
    # 2) SIMBAD yedegi
    try:
        from astroquery.simbad import Simbad
        kal = pn.index[~pn.konum_kaynagi.isin(["gaia_cs", "simbad"]) & (pn.png.astype(str).str.len() > 3)]
        adlar = ["PN G" + str(pn.png[k]).strip() for k in kal]
        n_sim = 0
        for b0 in range(0, len(adlar), 200):
            parca = adlar[b0:b0 + 200]
            r = None
            for sv in ("simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.u-strasbg.fr"):
                try:
                    try:
                        from astroquery.simbad import conf as sconf
                        sconf.server = sv
                    except ImportError:
                        pass
                    Simbad.server = sv
                    r = Simbad.query_objects(parca); break
                except Exception as e:
                    print("SIMBAD", sv, "olmadi:", repr(e)[:120])
            if r is None:
                continue
            cra = _sutun(r, ["ra", "RA_d", "RA"]); cde = _sutun(r, ["dec", "DEC_d", "DEC"])
            sc = SkyCoord(r[cra], r[cde], unit=(u.hourangle, u.deg) if isinstance(r[cra][0], str) else (u.deg, u.deg))
            for j, k in enumerate(kal[b0:b0 + 200]):
                if j >= len(sc) or not np.isfinite(sc[j].ra.deg):
                    continue
                d = c0[k].separation(sc[j]).arcsec
                if d < 60:
                    pn.loc[k, ["ra", "dec"]] = [sc[j].ra.deg, sc[j].dec.deg]
                    pn.loc[k, "konum_kaynagi"] = "simbad"; pn.loc[k, "konum_farki_yaysn"] = d; n_sim += 1
        print(f"SIMBAD: {n_sim} / {len(kal)}")
    except Exception as e:
        print("SIMBAD sorgusu basarisiz:", repr(e)[:300])
    print("konum kaynagi:", pn.konum_kaynagi.value_counts().to_dict(),
          "| medyan fark:", pn.groupby("konum_kaynagi").konum_farki_yaysn.median().round(1).to_dict())
    pn[["ra", "dec", "konum_kaynagi", "konum_farki_yaysn"]].to_csv(yol, index=False)
    return pn


def hedef(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.tohum)
    pn = katalog_oku(a)
    pn["cap_px"] = np.maximum(pn.cap, MIN_DIAM) / PIX
    sigmaz = pn.cap_px > MAX_DIAM_FRAC * NPIX
    print(f"katalog: {len(pn)} PN, alana sigmayan {sigmaz.sum()} cikarildi")
    pn = pn[~sigmaz].reset_index(drop=True)
    pn["taramalar"] = [",".join(tarama_sec(l, b, d)) for l, b, d in zip(pn.l, pn.b, pn.dec)]
    pn = pn[pn.taramalar != ""].reset_index(drop=True)
    if a.sinir:
        pn = pn.sample(n=min(a.sinir, len(pn)), random_state=a.tohum).reset_index(drop=True)
    # alan merkezi: PN'yi kenara yaklastiran rastgele kayma (model merkeze ezber yapmasin)
    fov = NPIX * PIX / 3600.0
    off = rng.uniform(-0.3, 0.3, size=(len(pn), 2)) * fov
    alan = pd.DataFrame({"alan": [f"pn{i:05d}" for i in range(len(pn))], "tur": "pn",
                         "ra": pn.ra + off[:, 0] / np.cos(np.radians(pn.dec)), "dec": pn.dec + off[:, 1],
                         "taramalar": pn.taramalar, "hedef_ad": pn.ad})
    # negatif alanlar: ayni gokyuzu bolgesinde, PN'lerden 0.2-1 derece uzakta
    n_neg = int(len(pn) * a.negatif_oran)
    idx = rng.integers(0, len(pn), n_neg)
    ang = rng.uniform(0, 2 * np.pi, n_neg); r = rng.uniform(0.2, 1.0, n_neg)
    nra = pn.ra.values[idx] + r * np.cos(ang) / np.cos(np.radians(pn.dec.values[idx]))
    ndec = np.clip(pn.dec.values[idx] + r * np.sin(ang), -89.9, 89.9)
    nl, nb = galaktik(nra % 360, ndec)
    neg = pd.DataFrame({"alan": [f"neg{i:05d}" for i in range(n_neg)], "tur": "negatif", "ra": nra % 360,
                        "dec": ndec, "taramalar": [",".join(tarama_sec(x, y, z)) for x, y, z in zip(nl, nb, ndec)],
                        "hedef_ad": ""})
    neg = neg[neg.taramalar != ""]
    alanlar = pd.concat([alan, neg], ignore_index=True)
    al, ab = galaktik(alanlar.ra.values, alanlar.dec.values)
    # bolum: galaktik boylamda 15 derecelik dilimler (komsu alanlar ayni bolume duser, sizinti olmaz)
    dilim = (al // 15).astype(int)
    bol = np.array(["egitim"] * 24, dtype=object)
    perm = np.random.default_rng(7).permutation(24)
    bol[perm[:3]] = "test"; bol[perm[3:5]] = "dogrulama"
    alanlar["bolum"] = bol[dilim]
    pn.to_csv(os.path.join(a.out, "pn_katalog.csv"), index=False)
    alanlar.to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    print(f"alan: {len(alan)} PN + {len(neg)} negatif;", alanlar.bolum.value_counts().to_dict())


# ---------------------------------------------------------------- indir
def hips_al(hips, ra, dec, deneme=4):
    import requests
    from astropy.io import fits
    p = {"hips": hips, "width": NPIX, "height": NPIX, "projection": "TAN", "fov": NPIX * PIX / 3600.0,
         "ra": ra, "dec": dec, "format": "fits", "coordsys": "icrs"}
    for k in range(deneme):
        try:
            r = requests.get(API, params=p, timeout=120)
            if r.status_code == 200:
                with fits.open(io.BytesIO(r.content)) as h:
                    return h[0].data.astype(np.float32), h[0].header
            if r.status_code in (400, 404):
                return None, None
        except Exception as e:  # ag hatasi: bekle, tekrar dene
            err = e
        time.sleep(2 * (k + 1))
    return None, None


def bos_mu(x):
    return x is None or not np.isfinite(x).any() or np.nanstd(x) == 0 or np.isfinite(x).mean() < 0.8


def alan_indir(satir, out):
    hedef_dosya = os.path.join(out, "goruntu", satir.alan + ".npz")
    if os.path.exists(hedef_dosya):
        return satir.alan, "var"
    for t in satir.taramalar.split(","):
        kan = []
        hdr = None
        for hips in TARAMALAR[t]:
            x, h = hips_al(hips, satir.ra, satir.dec)
            if bos_mu(x):
                kan = None; break
            kan.append(x); hdr = hdr or h
        if kan:
            from astropy.wcs import WCS
            np.savez_compressed(hedef_dosya, img=np.stack(kan).astype(np.float16),
                                wcs=WCS(hdr).to_header_string(), tarama=t)
            return satir.alan, t
    return satir.alan, "yok"


def indir(a):
    os.makedirs(os.path.join(a.out, "goruntu"), exist_ok=True)
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    sonuc = {}
    with ThreadPoolExecutor(a.isci) as ex:
        for i, (ad, t) in enumerate(ex.map(lambda s: alan_indir(s, a.out), al.itertuples())):
            sonuc[ad] = t
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(al)}", pd.Series(sonuc).value_counts().to_dict(), flush=True)
    eski = dict(zip(al.alan, al.tarama)) if "tarama" in al.columns else {}
    al["tarama"] = [eski.get(k, "yok") if sonuc.get(k) == "var" else sonuc.get(k, eski.get(k, "yok"))
                    for k in al.alan]
    al.to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    print("indirme:", al.tarama.value_counts().to_dict())


# ---------------------------------------------------------------- etiket
def gorunurluk(img, x, y, r):
    """Halka fotometrisi: ic daire ortalamasi - halka medyani, halka gurultusune gore SNR. Her kanal icin."""
    yy, xx = np.mgrid[:img.shape[1], :img.shape[2]]
    d = np.hypot(xx - x, yy - y)
    ic = d <= max(r, 2.5)
    hal = (d >= max(1.5 * r, 6)) & (d <= max(2.5 * r, 12))
    snr = []
    for k in img:
        k = k.astype(np.float32)
        a, h = k[ic & np.isfinite(k)], k[hal & np.isfinite(k)]
        if len(a) < 3 or len(h) < 10:
            snr.append(np.nan); continue
        med = np.median(h); sig = 1.4826 * np.median(np.abs(h - med)) + 1e-12
        v = (a.mean() - med) / sig * np.sqrt(min(len(a), 50))
        snr.append(v if np.isfinite(v) and sig > 1e-6 else np.nan)
    return snr


HA_TARAMA = ("iphas", "vphas")


def ha_fazlasi(img):
    """Halpha - s*r: yildizlar (surekli isinim) siler, salma cizgisi kalir. s, parlak piksellerdeki Ha/r oranindan."""
    ha, r = np.nan_to_num(img[0].astype(np.float32)), np.nan_to_num(img[1].astype(np.float32))
    ha = ha - np.median(ha); r = r - np.median(r)
    sig = 1.4826 * np.median(np.abs(r)) + 1e-9
    m = (r > 20 * sig) & (r < np.percentile(r, 99.99))  # parlak ama doymamis yildiz pikselleri
    s = float(np.sum(ha[m]) / np.sum(r[m])) if m.sum() > 20 else 1.0
    s = s if np.isfinite(s) and s > 0 else 1.0
    return ha - s * r


def kusur_haritasi(img, blok=32, kat=6.0):
    """Mozaik kusuru: 32 px bloklarin medyani (veya gurultusu) alanin geri kalanindan cok farkliysa ya da blok
    sabit/NaN ise isaretle. Donus: blok boyutunda bool dizi (True = kusurlu)."""
    n = img.shape[1] // blok
    kus = np.zeros((n, n), bool)
    for k in img.astype(np.float32):
        b = k[:n * blok, :n * blok].reshape(n, blok, n, blok).swapaxes(1, 2).reshape(n, n, -1)
        nanf = ~np.isfinite(b).all(-1)
        # arka plan seviyesi: bloğun 20. yuzdeligi (parlak PN/yildiz ust kuyrugu etkiler, alt seviyeyi etkilemez)
        med = np.nanpercentile(b, 20, -1); sd = 1.4826 * np.nanmedian(np.abs(b - np.nanmedian(b, -1)[..., None]), -1)
        g = np.nanmedian(med); gm = 1.4826 * np.nanmedian(np.abs(med - g)) + 1e-9
        gs = np.nanmedian(sd)
        kus |= nanf | (sd < 0.05 * gs) | (np.abs(med - g) > kat * gm + 0.5 * gs)
    # tek bir parlak nesne birkac blogu etkileyebilir; mozaik kusuru (serit, basamak, bosluk) genis alandir
    from scipy.ndimage import label
    lab, n_lab = label(kus)
    for i in range(1, n_lab + 1):
        if (lab == i).sum() < 5:
            kus[lab == i] = False
    return kus


def _serit(b, kat=8.0, gen=2):
    """Yatay serit: satir medyani (yildizlardan etkilenmez) 21 satirlik kayan medyandan cok sapan dar satirlar.
    Kayan medyan basamagi (dikdortgen leke kenari) korur, yalniz dar serit yakalanir. Donus: satir bool dizisi."""
    from scipy.ndimage import median_filter, binary_dilation
    fin = np.isfinite(b)
    ok = fin.mean(1) > 0.5
    p = np.where(ok, np.nanmedian(np.where(fin, b, np.nan), 1), np.nan) if ok.any() else np.full(b.shape[0], np.nan)
    if np.isfinite(p).sum() < 50:
        return np.zeros(b.shape[0], bool)
    p = np.where(np.isfinite(p), p, np.nanmedian(p))
    r = p - median_filter(p, 21, mode="nearest")
    sg = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    pix = 1.4826 * np.nanmedian(np.abs(b - np.nanmedian(b)))  # tek piksel gurultusu: cok duzgun alanda asiri hassasligi onler
    m = np.abs(r) > kat * sg + 0.3 * pix
    # serit dardir: 8 satirdan genis sapma serit degil (genis yapi kayan medyana girer zaten)
    return binary_dilation(m, iterations=gen)


def _basamak(ex, seg=64, esik=6.0, min_seg=3):
    """Ha fazlasinda keskin, eksene paralel basamak (kayan pencereli 64 px sutun parcalarinda ayni satirda 1-2 px'te
    olan sicrama), en az min_seg komsu parcada. Gercek bulutsu kenari bu kadar duz ve keskin degildir.
    Donus: [(satir, isaret (+: altta dusuk ustte yuksek), x0, x1), ...]"""
    H, W = ex.shape
    n = W // seg
    q = np.stack([np.nanmedian(ex[:, i * seg:(i + 1) * seg], 1) for i in range(n)], 1)  # (H, n)
    q = np.where(np.isfinite(q), q, np.nanmedian(q))
    d1 = np.diff(q, axis=0)  # q[y+1]-q[y]
    sg = 1.4826 * np.median(np.abs(d1 - np.median(d1, 0)), 0) + 1e-9  # parca basina 1 px fark gurultusu
    kenar = []
    for y in range(6, H - 7):
        ust = q[y + 1:y + 6].mean(0); alt = q[y - 4:y + 1].mean(0)
        ad = ust - alt
        z = ad / sg
        keskin = np.abs(q[y + 1] - q[y]) + np.abs(q[y + 2] - q[y + 1]) > 0.6 * np.abs(ad)  # sicramanin cogu 2 px'te
        for isr in (1, -1):
            m = (isr * z > esik) & keskin
            # en uzun ardisik parca kosusu
            best, cur, bas = 0, 0, 0
            for i, v in enumerate(m):
                cur = cur + 1 if v else 0
                if cur > best:
                    best, bas = cur, i - cur + 1
            if best >= min_seg:
                kenar.append((y, isr, bas * seg, (bas + best) * seg, float(np.median(isr * z[bas:bas + best]))))
    # ayni basamak komsu satirlarda tekrar bulunur: en gucluyu tut
    out = []
    for k in sorted(kenar, key=lambda t: -t[4]):
        if all(abs(k[0] - o[0]) > 3 or k[1] != o[1] for o in out):
            out.append(k)
    return out


def _leke_maskesi(ex, kenarlar):
    """Yatay basamaklardan leke maskesi: yukselen kenar (+) ile ustundeki ilk dusen kenar (-) arasi, ayni x araliginda;
    eslesi yoksa goruntu kenarina kadar."""
    H, W = ex.shape
    m = np.zeros((H, W), bool)
    art = [k for k in kenarlar if k[1] > 0]; dus = [k for k in kenarlar if k[1] < 0]
    kull = set()
    for y, _, x0, x1, _z in art:
        c = [k for k in dus if k[0] > y and min(x1, k[3]) - max(x0, k[2]) >= 64]
        if c:
            k = min(c, key=lambda t: t[0]); kull.add(k[0])
            m[y:k[0] + 2, min(x0, k[2]):max(x1, k[3])] = True
        else:
            m[y:, x0:x1] = True
    for y, _, x0, x1, _z in dus:
        if y not in kull and not any(a[0] < y for a in art):
            m[:y + 2, x0:x1] = True
    return m


def _kayan_nesne(img, yar=8):
    """Kayan nesne (asteroit): Ha, r, i ayri zamanlarda cekildigi icin uc bantta ayri, ayni dogru uzerinde noktalar.
    Eslesi olmayan Ha kaynagi + 4-30 px otede eslesi olmayan r kaynagi + o dogrultuda eslesi olmayan i kaynagi."""
    from scipy.spatial import cKDTree
    H, W = img.shape[1:]
    s = [yildizlar(img[k], n=600) for k in range(3)]
    m = np.zeros((H, W), bool)
    if min(len(t) for t in s) == 0:
        return m, 0
    T = [cKDTree(t) for t in s]
    yalniz = [np.array([len(T[j].query_ball_point(p, 2.0)) == 0 for p in s[k]]) for k, j in ((0, 1), (1, 0), (2, 1))]
    h, r, i = s[0][yalniz[0]], s[1][yalniz[1]], s[2][yalniz[2]]
    if not (len(h) and len(r) and len(i)):
        return m, 0
    n = 0
    tr, ti = cKDTree(r), cKDTree(i)
    yy, xx = np.ogrid[:H, :W]
    for p in h:
        for jr in tr.query_ball_point(p, 30.0):
            v = r[jr] - p; L = np.hypot(*v)
            if L < 4:
                continue
            u = v / L
            for ji in ti.query_ball_point(r[jr], 3.0 * L):
                w = i[ji] - r[jr]; t = w @ u
                if 0.3 * L < t < 3 * L and abs(w[0] * u[1] - w[1] * u[0]) < 3.0:
                    for q in (p, r[jr], i[ji]):
                        m |= (yy - q[0]) ** 2 + (xx - q[1]) ** 2 <= yar ** 2
                    n += 1
                    break
    return m, n


def ek_kusur(img, leke=False, kayan=False):
    """Mozaik kusur haritasinin kacirdigi goruntu hatalari, piksel duzeyinde: (1) dar yatay/dikey serit (her bant),
    (2) Ha'da keskin, eksene paralel kenarli dikdortgen leke (arka plan basamagi), (3) kayan nesne izi.
    (2) ve (3) varsayilan olarak kapali: butun alanlarda denendiginde leke dedektoru zararsiz mozaik basamaklarinda alanin
    yarisini, kayan nesne dedektoru kalabalik alanlarda rastgele cakismalari isaretledi (5713 alanin 3979'u; 1651 A etiketin
    163'u yok sayilacakti). Serit dedektoru de parlak PN'lerden gecen satir/sutunlari isaretledi (14 gercek A etiketi yok
    sayildi, M 1-72, NGC 6881, NGC 7354 gibi) ve testteki hicbir yanlis alarmi gidermedi: KULLANILMIYOR (pn_hazirla --ek-kusur
    verilmezse devre disi). Deneme sonucu: test F1 0.946 -> 0.945.
    Donus: (maske (H, W) bool, sayaclar dict)."""
    img = img.astype(np.float32)
    H, W = img.shape[1:]
    m = np.zeros((H, W), bool)
    n_s = 0
    for b in img:
        rs = _serit(b); cs = _serit(b.T)
        if rs.sum() < 0.3 * H:
            m[rs] = True; n_s += int(rs.any())
        if cs.sum() < 0.3 * W:
            m[:, cs] = True; n_s += int(cs.any())
    ky = kx = []; lm = np.zeros((H, W), bool); n_k = 0
    if leke:
        ex = ha_fazlasi(img)
        ex[~np.isfinite(img[0])] = np.nan
        ky = _basamak(ex); kx = _basamak(ex.T)
        lm = _leke_maskesi(ex, ky) | _leke_maskesi(ex.T, kx).T
        m |= lm
    if kayan:
        km, n_k = _kayan_nesne(img)
        m |= km
    return m, dict(serit=n_s, leke_kenar=len(ky) + len(kx), leke_px=int(lm.sum()), kayan=n_k)


def merkez_bul(ex, x, y, cap, x_kat=None, y_kat=None, min_cap=15.0):
    """Genis (cap >= min_cap px) PN'de etiketi nesnenin sekil merkezine al: konum duzeltmesi en parlak noktaya
    (halkali PN'de cogu zaman kenara) gider. Ha fazlasi (1.5 px yumusatilmis) arka plan + 3 sigma ustundeki
    piksellerden YALNIZ etiketin bulundugu bagli parca alinir (0.75 x cap pencerede); komsu yildiz artiklari ve
    kalabalik alan gurultusu ayri parca oldugu icin merkezi cekmez. Kompakt PN'de parca tepenin kendisidir,
    merkez yerinde kalir. Sonuc etiketten en cok 0.6 x cap uzaklasir. x_kat, y_kat kullanilmaz (uyumluluk icin).
    Donus: (x, y, duzeltildi_mi)."""
    from scipy.ndimage import gaussian_filter, label as bagli
    if not (cap == cap) or cap < min_cap:
        return x, y, False
    sm = gaussian_filter(np.nan_to_num(ex), 1.5)
    bg = np.median(sm); sd = 1.4826 * np.median(np.abs(sm - bg)) + 1e-9
    R = 0.75 * cap
    x0, x1 = int(max(0, x - R)), int(min(ex.shape[1], x + R + 1))
    y0, y1 = int(max(0, y - R)), int(min(ex.shape[0], y + R + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return x, y, False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (sm[y0:y1, x0:x1] > bg + 3 * sd) & (np.hypot(xx - x, yy - y) <= R)
    lab, n = bagli(m)
    if not n:
        return x, y, False
    d = np.where(lab > 0, np.hypot(xx - x, yy - y), np.inf)
    j = np.unravel_index(np.argmin(d), d.shape)
    if d[j] > 3:
        return x, y, False
    p = lab == lab[j]
    cx, cy = float(xx[p].mean()), float(yy[p].mean())
    dd = np.hypot(cx - x, cy - y)
    if dd > 0.6 * cap:
        cx, cy = x + (cx - x) * 0.6 * cap / dd, y + (cy - y) * 0.6 * cap / dd
    return cx, cy, True


def tepe_bul(ex, x, y, r_ara, sig):
    """Katalog konumu cevresinde (r_ara px) duzeltilmis Ha fazlasi tepesi."""
    from scipy.ndimage import gaussian_filter
    sm = gaussian_filter(ex, sig)
    yy, xx = np.mgrid[:ex.shape[0], :ex.shape[1]]
    m = np.hypot(xx - x, yy - y) <= r_ara
    if not m.any():
        return x, y, 0.0
    bg = np.median(sm); sd = 1.4826 * np.median(np.abs(sm - bg)) + 1e-9
    v = np.where(m, sm, -np.inf); j = np.argmax(v)
    return float(xx.flat[j]), float(yy.flat[j]), float((v.flat[j] - bg) / sd)


def cap_olc(ex, x, y, r0, r_max=30.0):
    """Capi bilinmeyen PN icin Ha fazlasi radyal profili: arka plan + 3 sigma ustunde kalan en buyuk yaricap
    (piksel). En az r0, en cok r_max yay saniyesi."""
    yy, xx = np.mgrid[:ex.shape[0], :ex.shape[1]]
    d = np.hypot(xx - x, yy - y)
    hal = (d > r_max / PIX) & (d < 1.5 * r_max / PIX)
    if hal.sum() < 50:
        return r0
    bg = np.median(ex[hal]); sg = 1.4826 * np.median(np.abs(ex[hal] - bg)) + 1e-9
    r_son = r0
    for rr in np.arange(1.0, r_max / PIX, 1.0):
        hk = (d >= rr - 0.5) & (d < rr + 0.5)
        if not hk.any():
            break
        if np.mean(ex[hk]) - bg > 3 * sg / np.sqrt(hk.sum()) * 3:
            r_son = max(r_son, rr)
        elif rr > r_son + 3:
            break
    return float(r_son)


def yildizlar(x, n=150, kenar=16):
    """Parlak nokta kaynaklarin alt piksel konumlari (y, x): 7x7 yerel tepe, > medyan + 8 sigma, en parlak n tanesi."""
    from scipy.ndimage import maximum_filter
    x = x.astype(np.float32)
    fin = np.isfinite(x)
    if fin.mean() < 0.2:
        return np.zeros((0, 2))
    med = np.median(x[fin]); sg = 1.4826 * np.median(np.abs(x[fin] - med)) + 1e-9
    x = np.where(fin, x, med)
    tep = (x == maximum_filter(x, 7)) & (x > med + 8 * sg)
    tep[:kenar] = tep[-kenar:] = False; tep[:, :kenar] = tep[:, -kenar:] = False
    ys, xs = np.nonzero(tep)
    if len(ys) > n:
        o = np.argsort(x[ys, xs])[::-1][:n]; ys, xs = ys[o], xs[o]
    out = []
    for y, xx in zip(ys, xs):
        w = np.clip(x[y - 1:y + 2, xx - 1:xx + 2] - med, 0, None); t = w.sum() + 1e-9
        out.append((y + (w.sum(1) * [-1, 0, 1]).sum() / t, xx + (w.sum(0) * [-1, 0, 1]).sum() / t))
    return np.array(out).reshape(-1, 2)


def bant_kaymasi(img, ref=1, k=0, maxk=40):
    """k kanalinin ref kanalina gore kaymasi (dy, dx), yildiz konumu oylamasiyla: iki kanaldaki parlak yildizlar
    arasindaki tum konum farklarindan en cok tekrar edeni. Bulutsu ya da yaygin Ha yayilimi sonucu bozmaz.
    guc = oy / yildiz sayisi (0-1); guc < 0.3 ya da oy < 8 ise kayma 'belirsiz' sayilir ve [0, 0] doner.
    Yildizlarin en az %30'u kaydirmadan eslesiyorsa alan hizali sayilir."""
    a, b = yildizlar(img[k]), yildizlar(img[ref])
    if len(a) < 8 or len(b) < 8:
        return [0, 0], 0.0
    d = (a[:, None, :] - b[None, :, :]).reshape(-1, 2)
    d = d[(np.abs(d) <= maxk).all(1)]
    if not len(d):
        return [0, 0], 0.0
    m0 = (np.abs(d) <= 1.5).all(1).sum() / min(len(a), len(b))
    if m0 >= 0.3:  # yildizlarin cogu zaten ust uste: hizali (baska bir tekrar eden fark, ornegin satir kusuru, yaniltmasin)
        return [0, 0], float(m0)
    r = np.round(d).astype(int)
    u, c = np.unique(r, axis=0, return_counts=True)
    oy = np.array([c[(np.abs(u - v) <= 1).all(1)].sum() for v in u])
    tepe = u[np.argmax(oy)]
    yak = d[(np.abs(d - tepe) <= 1.5).all(1)]
    sec = np.median(yak, axis=0)
    guc = len(yak) / min(len(a), len(b))
    if guc < 0.3 or len(yak) < 8:
        return [0, 0], float(guc)
    return [int(round(sec[0])), int(round(sec[1]))], float(guc)


def temizle(a):
    """Goruntu kaydini duzelt (yeniden indirmeden): float16 tasmasi (inf) -> kanalin en buyuk sonlu degeri
    (doyma); Ha ve i bantlarini r'ye hizala (<= --hiza-max px); daha buyuk kaymali alanlar 'bozuk' olur."""
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    kay, guc = {}, {}
    n_inf = n_hiza = n_boz = 0
    for s in al[al.tarama.isin(list(TARAMALAR))].itertuples():
        yol = os.path.join(a.out, "goruntu", s.alan + ".npz")
        z = np.load(yol); img = z["img"].astype(np.float32); meta = {k: z[k] for k in z.files if k != "img"}
        ninf = int(np.isinf(img).sum())
        if ninf:
            n_inf += 1
            for k in range(3):
                fin = img[k][np.isfinite(img[k])]
                img[k][np.isinf(img[k])] = fin.max() if len(fin) else np.nan
        kmax = 0; gmin = 1.0
        for k in (0, 2):
            (dy, dx), g_ = bant_kaymasi(img, 1, k); gmin = min(gmin, g_)
            m = max(abs(dy), abs(dx)); kmax = max(kmax, m)
            if 0 < m <= a.hiza_max:
                img[k] = np.roll(img[k], (-dy, -dx), axis=(0, 1))
                if dy:
                    img[k][(slice(-dy, None) if dy > 0 else slice(None, -dy)), :] = np.nan
                if dx:
                    img[k][:, (slice(-dx, None) if dx > 0 else slice(None, -dx))] = np.nan
        if 0 < kmax <= a.hiza_max:
            n_hiza += 1
        if kmax > a.hiza_max:
            n_boz += 1
        kay[s.alan] = kmax; guc[s.alan] = gmin
        if ninf or 0 < kmax <= a.hiza_max:
            np.savez_compressed(yol, img=np.clip(img, -65000, 65000).astype(np.float16), **meta)
    al["bant_kaymasi_px"] = al.alan.map(kay); al["kayma_guc"] = al.alan.map(guc)
    al.loc[al.bant_kaymasi_px > a.hiza_max, "tarama"] = "bozuk"
    al.to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    print(f"temizle: inf duzeltilen {n_inf}, hizalanan {n_hiza}, bozuk (>{a.hiza_max}px) {n_boz} alan")


KARISTIRICI = ["HII", "Em*", "Be*", "WR*", "Sy*", "Sy?", "PN?"]


def zor_negatif(a):
    """PN olmayan Ha kaynaklari (SIMBAD: HII, Em*, Be*, WR*, Sy*) etrafinda yeni alanlar. 'PN?' adaylari alan
    merkezi yapilmaz, yalnizca etiketlenip yok sayilir. Bolum, mevcut alanlarla ayni gokyuzu hucresinden."""
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    yol = os.path.join(a.out, "karistirici.csv")
    if os.path.exists(yol):
        kt = pd.read_csv(yol)
    else:
        q = ("SELECT main_id, ra, dec, otype, galdim_majaxis FROM basic WHERE otype IN ("
             + ",".join(f"'{t}'" for t in KARISTIRICI) + ") AND ra IS NOT NULL")
        kt = tap_sorgu(SIMBAD_TAP, q)
        if kt is None:
            print("karistirici katalogu alinamadi"); return
        _, kb = galaktik(kt.ra.values, kt.dec.values)
        kt = kt[np.abs(kb) < 11].reset_index(drop=True)
        kt.to_csv(yol, index=False)
    print("karistirici katalogu:", len(kt), kt.otype.value_counts().to_dict())
    if (al.tur == "zor").any():
        print("zor negatif alanlar zaten var"); return
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    pn = katalog_oku(a)
    cand = kt[(kt.otype != "PN?") & (pd.to_numeric(kt.galdim_majaxis, errors="coerce").fillna(0) < 1.0)].reset_index(drop=True)
    l, b = galaktik(cand.ra.values, cand.dec.values)
    cand["taramalar"] = [",".join(tarama_sec(x, y, z)) for x, y, z in zip(l, b, cand.dec)]
    cand = cand[cand.taramalar != ""].reset_index(drop=True)
    _, d, _ = SkyCoord(cand.ra.values * u.deg, cand.dec.values * u.deg).match_to_catalog_sky(
        SkyCoord(pn.ra.values * u.deg, pn.dec.values * u.deg))
    cand = cand[d.arcsec > 30].reset_index(drop=True)
    rng = np.random.default_rng(a.tohum + 11)
    secim = []
    for t, g in cand.groupby("otype"):
        secim.append(g.sample(n=min(len(g), a.zor_tur_basina), random_state=a.tohum))
    cand = pd.concat(secim).sample(frac=1, random_state=a.tohum).head(a.zor_sayi).reset_index(drop=True)
    fov = NPIX * PIX / 3600.0
    off = rng.uniform(-0.4, 0.4, size=(len(cand), 2)) * fov
    z = pd.DataFrame({"alan": [f"zor{i:05d}" for i in range(len(cand))], "tur": "zor",
                      "ra": (cand.ra + off[:, 0] / np.cos(np.radians(cand.dec))) % 360,
                      "dec": cand.dec + off[:, 1], "taramalar": cand.taramalar,
                      "hedef_ad": cand.main_id.astype(str) + " [" + cand.otype + "]"})
    # bolum: mevcut alanlarin gokyuzu hucresi -> bolum eslemesi (bolum() ile ayni hucre tanimi)
    def hucre(ra, dec):
        ll, bb = galaktik(np.asarray(ra), np.asarray(dec))
        return (ll // 5).astype(int) * 2 + (bb > 0).astype(int)
    al["_h"] = hucre(al.ra.values, al.dec.values)
    esle = al.groupby("_h").bolum.agg(lambda x: x.mode().iat[0]).to_dict()
    z["bolum"] = [esle.get(h, "egitim") for h in hucre(z.ra.values, z.dec.values)]
    al = pd.concat([al.drop(columns="_h"), z], ignore_index=True)
    al.to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    print("zor negatif alan:", len(z), z.bolum.value_counts().to_dict(),
          cand.otype.value_counts().to_dict())


def cakisma(a):
    """Farkli bolumlerde olup ortusen alan ciftlerinde, sonradan eklenen alani (zor > negatif > pn) digerinin
    bolumune tasi. Boylece ayni piksel iki bolumde bulunmaz."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    c = SkyCoord(al.ra.values * u.deg, al.dec.values * u.deg)
    once = {"pn": 0, "negatif": 1, "zor": 2}
    for tur in range(3):
        i1, i2, _, _ = c.search_around_sky(c, NPIX * PIX * 1.42 * u.arcsec)
        n = 0
        for x, y in zip(i1, i2):
            if x < y and al.bolum[x] != al.bolum[y]:
                tasi, kal = (y, x) if once.get(al.tur[y], 0) >= once.get(al.tur[x], 0) else (x, y)
                al.loc[tasi, "bolum"] = al.bolum[kal]; n += 1
        if not n:
            break
    al.to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    print("cakisma: tasinan alan", n, "| bolum:", al.bolum.value_counts().to_dict())


def karistirici_etiket(a):
    """Tum alanlarda PN olmayan Ha kaynaklarini ayri bir etiket dosyasina yaz (sinif 'karistirici'; 'PN?' ->
    'pn_aday', yok sayilir). Gorunurluk PN'lerle ayni olcutle; model degerlendirmesinde yanlis alarm testi icin."""
    from astropy.io.fits import Header
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    yol = os.path.join(a.out, "karistirici.csv")
    if not os.path.exists(yol):
        print("karistirici.csv yok"); return
    kt = pd.read_csv(yol)
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    al = al[al.tarama.isin(list(HA_TARAMA))].reset_index(drop=True)
    ck = SkyCoord(kt.ra.values * u.deg, kt.dec.values * u.deg)
    ca = SkyCoord(al.ra.values * u.deg, al.dec.values * u.deg)
    ik, ia, _, _ = ca.search_around_sky(ck, NPIX * PIX * 0.75 * u.arcsec)
    satir = []
    for i in np.unique(ia):
        s = al.iloc[i]
        z = np.load(os.path.join(a.out, "goruntu", s.alan + ".npz"))
        img = z["img"].astype(np.float32); img = np.where(np.isfinite(img), img, np.nan)
        w = WCS(Header.fromstring(str(z["wcs"]))); ex = ha_fazlasi(img)
        for k in ik[ia == i]:
            x0, y0 = (float(v) for v in w.world_to_pixel(ck[k]))
            if not (4 < x0 < NPIX - 4 and 4 < y0 < NPIX - 4):
                continue
            xt, yt, tsnr = tepe_bul(ex, x0, y0, a.konum_ara_iyi / PIX, 1.5)
            x, y = (xt, yt) if tsnr >= a.tepe_esik else (x0, y0)
            sn = gorunurluk(ex[None], x, y, 3)[0]
            satir.append({"alan": s.alan, "bolum": s.bolum, "tarama": s.tarama, "ad": kt.main_id[k],
                          "otype": kt.otype[k], "sinif": "pn_aday" if kt.otype[k] == "PN?" else "karistirici",
                          "x": round(x, 2), "y": round(y, 2), "snr": sn})
    K = pd.DataFrame(satir)
    K["katman"] = np.where(K.snr >= a.esik_a, "A", np.where((K.snr >= a.esik_b) | K.snr.isna(), "B", "C"))
    K.to_csv(os.path.join(a.out, "etiketler_karistirici.csv"), index=False)
    print("karistirici etiket:", len(K))
    print(K.groupby(["bolum", "sinif", "katman"]).size().unstack(fill_value=0))


def yinelenen_birlestir(e, min_px=4.0, oran=0.3):
    """Ayni alanda ayni nesneye dusen etiketleri birlestir (katalogda iki adla kayitli PN; konum duzeltmesi ikisini
    de ayni Ha tepesine tasir). Sira: A > B > C, sonra Acker konumu olan, sonra yuksek SNR. Uzaklik esigi
    max(min_px, oran x cap). Donus: (temiz tablo, atilan satir sayisi)."""
    if not len(e):
        return e, 0
    sira = {"A": 0, "B": 1, "C": 2}
    e = e.assign(_k=e.katman.map(sira).fillna(3), _s=-e.snr.fillna(-1)).sort_values(["alan", "_k", "_s"])
    tut = []
    for _, g in e.groupby("alan", sort=False):
        xs, ys, rs = [], [], []
        for i, r in zip(g.index, g.itertuples()):
            rad = max(min_px, oran * (r.cap_px if r.cap_px == r.cap_px else 0))
            if any(np.hypot(r.x - x, r.y - y) < max(rad, rr) for x, y, rr in zip(xs, ys, rs)):
                continue
            tut.append(i); xs.append(r.x); ys.append(r.y); rs.append(rad)
    out = e.loc[tut].drop(columns=["_k", "_s"]).sort_index()
    return out, len(e) - len(out)


def etiket(a):
    from astropy.io.fits import Header
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    tum = katalog_oku(a)  # alana dusen diger (orneklenmemis) PN'ler de etiketlensin
    tum["cap_px"] = np.maximum(tum.cap, MIN_DIAM) / PIX
    tc = SkyCoord(tum.ra.values * u.deg, tum.dec.values * u.deg)
    r_ara = a.konum_ara / PIX
    satirlar, alan_kusur = [], {}
    for s in al[al.tarama.isin(list(TARAMALAR))].itertuples():
        z = np.load(os.path.join(a.out, "goruntu", s.alan + ".npz"))
        img = z["img"].astype(np.float32); w = WCS(Header.fromstring(str(z["wcs"])))
        img = np.where(np.isfinite(img), img, np.nan)
        kus = kusur_haritasi(img); alan_kusur[s.alan] = float(kus.mean())
        np.save(os.path.join(a.out, "goruntu", s.alan + "_kusur.npy"), kus)
        ha = s.tarama in HA_TARAMA
        ex = ha_fazlasi(img) if ha else None
        merkez = SkyCoord(s.ra * u.deg, s.dec * u.deg)
        yakin = np.where(tc.separation(merkez).arcsec < NPIX * PIX * 0.75)[0]
        for j in yakin:
            x0, y0 = (float(v) for v in w.world_to_pixel(tc[j]))
            r = tum.cap_px[j] / 2
            if not (-r < x0 < NPIX + r and -r < y0 < NPIX + r):
                continue
            x, y, kayma = x0, y0, 0.0
            cap_bilinmiyor = tum.cap[j] <= 0
            r_sn = np.nan
            if ha:
                kk = tum.konum_kaynagi[j]
                ara = (a.konum_ara_iyi / PIX) if kk in ("simbad", "gaia_cs", "hash") else r_ara
                xt, yt, tsnr = tepe_bul(ex, x0, y0, max(ara, 0.5 * r), max(r / 2, 1.5))
                tb = kus[int(np.clip(yt // 32, 0, kus.shape[0] - 1)), int(np.clip(xt // 32, 0, kus.shape[1] - 1))]
                if tsnr >= a.tepe_esik and not tb:
                    x, y, kayma = xt, yt, float(np.hypot(xt - x0, yt - y0) * PIX)
                sn = gorunurluk(ex[None], x, y, r)[0]
                if not np.isfinite(sn):  # doymus/parlak cekirdek: Ha bandinin kendisine bak
                    sn = gorunurluk(img[0:1], x, y, r)[0]
                if cap_bilinmiyor and np.isfinite(sn) and sn >= a.esik_b:
                    r = cap_olc(ex, x, y, r)
                    sn2 = gorunurluk(ex[None], x, y, r)[0]
                    sn = sn2 if np.isfinite(sn2) else sn
                r_sn = gorunurluk(img[1:2], x, y, max(r, 2.5))[0]
            else:  # PS1: Halpha yok, r bandi (yildiz karisabilir; guven dusuk)
                sn = gorunurluk(img[1:2], x, y, r)[0]
            bi, bj = int(np.clip(y // 32, 0, kus.shape[0] - 1)), int(np.clip(x // 32, 0, kus.shape[1] - 1))
            satirlar.append({"alan": s.alan, "bolum": s.bolum, "tarama": s.tarama, "ad": tum.ad[j],
                             "durum": tum.durum[j], "konum_kaynagi": tum.konum_kaynagi[j], "x_kat": round(x0, 2), "y_kat": round(y0, 2),
                             "x": round(x, 2), "y": round(y, 2), "kayma_yaysn": round(kayma, 2),
                             "cap_px": round(float(2 * r), 2), "cap_olculdu": bool(cap_bilinmiyor and ha),
                             "snr": sn, "r_snr": r_sn, "ha_puani": ha,
                             "kusurlu": bool(kus[bi, bj]),
                             "kenar": not (r < x < NPIX - r and r < y < NPIX - r)})
    e = pd.DataFrame(satirlar)
    e["katman"] = np.where(e.snr >= a.esik_a, "A", np.where((e.snr >= a.esik_b) | e.snr.isna(), "B", "C"))
    e.loc[(e.kenar | e.kusurlu) & (e.katman == "A"), "katman"] = "B"  # kenardan tasan / kusurlu blok: yoksay
    e.loc[~e.ha_puani & (e.katman == "A"), "katman"] = "B"  # Halpha'siz PS1 etiketi dogrulanamaz: yoksay
    # supheli: katalogdan capindan ve 3"'den fazla kaymis -> baska nesneye kaymis olabilir
    e["buyuk_kayma"] = (e.kayma_yaysn > 3) & (e.kayma_yaysn > e.cap_px * PIX)
    # supheli: r bandinda cok parlak, Ha fazlasi gorece zayif -> yildiz olabilir
    e["yildiz_supheli"] = (e.r_snr > 50) & (e.snr / e.r_snr.clip(lower=1) < 0.3)
    e.loc[(e.buyuk_kayma | e.yildiz_supheli) & (e.katman == "A"), "katman"] = "B"
    e["b_nedeni"] = np.where(e.katman != "B", "", np.where(e.snr < a.esik_a, "snr",
                             np.where(~e.ha_puani, "ps1", np.where(e.kenar, "kenar", np.where(
                                 e.kusurlu, "kusur", np.where(e.buyuk_kayma, "buyuk_kayma", "yildiz_supheli"))))))
    e, n_yin = yinelenen_birlestir(e, oran=0.5)
    print(f"ayni nesneye dusen yinelenen etiket atildi: {n_yin}")
    print("B nedeni:", e[e.katman == "B"].b_nedeni.value_counts().to_dict())
    e.to_csv(os.path.join(a.out, "etiketler.csv"), index=False)
    al["kusur_orani"] = al.alan.map(alan_kusur)
    al.to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    print("etiket:", len(e), e.katman.value_counts().to_dict())
    print(e.groupby(["tarama", "katman"]).size().unstack(fill_value=0))
    print("katman x konum kaynagi:\n", e[e.ha_puani].groupby(["konum_kaynagi", "katman"]).size().unstack(fill_value=0))
    k = e[e.kayma_yaysn > 0]
    print(f"konum duzeltilen: {len(k)} / {len(e)}, medyan kayma {k.kayma_yaysn.median():.1f}\"")
    print("kusurlu alan (>%10 blok):", int((al.kusur_orani > 0.1).sum()), "/", int(al.kusur_orani.notna().sum()))


# ---------------------------------------------------------------- bolum
def bolum(a):
    """Bolumleri goruntuleri yeniden indirmeden yeniden kur: gokyuzu hucreleri (5 derece boylam x enlem isareti)
    rastgele sirayla teste eklenir, testte en az --test-hedef A katmanli PN olana kadar; sonra dogrulamaya."""
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    e = pd.read_csv(os.path.join(a.out, "etiketler.csv"))
    l, b = galaktik(al.ra.values, al.dec.values)
    # hucre: 5 derece boylam x galaktik enlem isareti (72 x 2). Bulge cok yogun; kucuk hucre test hedefini asmayi onler
    al["dilim"] = (l // 5).astype(int) * 2 + (b > 0).astype(int)
    e["dilim"] = e.alan.map(dict(zip(al.alan, al.dilim)))
    a_say = e[e.katman == "A"].groupby("dilim").size()
    sira = [d for d in np.random.default_rng(7).permutation(144) if a_say.get(d, 0) > 0]
    bol = {d: "egitim" for d in range(144)}
    for hedef_ad, hedef_n in (("test", a.test_hedef), ("dogrulama", a.dogrulama_hedef)):
        n = 0
        for d in list(sira):
            if n >= hedef_n:
                break
            if n + a_say[d] > 1.25 * hedef_n:  # hedefi cok asacak yogun hucreyi atla
                continue
            bol[d] = hedef_ad; n += int(a_say[d]); sira.remove(d)
    al["bolum"] = al.dilim.map(bol); e["bolum"] = e.dilim.map(bol)
    al.drop(columns="dilim").to_csv(os.path.join(a.out, "hedefler.csv"), index=False)
    e.drop(columns="dilim").to_csv(os.path.join(a.out, "etiketler.csv"), index=False)
    print("hucre sayisi:", {k: sum(v == k for v in bol.values()) for k in ("test", "dogrulama")})
    print("bolum x katman:\n", e.groupby(["bolum", "katman"]).size().unstack(fill_value=0))
    print("alan bolum:", al.bolum.value_counts().to_dict())


# ---------------------------------------------------------------- onizle
def rgb(img):
    out = []
    for k in img:  # R=Halpha (PS1: g), G=r, B=i
        k = np.nan_to_num(k.astype(np.float32))
        lo, hi = np.percentile(k, [5, 99.7])
        out.append(np.clip(np.arcsinh((k - lo) / (hi - lo + 1e-9) * 10) / np.arcsinh(10), 0, 1))
    return np.stack(out, -1)


def onizle(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    al = pd.read_csv(os.path.join(a.out, "hedefler.csv"))
    e = pd.read_csv(os.path.join(a.out, "etiketler.csv"))
    od = os.path.join(a.out, "onizleme"); os.makedirs(od, exist_ok=True)
    renk = {"A": "lime", "B": "yellow", "C": "red"}
    ok = al[al.tarama.isin(list(TARAMALAR))]
    rng = np.random.default_rng(1)
    gruplar = {"A": ok[ok.alan.isin(e[e.katman == "A"].alan)], "B": ok[ok.alan.isin(e[e.katman == "B"].alan)],
               "C": ok[ok.alan.isin(e[e.katman == "C"].alan)], "negatif": ok[ok.tur == "negatif"]}
    kp_ = os.path.join(a.out, "etiketler_karistirici.csv")
    K = pd.read_csv(kp_) if os.path.exists(kp_) else pd.DataFrame(columns=["alan", "x", "y", "katman", "otype", "snr"])
    if (ok.tur == "zor").any():
        gruplar["zor_negatif"] = ok[(ok.tur == "zor") & ok.alan.isin(K[K.katman == "A"].alan)]
    for g, df in gruplar.items():
        sec = df.sample(n=min(16, len(df)), random_state=1) if len(df) else df
        if not len(sec):
            continue
        fig, ax = plt.subplots(4, 4, figsize=(16, 16.8))
        for axi in ax.flat:
            axi.axis("off")
        for axi, s in zip(ax.flat, sec.itertuples()):
            img = np.load(os.path.join(a.out, "goruntu", s.alan + ".npz"))["img"]
            axi.imshow(rgb(img), origin="lower")
            kp = os.path.join(a.out, "goruntu", s.alan + "_kusur.npy")
            if os.path.exists(kp):
                for (bi, bj) in np.argwhere(np.load(kp)):
                    axi.add_patch(plt.Rectangle((bj * 32, bi * 32), 32, 32, fill=False, hatch="//",
                                                color="magenta", lw=0.3, alpha=0.6))
            for t in e[e.alan == s.alan].itertuples():
                if getattr(t, "kayma_yaysn", 0) > 0:
                    axi.plot([t.x_kat, t.x], [t.y_kat, t.y], color="white", lw=0.8)
                    axi.plot([t.x_kat], [t.y_kat], "x", color="white", ms=4)
                axi.add_patch(plt.Circle((t.x, t.y), max(t.cap_px / 2, 4) + 4, fill=False,
                                         color=renk[t.katman], lw=1.5))
                axi.text(t.x, t.y + t.cap_px / 2 + 10, f"{t.ad} SNR {t.snr:.0f}", color=renk[t.katman],
                         fontsize=7, ha="center")
            for t in K[K.alan == s.alan].itertuples():
                axi.add_patch(plt.Rectangle((t.x - 8, t.y - 8), 16, 16, fill=False,
                                            color="cyan" if t.katman == "A" else "gray", lw=1.2))
                axi.text(t.x, t.y - 16, f"{t.otype} {t.snr:.0f}", color="cyan", fontsize=6, ha="center")
            axi.set_title(f"{s.alan} [{s.tarama}] {s.bolum}", fontsize=9)
        fig.suptitle(f"PN pilotu - {g} ({len(df)} alan) | yesil=A gorunur, sari=B sinirda/kenar, kirmizi=C "
                     f"gorunmez | camgobegi kare=PN olmayan Ha kaynagi | x=katalog konumu, cizgi=duzeltme, mor tarama=mozaik kusuru | R=Ha (PS1'de g), G=r, B=i | {NPIX}px x {PIX}\"", fontsize=12)
        fig.tight_layout(); fig.savefig(os.path.join(od, f"ornek_{g}.jpg"), dpi=70); plt.close(fig)
    # SNR dagilimi
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for t, d in e.groupby("tarama"):
        axs[0].hist(np.log10(np.clip(d.snr.replace([np.inf, -np.inf], np.nan).dropna(), 0.1, 1e5)), bins=40, alpha=0.5, label=t)
    axs[0].axvline(np.log10(a.esik_a), c="g"); axs[0].axvline(np.log10(a.esik_b), c="orange")
    axs[0].set_xlabel("log10 SNR"); axs[0].legend(); axs[0].set_title("Gorunurluk puani")
    axs[1].hist(np.log10(e.cap_px * PIX), bins=40); axs[1].set_xlabel("log10 cap (\")"); axs[1].set_title("PN capi")
    fig.tight_layout(); fig.savefig(os.path.join(od, "dagilim.jpg"), dpi=80); plt.close(fig)
    ozet = {"alan": int(len(ok)), "pn_alan": int((ok.tur == "pn").sum()), "negatif_alan": int((ok.tur == "negatif").sum()),
            "indirilemeyen": int((~al.tarama.isin(list(TARAMALAR))).sum()),
            "tarama": ok.tarama.value_counts().to_dict(), "etiket": int(len(e)),
            "katman": e.katman.value_counts().to_dict(),
            "bolum_katman": {k: v for k, v in e.groupby("bolum").katman.value_counts().unstack(fill_value=0).T.to_dict().items()},
            "esik": {"A": a.esik_a, "B": a.esik_b},
            "konum_duzeltilen": int((e.kayma_yaysn > 0).sum()), "medyan_kayma_yaysn": float(e[e.kayma_yaysn > 0].kayma_yaysn.median()),
            "kusurlu_etiket": int(e.kusurlu.sum()), "kusurlu_alan": int((al.kusur_orani > 0.1).sum()),
            "b_nedeni": e[e.katman == "B"].b_nedeni.value_counts().to_dict() if "b_nedeni" in e else {},
            "karistirici_katman": K.groupby(["bolum", "katman"]).size().unstack(fill_value=0).to_dict() if len(K) else {},
            "zor_alan": int((ok.tur == "zor").sum()), "bozuk_alan": int((al.tarama == "bozuk").sum()),
            "not": "Merkez onyargisi: egitimde rastgele kirpma (512 -> 384, PN kesitin her yerine dusebilir) kullanilmali.", "piksel": PIX, "boyut": NPIX}
    json.dump(ozet, open(os.path.join(a.out, "ozet.json"), "w"), indent=1, default=int)
    print(json.dumps(ozet, indent=1, default=int))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("adim", choices=["hedef", "indir", "temizle", "zor_negatif", "cakisma", "etiket", "karistirici_etiket", "bolum", "onizle", "hepsi"])
    p.add_argument("--acker", required=True)
    p.add_argument("--hash", help="HASH PN disa aktarim CSV'si (istege bagli)")
    p.add_argument("--out", required=True)
    p.add_argument("--sinir", type=int, default=0, help="pilot icin en fazla PN sayisi (0 = hepsi)")
    p.add_argument("--negatif-oran", type=float, default=1.0)
    p.add_argument("--isci", type=int, default=8)
    p.add_argument("--esik-a", type=float, default=5.0)
    p.add_argument("--esik-b", type=float, default=2.0)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--konum-ara", type=float, default=20.0, help="katalog konumu duzeltme yaricapi (\")")
    p.add_argument("--tepe-esik", type=float, default=5.0, help="duzeltme icin en dusuk Ha tepe SNR'si")
    p.add_argument("--konum-guncelle", action="store_true",
                   help="konumlari Gaia merkez yildizi (Chornay & Walton 2021) + SIMBAD ile iyilestir")
    p.add_argument("--hiza-max", type=int, default=10, help="temizle: bu kadar piksele kadar bant kaymasi hizalanir")
    p.add_argument("--zor-sayi", type=int, default=1500, help="zor negatif alan sayisi")
    p.add_argument("--zor-tur-basina", type=int, default=450)
    p.add_argument("--test-hedef", type=int, default=320, help="bolum adimi: testte en az bu kadar A katmanli PN")
    p.add_argument("--dogrulama-hedef", type=int, default=200)
    p.add_argument("--simbad-pn", action="store_true", help="SIMBAD'daki tum PN'leri kataloga ekle")
    p.add_argument("--konum-ara-iyi", type=float, default=6.0,
                   help="SIMBAD/Gaia/HASH konumlu PN'ler icin duzeltme yaricapi (\")")
    p.add_argument("--ps1-yok", action="store_true", help="Pan-STARRS yedegini kullanma (yalnizca Halpha taramalari)")
    a = p.parse_args()
    global PS1_KULLAN
    PS1_KULLAN = not a.ps1_yok
    for ad in (["hedef", "indir", "etiket", "onizle"] if a.adim == "hepsi" else [a.adim]):
        print(f"== {ad}", flush=True)
        globals()[ad](a)


if __name__ == "__main__":
    main()
