"""PN veri seti ezber/sizinti denetimi. Goruntu indirmez; pn_pilot.py ciktisi uzerinde calisir.

Kontroller:
  1  bolumler arasi alan cakismasi (ayni piksellerin egitim ve testte olmasi)
  2  ayni PN'nin birden fazla bolumde etiketlenmesi
  3  yinelenen etiket (5" icinde iki farkli ad) ve yinelenen goruntu (piksel ozeti)
  4  konum onyargisi: etiketlerin kesit merkezine yigilmasi
  5  kisa yol testi: yalnizca genel goruntu istatistiklerinden (medyan, gurultu, yuzdelikler, kusur, tarama)
     "bu alanda PN var mi" tahmin edilebiliyor mu? (egitimde ogren, testte AUC; 0.5 = kisa yol yok)
  6  tarama karistiricisi: IPHAS/VPHAS oranlari bolum ve sinif arasinda
  7  Halpha yayan PN olmayan nesneler (SIMBAD: PN?, Sy*, HII, Em*, Be*, WR*): negatif ve PN alanlarinda kac tane,
     kaci PN kadar "gorunur" (Ha fazlasi SNR >= 5). Bunlar yoksa model "her Ha noktasi PN" diye ezberler.
  8  goruntu kalitesi: float16 tasmasi (inf), NaN, bos kanal, Ha-r bant kaymasi, kusur, gurultu aykirilari
  9  etiket kalitesi: cap bilinmeyen, buyuk konum kaymasi, yalniz SIMBAD'da olan PN, yildiza dusen A etiketi
Kullanim: python data/pn_denetim.py --veri <pn_pilot klasoru> --goruntu <goruntu klasoru>
"""
import argparse, hashlib, json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pn_pilot as P  # noqa: E402

KARISTIRICI_TURLER = ["PN?", "Sy*", "Sy?", "HII", "Em*", "Be*", "WR*"]


def alan_ozellik(z, kus):
    img = z["img"].astype(np.float32)
    f = {}
    for k, ad in enumerate(["k0", "k1", "k2"]):
        x = img[k][np.isfinite(img[k])]
        if not len(x):
            x = np.zeros(1)
        med = np.median(x)
        f.update({f"{ad}_med": med, f"{ad}_mad": np.median(np.abs(x - med)),
                  f"{ad}_p1": np.percentile(x, 1) - med, f"{ad}_p99": np.percentile(x, 99) - med,
                  f"{ad}_p999": np.percentile(x, 99.9) - med, f"{ad}_nan": 1 - np.isfinite(img[k]).mean()})
    f["kusur"] = float(kus.mean()) if kus is not None else 0.0
    raw = z["img"]
    f["inf_piksel"] = int(np.isinf(raw).sum())  # float16 tasmasi (>65504)
    f["nan_piksel"] = int(np.isnan(raw).sum())
    f["bos_kanal"] = int(sum(np.nanstd(img[k]) == 0 for k in range(3)))
    # bant hizasi: Ha ve r arasinda capraz korelasyonla kayma (piksel)
    try:
        a0 = np.nan_to_num(img[0]); a1 = np.nan_to_num(img[1])
        a0 = np.clip(a0 - np.percentile(a0, 99.5), 0, None); a1 = np.clip(a1 - np.percentile(a1, 99.5), 0, None)  # yalniz yildizlar
        c = 128
        A_ = np.fft.fft2(a0[c:-c, c:-c]); B_ = np.fft.fft2(a1[c:-c, c:-c])
        xc = np.fft.ifft2(A_ * np.conj(B_)).real
        j = np.unravel_index(np.argmax(xc), xc.shape)
        sh = [(v if v < n / 2 else v - n) for v, n in zip(j, xc.shape)]
        f["bant_kaymasi_px"] = float(np.hypot(*sh))
    except Exception:
        f["bant_kaymasi_px"] = np.nan
    # yildiz sayisi: r bandinda 5 sigma ustu yerel tepeler (3x3 maksimum)
    try:
        from scipy.ndimage import maximum_filter
        r = np.nan_to_num(img[1]); med = np.median(r); sg = 1.4826 * np.median(np.abs(r - med)) + 1e-9
        tep = (r == maximum_filter(r, 5)) & (r > med + 5 * sg)
        f["yildiz_sayisi"] = int(tep.sum())
        f["derinlik_5sigma"] = float(sg)  # gurultu seviyesi; sig alanlar yuksek
    except Exception:
        f["yildiz_sayisi"] = -1
    # doyma: en parlak piksellerin duz tepe yapmasi (ayni degerden cok piksel)
    k1 = img[1][np.isfinite(img[1])]
    tepe = np.max(k1) if len(k1) else 0
    f["doymus_piksel"] = int((k1 >= tepe * 0.999).sum()) if tepe > 0 else 0
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True)
    p.add_argument("--goruntu", required=True)
    a = p.parse_args()
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    al = pd.read_csv(os.path.join(a.veri, "hedefler.csv"))
    al = al[al.tarama.isin(["iphas", "vphas"])].reset_index(drop=True)
    e = pd.read_csv(os.path.join(a.veri, "etiketler.csv"))
    R = {}
    fov = P.NPIX * P.PIX  # yay saniyesi

    # 1 alan cakismasi
    c = SkyCoord(al.ra.values * u.deg, al.dec.values * u.deg)
    i1, i2, d, _ = c.search_around_sky(c, fov * u.arcsec)
    m = i1 < i2
    i1, i2, d = i1[m], i2[m], d.arcsec[m]
    farkli = al.bolum.values[i1] != al.bolum.values[i2]
    ortusme = np.clip(1 - d / fov, 0, 1) ** 2  # kabaca ortak alan orani
    R["1_cakisan_alan_cifti_bolumler_arasi"] = int(farkli.sum())
    R["1_cakisan_cift_ortusme_ort"] = float(ortusme[farkli].mean()) if farkli.any() else 0.0
    cak = set(i1[farkli]) | set(i2[farkli])
    R["1_cakismali_test_alani"] = int(sum(al.bolum[i] == "test" for i in cak))
    R["1_test_alani"] = int((al.bolum == "test").sum())

    # 2 ayni PN birden fazla bolumde
    nb = e.groupby("ad").bolum.nunique()
    R["2_birden_fazla_bolumde_PN"] = int((nb > 1).sum())
    R["2_bunlarin_testte_A_etiketi"] = int(e[(e.ad.isin(nb[nb > 1].index)) & (e.bolum == "test") & (e.katman == "A")].ad.nunique())

    # 3 yinelenen etiket ve goruntu
    uniq = e.drop_duplicates("ad")
    if "x" in e.columns:
        ce = SkyCoord(uniq.merge(al[["alan", "ra", "dec"]], on="alan").ra.values * u.deg,
                      uniq.merge(al[["alan", "ra", "dec"]], on="alan").dec.values * u.deg)
    pn = P.katalog_oku(argparse.Namespace(acker=os.path.join(os.path.dirname(P.__file__), "katalog_v3", "acker_pn.csv"),
                                          hash=None, out=a.veri, simbad_pn=True, konum_guncelle=False))
    cp = SkyCoord(pn.ra.values * u.deg, pn.dec.values * u.deg)
    j1, j2, dd, _ = cp.search_around_sky(cp, 5 * u.arcsec)
    mm = j1 < j2
    R["3_katalogda_5yaysn_icinde_cift_PN"] = int(mm.sum())
    R["3_ornek_ciftler"] = [f"{pn.ad[x]} ~ {pn.ad[y]}" for x, y in list(zip(j1[mm], j2[mm]))[:8]]

    ozellik, ozet_h = [], {}
    kar_sonuc = []
    # 7 icin karistirici katalog
    kt = None
    try:
        q = ("SELECT main_id, ra, dec, otype FROM basic WHERE otype IN ("
             + ",".join(f"'{t}'" for t in KARISTIRICI_TURLER) + ") AND ra IS NOT NULL")
        kt = P.tap_sorgu(P.SIMBAD_TAP, q)
        if kt is not None:
            _, kb = P.galaktik(kt.ra.values, kt.dec.values)
            kt = kt[np.abs(kb) < 11].reset_index(drop=True)
            print("SIMBAD karistirici (|b|<11):", len(kt), kt.otype.value_counts().to_dict(), flush=True)
    except Exception as ex:
        print("karistirici sorgusu olmadi:", repr(ex)[:200])
    if kt is not None:
        ck = SkyCoord(kt.ra.values * u.deg, kt.dec.values * u.deg)
        ia, ik, _, _ = c.search_around_sky(ck, fov * 0.71 * u.arcsec)  # ia: karistirici, ik: alan
        alan_kar = pd.DataFrame({"k": ia, "alan_i": ik})
    from astropy.io.fits import Header
    from astropy.wcs import WCS
    for i, s in enumerate(al.itertuples()):
        yol = os.path.join(a.goruntu, s.alan + ".npz")
        if not os.path.exists(yol):
            continue
        z = np.load(yol)
        kp = os.path.join(a.goruntu, s.alan + "_kusur.npy")
        kus = np.load(kp) if os.path.exists(kp) else P.kusur_haritasi(z["img"].astype(np.float32))
        f = alan_ozellik(z, kus); f.update({"alan": s.alan, "tur": s.tur, "bolum": s.bolum, "tarama": s.tarama})
        ozellik.append(f)
        h = hashlib.md5(z["img"][:, ::8, ::8].tobytes()).hexdigest()
        ozet_h.setdefault(h, []).append(s.alan)
        if kt is not None:
            ks = alan_kar.k[alan_kar.alan_i == i].values
            if len(ks):
                img = z["img"].astype(np.float32); w = WCS(Header.fromstring(str(z["wcs"])))
                ex = P.ha_fazlasi(img)
                for k in ks:
                    x, y = (float(v) for v in w.world_to_pixel(ck[k]))
                    if not (8 < x < P.NPIX - 8 and 8 < y < P.NPIX - 8):
                        continue
                    xt, yt, _ = P.tepe_bul(ex, x, y, 6 / P.PIX, 1.5)
                    sn = P.gorunurluk(ex[None], xt, yt, 3)[0]
                    kar_sonuc.append({"alan": s.alan, "tur": s.tur, "bolum": s.bolum, "otype": kt.otype[k],
                                      "ad": kt.main_id[k], "snr": sn})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(al)}", flush=True)
    F = pd.DataFrame(ozellik)
    R["3_yinelenen_goruntu_grubu"] = int(sum(len(v) > 1 for v in ozet_h.values()))

    # 4 konum onyargisi
    A = e[e.katman == "A"]
    dx = (A.x - P.NPIX / 2) / (P.NPIX / 2); dy = (A.y - P.NPIX / 2) / (P.NPIX / 2)
    R["4_A_etiketi_merkez_%50_kutuda"] = float(((dx.abs() < 0.5) & (dy.abs() < 0.5)).mean())
    R["4_duzgun_dagilimda_beklenen"] = 0.25
    R["4_negatif_alanda_etiket"] = int(e[e.alan.str.startswith("neg")].shape[0])

    # 5 kisa yol testi
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
        F["pn_var"] = F.alan.isin(A.alan).astype(int)
        X = pd.get_dummies(F.drop(columns=["alan", "tur", "bolum", "pn_var"]), columns=["tarama"]).astype(float)
        tr, te = F.bolum == "egitim", F.bolum == "test"
        for hedef, yv in (("PN_alani_mi", (F.tur == "pn").astype(int)), ("A_etiketli_mi", F.pn_var)):
            mdl = GradientBoostingClassifier(n_estimators=200, max_depth=3).fit(X[tr], yv[tr])
            auc = roc_auc_score(yv[te], mdl.predict_proba(X[te])[:, 1])
            R[f"5_kisa_yol_AUC_{hedef}"] = round(float(auc), 3)
            imp = pd.Series(mdl.feature_importances_, X.columns).sort_values(ascending=False).head(5)
            R[f"5_en_etkili_ozellik_{hedef}"] = {k: round(float(v), 3) for k, v in imp.items()}
    except Exception as ex:
        R["5_hata"] = repr(ex)[:200]

    # 6 tarama karistiricisi
    R["6_PN_alani_orani_taramaya_gore"] = F.groupby("tarama").apply(lambda d: round(float((d.tur == "pn").mean()), 3)).to_dict()
    R["6_A_orani_taramaya_gore"] = e.groupby("tarama").apply(lambda d: round(float((d.katman == "A").mean()), 3)).to_dict()
    R["6_bolum_x_tarama_alan"] = F.groupby(["bolum", "tarama"]).size().unstack(fill_value=0).to_dict()

    # 7 Ha yayan PN olmayan nesneler
    if kar_sonuc:
        K = pd.DataFrame(kar_sonuc)
        K["gorunur"] = K.snr >= 5
        R["7_karistirici_toplam_alan_icinde"] = int(len(K))
        R["7_gorunur_karistirici_(SNR>=5)"] = int(K.gorunur.sum())
        R["7_gorunur_karistirici_turu"] = K[K.gorunur].otype.value_counts().to_dict()
        R["7_gorunur_karistirici_negatif_alanda"] = int(K[K.gorunur & (K.tur == "negatif")].shape[0])
        R["7_gorunur_karistirici_testte"] = int(K[K.gorunur & (K.bolum == "test")].shape[0])
        R["7_negatif_alan_orani_gorunur_karistiricili"] = round(float(
            K[K.gorunur & (K.tur == "negatif")].alan.nunique() / max(1, (F.tur == "negatif").sum())), 4)
        K.to_csv(os.path.join(a.veri, "karistiricilar.csv"), index=False)
    # 8 goruntu kalitesi
    R["8_inf_iceren_alan"] = int((F.inf_piksel > 0).sum())
    R["8_nan_iceren_alan_(>%1)"] = int((F.nan_piksel > 0.01 * 3 * P.NPIX ** 2).sum())
    R["8_bos_kanalli_alan"] = int((F.bos_kanal > 0).sum())
    R["8_bant_kaymasi>1px_alan"] = int((F.bant_kaymasi_px > 1).sum())
    R["8_bant_kaymasi_dagilimi"] = F.bant_kaymasi_px.describe().round(2).to_dict()
    R["8_kusurlu_alan_(>%10)"] = int((F.kusur > 0.1).sum())
    for k in ("k0", "k1"):
        mad = F[f"{k}_mad"]; med = mad.median()
        R[f"8_{k}_gurultu_aykiri_alan_(>5x_medyan)"] = int((mad > 5 * med).sum())
    R["8_toplam_alan"] = int(len(F))
    ys = F.yildiz_sayisi
    R["8_yildiz_sayisi_dagilimi"] = ys.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(0).to_dict()
    R["8_bos_alan_(<30_yildiz)"] = int((ys < 30).sum())
    R["8_cok_kalabalik_alan_(>3000_yildiz)"] = int((ys > 3000).sum())
    R["8_bos_alan_ornekleri"] = F[ys < 30].sort_values("yildiz_sayisi").head(12)[["alan", "tarama", "tur", "yildiz_sayisi"]].to_dict("records")
    R["8_yildiz_sayisi_medyan_PN_vs_negatif"] = F.groupby("tur").yildiz_sayisi.median().to_dict()
    R["8_yildiz_sayisi_medyan_bolum"] = F.groupby("bolum").yildiz_sayisi.median().to_dict()
    # bos alandaki A etiketleri
    bos = set(F[ys < 30].alan)
    R["8_bos_alandaki_A_etiketi"] = int(e[(e.katman == "A") & e.alan.isin(bos)].shape[0])
    # 9 etiket kalitesi
    A = e[e.katman == "A"]
    R["9_A_etiket"] = int(len(A))
    R["9_cap_bilinmeyen_(4yaysn_varsayilan)_A"] = int((A.cap_px <= P.MIN_DIAM / P.PIX + 1e-6).sum())
    R["9_buyuk_kayma_A_(>cap_ve>3yaysn)"] = int(((A.kayma_yaysn > 3) & (A.kayma_yaysn > A.cap_px * P.PIX)).sum())
    R["9_kayma_dagilimi_A_yaysn"] = A.kayma_yaysn.describe().round(2).to_dict()
    R["9_simbad_yalniz_A_(Acker'da_yok)"] = int(A.durum.eq("simbad").sum())
    R["9_A_alan_basina_etiket"] = A.groupby("alan").size().value_counts().sort_index().to_dict()
    # A etiketinde r bandinda yildiz mi var? (Ha fazlasi dusuk ama r SNR cok yuksek -> yildiz/karisma)
    yildiz = []
    for t in A.itertuples():
        yol = os.path.join(a.goruntu, t.alan + ".npz")
        if not os.path.exists(yol):
            continue
        img = np.load(yol)["img"].astype(np.float32)
        r_sn = P.gorunurluk(img[1:2], t.x, t.y, max(t.cap_px / 2, 2.5))[0]
        yildiz.append({"ad": t.ad, "alan": t.alan, "bolum": t.bolum, "ha_snr": t.snr, "r_snr": r_sn})
    Y = pd.DataFrame(yildiz)
    if len(Y):
        Y["oran"] = Y.ha_snr / Y.r_snr.clip(lower=1)
        supheli = Y[(Y.r_snr > 50) & (Y.oran < 0.3)]
        R["9_supheli_yildiz_A_(r_cok_parlak,_Ha_zayif)"] = int(len(supheli))
        R["9_supheli_ornekler"] = supheli.sort_values("oran").head(10)[["ad", "alan", "bolum", "ha_snr", "r_snr"]].round(1).to_dict("records")
        Y.to_csv(os.path.join(a.veri, "a_etiket_kalite.csv"), index=False)
    F.to_csv(os.path.join(a.veri, "alan_kalite.csv"), index=False)
    json.dump(R, open(os.path.join(a.veri, "denetim.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print("DENETIM", json.dumps(R, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
