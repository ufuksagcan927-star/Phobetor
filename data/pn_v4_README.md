# LichSpec / Phobetor: v4 gezegenimsi bulutsu (PN) veri seti

Galaktik düzlemdeki gezegenimsi bulutsuları (PN) bulmayı öğrenmek için kesitler.
Görüntüler IPHAS DR2 (kuzey) ve VPHAS+ DR4 (güney) Hα taramalarından; her kesitte üç kanal var: **Hα, r, i**.
Bu sürüm 5 tur veri denemesi ve bir denetim/temizlik turundan sonra sabitlendi (Kaggle çekirdeği `ufuksacan/phobetor-pn-tur5c`, çıktı klasörü `pn_pilot/`).
Eğitim bu veriyle henüz yapılmadı.

## Özet

| | Eğitim | Doğrulama | Test | Toplam |
|---|---|---|---|---|
| A (görünür PN, eğitim ve ölçüm hedefi) | 1184 | 171 | 296 | 1651 |
| B (sınırda / kenarda / kusurlu, yok sayılır) | 357 | 42 | 84 | 483 |
| C (bu görüntüde görünmeyen PN, kullanılmaz) | 125 | 30 | 31 | 186 |
| Görünür Hα karıştırıcı (PN olmayan, A katmanı) | 1605 | 117 | 281 | 2003 |

Alanlar: 5713 kullanılabilir kesit (2158 PN alanı, 2157 rastgele negatif alan, 1398 "zor negatif" alan), 15 bozuk kesit dışarıda.
IPHAS 1598, VPHAS 4115 kesit. 852 hedef iki taramanın da dışında kaldığı için indirilemedi.

## Klasör (`pn_pilot/`)

```
goruntu/<alan>.npz        img: (3, 512, 512) float16 [Hα, r, i]; wcs: FITS başlığı (metin); tarama: iphas | vphas
hedefler.csv              her kesit: alan, tur (pn | negatif | zor), hedef_ad, ra, dec, tarama, bolum, bant_kaymasi_px, kayma_guc
etiketler.csv             PN etiketleri (aşağıda)
etiketler_karistirici.csv PN olmayan Hα kaynakları (HII, Em*, Be*, WR*, Sy*) ve PN? adayları, piksel konumu ve görünürlüğü
ozet.json                 sayılar
denetim.json              denetim sonuçları (pn_denetim.py)
alan_kalite.csv           kesit başına kalite ölçüleri (NaN, kusur, gürültü, yıldız sayısı, bant kayması)
a_etiket_kalite.csv       A etiketi başına kalite ölçüleri
kayma_karsilastirma.csv   eski ve yeni bant kayması ölçümü (aşağıda)
onizleme/                 kontrol resimleri
```

Görüntü: 512×512 piksel, 0.4″/piksel (204.8″ kare), CDS hips2fits ile HiPS'ten kesildi.
Değerler taramanın kendi biriminde, kanallar ayrı ayrı normalize edilmeli.
Doymuş pikseller float16 sınırına (65000) kırpıldı.

### etiketler.csv sütunları
`alan, bolum, tarama, ad, durum, konum_kaynagi, x_kat, y_kat, x, y, kayma_yaysn, cap_px, cap_olculdu, snr, r_snr, ha_puani, kusurlu, kenar, buyuk_kayma, yildiz_supheli, katman, b_nedeni`

- `x, y`: düzeltilmiş konum (piksel, numpy dizisinde [y, x]); `x_kat, y_kat`: katalog konumu.
- `cap_px`: çap (piksel). Katalogda yoksa radyal profilden ölçüldü (`cap_olculdu`); ölçülemeyen 175 A etiketinde 4″ varsayılan.
- `snr`: Hα fazlası halka fotometrisi (Hα − s·r, s her kesitte parlak yıldızlardan). `katman`: A ≥ 5, B 2–5, C < 2.
- `b_nedeni`: A'dan B'ye düşürme nedeni (kusur, snr, yildiz_supheli, buyuk_kayma, kenar).

## Nasıl üretildi

1. **Katalog.** Acker (1143 PN) + SIMBAD `otype = 'PN'` (13175 nesne, TAP). Acker konumları SIMBAD ile 10″ içinde eşleşince SIMBAD konumu kullanıldı.
2. **İndirme.** Her PN için bir kesit; PN olmayan rastgele negatif alanlar aynı enlem aralığından.
3. **Zor negatifler.** SIMBAD'dan Hα yayan ama PN olmayan nesneler (HII, Em*, Be*, WR*, Sy*), PN'lerden 30″ uzakta; tür başına en çok 450. Kesit merkezi nesneden ±0.4 alan kadar kaydırıldı.
4. **Temizlik.**
   - float16 taşması (inf): 1971 kesitte doymuş piksel kanalın en büyük sonlu değerine çekildi.
   - Bant hizası: Hα ve i, r'ye göre yıldız konumu oylamasıyla ölçüldü. 31 kesit 2–10 piksel kaydırılarak hizalandı, 10 pikselden fazla kayan 15 kesit "bozuk" sayılıp dışarıda bırakıldı.
   - Mozaik kusurları: 32 piksellik bloklarda arka plan haritası; kusurlu bölgeye düşen etiket B olur.
5. **Konum düzeltme.** Etiket, Hα fazlasının tepesine taşındı (SIMBAD kaynakları için en çok 6″, Acker için 20″). 2485 etiketin 1846'sı düzeltildi, medyan kayma 0.9″.
6. **Görünürlük katmanı** (A/B/C, yukarıda). Parlak bir yıldıza düşen ve Hα fazlası zayıf olan etiket (`yildiz_supheli`) B'ye düşer.
7. **Bölümler.** Gökyüzü 5° (l) × b işareti hücrelerine bölündü, hücreler bütün halinde bir bölüme gider; test ≥ 320 A, doğrulama ≥ 200 A hedeflendi. Bölümler arasında üst üste binen kesit kalmayana kadar sonradan eklenen kesit eşinin bölümüne taşındı.

## Denetim sonuçları (`denetim.json`)

| Kontrol | Sonuç |
|---|---|
| Bölümler arası üst üste binen kesit çifti | 0 |
| Aynı PN birden fazla bölümde | 0 |
| Aynı görüntü iki kez | 0 |
| inf içeren kesit | 0 |
| Bant kayması > 1 piksel | 2 / 5713 |
| Boş kanal | 0 |
| %1'den fazla NaN içeren kesit (tarama kenarı) | 398 |
| %10'dan fazla kusurlu blok | 543 |
| Yıldız sayısı (r, 5σ) | %1: 70, medyan 914, %99: 3329; 30'dan az: 9 kesit |
| Görünür Hα karıştırıcı (SNR ≥ 5) | 2233 (testte 305) |
| Kısa yol testi AUC (yalnız genel istatistiklerle "PN alanı mı") | 0.68 |
| A etiketlerinin kesit merkezindeki %50'lik kutuda olma oranı | %67 (düzgün dağılımda %25) |

Bilinen ve kabul edilen durumlar:
- **Merkez yanlılığı.** Kesitler PN'ye göre alındığı için PN'ler merkeze yakın. Eğitimde rastgele kırpma (512 → 384, PN kırpmanın her yerine düşebilir) kullanılmalı.
- **Kısa yol AUC 0.68.** En etkili özellik yıldız sayısı: zor negatif kesitler parlak HII bölgelerinde olduğu için daha az yıldız sayılıyor (medyan 429, PN kesitlerinde 1218). Model nesne düzeyinde çalıştığı için etkisi sınırlı, ama karıştırıcılar ayrı sınıf olarak öğretilmeli.
- **Yıldız yoğunluğu** Galaksi düzleminde doğal olarak 70 ile 3300 arasında değişiyor. Bu gerçek gökyüzü; temizlenmedi.
- **Katalogda 5″ içinde iki ad taşıyan 882 PN çifti** var. Bunların bir kısmı Samanyolu kesitlerine düşüyor ve konum düzeltmesi iki adı da aynı Hα tepesine taşıyordu: aynı nesneye iki etiket. İlk eğitim testinde fark edildi; `yinelenen_birlestir` (data/pn_pilot.py) aynı alanda max(4 px, 0.3 × çap) içindeki etiketleri birleştirir (A > B > C, sonra yüksek SNR). 231 etiket atıldı, A sayısı 1816'dan 1651'e indi; tablodaki sayılar birleştirilmiş hâli.

### Bant kayması ölçümü neden değişti
İlk yöntem (Hα ile r arasında çapraz korelasyon) parlak bulutsu ve HII ışığına aldanıp 778 kesitte olmayan bir kayma ölçtü; 300 kadarını yanlışlıkla bozuk saydı.
Yeni yöntem iki bantta parlak yıldızları ayrı ayrı bulur, aralarındaki konum farklarından en çok tekrar edeni alır; yıldızların en az %30'u kaydırmadan eşleşiyorsa kesit hizalı sayılır.
`onizleme/kayma_*.jpg` resimlerinde Hα kırmızı, r yeşil: hizalı kesitte yıldızlar sarı görünür.

## Ölçüt
Sınıf başına F1 ≥ 0.97, yalnız A etiketleri üzerinde, test bölümünde (296 A, %97'de güven aralığı yaklaşık ±1.9 puan).
B etiketleri ne doğru ne yanlış sayılır; C etiketleri kullanılmaz.

## Yeniden üretmek
`data/pn_pilot.py` adımları: `hedef, indir, temizle, zor_negatif, cakisma, etiket, karistirici_etiket, bolum, onizle`; denetim `data/pn_denetim.py`.
Kaggle zinciri: `kaggle/pn_pilot_kernel/` (tur4 indirme → tur4b bölümler → tur5 zor negatifler → tur5c ham görüntülerden temizlik ve denetim).
