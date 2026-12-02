# LichSpec / Phobetor: Euclid yıldız tespiti veri seti (v1)

Euclid uydusunun (ESA) Q1 sürümünden **436 kesit**, 62 karodan. Toplam boyut yaklaşık 3.9 GB.
**Tek uydu, aynı iki kamera (VIS + NISP), aynı 4 bant, aynı işlem hattı.** Bütün görüntüler aynı yöne bakar (kuzey yukarı, doğu sol; FITS dizisinde satır 0 güneydir).
Etiketlerin hepsi Euclid'in kendi resmi kataloglarından geliyor (MER + PHZ). Hiçbiri sonradan üretilmedi, tahmin edilmedi veya elle doldurulmadı.

## Klasörler

```
train/ val/ test/
  goruntuler/<ad>.fits   1024×1024 piksel, 0.1″/piksel (102″×102″), 12 katman (aşağıda)
  etiketler/<ad>.csv     karedeki HER kaynak, resmi katalogdan
  onizleme/<ad>.jpg      sadece bakmak için renkli resim (mavi=VIS, yeşil=Y+J, kırmızı=H)
kontrol/                 her karonun ilk kesiti, etiketleri çizilmiş hâlde (göz kontrolü için)
ozet/                    özet kontrol resimleri (alan başına örnekler, yıldızların yakın görünümü)
index.csv                her kesit: bölüm, alan, karo, galaktik konum, sınıf sayıları, kapsama
euclid_tiles_q1.csv      kullanılan karolar ve bölüm ataması
euclid_dataset.py        bu seti üreten betik (daha fazla kesit için)
euclid_validate.py       dosya bütünlüğü kontrolü
euclid_figures.py        özet kontrol resimleri
euclid_finalize.py       index.csv ve bu README'yi üreten betik
```

Kontrol resimlerinde: camgöbeği halka = yıldız, turuncu = galaksi, mor = kuasar, gri = belirsiz, kırmızı çarpı = sahte.
Önizlemelerde bazı yıldızların merkezi koyu mavi görünür: VIS görüntüsü kızılötesinden çok daha keskin olduğu için merkez pikselde mavi baskın kalıyor. Bu yalnızca renkli önizlemenin görünüşü; FITS verisinde sorun yok.
JPG önizlemeler FITS dizisiyle aynı satır sırasındadır (satır 0 üstte), yani gökyüzüne göre baş aşağı görünür. Etiketlerin x, y değerleri hem FITS dizisine hem JPG'ye birebir uyar.

### FITS katmanları (hepsi aynı piksel ızgarasında)
| Katman | İçerik |
|---|---|
| SCI_VIS, SCI_Y, SCI_J, SCI_H | Arka planı çıkarılmış bilimsel görüntü. AB kadir = MAGZERO − 2.5·log10(toplam piksel değeri); MAGZERO her katmanın başlığında (VIS 24.6, NIR yaklaşık 30). |
| RMS_VIS … RMS_H | Piksel başına gürültü (1σ). Sinyal/gürültü hesabı için. Kapsanmayan piksellerde çok büyük değer (1e16) bulunur. |
| FLAG_VIS … FLAG_H | Euclid'in kendi piksel bayrak haritası (bit maskesi). Ayrıntı aşağıda. |

Sıkıştırma: SCI katmanları gürültünün 1/16'sı adımla, RMS katmanları 1/4 adımla (göreli hata %0.5'in altında) FITS RICE ile; FLAG katmanları kayıpsız (GZIP).
Okumak için: `astropy.io.fits.open(dosya)["SCI_VIS"].data`.
Bantlar: VIS (görünür, 550–900 nm), Y, J, H (yakın kızılötesi, 0.95–2.0 µm). Kızılötesi bantların keskinliği VIS'ten düşük.

### FLAG haritaları
MER mozaiklerindeki bayrak haritası, mozaiğe giren bütün pozların bayraklarının VEYA (OR) işlemiyle birleşimidir: tek bir pozda işaretlenen piksel mozaikte de işaretli görünür. Bitlerin anlamı kameraya göre değişir (kaynak: Euclid Q1 veri ürünü belgesi, "MER Background-Subtracted Mosaic" kartı).

**VIS** (Euclid VIS işlem hattının bayrak tanımları):

| Bit | Değer | Ad | Anlamı |
|---|---|---|---|
| 1 | 2 | HOT | sıcak piksel |
| 2 | 4 | COLD | ölü ya da az duyarlı piksel |
| 3 | 8 | SAT | doymuş piksel |
| 4 | 16 | COSMIC | kozmik ışın (en az bir pozda) |
| 5 | 32 | GHOST | optik hayalet (yansıma) |
| 12 | 4096 | OVRCOL | doymuş komşudan taşma |
| 13 | 8192 | EXTOBJ | genişlemiş nesne |
| 14 | 16384 | SCATLIGHT | saçılmış ışık |
| 15, 16 | 32768, 65536 | CHARINJ, NEARCHARINJ | yük enjeksiyonu satırı ve çevresi |
| 17 | 131072 | SATXTALKGHOST | doymuş pikselden çapraz karışma |
| 18 | 262144 | STARSIGNAL | yıldız ışığının düştüğü bölge |
| 19 | 524288 | SATURATEDSTAR | doymuş yıldızın ışığının düştüğü bölge |
| 21 | 2097152 | ADCMAX | ham değer 65535, sayaç taşmış (taşma çizgileri) |
| 22 | 4194304 | TXERROR | ham değer 0, iletim hatası |
| 23 | 8388608 | STITCHBLOCK | dedektör üretim bloğu sınırı (zararsız) |
| 24 | 16777216 | OBJECTS | nesne tespit haritası (hata değil) |

Bu tablo VIS işlem hattı belgesinden alındı; Q1'i üreten sürümde bazı bitler değişmiş olabilir. Verimizde tabloda olmayan 6 ve 8. bitler de az sayıda pikselde açık.
Kontrol: verideki mavi halka şeklindeki optik hayaletler FLAG_VIS bit 5 (GHOST) ile işaretli (baktığımız örnekte halka bölgesinin %98'i).
Kayıpta maskelemek için öneri (yalnızca VIS): `FLAG_VIS & 6950958 != 0` (bitler 1, 2, 3, 5, 12, 17, 19, 21, 22). Kozmik ışın biti (4) birleştirmede zaten temizlenmiş pikselleri de işaretlediği için (piksellerin yaklaşık %15'i) bu maskeye konmadı.

**NIR (Y, J, H):** NISP bit tablosu belgelerde yalnızca resim olarak var ve buradan okunamadı. Verimizde 11. ve 15. bitler her pikselde açık, yani kızılötesinde "0 = temiz" değil. NIR bayraklarını kullanmadan önce NISP belgelerine bakılmalı. Kaynak düzeyinde temizlik için etiketlerdeki `det_quality_flag`, `spurious_flag` ve `flag_y/j/h` sütunları kullanılabilir.

## Etiket sütunları (önemli olanlar)
- `x`, `y`: piksel konumu (0'dan başlar, piksel merkezi tam sayı). Numpy'da `dizi[round(y), round(x)]`.
- `sinif`: **yildiz / galaksi / kuasar / kuresel_kume / belirsiz / sahte**
  - Euclid PHZ sınıflandırmasından: 1→yildiz, 2→galaksi, 4→kuasar, 8→kuresel_kume (Q1'de bu sınıf hiç atanmamış, sette yok). Birden fazla sınıfa uyan (ör. 3 = yıldız+galaksi) ya da sınıflanamayan (0, −1) → belirsiz.
  - Katalogda `spurious_flag = 1` olanlar → sahte (kamera hatası, kırınım çizgisi, yansıma, kozmik ışın vb.).
- `vis_det`: 1 = kaynak VIS görüntüsünde bulunmuş; 0 = yalnızca kızılötesi (NIR) birleşik görüntüde bulunmuş.
- `phz_classification`, `phz_star_prob`, `phz_gal_prob`, `phz_qso_prob`, `phz_glob_cl_prob`: PHZ sınıfı ve sınıf olasılıkları.
- `point_like_prob`: şekle göre nokta kaynak olma olasılığı. `spurious_prob`: sahte kaynak olasılığı.
- `det_quality_flag`: tespit kalitesi bayrakları (0 = sorunsuz). `flag_vis` … `flag_h`: kaynağın piksellerindeki bayrak bitleri.
- `gaia_id`: Gaia DR3 eşleşmesi (varsa); yıldızın kimliğini ve adını bulmak için. `gaia_match_quality`: eşleşme kalitesi.
- `flux_*` / `fluxerr_*`: akı (µJy). `mag_vis`, `mag_y`, `mag_j`, `mag_h`: AB kadir (akı ≤ 0 ise boş).
- Şekil ve karışma: `fwhm`, `ellipticity`, `semimajor_axis`, `position_angle`, `kron_radius`, `segmentation_area`, `mu_max`, `mumax_minus_mag`, `mag_stargal_sep`, `blended_prob`, `deblended_flag`.
- Diğer: `she_flag`, `binary_flag`, `variable_flag`, `point_like_flag`, `extended_prob`.

## Eğitim önerisi
- **Pozitif (yıldız):** `sinif == "yildiz"` **ve** `vis_det == 1`.
- **Negatif (yıldız değil):** `galaksi`, `kuasar`, `kuresel_kume`, `sahte`.
- **Kayıpta yok say:** `belirsiz` ve `vis_det == 0` olan yıldızlar. Yalnızca kızılötesinde bulunan kaynakların bir kısmı uydu izleri ve kızılötesi kamera izleri boyunca dizilmiş sahte tespitlerdir; katalog bunların hepsini `sahte` olarak işaretlememiş. Bu kural etiketleri değiştirmez, sadece hangi resmi etiketin eğitimde kullanılacağını seçer.
- FLAG haritasında işaretli pikseller (özellikle doymuş merkezler) kayıpta maskelenebilir.
- Her kesitte VIS ve kızılötesi bantların en az %95'i dolu. Boş kalan küçük kısımlar çoğunlukla parlak yıldız merkezleri ve taşma çizgileridir (Euclid bunları sıfırlar). `index.csv`'de `kapsama_vis` ve `kapsama_nir` sütunları var.
- `index.csv`'deki `sadece_nir` (yalnızca kızılötesinde bulunan kaynak sayısı) kesitteki kızılötesi izlerin iyi bir göstergesidir. `sadece_nir / kaynak` oranı 0.35'in üstünde olan 15 kesitte kızılötesi izleri gözle görülüyor; istenirse bunlar eğitimden çıkarılabilir.
- Bölümler gökyüzü bölgesine göre ayrıldı (2°×2° hücreler): aynı bölge hem eğitimde hem testte yok. Aynı karodaki kesitler birbiriyle çakışmaz (merkezler arası en az 0.1°, kesit 0.028°).

## Özet
| bolum   |   kesit |   karo |   kaynak |   yildiz |   yildiz_vis |   galaksi |   kuasar |   belirsiz |   sahte |
|:--------|--------:|-------:|---------:|---------:|-------------:|----------:|---------:|-----------:|--------:|
| train   |     298 |     43 |   110532 |     2864 |         2325 |     87312 |     2566 |       9300 |    8490 |
| val     |      64 |      9 |    23580 |      528 |          422 |     18960 |      500 |       1793 |    1799 |
| test    |      74 |     10 |    27174 |      685 |          558 |     21919 |      564 |       2061 |    1945 |
| toplam  |     436 |     62 |   161286 |     4077 |         3305 |    128191 |     3630 |      13154 |   12234 |

`yildiz_vis` = VIS'te de bulunan yıldızlar (önerilen pozitifler).

Alan bazında (kesit başına ortalama):
| alan   |   kesit |   yildiz_ort |   yildiz_vis_ort |   kaynak_ort |
|:-------|--------:|-------------:|-----------------:|-------------:|
| EDF-F  |      84 |          4.5 |              3.6 |        329.4 |
| EDF-N  |     258 |         11.7 |              9.6 |        387.3 |
| EDF-S  |      94 |          7.2 |              5.6 |        358.6 |

## Dürüst sınırlamalar
- Euclid Q1 alanları (EDF-Kuzey, EDF-Fornax, EDF-Güney) galaksi ağırlıklı; yıldızlar kaynakların küçük bir kısmı. EDF-Kuzey (galaktik enlem yaklaşık +30°) en yıldızca zengin olanı.
- Çok parlak (doymuş) yıldızlar katalogda çoğu zaman "belirsiz" kalır; bazen yanlış sınıflanabilir. Çevrelerindeki kırınım çizgileri ve yansımalar `sahte` olarak işaretlidir.
- Görüntü kapsaması %95'in altında kalan 12 kesit (boş şeritler, görüntü kenarları) setten çıkarıldı.
- Bazı kesitlerde uydu izleri ve kızılötesi kamera izleri var. Bunlar gerçek veride de karşılaşılacak şeyler; model bunları yıldız sanmamayı öğrenmeli (bkz. eğitim önerisi).
- PHZ sınıflandırması sönük kaynaklarda (VIS 24.5 kadirden sönük) daha belirsizdir; `phz_star_prob` ve `mag_vis` ile eşik koyulabilir.
- Q1'deki 352 karonun 36'sında PHZ sınıflandırma dosyası yok. İlk listedeki 11 karo bu yüzden aynı gökyüzü bölgesinden (yoksa aynı bölüme ait başka bir bölgeden) tam kapsanan bir karoyla değiştirildi. Kenardaki karolar kısmen kapsandığı için bazılarından 8'den az kesit çıktı.
- Derinlik tek geçişli Euclid geniş tarama derinliğinde; NASA'nın binlerce pozlu derin alanları kadar derin değil.
- Euclid DR1 (Ekim 2026) daha geniş ve daha yıldızca zengin alanlar içeriyor, ama IRSA'da DR1 için kesit servisi henüz yok; tüm karoyu (bant başına 1.5 GB) indirmek gerekiyor.

## Kaynak
Euclid Quick Release Q1 (ESA / Euclid Consortium, Mart 2025), NASA/IPAC IRSA üzerinden.
Görüntüler: MER mozaikleri (BGSUB-MOSAIC, RMS, FLAG), IRSA kesit servisiyle.
Kataloglar: karo başına resmi dosyalar, `MER_FINAL_CATALOG/<karo>/EUC_MER_FINAL-CAT_*.fits` ve `PHZ_PF_OUTPUT_FOR_L3/<karo>/EUC_PHZ_CLASSCAT_*.fits`
(IRSA'daki `euclid_q1_mer_catalogue` ve `euclid_q1_phz_classification` tablolarının kaynağı).
Kullanırken Euclid Q1 makalelerine atıf yapılmalı (ör. "Euclid Quick Data Release (Q1): Data release overview", arXiv:2503.15302).
