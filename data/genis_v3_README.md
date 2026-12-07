# LichSpec / Phobetor: geniş alan veri seti (v1 → v2 → v3)

Amatör gökyüzü fotoğraflarına benzeyen geniş alanlarda **galaksi, açık küme, küresel küme, gezegenimsi bulutsu ve bulutsu**
bulmak için. Görüntüler DSS2 fotoğraf plaklarından, etiketlerin hepsi yayımlanmış kataloglardan gelir. Hiçbir etiket
elle çizilmedi, tahmin edilmedi ya da modelle üretilmedi.

Bu belge verinin **nasıl toplandığını**, hangi kuralların uygulandığını, nasıl bölündüğünü ve v3 modelinin bu veride
aldığı sonucu (bilinen zayıflıklarıyla) anlatır. Bütün adımlar bu klasördeki betiklerle yeniden üretilebilir.

## Sürümler

| Sürüm | Betik | Alan | Ne değişti |
|---|---|---|---|
| v1 | `genis_alan_dataset.py` | 2.420 | DSS2 görüntüleri + OpenNGC etiketleri, 9 sınıf |
| v2 | `genis_v2.py` | 2.420 (aynı görüntüler) | bulutsu türleri tek sınıf, açık kümeler Hunt & Reffert 2024 ile, plak kusuru maskesi |
| v3 | `genis_v3.py` | 4.331 (2.420 + 1.908 yeni, 1 indirme hatası) | ek kataloglar, yeni bulutsu / PN / Macellan alanları, 2MASS XSC galaksileri |

## 1. Görüntüler (v1'den beri aynı yöntem)

- **Kaynak:** DSS2 (POSS-II kuzey, UKST güney Schmidt plakları), IRSA Finder Chart servisi
  (`irsa.ipac.caltech.edu/applications/finderchart`). DSS2 bandı olmayan yerde DSS1 kullanılır (FITS başlığında yazar).
- **Bantlar:** mavi (`DSS_MAVI`), kırmızı (`DSS_KIRMIZI`), yakın kızılötesi (`DSS_KIZILOTESI`). Hepsi aynı kuzey-yukarı
  ızgaraya yeniden örneklenir.
- **Alan boyutu:** hedef nesnenin büyük ekseninin 3,5 katı, 8′ ile 60′ arasında sınırlı. En uzun kenar en çok 768 piksel,
  ölçek en az 1″/piksel (DSS2 kırmızı plak ölçeği).
- **Hedef seçimi:** v1'de OpenNGC nesneleri (küçük galaksiler seyreltilerek). v3'te ek kataloglardaki, OpenNGC'de
  olmayan pozitif nesneler (bulutsu, PN, küme). Alan merkezi hedeften alan boyunun ±%20'si kadar rastgele kaydırılır.
  Mevcut bir alanla aynı ölçekte ve %30'dan fazla örtüşen hedef alınmaz. Bica (Macellan) kümelerinden yalnızca
  ≥ 1′ olanlardan örneklem alınır, çok küçük LBN lekeleri hedef yapılmaz (etiket olarak kalırlar).
- **Kusur katmanı (`KUSUR`, v2):** Bantlar farklı yıllarda, farklı plaklarda çekildi. Gerçek bir cisim her plakta görünür.
  Yalnızca tek bir bantta görünen keskin ve parlak iz (çizik, toz, emülsiyon hatası, uydu / uçak izi, asteroit) kusur
  sayılır: bir bantta yerel arka plana göre ≥ 8σ parlak, diğer bantlarda < 1,5σ. Bulutsu içinde (yerel arka plan > 3σ)
  kusur sayılmaz. Kusurlu pikseller ağ girişinde aynen kalır, sadece kayıpta ve ölçümde yok sayılır.

## 2. Etiketler

### v1: OpenNGC
[OpenNGC](https://github.com/mattiaverga/OpenNGC) (NGC, IC ve ek liste). Konum, tür, büyük / küçük eksen ve konum açısı
katalogdan aynen alınır. 9 sınıf: galaksi, açık küme, küresel küme, gezegenimsi bulutsu, salma bulutsusu, yansıma bulutsusu,
süpernova kalıntısı, bulutsu, küme + bulutsu. Yıldız grupları, karanlık bulutsular ve tek yıldızlar yok sayılır.

### v2: temizlenmiş kurallar
- Bulutsu türleri (HII, EmN, RfN, SNR, Neb, Cl+N) **tek "bulutsu" sınıfı**, PN ayrı kalır. v1'de bu nadir sınıfların
  çoğu hiç öğrenilememişti.
- **Açık kümeler Hunt & Reffert 2024** (J/A+A/686/A42) ile: OpenNGC'deki açık küme, Hunt & Reffert'te türü "o" olan bir
  kümeyle eşleşirse konum ve boyut (2 × r50) oradan alınır. Eşleşmeyen OpenNGC açık kümeleri ve Gaia'da bulunup OpenNGC'de
  olmayan kümeler **yok sayılır** (kayba girmez).

### v3: birleştirilmiş kataloglar
VizieR'den (CDS kapalıyken CfA aynasından) indirildi, dosyalar `katalog_v3/` klasöründe:

| Katalog | Sınıf | Kural |
|---|---|---|
| OpenNGC | v2 kuralları | Macellan Bulutları'ndaki OpenNGC açık kümesi, Bica'da 1′ içinde karşılığı varsa geri alınır |
| Sharpless (VII/20), RCW (VII/216), LBN (VII/9), van den Bergh (VII/21) | bulutsu | boyut: Diam / MajAxis / Diam1-2 / 2 × RadMax |
| Acker PN (V/84) | gezegenimsi bulutsu | çap ≥ 8″; daha küçüğü yok sayılır |
| Bica 2008 Macellan (J/MNRAS/389/678) | açık küme (C), küresel küme ("Glob"), bulutsu (NC, EN) | dernek, SNR, HI kabuğu yok sayılır |
| 2MASS XSC (IRSA fp_xsc) | galaksi | \|b\| > 10°, K ≤ 13, galaksi puanı < 1,4, artefakt bayrağı yok; diğerleri yok sayılır |
| Green SNR (VII/297) | yok say | çoğu yalnızca radyoda görünür |
| WISE HII (IRSA) | yok say | çoğu yalnızca kızılötesinde görünür |

- **Aynı nesne birden çok katalogda ise** öncelik: OpenNGC, Sharpless, RCW, LBN, van den Bergh, Bica, Acker. Aynı aileden
  (bulutsu / PN / küme / galaksi) iki kayıt, aralarındaki uzaklık ≤ max(2′, 0,3 × büyük boyut) ise aynı nesne sayılır ve
  öncelikli olan tutulur. Atılanlar `ayni_nesne_atilan.csv` dosyasına yazılır.
- Bir alanda boyutu 3 pikselden küçük kalan nesne yok sayılır.
- **Yok say** etiketi kayba girmez: model orada bir şey bulursa da bulmazsa da cezalandırılmaz.

## 3. Bölme (train / val / test)

Gökyüzü bölgesine göre: 10° × 10° bloklar sabit tohumla rastgele %70 / %15 / %15 ayrılır (`split_of`). Aynı gök bölgesi
iki bölüme düşmez. v3'te yeni alanlar da aynı kuralla bölünür. Birden fazla bölümde görünen nesne `baska_bolumde`
sütunuyla işaretlenir.

| Bölüm | Görüntü | Nesne |
|---|---|---|
| train | 2.788 | 8.301 |
| val | 794 | 1.825 |
| test | 749 | 1.963 |

Ölçümde, v1 / v2 ile adil karşılaştırma için test ayrıca yalnızca eski (v1/v2) alanlarla da ölçülür (`--kok 0`, 412 görüntü).

## 4. Nasıl üretilir

```
# v1 görüntüleri ve v2 etiketleri
python genis_alan_dataset.py --ngc NGC.csv --addendum addendum.csv --out veri/genis_v2
python genis_v2.py kusur --data veri/genis_v2
# v3
python genis_v3.py hedef  --kat katalog_v3 --ngc NGC.csv --addendum addendum.csv --hr katalog_v3/hr24.csv \
                          --wise katalog_v3/wisehii.csv --out veri/v3 --eski-index veri/genis_v2/index.csv
python genis_v3.py indir  --out veri/v3 --ngc NGC.csv --addendum addendum.csv --hedefler katalog_v3/yeni_hedefler.csv
python genis_v2.py kusur  --data veri/v3
python genis_v3.py etiket --out veri/v3 --alanlar veri/genis_v2 veri/v3 --xsc katalog_v3/xsc_tum.parquet
```

Aynı adımlar bulutta: `../kaggle/genis_v3_veri.sh` (Kaggle CPU, çıktı `veri_v3.tar`) ve `../colab/genis_v3.ipynb`
(1. adım). İndirme yarıda kalırsa kaldığı yerden devam eder.

## 5. v3 modelinin sonucu (7 Aralık 2026)

Colab L4, 20.000 adım, kesit 384 px, toplu 16. En iyi doğrulama puanı **9000. adımda**; sonrasında iyileşmedi.
Test F1 (sınıf eşikleri doğrulamada seçildi):

| Sınıf | v3, tüm test (749) | v3, eski alanlar (412) | v2, eski alanlar (415) | v1, eski alanlar (415) |
|---|---|---|---|---|
| galaksi | 0,73 | 0,78 | 0,72 | 0,83 |
| açık küme | 0,31 | 0,25 | 0,29 | 0,21 |
| küresel küme | 0,54 | 0,56 | 0,55 | 0,51 |
| gezegenimsi bulutsu | 0,41 | 0,73 | 0,75 | 0,67 |
| bulutsu | 0,12 | 0,14 | 0,17 | v1'de 5 ayrı sınıf, çoğu 0 |
| **ortalama** | **0,42** | **0,49** | **0,50** | 0,28 (9 sınıf) |

Not: v3 eski alanlarda daha çok etiket taşır (XSC galaksileri, Bica kümeleri), yani aynı görüntülerde daha zor bir test.

### Bilinen zayıflıklar
1. **Kaçırma, yanlış alarmdan çok daha büyük sorun.** Testte açık kümelerin %76'sı, bulutsuların %87'si hiç bulunamadı.
   Kesinlik bu sınıflarda duyarlılıktan yüksek.
2. **Etiketlerin bir kısmı DSS2'de görünmüyor olabilir.** Hunt & Reffert ve Bica kümelerinin çoğu, LBN / Sharpless'ın sönük ve
   dev bulutsuları plakta zor ayırt edilir. Kaçırılanların gözle kontrolü (`test_goruntuler/`) bunu doğrulamak için ilk adım.
3. **Büyük nesneler kesitten büyük.** Parlak açık kümelerde (0-10 kadir) bulma oranı ~%20. Model nesnenin merkezini nokta
   olarak arıyor; derecelerce yayılan bir bulutsunun merkezi tanımsız.
4. **Küresel küme az** (testte 32): F1 oynak.
5. **%97 hedefi** bu etiket tanımıyla ulaşılamaz. Görünür nesnelerle sınırlanırsa galaksi, PN ve küresel kümede %90 üstü
   gerçekçi görünüyor; dağınık bulutsuda nokta tespitiyle değil.

### v4 için plan
- **Görünürlük süzgeci:** DSS2'de görülemeyecek nesneler (az parlak üyeli açık küme, LBN parlaklık sınıfı 4-6, çok küçük
  Bica kümesi) pozitif değil "yok say" olur. Eşikler kaçırılanların gözle kontrolüyle seçilecek.
- **Çok ölçekli giriş:** büyük nesnelerin sığması için görüntünün küçültülmüş bir kopyası da modele verilir.
