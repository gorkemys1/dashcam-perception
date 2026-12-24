# KITTI Değerlendirmesi

Tespit ve takip, KITTI Tracking eğitim setinin tamamında ölçüldü: 21 sürüş, 8008 kare, 31.790 araç etiketi.

```bash
python scripts/evaluate_kitti.py
```

## Yöntem

- **Model:** `yolo11s`, `imgsz=960`, `conf=0.25`, `agnostic_nms=True`. KITTI üzerinde eğitim yapılmadı.
- **Araç sınıfları:** KITTI'de Car, Van, Truck; modelde `car`, `bus`, `truck`. Sınıf ayrımı ölçülmedi, hepsi "araç" sayıldı.
- **Eşleştirme:** IoU >= 0.5. Tespit ölçülerinde açgözlü eşleştirme (`matching.py`), kimlik ölçülerinde `trackers` paketindeki TrackEval uyarlaması kullanıldı.
- **Etiketsiz bölgeler:** DontCare, Tram ve Misc bölgelerinde açıkta kalan tahminler ne doğru ne yanlış sayıldı.
- **Takip:** Her sürüşte sıfırdan başlatıldı, `frame_rate=10`.

## Tespit

| | Precision | Recall | 0-20 m | 20-40 m | 40+ m |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Yalnız YOLO | %83.8 | %80.8 | %89.2 | %80.3 | %72.2 |
| Takip A (0.5 / 0.4) | %90.7 | %76.9 | %88.4 | %77.1 | %63.2 |
| Takip B (0.7 / 0.6) | %94.1 | %67.9 | %87.3 | %68.7 | %44.0 |

Mesafe sütunları recall değeridir.

## Kimlik takibi

| | IDF1 | IDP | IDR | MOTA | ID değişimi | Kopma | Çoğu takipli araç |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Takip A | %76.9 | %83.8 | %71.1 | %68.1 | 255 | 520 | 328 / 649 |
| Takip B | %74.1 | %88.4 | %63.8 | %63.1 | 145 | 342 | 215 / 649 |

## Karar: A ayarı

- A, 40 metreden uzakta B'den 19 puan daha fazla araç buluyor. 100 km/sa ile duran bir araca yaklaşırken 40 m yaklaşık 1.4 saniyedir.
- A'nın B'ye göre fazladan verdiği 4.023 kutunun 2.866'sı (%71) gerçek araç.
- Bedeli: A'da ID değişimi daha sık (100 doğru kutuda 1.04'e karşı 0.67). Hız hesabı ID değişimine dayanıklı olmalı.

## Yakındaki araçlar neden kaçıyor?

20 metreden yakın 9.782 araç etiketi, yalnız YOLO:

| Görünürlük | Bulunan / toplam | Recall | Kayıptaki payı |
| :--- | ---: | ---: | ---: |
| Tam görünen | 4184 / 4190 | %99.9 | %0.6 |
| Kısmen kapalı | 1825 / 1887 | %96.7 | %5.8 |
| Çok kapalı | 537 / 940 | %57.1 | %38.0 |
| Bilinmiyor | 117 / 152 | %77.0 | %3.3 |
| Kadraj dışına taşan | 2058 / 2613 | %78.8 | %52.3 |

Kaybın %90'ı çok kapalı veya kadrajdan taşan araçlardan geliyor. Tam görünen yakın araçlarda kayıp yok denecek kadar az olduğu için fine-tuning yapılmadı.

## Sınırlar

- KITTI gündüz ve açık havada, tek bir şehrin çevresinde çekildi. Gece ve yağmur için sonuç çıkarılamaz.
- Precision olduğundan düşük olabilir: incelenen örneklerde bazı "uydurma" kutuların, KITTI'nin etiketlemediği küçük park halindeki araçlar olduğu görüldü.
- A ve B aynı veri üzerinde karşılaştırıldı; ayrı bir doğrulama seti yok.
- Araç sınıfları ve etiketsiz bölgeler için kendi kurallarımız kullanıldı. Sayılar resmi KITTI sıralamasıyla karşılaştırılamaz.

## Veri

A. Geiger, P. Lenz, R. Urtasun, "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite", CVPR 2012. Lisans: CC BY-NC-SA 3.0 (ticari kullanım yok). Veri bu repoda yer almaz.
