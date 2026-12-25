# Mesafe Tahmini Değerlendirmesi

Tek kamerayla, düz yol varsayımıyla mesafe tahmini KITTI Tracking eğitim setinde ölçüldü.

```bash
python scripts/evaluate_distance.py
```

## Yöntem

> mesafe = f × H / (kutunun alt kenarı − ufuk)

- **f ve ufuk:** Her sürüşün `P2` kalibrasyon matrisinden alınır. Ufuk, görüntü merkezinin satırı sayılır (kamera yola paralel).
- **H:** 1.65 m, KITTI kurulumunda kameranın yoldan yüksekliği.
- **Gerçek mesafe:** Aracın ortası değil, kameraya en yakın noktası (`KittiObject.nearest_z`).
- **Kutular:** KITTI'nin gerçek kutuları. Yani tablo yalnızca formülün hatasını gösterir; YOLO kutularının hatası buna dahil **değildir**.
- Kadrajdan taşan araçlar alınmadı: alt kenarları yola değdikleri yer değil, resmin sınırıdır.

## Sonuç

| Mesafe (m) | Araç | MAE (m) | Medyan (m) | Göreli hata | Hesaplanamayan |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0-10 | 2380 | 0.70 | 0.53 | %11.2 | 0 |
| 10-20 | 6177 | 1.87 | 1.41 | %12.0 | 0 |
| 20-30 | 7156 | 8.34 | 3.37 | %32.1 | 6 |
| 30-40 | 5303 | 17.51 | 6.79 | %51.6 | 19 |
| 40-60 | 5415 | 26.27 | 10.02 | %54.4 | 72 |
| 60+ | 1745 | 85.50 | 13.90 | %125.5 | 28 |

Göreli hata ortalamadır. "Hesaplanamayan", alt kenarı ufkun üstünde kalan araçlardır.

20 metreye kadar MAE ile medyan yakındır, yani formül tutarlıdır. Sonrasında bazı araçlarda hata çok büyür (30-40 m grubunda en fazla 7106 m) ve ortalamayı bozar.

## Neden 20 metreden sonra bozuluyor?

Formül, uzak araçlarda küçük bir sayıya böler. Bu yüzden ufkun yeri çok önemlidir: KITTI kamerasında kamera ile yol arasındaki **1 derecelik** fark ufku yaklaşık 12.6 piksel kaydırır ve 40 m uzaktaki araç 69 m görünür.

Etiketler bu farkın gerçekten oluştuğunu gösteriyor. Yol düz olsaydı araçların altı kameradan yaklaşık 1.65 m aşağıda kalırdı (medyan değerler):

| Araçların uzaklığı | Sürüş 0006 | Sürüş 0015 |
| :--- | ---: | ---: |
| 5-15 m | 1.64 m | 1.53 m |
| 15-25 m | 1.63 m | 0.88 m |
| 25-40 m | 1.66 m | 1.02 m |

Nedeni ileride yükselen yol veya kameranın eğilmesi olabilir; etiketlerden ikisi ayırt edilemiyor.

## Karar

- Mesafe yaklaşık 20 metreye kadar kullanılabilir ve yaklaşık bilgi olarak gösterilir.
- Çarpışma uyarısı bu mesafeye dayandırılmaz. Çarpışmaya kalan süre, kutunun büyüme hızından hesaplanacak; o hesap ufka, odak uzaklığına ve kamera yüksekliğine ihtiyaç duymaz.
- Ufkun her karede yeniden tahmin edilmesi kapsam dışında bırakıldı.
