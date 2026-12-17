# Benchmark Notları: ByteTrack Takip (A/B Karşılaştırması)

## Test Koşulları

- **Video:** `data/dashcam_sample.mp4` (1080p, 25 FPS, 750 kare)
- **Model & Ayarlar:** `yolo11s.pt`, `imgsz=960`, `conf=0.25`
- **Donanım & Ortam:** NVIDIA RTX 4060 Laptop GPU, prizde (şarjda) / varsayılan güç modu *(gerekirse güncelleyin)*
- **Yöntem:** A ve B ayarları sırayla (bir A, bir B) 3'er kez çalıştırıldı ve süre/FPS için medyan değerler alındı.

## Sonuç Tablosu (3 Koşu Medyanı)

| Konfigürasyon | `--track-activation` | `--track-high-conf` | Toplam Benzersiz ID | Kısa Ömürlü ID (<10 kare) | `track` Süresi (Medyan) | Ortalama FPS (Medyan) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** (`outputs/track_a.mp4`) | 0.5 | 0.4 | **94** | **28** | **0.79 ms/kare** (0.68 / 0.79 / 0.81) | **22.98 FPS** (22.98 / 25.95 / 22.98) |
| **B** (`outputs/track_b.mp4`) | 0.7 | 0.6 | **42** | **8** | **0.66 ms/kare** (0.59 / 0.66 / 0.68) | **23.80 FPS** (23.52 / 25.57 / 23.80) |

### Referans Koşular (Tekil Ölçüm)
- **Takipsiz (`--track` yok):** `read` 3.09 ms, `detect` 18.09 ms → **45.73 FPS**
- **Takipli, yazmasız (`--track`):** `read` 3.13 ms, `detect` 16.62 ms, `track` 0.75 ms → **48.52 FPS** (94 benzersiz ID, 28 kısa ömürlü ID)

## Gözlemler ve İhtiyat Notları

- **Deterministik ID üretimi:** Üç tekrarın tamamında ID sayıları birebir aynı çıktı (A: 94/28, B: 42/8).
- **ID ömür tanımı:** `lifetimes`, iz `minimum_consecutive_frames` (2) eşiğini geçip ID aldıktan sonraki kareleri sayar; yani ölçülen değer "ID ile görünen kare sayısı"dır (ilk 1–2 kare dahil edilmez).
- **`track` süresi farkı gürültü içinde:** A (0.79 ms) ile B (0.66 ms) arasındaki ~0.13 ms/kare fark, toplam kare süresi (~42–43 ms) içinde ve koşular arası GPU/CPU dalgalanmaları göz önüne alındığında pratikte gürültü sınırındadır; belirgin bir hız kazancı anlamına gelmez.
- **ID azalması kapsam kaybı olabilir:** Yüksek eşikler (B) toplam ID'yi 94'ten 42'ye ve kısa ömürlü ID'yi 28'den 8'e düşürdü. Bu, gürültülü/kısa ömürlü yanlış izlerin azaldığını gösterse de aynı zamanda düşük güven skorlu uzak veya kısmen kapanmış gerçek nesnelerin geç yakalanmasına ya da hiç izlenmemesine (kapsam kaybına) yol açabilir.