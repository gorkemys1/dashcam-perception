from __future__ import annotations

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def iou(a: Box, b: Box) -> float:
    """İki kutunun kesişim alanının birleşim alanına oranı (0.0 - 1.0)."""
    ax1,ay1,ax2,ay2 = a
    bx1,by1,bx2,by2 = b
    x1,y1 = max(ax1,bx1), max(ay1,by1)
    x2,y2 = min(ax2,bx2), min(ay2,by2)
    w,h = max(x2-x1,0), max(y2-y1,0)
    inter = h*w
    area_a = (ax2-ax1) * (ay2-ay1)
    area_b = (bx2-bx1) * (by2-by1)
    union = area_a + area_b - inter

    if union == 0:
        return 0.0

    return inter / union



def match_boxes(
    predictions: list[Box], ground_truth: list[Box], iou_threshold: float = 0.5
) -> list[tuple[int, int]]:
    """Tahminleri gerçek kutularla eşleştirir, (tahmin_indeksi, gercek_indeksi) listesi döner.

    En yüksek IoU'lu çift önce eşleşir. Her kutu en fazla bir kez kullanılır.
    """
    # TODO 1: Her cift icin IoU hesapla, esigin altindakileri at (esit olan kalir).
    # TODO 2: Ciftleri IoU'ya gore buyukten kucuge sirala.
    # TODO 3: Sirayla gez; iki tarafi da bos olan cifti eslestir ve kullanildi diye isaretle.
    raise NotImplementedError
