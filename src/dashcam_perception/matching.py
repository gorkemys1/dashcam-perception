from __future__ import annotations

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def iou(a: Box, b: Box) -> float:
    """İki kutunun kesişim alanının birleşim alanına oranı (0.0 - 1.0)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    w, h = max(x2 - x1, 0), max(y2 - y1, 0)
    inter = h * w
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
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
    pairs = []
    for i, pred in enumerate(predictions):
        for j, truth in enumerate(ground_truth):
            score = iou(pred, truth)
            if score >= iou_threshold:
                pairs.append((score, i, j))
    pairs.sort(reverse=True)

    matches = []
    used_predictions = set()
    used_truths = set()

    for _score, i, j in pairs:
        if i in used_predictions or j in used_truths:
            continue
        matches.append((i, j))
        used_predictions.add(i)
        used_truths.add(j)

    return matches
