from __future__ import annotations


def ground_distance(
    bottom: float, focal: float, horizon: float, camera_height: float
) -> float | None:
    """Kutunun alt kenarından aracın mesafesi (metre). Yol düz varsayılır.

    Alt kenar ufuktaysa veya üstündeyse mesafe hesaplanmaz, None döner.
    """

    difference = bottom - horizon

    if difference <= 0:
        return None

    distance = (focal * camera_height) / (difference)

    return distance
