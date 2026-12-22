from __future__ import annotations

from collections import deque
from dataclasses import replace

from dashcam_perception.tracker import Track


class ClassSmoother:
    """Her track_id için son N karedeki sınıf oylarından güven ağırlıklı çoğunluk sınıfını seçer."""

    def __init__(self, names: dict[int, str], window: int = 30, max_age: int = 60) -> None:
        if window < 1:
            raise ValueError(f"window en az 1 olmali, gelen: {window}")

        self._names = names
        self._window = window
        self._max_age = max_age
        self._history: dict[int, deque[tuple[int, float]]] = {}
        self._last_seen: dict[int, int] = {}
        self._frame = 0

    def update(self, tracks: list[Track]) -> list[Track]:

        self._frame += 1

        voted_tracks: list[Track] = []
        for track in tracks:
            tid = track.track_id
            if tid not in self._history:
                self._history[tid] = deque(maxlen=self._window)
            self._history[tid].append((track.class_id, track.confidence))
            self._last_seen[tid] = self._frame

            scores: dict[int, float] = {}
            for cls_id, conf in self._history[tid]:
                scores[cls_id] = scores.get(cls_id, 0.0) + conf
            best_class_id = max(scores, key=lambda cid: scores[cid])

            voted_track = replace(
                track,
                class_id=best_class_id,
                class_name=self._names[best_class_id],
            )
            voted_tracks.append(voted_track)

        stale_ids = [
            tid
            for tid, last_frame in self._last_seen.items()
            if self._frame - last_frame > self._max_age
        ]
        for tid in stale_ids:
            del self._last_seen[tid]
            self._history.pop(tid, None)

        return voted_tracks
