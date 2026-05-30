import cv2
import numpy as np

from config import (
    MAIN_RATIO,
    MIN_PERSON_AREA
)

# ── 인물 실루엣 ───────────────────────────────────────────────────────────────
def get_silhouettes(mask, persons, w, h):
    if mask is None:
        return []
    bm = (mask > 0.5).astype(np.uint8) * 255
    if not persons:
        cs, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            if cv2.contourArea(c) > 500:
                return [(c, True)]
        return []
    sorted_p = sorted(persons, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    max_a    = (sorted_p[0][2]-sorted_p[0][0]) * (sorted_p[0][3]-sorted_p[0][1])
    result   = []
    for b in sorted_p:
        area    = (b[2]-b[0]) * (b[3]-b[1])
        is_main = area >= max_a * MAIN_RATIO and area >= MIN_PERSON_AREA
        x1, y1  = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2  = min(w, int(b[2])), min(h, int(b[3]))
        reg = np.zeros((h, w), np.uint8)
        reg[y1:y2, x1:x2] = 255
        pm  = cv2.bitwise_and(bm, reg)
        cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            if cv2.contourArea(c) > 300:
                result.append((c, is_main))
    return result