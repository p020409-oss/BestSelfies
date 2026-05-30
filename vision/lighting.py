import cv2
import numpy as np

from config import BACKLIGHT_THRESH

# ── 조명 분석 ─────────────────────────────────────────────────────────────────
def analyze_lighting(frame):
    h, w = frame.shape[:2]
    b = 60
    segs = [frame[:b, :], frame[h-b:, :], frame[:, :b], frame[:, w-b:]]
    bg   = np.concatenate([s.reshape(-1, 3) for s in segs]).astype(np.float32)
    bm, gm, rm = np.mean(bg[:, 0]), np.mean(bg[:, 1]), np.mean(bg[:, 2])
    hsv = cv2.cvtColor(bg.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sm = float(np.mean(hsv[:, 1]))
    if rm > bm + 25 and rm > gm + 15 and sm > 55:
        return "감성적인색", (30, 30, 210)
    if rm > bm + 15 and gm > bm + 5  and sm > 35:
        return "따뜻한색",   (0, 120, 255)
    return "밝은색", (210, 210, 210)

# ── 역광 감지 ─────────────────────────────────────────────────────────────────
def detect_backlight(frame, face_lm, w, h):
    if face_lm is None:
        return False

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    xs = [lm.x * w for lm in face_lm]
    ys = [lm.y * h for lm in face_lm]

    fx1, fy1 = max(0, int(min(xs))), max(0, int(min(ys)))
    fx2, fy2 = min(w, int(max(xs))), min(h, int(max(ys)))

    if fx2 <= fx1 or fy2 <= fy1:
        return False

    face_b = float(np.mean(gray[fy1:fy2, fx1:fx2]))

    # 얼굴이 충분히 밝으면 역광 아님
    if face_b > 90:
        return False

    bd = 55

    bg_b = float(np.mean([
        np.mean(gray[:bd, :]),
        np.mean(gray[h-bd:, :]),
        np.mean(gray[:, :bd]),
        np.mean(gray[:, w-bd:])
    ]))

    # 매우 강한 광원만 검출
    _, bright = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)

    fm = np.zeros_like(gray)

    p = 20

    fm[
        max(0, fy1-p):min(h, fy2+p),
        max(0, fx1-p):min(w, fx2+p)
    ] = 255

    direct = (
        np.sum(cv2.bitwise_and(bright, cv2.bitwise_not(fm)) > 0)
        / (h * w)
    ) > 0.08

    # OR → AND 로 변경
    return (bg_b - face_b) > BACKLIGHT_THRESH and direct
