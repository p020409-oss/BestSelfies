from config import (
    YOLO_CONF,
    DRINK_CLASSES,
    KOREAN_LABELS
)

# ── YOLO 워커 ─────────────────────────────────────────────────────────────────
def run_yolo(yolo, frame):
    res = yolo(frame, verbose=False, conf=YOLO_CONF)[0]

    persons = []
    objects = []

    for box in res.boxes:
        cls = int(box.cls[0])
        nm  = res.names[cls]

        xy  = box.xyxy[0].cpu().numpy()
        cf  = float(box.conf[0])

        x1, y1, x2, y2 = xy

        w_box = x2 - x1
        h_box = y2 - y1

        ratio = h_box / max(w_box, 1)

        # 사람
        if nm == "person":
            persons.append(xy)
            continue

        # ─────────────────────────────
        # 음료 관련 후처리
        # ─────────────────────────────

        # 와인잔 → 컵
        if nm == "wine glass":

            if ratio > 1.3:
                nm = "cup"

        # bottle 오탐
        elif nm == "bottle" and cf < 0.60:
            nm = "cup"

        # 빨대 → toothbrush 오탐
        elif nm == "toothbrush":

            area = w_box * h_box

            # 실제 빨대 수준 크기
            is_straw_shape = (
                ratio > 4.0 and
                w_box < 40 and
                h_box > 80 and
                area < 3500
            )

            if is_straw_shape:
                nm = "straw"

        # 컵 → 스마트폰 오탐 보정
        elif nm == "cell phone":

            area = w_box * h_box

            # 세로형 + 중간 크기
            if ratio > 1.4 and area > 1500:
                nm = "cup"

        # 음료 통합
        if nm in DRINK_CLASSES:
            nm = "cup"

        # 저장
        if nm in KOREAN_LABELS:
            objects.append((nm, xy, cf))

    return persons, objects[:5]