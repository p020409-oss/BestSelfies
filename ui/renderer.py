import cv2
import numpy as np

from PIL import Image, ImageDraw

from utils.font_utils import _put, _text_sz

from vision.composition import thirds_pts

from vision.emotion import expression_match

from config import (
    KOREAN_LABELS,
    EMOTION_KR
)

# ── UI 렌더링 ─────────────────────────────────────────────────────────────────
def draw_ui(frame, face_lm, face_center, silhouettes, is_opt, arrows, coach_msgs,
            light_label, light_color, backlit, objects,
            emotion_result, rec_emotion, rec_msg, w, h):
    cx, cy = w // 2, h // 2

    # ── Phase 1: OpenCV ──────────────────────────────────────────────────────
    # 삼분할 격자
    for x in [w//3, 2*w//3]:
        cv2.line(frame, (x, 0), (x, h), (65, 65, 65), 1, cv2.LINE_AA)
    for y in [h//3, 2*h//3]:
        cv2.line(frame, (0, y), (w, y), (65, 65, 65), 1, cv2.LINE_AA)
    for px, py in thirds_pts(w, h):
        cv2.circle(frame, (px, py), 10, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.drawMarker(frame, (px, py), (90, 90, 90), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # 실루엣 윤곽선 (메인=색상, 엑스트라=무시)
    for c, is_main in silhouettes:
        if is_main:
            col = (0, 210, 0) if is_opt else (0, 0, 210)
            cv2.drawContours(frame, [c], -1, col, 3)

    # 최적 구도 외곽 테두리
    if is_opt and not backlit:
        cv2.rectangle(frame, (5, 5), (w-5, h-5), (0, 210, 0), 4)

    # 역광 경고 배경
    if backlit:
        warn = "[ 역광 감지 — 빛을 정면으로 받으세요 ]"
        ww, _ = _text_sz(warn, 22)
        cv2.rectangle(frame, (cx-ww//2-10, 46), (cx+ww//2+10, 74), (0, 0, 150), cv2.FILLED)

    # 이동 화살표
    if face_center and arrows and not backlit:
        fx, fy = face_center
        AL, AC = 80, (0, 50, 255)
        tgt = {
            "MOVE_LEFT":  (fx - AL, fy),
            "MOVE_RIGHT": (fx + AL, fy),
            "MOVE_UP":    (fx, fy - AL),
            "MOVE_DOWN":  (fx, fy + AL),
        }
        for act in arrows:
            if act in tgt:
                cv2.arrowedLine(frame, (fx, fy), tgt[act], AC, 3, tipLength=0.35)

    # 사물 바운딩 박스
    for lbl, box, _ in objects:
        cv2.rectangle(frame,
                      (int(box[0]), int(box[1])), (int(box[2]), int(box[3])),
                      (200, 180, 0), 2)

    # 하단 코치 패널 반투명 배경
    all_coach = []
    if face_lm is not None and not backlit:
        all_coach.append(f"💡 {rec_msg}")
    all_coach += [f"📸 {m}" for m in coach_msgs if m not in ("얼굴이 감지되지 않습니다",)]
    if all_coach:
        ph = len(all_coach) * 28 + 16
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - ph), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # ── Phase 2: PIL 한국어 텍스트 ───────────────────────────────────────────
    img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)

    # 좌상단: 조명 + 사물 목록
    _put(draw, f"조명: {light_label}", (12, 12), 24, light_color, bg=(15, 15, 15), pad=6)
    y_s = 12 + _text_sz(f"조명: {light_label}", 24)[1] + 14
    if objects:
        _put(draw, "인식된 사물:", (12, y_s), 16, (160, 160, 160), bg=(15, 15, 15), pad=4)
        y_s += 24
        for lbl, box, _ in objects:
            kr = KOREAN_LABELS.get(lbl, lbl)
            _put(draw, f"  • {kr}", (12, y_s), 16, (0, 200, 255), bg=(15, 15, 15), pad=3)
            y_s += 22
            _put(draw, kr, (int(box[0]), max(0, int(box[1]) - 20)),
                 13, (200, 180, 0), bg=(20, 20, 20), pad=3)

    # 우상단: 표정 인식
    if emotion_result and emotion_result[0]:
        emo_name, emo_score = emotion_result
        emo_kr  = EMOTION_KR.get(emo_name, emo_name)
        emo_txt = f"표정: {emo_kr}  {int(emo_score*100)}%"
        ew, _   = _text_sz(emo_txt, 18)
        _put(draw, emo_txt, (w - ew - 12, 12), 18, (210, 210, 210), bg=(15, 15, 15), pad=4)
        # 표정 일치 판정
        if expression_match(emo_name, rec_emotion):
            ok_txt = "✨ 완벽한 표정입니다!"
            ow, _  = _text_sz(ok_txt, 17)
            _put(draw, ok_txt, (w - ow - 12, 36), 17, (0, 220, 120), bg=(0, 40, 10), pad=4)

    # 중앙 상단: 역광 경고
    if backlit:
        warn = "[ 역광 감지 — 빛을 정면으로 받으세요 ]"
        ww, _ = _text_sz(warn, 22)
        _put(draw, warn, (cx - ww//2, 52), 22, (255, 255, 255))

    # 중앙: 최적 구도 or 얼굴 없음
    if is_opt and not backlit:
        opt = "사물 포함 최적 구도!" if objects else "최적 구도!"
        sz  = 44 if objects else 56
        ow, oh = _text_sz(opt, sz)
        _put(draw, opt, (cx - ow//2, cy - oh//2), sz, (0, 210, 0))
    elif face_lm is None:
        nd = "얼굴이 감지되지 않습니다"
        nw, nh = _text_sz(nd, 24)
        _put(draw, nd, (cx - nw//2, cy - nh//2), 24, (0, 150, 255))

    # 하단: 코치 패널 텍스트
    if all_coach:
        ph   = len(all_coach) * 28 + 16
        py_c = h - ph + 8
        for line in all_coach:
            _put(draw, line, (14, py_c), 14, (230, 220, 190))
            py_c += 28

    _put(draw, "ESC: 종료", (10, h - 18), 14, (100, 100, 100))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)