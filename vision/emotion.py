from config import (
    FOOD_ITEMS,
    COZY_ITEMS
)

try:
    from fer import FER as _FER
    _EMOTION_OK = True
except ImportError:
    _FER = None
    _EMOTION_OK = False

# ── 표정 추천 ─────────────────────────────────────────────────────────────────
def recommend_expression(light_label, objects):
    obj_set  = {o[0] for o in objects}
    has_food = bool(obj_set & FOOD_ITEMS)
    has_cozy = bool(obj_set & COZY_ITEMS)
    if light_label == "따뜻한색":
        if has_food:
            return "happy", "☕ 음식·음료 + 따뜻한 조명 → 부드러운 미소를 지어보세요!"
        return "happy", "따뜻한 조명이 감돕니다. 밝은 미소가 잘 어울려요!"
    if light_label == "감성적인색":
        return "neutral", "시크한 분위기. 무표정이나 강렬한 눈빛을 연출해 보세요."
    if has_cozy:
        return "happy", "밝고 아늑한 공간! 환한 미소로 사진을 완성하세요."
    return "neutral", "자연스러운 표정이 가장 잘 어울립니다."

def expression_match(detected, recommended):
    if recommended == "happy":
        return detected in ("happy", "surprise")
    return detected == recommended

# ── FER 워커 ──────────────────────────────────────────────────────────────────
def run_fer(fer_det, frame_bgr):
    res = fer_det.detect_emotions(frame_bgr)
    if res:
        emo = res[0]["emotions"]
        dom = max(emo, key=emo.get)
        return dom, emo[dom]
    return None, 0.0