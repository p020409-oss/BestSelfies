import math

from config import *

# ── 삼분할 & 얼굴 방향(리드룸) ───────────────────────────────────────────────
def thirds_pts(w, h):
    return [(w//3, h//3), (2*w//3, h//3), (w//3, 2*h//3), (2*w//3, 2*h//3)]

def face_direction(face_lm):
    """
    코 끝(landmark 4)이 두 눈 중점 대비 얼마나 치우쳤는지로 얼굴 방향 추정.
    turn > 0  → 화면 기준 오른쪽 응시
    turn < 0  → 화면 기준 왼쪽 응시
    """
    if face_lm is None or len(face_lm) <= 263:
        return 0.0, "frontal"
    le, re, nose = face_lm[33], face_lm[263], face_lm[4]
    eye_mid = (le.x + re.x) / 2
    eye_w   = abs(re.x - le.x)
    if eye_w < 0.01:
        return 0.0, "frontal"
    turn = (nose.x - eye_mid) / eye_w
    if   turn >  LOOK_THRESHOLD: return turn, "right"
    elif turn < -LOOK_THRESHOLD: return turn, "left"
    return turn, "frontal"

def detect_pitch(face_lm):
    """
    얼굴 상하 각도(pitch) 추정
    return:
        "up"    -> 카메라가 아래쪽에 있음 (올려다보는 구도)
        "down"  -> 카메라가 위쪽에 있음
        "front" -> 정상
    """

    if face_lm is None or len(face_lm) <= 152:
        return "front", 0.0

    nose = face_lm[4]
    chin = face_lm[152]

    left_eye  = face_lm[33]
    right_eye = face_lm[263]

    eye_y = (left_eye.y + right_eye.y) / 2

    eye_to_nose  = abs(nose.y - eye_y)
    nose_to_chin = abs(chin.y - nose.y)

    if nose_to_chin < 0.001:
        return "front", 0.0

    ratio = eye_to_nose / nose_to_chin

    # 카메라가 아래쪽 → 턱 강조
    if ratio < PITCH_THRESHOLD:
        return "up", ratio

    # 카메라가 위쪽 → 이마 강조 0.42->0.50
    if ratio > 0.50:
        return "down", ratio

    return "front", ratio

def preferred_thirds(face_lm, w, h):
    """리드룸을 고려한 최적 삼분할 교차점 반환."""
    _, direction = face_direction(face_lm)
    if   direction == "right": return [(w//3, h//3), (w//3, 2*h//3)], direction
    elif direction == "left":  return [(2*w//3, h//3), (2*w//3, 2*h//3)], direction
    return thirds_pts(w, h), direction

# ── 헤드룸 체크 ───────────────────────────────────────────────────────────────
def check_headroom(face_lm, h):
    if face_lm is None:
        return None, None
    top_y = min(lm.y * h for lm in face_lm)
    ratio = top_y / h
    if ratio < HEADROOM_MIN:
        return "HEADROOM_LOW",  "머리 위 공간이 너무 답답해요. 카메라를 위로 올려주세요."
    if ratio > HEADROOM_MAX:
        return "HEADROOM_HIGH", "머리 위 여백이 너무 많습니다. 카메라를 아래로 내려주세요."
    return None, None

# ── 구도 평가 ─────────────────────────────────────────────────────────────────
def evaluate(face_lm, face_center, w, h, backlit, objects, silhouettes):
    """
    Returns (is_optimal, arrow_actions, coach_msgs)
    arrow_actions : ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN"]
    coach_msgs    : 한국어 코치 텍스트 리스트
    """
    if face_lm is None:
        return False, [], ["얼굴이 감지되지 않습니다"]
    if backlit:
        return False, [], ["역광! 빛을 등지지 마세요"]

    arrows = []
    coach  = []
    cx, cy = face_center
    xs = [lm.x * w for lm in face_lm]
    ys = [lm.y * h for lm in face_lm]
    m  = EDGE_MARGIN
    too_close = (min(xs) < w*m or max(xs) > w*(1-m) or
                 min(ys) < h*m or max(ys) > h*(1-m))
    if too_close:
        coach.append("피사체가 너무 가깝습니다. 카메라를 뒤로 이동하거나 줌 아웃하세요.")

    # 헤드룸
    hr_act, hr_msg = check_headroom(face_lm, h)
    if hr_act:
        coach.append(hr_msg)
        if hr_act == "HEADROOM_LOW":  arrows.append("MOVE_UP")
        if hr_act == "HEADROOM_HIGH": arrows.append("MOVE_DOWN")

    # 고개 기울기
    pitch_dir = "front"
    
    if len(face_lm) > 263:
        # 상하 각도(pitch) : 카메라를 아래 각도에서 비추는 경우 방지
        pitch_dir, pitch_ratio = detect_pitch(face_lm)

        if pitch_dir == "up":
            coach.append(
                "카메라가 얼굴 아래쪽에 있습니다. 카메라를 조금 위로 올려주세요."
            )

        elif pitch_dir == "down":
            coach.append(
                "카메라가 너무 위쪽에 있습니다. 카메라를 조금 내려주세요."
            )

        le, re = face_lm[33], face_lm[263]
        ang = math.degrees(math.atan2((re.y-le.y)*h, (re.x-le.x)*w))
        # ANGLE_THRESHOLD -> ANGLE_THRESHOLD * 1.7 : 약간의 자연스러운 틀어짐 허용
        if ang >  ANGLE_THRESHOLD * 1.7:
            coach.append("고개가 오른쪽으로 기울어져 있습니다. 왼쪽으로 바로 세워주세요.")
        elif ang < -ANGLE_THRESHOLD * 1.7:
            coach.append("고개가 왼쪽으로 기울어져 있습니다. 오른쪽으로 바로 세워주세요.")

    # 엑스트라 인물
    extras = sum(1 for _, is_main in silhouettes if not is_main)
    if extras >= 2:
        coach.append("주인공 뒤에 사람이 너무 많습니다. 각도를 조금 틀어보세요.")

    # 삼분할 + 리드룸
    pref, look_dir = preferred_thirds(face_lm, w, h)
    nx, ny = min(pref, key=lambda p: math.hypot(cx-p[0], cy-p[1]))
    dist   = math.hypot(cx-nx, cy-ny)
    thr    = THIRDS_THRESHOLD + (30 if objects else 0)
    on_thirds = dist <= thr

    if not on_thirds:
        dx, dy = nx - cx, ny - cy
        if look_dir == "right":
            coach.append("시선이 향하는 쪽에 여백이 부족합니다. 카메라를 왼쪽으로 이동하세요.")
        elif look_dir == "left":
            coach.append("시선이 향하는 쪽에 여백이 부족합니다. 카메라를 오른쪽으로 이동하세요.")
        if abs(dx) > 30:
            arrows.append("MOVE_RIGHT" if dx > 0 else "MOVE_LEFT")
        if abs(dy) > 30:
            arrows.append("MOVE_DOWN"  if dy > 0 else "MOVE_UP")

    pitch_ok = (pitch_dir == "front")

    # coach 메시지가 있어도 최적 가능하게 수정
    minor_issue = len(coach) <= 1

    is_opt = (
        not too_close
        and hr_act is None
        and on_thirds
        and pitch_ok
        and minor_issue
    )
    return is_opt, arrows, coach