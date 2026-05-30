import cv2
import numpy as np

from ultralytics import YOLO

from config import (
    YOLO_INTERVAL,
    EMOTION_INTERVAL
)

from utils.async_task import AsyncTask

from vision.mediapipe_compat import (
    mp_face_mesh,
    mp_selfie_seg
)

from vision.lighting import (
    analyze_lighting,
    detect_backlight
)

from vision.composition import evaluate

from vision.segmentation import get_silhouettes

from vision.emotion import (
    run_fer,
    recommend_expression,
    _EMOTION_OK,
    _FER
)

from detection.yolo_detector import run_yolo
from ui.renderer import draw_ui

# ── 메인 ──────────────────────────────────────────────────────────────────────
def main():
    print("[초기화] YOLO 모델 로딩 중... (첫 실행 시 자동 다운로드)")
    yolo = YOLO("yolov8n.pt")

    fer_det = None
    if _EMOTION_OK:
        print("[초기화] 표정 인식 모델 로딩 중...")
        fer_det = _FER(mtcnn=False)
    else:
        print("[경고] FER 없음 → pip install fer 로 설치하면 표정 인식이 활성화됩니다.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[오류] 웹캠을 열 수 없습니다.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    yolo_task    = AsyncTask()
    emotion_task = AsyncTask()

    with mp_face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh, \
         mp_selfie_seg.SelfieSegmentation(model_selection=1) as seg:

        fn       = 0
        persons  = []
        objects  = []
        emotion_result = None

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # YOLO: 백그라운드 스레드, 매 YOLO_INTERVAL 프레임
            if fn % YOLO_INTERVAL == 0:
                yolo_task.run(run_yolo, yolo, frame.copy())
            yr = yolo_task.get()
            if yr is not None:
                persons, objects = yr

            # FER: 백그라운드 스레드, 매 EMOTION_INTERVAL 프레임
            if fer_det and fn % EMOTION_INTERVAL == 0:
                emotion_task.run(run_fer, fer_det, frame.copy())
            er = emotion_task.get()
            if er is not None and er[0] is not None:
                emotion_result = er

            fn += 1

            # MediaPipe: 메인 스레드 (상태 공유 불가)
            face_res = face_mesh.process(rgb)
            face_lm  = (face_res.multi_face_landmarks[0].landmark
                        if face_res.multi_face_landmarks else None)
            seg_mask = seg.process(rgb).segmentation_mask

            if face_lm:
                xs = [lm.x * w for lm in face_lm]
                ys = [lm.y * h for lm in face_lm]
                face_center = (int(np.mean(xs)), int(np.mean(ys)))
            else:
                face_center = None

            light_label, light_color = analyze_lighting(frame)
            backlit     = detect_backlight(frame, face_lm, w, h)
            silhouettes = get_silhouettes(seg_mask, persons, w, h)
            rec_emo, rec_msg = recommend_expression(light_label, objects)
            is_opt, arrows, coach = evaluate(
                face_lm, face_center, w, h, backlit, objects, silhouettes)

            frame = draw_ui(frame, face_lm, face_center, silhouettes,
                            is_opt, arrows, coach,
                            light_label, light_color, backlit, objects,
                            emotion_result, rec_emo, rec_msg, w, h)

            cv2.imshow("AI 사진 감독  [ESC: 종료]", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()