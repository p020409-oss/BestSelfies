import mediapipe as mp

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    ImageSegmenter,
    ImageSegmenterOptions
)

# FaceMesh API 호환용 래퍼 클래스
class _FaceMeshCompat:
    # 기존 mp.solutions.face_mesh.FaceMesh 를 흉내내는 클래스
    class FaceMesh:
        def __init__(
            self,
            static_image_mode=False,      # 정적 이미지 모드 여부
            max_num_faces=1,             # 최대 탐지 얼굴 수
            refine_landmarks=True,       # 세부 랜드마크 사용 여부(현재 미사용)
            min_detection_confidence=0.5,# 얼굴 검출 최소 신뢰도
            min_tracking_confidence=0.5  # 얼굴 존재 최소 신뢰도
        ):

            # 모델 다운로드에 필요한 모듈
            import urllib.request, os, tempfile

            # FaceLandmarker 모델 다운로드 주소
            model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

            # 임시 폴더에 저장할 모델 경로
            self._model_path = os.path.join(
                tempfile.gettempdir(),
                "face_landmarker.task"
            )

            # 모델이 없으면 다운로드
            if not os.path.exists(self._model_path):
                print("[mediapipe] face_landmarker.task 다운로드 중...")
                urllib.request.urlretrieve(
                    model_url,
                    self._model_path
                )

            # FaceLandmarker 옵션 설정
            opts = FaceLandmarkerOptions(

                # 모델 파일 경로 지정
                base_options=mp_python.BaseOptions(model_asset_path=self._model_path),

                # 단일 이미지 처리 모드
                running_mode=mp_vision.RunningMode.IMAGE,

                # 최대 얼굴 수
                num_faces=max_num_faces,

                # 얼굴 검출 최소 신뢰도
                min_face_detection_confidence=min_detection_confidence,

                # 얼굴 존재 최소 신뢰도
                min_face_presence_confidence=min_tracking_confidence,

                # 블렌드셰이프 비활성화
                output_face_blendshapes=False,

                # 얼굴 변환 행렬 비활성화
                output_facial_transformation_matrixes=False,
            )

            # FaceLandmarker 생성
            self._det = FaceLandmarker.create_from_options(opts)

        # 기존 FaceMesh.process() 와 동일한 인터페이스 제공
        def process(self, rgb_frame):

            import numpy as np

            # numpy 배열을 MediaPipe 이미지로 변환
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # 얼굴 랜드마크 검출
            result = self._det.detect(mp_img)

            # 기존 FaceMesh 결과 형식으로 변환
            return _FaceResult(result)

        # with 문 지원
        def __enter__(self):
            return self

        # with 문 종료 처리
        def __exit__(self, *a):
            pass


# FaceMesh 결과 객체를 흉내냄
class _FaceResult:

    def __init__(self, result):

        # 얼굴이 검출된 경우
        if result.face_landmarks:

            # multi_face_landmarks 형식으로 변환
            self.multi_face_landmarks = [
                _LandmarkList(lms)
                for lms in result.face_landmarks
            ]

        else:
            # 얼굴이 없으면 None
            self.multi_face_landmarks = None


# 랜드마크 리스트 래퍼
class _LandmarkList:

    def __init__(self, lms):

        # 기존 face_landmarks.landmark 형식 유지
        self.landmark = lms

# SelfieSegmentation API와 호환되도록 만든 래퍼 클래스
class _SelfieSegCompat:

    # 기존 mp.solutions.selfie_segmentation.SelfieSegmentation을 흉내내는 클래스
    class SelfieSegmentation:

        # 객체 생성 시 실행
        def __init__(self, model_selection=1):

            # 모델 다운로드 및 파일 처리를 위한 모듈
            import urllib.request, os, tempfile

            # Selfie Segmenter 모델 다운로드 주소
            model_url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"

            # 임시 디렉토리에 저장할 모델 경로 생성
            self._model_path = os.path.join(
                tempfile.gettempdir(),
                "selfie_segmenter.tflite"
            )

            # 모델 파일이 존재하지 않으면 다운로드
            if not os.path.exists(self._model_path):
                print("[mediapipe] selfie_segmenter.tflite 다운로드 중...")
                urllib.request.urlretrieve(
                    model_url,
                    self._model_path
                )

            # ImageSegmenter 옵션 설정
            opts = ImageSegmenterOptions(

                # 사용할 모델 파일 지정
                base_options=mp_python.BaseOptions(
                    model_asset_path=self._model_path
                ),

                # 정적 이미지 처리 모드
                running_mode=mp_vision.RunningMode.IMAGE,

                # 클래스별 마스크는 출력하지 않음
                output_category_mask=False,

                # 신뢰도 마스크 출력
                output_confidence_masks=True,
            )

            # ImageSegmenter 객체 생성
            self._seg = ImageSegmenter.create_from_options(opts)

        # 기존 SelfieSegmentation.process()와 동일한 인터페이스 제공
        def process(self, rgb_frame):

            # numpy 사용
            import numpy as np

            # numpy 배열 이미지를 MediaPipe Image 객체로 변환
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # 사람 영역 분할 수행
            result = self._seg.segment(mp_img)

            # confidence mask가 존재하면 numpy 배열로 변환
            mask = (
                result.confidence_masks[0].numpy_view()
                if result.confidence_masks
                else None
            )

            # 기존 segmentation_mask 형식으로 반환
            return _SegResult(mask)

        # with 문 지원
        def __enter__(self):
            return self

        # with 문 종료 시 특별한 처리 없음
        def __exit__(self, *a):
            pass


# process() 결과를 기존 API 형식으로 맞추기 위한 클래스
class _SegResult:

    # 생성자
    def __init__(self, mask):

        # 기존 코드에서 사용하던
        # results.segmentation_mask 형태 제공
        self.segmentation_mask = mask


# 기존 코드와 호환되도록 별칭 생성
mp_face_mesh = _FaceMeshCompat

# 기존 코드와 호환되도록 별칭 생성
mp_selfie_seg = _SelfieSegCompat