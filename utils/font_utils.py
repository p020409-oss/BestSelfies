from PIL import Image, ImageDraw, ImageFont
from config import FONT_PATH

# 이미 생성한 폰트 객체를 저장해두는 딕셔너리
# 같은 크기의 폰트를 여러 번 생성하지 않아 성능 향상
_font_cache: dict = {}


# 지정한 크기의 폰트 객체를 반환하는 함수
def _font(size: int):

    # 해당 크기의 폰트가 캐시에 없으면
    if size not in _font_cache:

        try:
            # FONT_PATH에 있는 폰트 파일을 로드
            _font_cache[size] = ImageFont.truetype(FONT_PATH, size)

        except:
            # 폰트 로드 실패 시 기본 폰트 사용
            _font_cache[size] = ImageFont.load_default()

    # 캐시된 폰트 반환
    return _font_cache[size]


# 문자열의 픽셀 크기(width, height)를 계산하는 함수
def _text_sz(text: str, size: int):

    # 임시 이미지를 생성하여 Draw 객체 생성
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    # 텍스트가 차지하는 경계 상자 계산
    b = d.textbbox(
        (0, 0),
        text,
        font=_font(size)
    )

    # (너비, 높이) 반환
    return b[2] - b[0], b[3] - b[1]


# 이미지에 텍스트를 그리는 함수
def _put(draw, text: str, xy, size: int, bgr, bg=None, pad: int = 5):

    # 지정한 크기의 폰트 가져오기
    f = _font(size)

    # 텍스트 시작 위치
    x, y = xy

    # 텍스트가 차지하는 영역 계산
    bbox = draw.textbbox(
        (x, y),
        text,
        font=f
    )

    # 배경색이 지정된 경우
    if bg is not None:

        # 텍스트 뒤에 사각형 배경 생성
        draw.rectangle(
            [
                bbox[0] - pad,  # 왼쪽
                bbox[1] - pad,  # 위쪽
                bbox[2] + pad,  # 오른쪽
                bbox[3] + pad   # 아래쪽
            ],

            # OpenCV(BGR) → PIL(RGB) 변환
            fill=(bg[2], bg[1], bg[0])
        )

    # 텍스트 출력
    draw.text(

        # 출력 위치
        (x, y),

        # 출력 문자열
        text,

        # 사용할 폰트
        font=f,

        # OpenCV(BGR) → PIL(RGB) 변환
        fill=(bgr[2], bgr[1], bgr[0])
    )