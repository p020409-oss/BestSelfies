THIRDS_THRESHOLD = 120    # 삼분할 교차점 허용 거리(px) 90->120
ANGLE_THRESHOLD  = 9.0   # 고개 기울기 임계값(도) 5.0->9.0
BACKLIGHT_THRESH = 65    # 역광 판정 밝기 차이 40->65
EDGE_MARGIN      = 0.06  # 가장자리 여백 비율
MAIN_RATIO       = 0.45  # 메인 피사체 최소 크기 비율
MIN_PERSON_AREA  = 4000
YOLO_CONF        = 0.40
YOLO_INTERVAL    = 3     # YOLO 실행 간격(프레임)
EMOTION_INTERVAL = 10    # 표정 인식 간격(프레임)
HEADROOM_MIN     = 0.05  # 헤드룸 최소 비율
HEADROOM_MAX     = 0.20  # 헤드룸 최대 비율
LOOK_THRESHOLD   = 0.08  # 리드룸 판정 얼굴 방향 임계값
PITCH_THRESHOLD = 0.12 # 카메라 상하 각도 0.16->0.12
FONT_PATH        = "C:/Windows/Fonts/malgun.ttf"

FOOD_ITEMS = {"cake","cup","donut","pizza","sandwich","banana","apple",
              "wine glass","bowl","hot dog","orange","broccoli","carrot"}
COZY_ITEMS = FOOD_ITEMS | {"potted plant","book","vase","teddy bear"}

KOREAN_LABELS = {
    "cake":"케이크","cup":"컵","donut":"도넛","pizza":"피자",
    "sandwich":"샌드위치","bottle":"병","banana":"바나나","apple":"사과",
    "orange":"오렌지","broccoli":"브로콜리","carrot":"당근",
    "hot dog":"핫도그","wine glass":"와인잔","fork":"포크",
    "knife":"칼","spoon":"숟가락","bowl":"그릇",
    "chair":"의자","dining table":"테이블","couch":"소파",
    "bed":"침대","potted plant":"화분","sink":"싱크대",
    "laptop":"노트북","mouse":"마우스","keyboard":"키보드",
    "cell phone":"스마트폰","remote":"리모컨","tv":"TV",
    "monitor":"모니터","microwave":"전자레인지","oven":"오븐",
    "refrigerator":"냉장고","toaster":"토스터",
    "umbrella":"우산","handbag":"가방","backpack":"배낭",
    "tie":"넥타이","suitcase":"여행가방",
    "book":"책","clock":"시계","vase":"화병","scissors":"가위",
    "toothbrush":"칫솔","hair drier":"헤어드라이기",
    "bench":"벤치","sports ball":"공","teddy bear":"인형",
    "bird":"새","cat":"고양이","dog":"강아지","horse":"말",
    "cow":"소","elephant":"코끼리","bear":"곰",
    "bicycle":"자전거","car":"자동차","motorcycle":"오토바이",
    "airplane":"비행기","bus":"버스","train":"기차",
    "truck":"트럭","boat":"보트","toilet":"변기", "straw":"빨대"
}

# 카페 플라스틱 잔 탐지 오류 해결
DRINK_CLASSES = {"cup":"컵", 
                 "wine glass":"와인잔",
                 "bottle":"병", 
                 "toothbrush": "칫솔", 
                 "cell phone": "스마트폰"}

EMOTION_KR = {
    "angry":"화남","disgust":"싫음","fear":"두려움",
    "happy":"행복","sad":"슬픔","surprise":"놀람","neutral":"무표정",
}