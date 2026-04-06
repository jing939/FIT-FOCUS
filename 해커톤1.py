import cv2
import torch
from alpha_pose import create_model
from alpha_pose.utils import get_detector

# AlphaPose 모델 초기화
model = create_model('resnet50', pretrained=True)

# 웹캠으로 실시간 영상 캡처
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 모델을 사용하여 자세 추정
    poses, _, _ = model(frame)

    # 추적된 자세를 화면에 표시
    for pose in poses:
        for keypoint in pose:
            cv2.circle(frame, tuple(keypoint), 5, (0, 255, 0), -1)

    cv2.imshow("AlphaPose", frame)

    # 'q' 키를 눌러 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
