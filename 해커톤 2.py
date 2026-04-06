import cv2
import torch
from alpha_pose import create_model
from alpha_pose.utils import get_detector

# AlphaPose 모델과 얼굴 인식 및 자세 추적 모델을 초기화합니다.
model = create_model('resnet50', pretrained=True)
detector = get_detector()

# 웹캠을 통해 실시간으로 영상 캡처
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # AlphaPose 모델을 사용하여 사람의 자세 추적
    poses, _, _ = model(frame)
    
    # 추적된 자세를 화면에 그립니다
    for pose in poses:
        for keypoint in pose:
            cv2.circle(frame, tuple(keypoint), 5, (0, 255, 0), -1)
    
    # 추적된 자세가 그려진 영상을 출력합니다.
    cv2.imshow('AlphaPose', frame)

    # 'q'를 눌러 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
