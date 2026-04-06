from flask import Flask, render_template, request, redirect, url_for
from PIL import Image
import numpy as np
import cv2
import os

app = Flask(__name__)

# 기준 이미지 경로
REFERENCE_IMAGE_PATH = "OIP.jpg"

# 업로드 파일이 저장될 폴더
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def calculate_similarity(image_path):
    # 기준 이미지 로드
    reference_image = cv2.imread(REFERENCE_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    input_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 이미지 크기 맞추기
    input_image = cv2.resize(input_image, (reference_image.shape[1], reference_image.shape[0]))

    # 이미지 비교 (Normalized Cross-Correlation)
    result = cv2.matchTemplate(reference_image, input_image, cv2.TM_CCOEFF_NORMED)
    similarity = float(np.max(result)) * 100  # 유사도 (0~100%)
    return round(similarity, 2)

@app.route("/", methods=["GET"])
def index():
    return render_template("해커톤.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return redirect("/")
    
    # 업로드된 파일 처리
    uploaded_file = request.files["image"]
    
    # 파일 이름 안전하게 처리
    filename = uploaded_file.filename
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    uploaded_file.save(image_path)

    # 유사도 계산
    similarity = calculate_similarity(image_path)

    # 결과 렌더링
    return render_template("해커톤.html", result=similarity, image_url=url_for('static', filename=f'uploads/{filename}'))

if __name__ == "__main__":
    app.run(debug=True)
