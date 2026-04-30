import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageOps
import numpy as np
import cv2
import os
import math

# 1. 아이폰 HEIC/HEIF 이미지 지원 설정
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

st.set_page_config(page_title="초정밀 균열 진단 AI", page_icon="🏗️", layout="wide")
st.title("🏗️ 콘크리트 균열 정밀 진단 시스템 V3")
st.write("단순 탐지를 넘어 **자동 스케일 추정**, **보수적 마스킹 교정**, 그리고 **최대 균열 폭(mm)**을 정량적으로 산출하는 고도화 시스템입니다.")

if not HEIC_SUPPORTED:
    st.warning("💡 아이폰 HEIC 업로드 지원을 위해 서버 배포 시 pillow-heif 설치가 필요합니다.")

# 2. 모델 경로 설정 (서버/로컬 공용)
# 서버(GitHub)에 올렸을 때는 현재 폴더에서 찾고, 없으면 맥북 바탕화면에서 찾습니다.
if os.path.exists("bestcrack.pt"):
    MODEL_PATH = "bestcrack.pt"
else:
    MODEL_PATH = os.path.expanduser("~/Desktop/bestcrack.pt")

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

try:
    model_crack = load_model()
    st.success(f"✅ V3 AI 엔진 로드 완료!")
except Exception as e:
    st.error(f"❌ 모델 파일을 찾을 수 없습니다. (파일명: bestcrack.pt) \n에러: {e}")
    st.stop()

# 정밀 분석 및 시각화 함수
def analyze_and_draw(image_np, results_crack, dilation_iter):
    draw_img = image_np.copy()
    overlay = image_np.copy()
    
    if not results_crack or len(results_crack) == 0: 
        return draw_img, 0, 0
        
    result = results_crack[0]
    color = (255, 0, 0) # 빨간색
    
    mask_canvas = np.zeros(image_np.shape[:2], dtype=np.uint8)
    
    if result.masks is not None:
        for mask in result.masks.xy:
            if len(mask) > 0:
                pts = np.array(mask, np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(mask_canvas, [pts], 1)
                
    if dilation_iter > 0:
        kernel = np.ones((3, 3), np.uint8)
        mask_canvas = cv2.dilate(mask_canvas, kernel, iterations=dilation_iter)
        
    overlay[mask_canvas == 1] = color
    
    max_thickness_px = 0
    if np.sum(mask_canvas) > 0:
        dist_transform = cv2.distanceTransform(mask_canvas, cv2.DIST_L2, 3)
        max_radius_px = np.max(dist_transform)
        max_thickness_px = max_radius_px * 2 
        
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(draw_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(draw_img, f"Crack {conf:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.addWeighted(overlay, 0.5, draw_img, 0.5, 0, draw_img)
    
    total_pixels = int(np.sum(mask_canvas))
    return draw_img, total_pixels, max_thickness_px

# 3. 입력 방식 선택 (업로드 vs 카메라 촬영)
allowed_types = ["jpg", "jpeg", "png"]
if HEIC_SUPPORTED: allowed_types.extend(["heic", "heif"])

st.markdown("---")
tab1, tab2 = st.tabs(["📁 이미지 업로드", "📸 현장 실시간 촬영"])

uploaded_file = None

with tab1:
    up_file = st.file_uploader(f"이미지 선택 ({', '.join(allowed_types).upper()})", type=allowed_types)
    if up_file:
        uploaded_file = up_file

with tab2:
    cam_file = st.camera_input("스마트폰 카메라로 균열을 찍어주세요")
    if cam_file:
        uploaded_file = cam_file

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)
    
    st.markdown("### ⚙️ V3 정밀 튜닝 및 스케일 자동 추정")
    
    col_set1, col_set2, col_set3 = st.columns(3)
    
    with col_set1:
        # 아이폰 측정 앱으로 잰 거리를 여기에 입력
        shooting_distance_m = st.number_input("🚶‍♂️ 촬영 거리 (미터)", min_value=0.1, value=1.0, step=0.1)
    with col_set2:
        conf_threshold = st.slider("탐지 민감도", 0.05, 0.95, 0.25, 0.05)
    with col_set3:
        dilation_level = st.slider("마스킹 팽창 교정", 0, 5, 1)
        
    analyze_btn = st.button("🚀 초정밀 AI 진단 시작", type="primary", use_container_width=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🖼️ 분석 대상")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("✨ AI 분석 결과")
        
        if analyze_btn:
            with st.spinner('AI 연산 중...'):
                try:
                    img_array = np.array(image.convert("RGB"))
                    img_shape = img_array.shape 
                    
                    fov_radians = math.radians(70 / 2) # 표준 화각 70도 가정
                    predicted_real_width_cm = 2 * (shooting_distance_m * 100) * math.tan(fov_radians)
                    
                    image_width_px = img_shape[1]
                    cm_per_pixel = predicted_real_width_cm / image_width_px
                    mm_per_pixel = cm_per_pixel * 10
                    area_per_pixel_cm2 = cm_per_pixel ** 2
                    
                    res_crack = model_crack.predict(source=img_array, conf=conf_threshold, verbose=False)
                    final_image, crack_area_px, max_thickness_px = analyze_and_draw(img_array, res_crack, dilation_level)
                    
                    st.image(final_image, use_container_width=True)
                    
                    if crack_area_px > 0:
                        st.success(f"🚨 **분석 완료!**")
                        
                        crack_area_cm2 = crack_area_px * area_per_pixel_cm2
                        max_thickness_mm = max_thickness_px * mm_per_pixel
                        
                        m1, m2, m3 = st.columns(3)
                        m1.metric(label="📐 식별 면적", value=f"{crack_area_cm2:.2f} cm²")
                        m2.metric(label="🔥 최대 균열 폭", value=f"{max_thickness_mm:.2f} mm")
                        
                        if max_thickness_mm >= 0.3:
                            safety_status = "⚠️ 보수 필요"
                        else:
                            safety_status = "✅ 양호"
                        m3.metric(label="📋 안전 진단", value=safety_status)
                        
                    else:
                        st.info("탐지된 균열이 없습니다.")
                except Exception as e:
                    st.error(f"예측 중 오류 발생: {e}")