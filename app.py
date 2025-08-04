import cv2
import streamlit as st
import tempfile
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # or yolov8s.pt, yolov8m.pt

# App UI
st.title("🔍 YOLOv8 Object Detection")
input_type = st.sidebar.selectbox("Choose Input Type", ("Webcam", "Image", "Video"))

class_names = model.names  # Class labels from YOLO model


# Function to draw boxes
def draw_boxes(frame, results):
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{class_names[cls]} {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    return frame


# ----------- Webcam Detection -----------
if input_type == "Webcam":
    run = st.checkbox('Start Webcam')
    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.warning("Webcam error.")
            break

        results = model.predict(source=frame, imgsz=640, conf=0.5, verbose=False)[0]
        annotated = draw_boxes(frame.copy(), results)
        FRAME_WINDOW.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

    cap.release()

# ----------- Image Upload Detection -----------
elif input_type == "Image":
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)

        results = model.predict(source=image_np, imgsz=640, conf=0.5, verbose=False)[0]
        annotated = draw_boxes(image_np.copy(), results)

        st.image(annotated, caption="Detected Image", use_column_width=True)

# ----------- Video Upload Detection -----------
elif input_type == "Video":
    uploaded_video = st.file_uploader("Upload a Video", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)
        FRAME_WINDOW = st.image([])

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(source=frame, imgsz=640, conf=0.5, verbose=False)[0]
            annotated = draw_boxes(frame.copy(), results)

            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(rgb_frame)

        cap.release()





