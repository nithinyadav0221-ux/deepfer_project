import streamlit as st
import numpy as np
import cv2
import pandas as pd
from tensorflow.keras.models import load_model

# Load model
model = load_model("../models/emotion_cnn_v3.h5", compile=False)

# Emotion labels
emotion_labels = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

# Preprocessing function
def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48,48))
    return resized.reshape(1,48,48,1) / 255.0

# Streamlit UI
st.title("Facial Emotion Recognition (Enhanced with Logging)")

mode = st.sidebar.selectbox("Choose Mode", ["Upload Image", "Webcam Live"])

if mode == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg","png","jpeg"])
    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        st.image(img, channels="BGR")

        X_sample = preprocess_image(img)
        pred = model.predict(X_sample)
        emotion = emotion_labels[np.argmax(pred)]

        st.success(f"Predicted Emotion: {emotion}")
        st.bar_chart(pred[0])

        # Log prediction
        log_entry = pd.DataFrame([pred[0]], columns=emotion_labels)
        log_entry["Predicted"] = emotion
        log_entry.to_csv("../reports/prediction_log.csv", mode="a", header=False, index=False)
        st.info("Prediction logged to reports/prediction_log.csv")

elif mode == "Webcam Live":
    run_webcam = st.button("Start Webcam")
    if run_webcam:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            X_sample = preprocess_image(frame)
            pred = model.predict(X_sample)
            emotion = emotion_labels[np.argmax(pred)]

            # Overlay prediction on frame
            cv2.putText(frame, emotion, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            stframe.image(frame, channels="BGR")

            # Log every 10th frame to avoid huge CSV
            frame_count += 1
            if frame_count % 10 == 0:
                log_entry = pd.DataFrame([pred[0]], columns=emotion_labels)
                log_entry["Predicted"] = emotion
                log_entry.to_csv("../reports/prediction_log.csv", mode="a", header=False, index=False)
