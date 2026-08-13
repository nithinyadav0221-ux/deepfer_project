import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

model = load_model("../models/emotion_cnn_v3.h5")

data = pd.read_csv("../data/fer2013.csv")

def preprocess_pixels(pixels):
    pixels = np.array(pixels.split(), dtype="float32")
    return pixels.reshape(48, 48, 1) / 255.0

sample_pixels = data["pixels"][0]
sample_emotion = data["emotion"][0]

X_sample = np.expand_dims(preprocess_pixels(sample_pixels), axis=0)

pred = model.predict(X_sample)
emotion_labels = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

print("True label:", emotion_labels[sample_emotion])
print("Predicted:", emotion_labels[np.argmax(pred)])

