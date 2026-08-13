import pandas as pd 
import numpy as np

data = pd.read_csv("../data/fer2013.csv")

def preprocess_pixels(pixels):
    pixels = np.array(pixels.split(), dtype="float32")
    return pixels.reshape(48, 48, 1) / 255.0

x = np.array([preprocess_pixels(p) for p in data["pixels"]])
y = np.array(data["emotion"]) 

print("Image data shape:", x.shape)
print("Lables shape:", y.shape)
print("First image array:\n", x[0])