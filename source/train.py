import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

# -----------------------------
# Load your preprocessed dataset
# -----------------------------
X_train = np.load("../data/X_train.npy")
y_train = np.load("../data/y_train.npy")
X_val   = np.load("../data/X_val.npy")
y_val   = np.load("../data/y_val.npy")

# -----------------------------
# Compute class weights
# -----------------------------
y_integers = np.argmax(y_train, axis=1)
class_weights = compute_class_weight('balanced', classes=np.unique(y_integers), y=y_integers)
class_weights = dict(enumerate(class_weights))

# -----------------------------
# Define focal loss
# -----------------------------
def focal_loss(gamma=2., alpha=0.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        pt = tf.exp(-ce)
        return tf.reduce_mean(alpha * (1-pt)**gamma * ce)
    return loss

# -----------------------------
# Build CNN model
# -----------------------------
model = Sequential([
    Conv2D(64, (3,3), activation='relu', input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    
    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    
    Conv2D(256, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

# -----------------------------
# Compile with focal loss
# -----------------------------
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss=focal_loss(),
              metrics=['accuracy'])

# -----------------------------
# Data augmentation
# -----------------------------
datagen = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.8,1.2]
)

datagen.fit(X_train)

# -----------------------------
# Learning rate scheduler
# -----------------------------
lr_schedule = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
)

# -----------------------------
# Train the model
# -----------------------------
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=50,
    validation_data=(X_val, y_val),
    class_weight=class_weights,
    callbacks=[lr_schedule]
)

# -----------------------------
# Save model
# -----------------------------
model.save("../models/emotion_cnn_v4.h5")
print("Model saved as emotion_cnn_v4.h5")
