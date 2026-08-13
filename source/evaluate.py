import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load your trained model
model = tf.keras.models.load_model("../models/emotion_cnn_v3.h5", compile=False)

# Load your test data (replace with your actual test set)
# Example: X_test shape (num_samples, 48, 48, 1), y_test shape (num_samples,)
# Ensure y_test are integers (0–6 for 7 emotions)
X_test = np.load("../data/X_test.npy")
y_test = np.load("../data/y_test.npy")

# For faster evaluation, sample a subset
subset_idx = np.random.choice(len(X_test), 1000, replace=False)
X_eval = X_test[subset_idx]
y_eval = y_test[subset_idx]

# Run predictions in batches
pred_probs = model.predict(X_eval, batch_size=64, verbose=0)
y_pred = np.argmax(pred_probs, axis=1)

# Define emotion labels
emotion_labels = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

# Print classification report
print(classification_report(y_eval, y_pred, target_names=emotion_labels))

# Plot confusion matrix
cm = confusion_matrix(y_eval, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=emotion_labels,
            yticklabels=emotion_labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

