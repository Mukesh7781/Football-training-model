import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import sys
 
target_class = None
if len(sys.argv) > 1:
    target_class = int(sys.argv[1])
# ==============================
# LOAD DATA
# ==============================
X = np.load("X_features_video.npy")
y_true = np.load("y_labels_video.npy")
if target_class is not None:
     X = X[y_true == target_class]
     y_true = y_true[y_true == target_class]

# Load trained model
model = tf.keras.models.load_model("cnn_lstm_soccer_model.h5")

# Predict
y_pred_prob = model.predict(X)
y_pred = np.argmax(y_pred_prob, axis=1)

# ==============================
# CLASS NAMES (MUST MATCH DATASET)
# ==============================
CLASS_NAMES = ["red card","scoring","juggling", "penalty","takling"]

# ==============================
# CONFUSION MATRIX
# ==============================
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

print("\nClassification Report:\n")
if target_class is not None:
    print(f"\nEvaluating only class: {CLASS_NAMES[target_class]}")
    print(classification_report(y_true, y_pred))
else:
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
# ==============================
# PLOT CONFUSION MATRIX
# ==============================
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Soccer Action Recognition")
plt.tight_layout()
plt.show()
