import os
import cv2
import imageio
import numpy as np

import tensorflow as tf
from extract_frames import load_dataset

# CONSTANTS
TIMESTEPS = 16
DATASET_PATH = "dataset"

print("Loading dataset...")
X, y, label_map = load_dataset(DATASET_PATH)

print("Dataset loaded")
print("X shape:", X.shape)
print("y shape:", y.shape)

# Load Pre-trained CNN
base_model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

base_model.trainable = False

feature_dim = base_model.output_shape[-1]
num_samples = X.shape[0]

print("Extracting CNN features...")

X_features = np.zeros((num_samples, TIMESTEPS, feature_dim))

for i in range(num_samples):
    X_features[i] = base_model.predict(X[i], verbose=0)

# Save extracted features
np.save("X_features.npy", X_features)
np.save("y_labels.npy", y)

print("Feature extraction complete!")
print("Feature shape:", X_features.shape)
print("Labels saved")
