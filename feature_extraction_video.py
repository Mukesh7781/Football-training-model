import numpy as np
import tensorflow as tf
from load_video_dataset import load_video_dataset

DATASET_PATH = "dataset_video"   # placeholder
TIMESTEPS = 16

print("Loading video dataset...")
X, y, label_map = load_video_dataset(DATASET_PATH)

print("Dataset loaded")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Label map:", label_map)

# Pretrained CNN
base_model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

base_model.trainable = False

feature_dim = base_model.output_shape[-1]
num_samples = X.shape[0]

X_features = np.zeros((num_samples, TIMESTEPS, feature_dim))

print("Extracting CNN features from video frames...")

for i in range(num_samples):
    X_features[i] = base_model.predict(X[i], verbose=0)

np.save("X_features_video.npy", X_features)
np.save("y_labels_video.npy", y)

print("Video feature extraction complete!")
