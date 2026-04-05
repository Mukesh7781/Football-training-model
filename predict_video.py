import cv2
import numpy as np
import tensorflow as tf
from extract_video_frames import extract_video_frames
from labels import CLASS_NAMES

# Load trained model
model = tf.keras.models.load_model("cnn_lstm_soccer_model.h5")

# Load CNN for feature extraction
cnn = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)
cnn.trainable = False

def predict_video(video_path):
    # Step 1: Extract frames
    frames = extract_video_frames(video_path)

    if frames.shape[0] != 16:
        raise ValueError("Video does not have enough frames")

    # Step 2: CNN feature extraction
    features = cnn.predict(frames, verbose=0)

    # Step 3: LSTM prediction
    features = np.expand_dims(features, axis=0)
    predictions = model.predict(features)[0]

    class_id = np.argmax(predictions)
    confidence = predictions[class_id]

    return CLASS_NAMES[class_id], confidence


if __name__ == "__main__":
    video_path = "C:/Users/admin/Desktop/soccor action recognition/test_video.mp4"

    label, conf = predict_video(video_path)
    print(f"Predicted Action: {label} ({conf*100:.2f}%)")
