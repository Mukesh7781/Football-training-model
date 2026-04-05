import os
import numpy as np
from extract_video_frames import extract_video_frames

def load_video_dataset(dataset_path):
    X, y = [], []

    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    label_map = {cls: idx for idx, cls in enumerate(class_names)}

    for cls in class_names:
        cls_path = os.path.join(dataset_path, cls)

        for file in os.listdir(cls_path):
            if not file.lower().endswith((".mp4", ".avi")):
                continue

            video_path = os.path.join(cls_path, file)
            frames = extract_video_frames(video_path)

            if frames.shape[0] == 16:
                frames = frames[:16]   # take first 16 frames
                X.append(frames)
                y.append(label_map[cls])

    return np.array(X), np.array(y), label_map
