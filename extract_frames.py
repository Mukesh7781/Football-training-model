import os
import numpy as np
import imageio
import cv2

# CONSTANTS
IMG_SIZE = 224
MAX_FRAMES = 16

def extract_gif_frames(gif_path):
    """
    Extracts fixed number of frames from a GIF
    """
    gif = imageio.mimread(gif_path)
    frames = []

    total_frames = len(gif)
    step = max(1, total_frames // MAX_FRAMES)

    for i in range(0, total_frames, step):
        frame = gif[i]
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frame = frame / 255.0
        frames.append(frame)

        if len(frames) == MAX_FRAMES:
            break

    return np.array(frames)

def load_dataset(dataset_path):
    X = []
    y = []

    print("Looking for dataset in:", dataset_path)

    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    print("Classes found:", class_names)

    label_map = {name: idx for idx, name in enumerate(class_names)}

    for class_name in class_names:
        class_path = os.path.join(dataset_path, class_name)
        print(f"Reading class: {class_name}")

        for file_name in os.listdir(class_path):
            print("  Found file:", file_name)

            if not file_name.lower().endswith(".gif"):
                continue

            gif_path = os.path.join(class_path, file_name)
            frames = extract_gif_frames(gif_path)

            if frames.shape[0] == MAX_FRAMES:
                X.append(frames)
                y.append(label_map[class_name])

    return np.array(X), np.array(y), label_map
