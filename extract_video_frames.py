import cv2
import numpy as np

IMG_SIZE = 160   # 🔥 reduce size (important)
MAX_FRAMES = 16

def extract_video_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        raise ValueError("No frames in video")

    # 🔥 sample frame indices (no full loading)
    indices = np.linspace(0, total_frames - 1, MAX_FRAMES).astype(int)

    current_frame = 0
    idx_pointer = 0

    while cap.isOpened() and idx_pointer < len(indices):
        ret, frame = cap.read()
        if not ret:
            break

        if current_frame == indices[idx_pointer]:
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = frame / 255.0
            frames.append(frame)
            idx_pointer += 1

        current_frame += 1

    cap.release()

    # 🔥 safety check
    if len(frames) == 0:
        raise ValueError("No frames extracted from video")

    # 🔥 pad if needed
    while len(frames) < MAX_FRAMES:
        frames.append(frames[-1])

    return np.array(frames)