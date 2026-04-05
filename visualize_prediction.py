import os
import random
import cv2
import sys


from predict_video import predict_video

# ==============================
# RANDOM VIDEO SELECTION
# ==============================
DATASET_PATH = "dataset_video"

classes = [
    d for d in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, d))
]

chosen_class = random.choice(classes)
video_dir = os.path.join(DATASET_PATH, chosen_class)

videos = [
    f for f in os.listdir(video_dir)
    if f.lower().endswith((".avi", ".mp4"))
]

# chosen_video = random.choice(videos)

if len(sys.argv) > 1:
    chosen_video = videos[int(sys.argv[1])]
else:
    chosen_video = random.choice(videos)
video_path = os.path.join(video_dir, chosen_video)

print("Randomly selected video:", video_path)

# ==============================
# PREDICT ACTION
# ==============================
label, confidence = predict_video(video_path)
text = f"{label} ({confidence*100:.1f}%)"

# ==============================
# VIDEO VISUALIZATION
# ==============================
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise ValueError("Cannot open video file")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.putText(
        frame,
        text,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Soccer Action Recognition", frame)

    # press Q to quit
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

cap.release()
cap.release()
cv2.destroyAllWindows()
