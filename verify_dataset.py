import os

DATASET_PATH = "dataset_video"

print("Checking dataset...\n")

for cls in os.listdir(DATASET_PATH):
    cls_path = os.path.join(DATASET_PATH, cls)
    if os.path.isdir(cls_path):
        videos = [f for f in os.listdir(cls_path) if f.endswith(".avi")]
        print(f"{cls}: {len(videos)} videos")
