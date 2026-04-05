import os

dataset_path = "dataset"
for cls in os.listdir(dataset_path):
    print(cls, ":", len(os.listdir(os.path.join(dataset_path, cls))))
