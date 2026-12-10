import os
import numpy as np
from combine_feature import extract_all_features


INPUT_FOLDER = "../../data/processed"
FEATURE_OUTPUT = "../../data/features.npy"
FILENAME_OUTPUT = "../../data/filenames.npy"


def extract_dataset():

    features = []
    filenames = []

    files = [
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(".bmp")
    ]

    files.sort()

    total = len(files)

    print("Tổng số ảnh:", total)
    print("-----------------------------")

    for index, filename in enumerate(files, start=1):

        image_path = os.path.join(INPUT_FOLDER, filename)

        feature_vector = extract_all_features(image_path)

        features.append(feature_vector)
        filenames.append(filename)

        if index % 100 == 0 or index == total:
            print(f"Đã xử lý: {index}/{total}")

    features = np.array(features, dtype=np.float32)
    filenames = np.array(filenames)

    np.save(FEATURE_OUTPUT, features)
    np.save(FILENAME_OUTPUT, filenames)

    print()
    print("Hoàn thành!")
    print("-----------------------------")
    print("Feature shape:", features.shape)
    print("Filename shape:", filenames.shape)
    print("Số ảnh:", len(filenames))
    print("Số feature:", features.shape[1])


if __name__ == "__main__":
    extract_dataset()