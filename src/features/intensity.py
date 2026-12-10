from PIL import Image
import numpy as np


def extract_intensity_features(image_path):

    # Đọc ảnh grayscale
    image = Image.open(image_path).convert("L")

    # Chuyển sang NumPy
    image = np.array(image, dtype=np.float32)

    # Mean
    mean = np.mean(image)

    # Standard deviation
    std = np.std(image)

    return {
        "mean": mean,
        "std": std
    }


# ==========================================
# TEST 1 ẢNH
# ==========================================

if __name__ == "__main__":

    image_path = "../../data/processed/226__M_Left_index_finger.BMP"

    features = extract_intensity_features(image_path)

    print("Ảnh:", image_path)
    print()
    print("Intensity Features")
    print("------------------------")

    for name, value in features.items():
        print(f"{name}: {value:.6f}")