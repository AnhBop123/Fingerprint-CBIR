from PIL import Image
import numpy as np

from skimage.feature import hog


def extract_hog_features(image_path):

    # 1. Đọc ảnh grayscale
    image = Image.open(image_path).convert("L")

    # 2. Chuyển sang NumPy array
    image = np.array(image)

    # 3. Trích xuất HOG
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# ==========================================
# TEST 1 ẢNH
# ==========================================

if __name__ == "__main__":

    image_path = "../../data/processed/226__M_Left_index_finger.BMP"

    features = extract_hog_features(image_path)

    print("Ảnh:", image_path)
    print()
    print("HOG Features")
    print("------------------------")

    print("Số chiều:", len(features))

    print("5 giá trị đầu tiên:")

    for value in features[:5]:
        print(f"{value:.6f}")