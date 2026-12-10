from PIL import Image
import numpy as np

from skimage.feature import graycomatrix, graycoprops


def extract_glcm_features(image_path):

    # 1. Đọc ảnh và chuyển sang grayscale
    image = Image.open(image_path).convert("L")

    # 2. Chuyển ảnh thành NumPy array
    image = np.array(image)

    # 3. Lượng tử hóa 256 mức xám → 16 mức xám
    image = image // 16
    image = image.astype(np.uint8)

    # 4. Khoảng cách giữa hai pixel
    distances = [1]

    # 5. Bốn hướng: 0°, 45°, 90°, 135°
    angles = [
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    ]

    # 6. Tạo ma trận GLCM
    glcm = graycomatrix(
        image,
        distances=distances,
        angles=angles,
        levels=16,
        symmetric=True,
        normed=True
    )

    # 7. Tính các đặc trưng GLCM
    contrast = graycoprops(glcm, "contrast").mean()
    dissimilarity = graycoprops(glcm, "dissimilarity").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()
    energy = graycoprops(glcm, "energy").mean()
    correlation = graycoprops(glcm, "correlation").mean()

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "energy": energy,
        "correlation": correlation
    }


# ==========================================
# TEST 1 ẢNH
# ==========================================

if __name__ == "__main__":

    image_path = "../../data/processed/226__M_Left_index_finger.BMP"

    features = extract_glcm_features(image_path)

    print("Ảnh:", image_path)
    print()
    print("GLCM Features")
    print("------------------------")

    for name, value in features.items():
        print(f"{name}: {value:.6f}")