from glcm import extract_glcm_features
from hog import extract_hog_features
from intensity import extract_intensity_features

import numpy as np


def extract_all_features(image_path):

    # 1. GLCM
    glcm = extract_glcm_features(image_path)

    glcm_vector = np.array([
        glcm["contrast"],
        glcm["dissimilarity"],
        glcm["homogeneity"],
        glcm["energy"],
        glcm["correlation"]
    ], dtype=np.float32)

    # 2. HOG
    hog_vector = extract_hog_features(image_path)

    # 3. Intensity
    intensity = extract_intensity_features(image_path)

    intensity_vector = np.array([
        intensity["mean"],
        intensity["std"]
    ], dtype=np.float32)

    # 4. Ghép tất cả
    feature_vector = np.concatenate([
        glcm_vector,
        hog_vector,
        intensity_vector
    ])

    return feature_vector


if __name__ == "__main__":

    image_path = "../../data/processed/226__M_Left_index_finger.BMP"

    features = extract_all_features(image_path)

    print("Ảnh:", image_path)
    print("------------------------")
    print("Số chiều:", len(features))

    print("\n5 feature GLCM đầu:")
    print(features[:5])

    print("\n5 feature HOG đầu:")
    print(features[5:10])

    print("\n2 feature Intensity cuối:")
    print(features[-2:])

    print("\n5 feature cuối:")
    print(features[-5:])