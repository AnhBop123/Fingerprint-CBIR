import sys
import os
import joblib
import numpy as np


# ==========================================
# 1. CHO PHÉP IMPORT MODULE FEATURES
# ==========================================
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "src",
            "features"
        )
    )
)

from combine_feature import extract_all_features


# ==========================================
# 2. ĐƯỜNG DẪN
# ==========================================
query_image = r"D:\Fingerprint-CBIR\data\processed\100__M_Left_index_finger.BMP"

scaler_path = r"D:\Fingerprint-CBIR\data\scaler.pkl"


# ==========================================
# 3. KIỂM TRA FILE
# ==========================================
if not os.path.exists(query_image):
    print("Không tìm thấy ảnh query!")
    print(query_image)
    sys.exit()

if not os.path.exists(scaler_path):
    print("Không tìm thấy scaler.pkl!")
    print(scaler_path)
    sys.exit()


# ==========================================
# 4. TRÍCH XUẤT FEATURE
# ==========================================
print("Đang trích xuất feature từ ảnh query...")

features = extract_all_features(query_image)

print("Đã trích xuất feature.")


# ==========================================
# 5. KIỂM TRA FEATURE
# ==========================================
print()
print("Số chiều feature:", len(features))

print()
print("5 feature GLCM đầu:")
print(features[:5])

print()
print("5 feature HOG đầu:")
print(features[5:10])

print()
print("2 feature Intensity cuối:")
print(features[-2:])


# ==========================================
# 6. CHUYỂN THÀNH MA TRẬN 2D
# ==========================================
features = features.reshape(1, -1)

print()
print("Shape trước chuẩn hóa:", features.shape)


# ==========================================
# 7. LOAD SCALER ĐÃ TRAIN
# ==========================================
scaler = joblib.load(scaler_path)


# ==========================================
# 8. CHUẨN HÓA
# ==========================================
normalized_features = scaler.transform(features)


# ==========================================
# 9. KIỂM TRA KẾT QUẢ
# ==========================================
print()
print("Shape sau chuẩn hóa:", normalized_features.shape)

print()
print("5 feature chuẩn hóa đầu:")
print(normalized_features[0][:5])

print()
print("5 feature chuẩn hóa cuối:")
print(normalized_features[0][-5:])


print()
print("Hoàn thành!")