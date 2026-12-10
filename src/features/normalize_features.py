import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


FEATURE_FILE = "../../data/features.npy"

OUTPUT_FEATURE_FILE = "../../data/features_normalized.npy"
OUTPUT_SCALER_FILE = "../../data/scaler.pkl"


# =========================
# 1. Load feature dataset
# =========================

features = np.load(FEATURE_FILE)

print("Feature shape ban đầu:", features.shape)


# =========================
# 2. Tạo StandardScaler
# =========================

scaler = StandardScaler()

features_normalized = scaler.fit_transform(features)


# =========================
# 3. Lưu dữ liệu
# =========================

np.save(
    OUTPUT_FEATURE_FILE,
    features_normalized.astype(np.float32)
)

joblib.dump(
    scaler,
    OUTPUT_SCALER_FILE
)


# =========================
# 4. Kiểm tra
# =========================

print()
print("Chuẩn hóa hoàn thành!")
print("-----------------------------")

print("Shape:", features_normalized.shape)

print()
print("Min:", features_normalized.min())
print("Max:", features_normalized.max())

print()
print("Mean:", features_normalized.mean())
print("Std:", features_normalized.std())

print()
print("Đã lưu:")
print(OUTPUT_FEATURE_FILE)
print(OUTPUT_SCALER_FILE)