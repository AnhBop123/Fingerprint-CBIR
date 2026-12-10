import numpy as np


FEATURE_FILE = "../../data/features.npy"
FILENAME_FILE = "../../data/filenames.npy"


features = np.load(FEATURE_FILE)
filenames = np.load(FILENAME_FILE)


print("========== FEATURE DATASET CHECK ==========")

print("Feature shape:", features.shape)
print("Filename shape:", filenames.shape)

print()
print("Kiểu dữ liệu:", features.dtype)

print()
print("NaN:", np.isnan(features).sum())
print("Inf:", np.isinf(features).sum())

print()
print("Giá trị nhỏ nhất:", features.min())
print("Giá trị lớn nhất:", features.max())

print()
print("Mean toàn bộ:", features.mean())
print("Std toàn bộ:", features.std())

print()
print("==========================================")