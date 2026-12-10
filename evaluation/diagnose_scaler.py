
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EVAL_DIR = DATA_DIR / "evaluation"
RESULT_DIR = EVAL_DIR / "results"

scaler = joblib.load(DATA_DIR / "scaler.pkl")

raw = np.load(
    RESULT_DIR / "query_features_raw.npy"
)

normalized = np.load(
    RESULT_DIR / "query_features_normalized.npy"
)

metadata = pd.read_csv(
    EVAL_DIR / "metadata.csv"
)

assert raw.shape == normalized.shape
assert raw.shape == (len(metadata), 1771)

groups = {
    "GLCM": slice(0, 5),
    "HOG": slice(5, 1769),
    "Intensity": slice(1769, 1771)
}

print("=" * 60)
print("STANDARD SCALER DIAGNOSTICS")
print("=" * 60)

# 1. Kiểm tra hệ số chia của StandardScaler

for name, indices in groups.items():

    scales = scaler.scale_[indices]

    print(f"\n{name}")
    print("Dimensions:", len(scales))
    print("Min scale:", np.min(scales))
    print("Median scale:", np.median(scales))
    print("Max scale:", np.max(scales))

    print(
        "Scale < 1e-6:",
        np.sum(scales < 1e-6)
    )

    print(
        "Scale < 1e-4:",
        np.sum(scales < 1e-4)
    )

    print(
        "Scale < 1e-3:",
        np.sum(scales < 1e-3)
    )

# 2. Kiểm tra độ lớn vector sau chuẩn hóa

print("\n" + "=" * 60)
print("QUERY VECTOR STATISTICS")
print("=" * 60)

for test_type in [
    "original",
    "rotation",
    "brightness",
    "noise"
]:

    mask = (
            metadata["test_type"] == test_type
    ).to_numpy()

    raw_group = raw[mask]
    normalized_group = normalized[mask]

    norms = np.linalg.norm(
        normalized_group,
        axis=1
    )

    print(f"\nTest type: {test_type}")

    print(
        "Raw max absolute value:",
        np.max(np.abs(raw_group))
    )

    print(
        "Normalized max absolute value:",
        np.max(np.abs(normalized_group))
    )

    print(
        "Mean normalized vector norm:",
        np.mean(norms)
    )

    print(
        "Median normalized vector norm:",
        np.median(norms)
    )

    print(
        "Max normalized vector norm:",
        np.max(norms)
    )

    for name, indices in groups.items():

        group_norms = np.linalg.norm(
            normalized_group[:, indices],
            axis=1
        )

        print(
            f"{name} mean norm:",
            np.mean(group_norms)
        )

# 3. Tìm các chiều có scale nhỏ nhất

print("\n" + "=" * 60)
print("10 SMALLEST SCALE DIMENSIONS")
print("=" * 60)

indices = np.argsort(
    scaler.scale_
)[:10]

for index in indices:

    print(
        f"Dimension {index}:",
        f"scale={scaler.scale_[index]:.10e}",
        f"variance={scaler.var_[index]:.10e}"
    )

# 4. Kiểm tra ảnh thường xuyên đứng Top 1

details = pd.read_csv(
    RESULT_DIR / "retrieval_details.csv"
)

failures = details[
    details["hit5"] == 0
    ]

print("\n" + "=" * 60)
print("MOST FREQUENT INCORRECT TOP 1 RESULTS")
print("=" * 60)

print(
    failures["top1_filename"]
    .value_counts()
    .head(10)
    .to_string()
)

print("\nDIAGNOSTICS COMPLETED")
