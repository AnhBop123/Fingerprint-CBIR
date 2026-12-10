
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EVAL_DIR = DATA_DIR / "evaluation"
RESULT_DIR = EVAL_DIR / "results"

# 1. Đọc dữ liệu đã có

database_raw = np.load(
    DATA_DIR / "features.npy"
).astype(np.float64)

query_raw = np.load(
    RESULT_DIR / "query_features_raw.npy"
).astype(np.float64)

filenames = np.load(
    DATA_DIR / "filenames.npy",
    allow_pickle=False
).astype(str)

metadata = pd.read_csv(
    EVAL_DIR / "metadata.csv"
)

scaler = joblib.load(
    DATA_DIR / "scaler.pkl"
)

assert database_raw.shape == (6000, 1771)
assert query_raw.shape == (400, 1771)

filename_to_index = {
    name: i
    for i, name in enumerate(filenames)
}

correct_indices = np.array([
    filename_to_index[name]
    for name in metadata["source_filename"]
])

# 2. Các ngưỡng cần khảo sát

thresholds = [
    0.0,
    0.0001,
    0.001,
    0.01,
    0.05
]

# 3. Chuẩn hóa L2 để tính Cosine

def l2_normalize(matrix):

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    return np.divide(
        matrix,
        norms,
        out=np.zeros_like(matrix),
        where=norms > 0
    )

# 4. Đánh giá từng phương án

results = []

for epsilon in thresholds:

    print("\n" + "=" * 60)
    print("EPSILON:", epsilon)
    print("=" * 60)

    # Chỉ điều chỉnh hệ số scale của HOG
    scales = scaler.scale_.copy()

    scales[5:1769] = np.maximum(
        scales[5:1769],
        epsilon
    )

    database = (
                       database_raw - scaler.mean_
               ) / scales

    queries = (
                      query_raw - scaler.mean_
              ) / scales

    query_norms = np.linalg.norm(
        queries,
        axis=1
    )

    similarities = (
            l2_normalize(queries)
            @ l2_normalize(database).T
    )

    similarities = np.clip(
        similarities,
        -1.0,
        1.0
    )

    top5 = np.argsort(
        -similarities,
        axis=1,
        kind="stable"
    )[:, :5]

    matches = (
            top5 == correct_indices[:, None]
    )

    ranks = np.where(
        matches.any(axis=1),
        matches.argmax(axis=1) + 1,
        0
    )

    rank1 = (ranks == 1).astype(int)
    hit5 = (ranks > 0).astype(int)

    rr5 = np.divide(
        1.0,
        ranks,
        out=np.zeros(len(ranks), dtype=float),
        where=ranks > 0
    )

    for test_type in [
        "original",
        "rotation",
        "brightness",
        "noise",
        "ALL"
    ]:

        mask = (
            np.ones(len(metadata), dtype=bool)
            if test_type == "ALL"
            else (
                    metadata["test_type"] == test_type
            ).to_numpy()
        )

        result = {

            "epsilon": epsilon,

            "test_type": test_type,

            "queries": int(mask.sum()),

            "rank1_percent": round(
                rank1[mask].mean() * 100, 2
            ),

            "hit5_percent": round(
                hit5[mask].mean() * 100, 2
            ),

            "mrr_at5": round(
                rr5[mask].mean(), 4
            ),

            "mean_query_norm": round(
                query_norms[mask].mean(), 4
            )
        }

        results.append(result)

        print(
            f"{test_type:12s}",
            f"Rank-1: {result['rank1_percent']:6.2f}%",
            f"Hit@5: {result['hit5_percent']:6.2f}%",
            f"MRR@5: {result['mrr_at5']:.4f}"
        )

# 5. Lưu kết quả

df = pd.DataFrame(results)

output_path = (
        RESULT_DIR / "robust_scaler_summary.csv"
)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("OVERALL COMPARISON")
print("=" * 70)

print(
    df[df["test_type"] == "ALL"]
    .to_string(index=False)
)

print("\nSaved:", output_path)
print("EXPERIMENT COMPLETED")
