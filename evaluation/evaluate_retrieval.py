
from pathlib import Path
import sys
import csv
import time
import joblib
import numpy as np
import pandas as pd

# ==========================================
# 1. CẤU HÌNH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EVAL_DIR = DATA_DIR / "evaluation"
RESULT_DIR = EVAL_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0,
    str(BASE_DIR / "src" / "features")
)

from combine_feature import extract_all_features

TOP_K = 5

# ==========================================
# 2. ĐỌC DỮ LIỆU
# ==========================================

print("=" * 70)
print("FINGERPRINT RETRIEVAL EVALUATION")
print("=" * 70)

filenames = np.load(
    DATA_DIR / "filenames.npy",
    allow_pickle=False
).astype(str)

features_raw = np.load(
    DATA_DIR / "features.npy"
).astype(np.float32)

features_normalized = np.load(
    DATA_DIR / "features_normalized.npy"
).astype(np.float32)

scaler = joblib.load(
    DATA_DIR / "scaler.pkl"
)

metadata = pd.read_csv(
    EVAL_DIR / "metadata.csv"
)

assert features_raw.shape == (len(filenames), 1771)
assert features_normalized.shape == features_raw.shape
assert len(set(filenames)) == len(filenames)
assert len(metadata) == 400
assert metadata["query_filename"].is_unique

assert np.isfinite(features_raw).all()
assert np.isfinite(features_normalized).all()

# Kiểm tra sự nhất quán của StandardScaler
assert np.allclose(
    scaler.transform(features_raw),
    features_normalized,
    rtol=1e-5,
    atol=1e-6
)

filename_to_index = {
    name: index
    for index, name in enumerate(filenames)
}

assert metadata["source_filename"].isin(
    filenames
).all()

print("Database shape:", features_raw.shape)
print("Number of queries:", len(metadata))
print("Database consistency: PASSED")

# ==========================================
# 3. TRÍCH XUẤT ĐẶC TRƯNG 400 ẢNH
# ==========================================

print("\nEXTRACTING QUERY FEATURES")

query_features = []

start = time.perf_counter()

for index, row in enumerate(
        metadata.itertuples(index=False),
        start=1
):

    image_path = BASE_DIR / row.query_path

    vector = extract_all_features(
        str(image_path)
    )

    query_features.append(vector)

    if index % 20 == 0:
        print(
            f"Processed: {index}/{len(metadata)}"
        )

query_raw = np.asarray(
    query_features,
    dtype=np.float32
)

assert query_raw.shape == (400, 1771)
assert np.isfinite(query_raw).all()

query_normalized = scaler.transform(
    query_raw
).astype(np.float32)

assert np.isfinite(query_normalized).all()

np.save(
    RESULT_DIR / "query_features_raw.npy",
    query_raw
)

np.save(
    RESULT_DIR / "query_features_normalized.npy",
    query_normalized
)

print("Query feature shape:", query_raw.shape)

print(
    "Extraction time:",
    f"{time.perf_counter() - start:.3f} seconds"
)

# ==========================================
# 4. KIỂM TRA ẢNH ORIGINAL
# ==========================================

original_mask = (
        metadata["test_type"] == "original"
).to_numpy()

original_indices = [
    filename_to_index[name]
    for name in metadata.loc[
        original_mask, "source_filename"
    ]
]

original_difference = np.max(
    np.abs(
        query_raw[original_mask]
        - features_raw[original_indices]
    )
)

print(
    "Original feature max difference:",
    original_difference
)

assert np.allclose(
    query_raw[original_mask],
    features_raw[original_indices],
    rtol=1e-5,
    atol=1e-6
), "Original features do not match database!"

# ==========================================
# 5. XÁC ĐỊNH CÁC NHÓM ĐẶC TRƯNG
# ==========================================

glcm_indices = np.arange(0, 5)
hog_indices = np.arange(5, 1769)
intensity_indices = np.arange(1769, 1771)

feature_groups = {

    "GLCM": glcm_indices,

    "HOG": hog_indices,

    "Intensity": intensity_indices,

    "GLCM + HOG": np.concatenate([
        glcm_indices,
        hog_indices
    ]),

    "GLCM + Intensity": np.concatenate([
        glcm_indices,
        intensity_indices
    ]),

    "HOG + Intensity": np.concatenate([
        hog_indices,
        intensity_indices
    ]),

    "GLCM + HOG + Intensity": np.arange(1771)
}

# ==========================================
# 6. HÀM TÍNH COSINE SIMILARITY
# ==========================================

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


def cosine_similarity_matrix(
        queries,
        database
):

    queries = l2_normalize(queries)
    database = l2_normalize(database)

    similarities = queries @ database.T

    return np.clip(
        similarities,
        -1.0,
        1.0
    )

# ==========================================
# 7. HÀM ĐÁNH GIÁ TRUY HỒI
# ==========================================

def evaluate(
        method_name,
        queries,
        database,
        dimensions,
        normalized
):

    print(f"\nEvaluating: {method_name}")

    similarities = cosine_similarity_matrix(
        queries,
        database
    )

    results = []

    for i, row in enumerate(
            metadata.itertuples(index=False)
    ):

        scores = similarities[i]

        # Sắp xếp giảm dần theo Cosine.
        # Stable sort để xử lý điểm bằng nhau
        # theo thứ tự cố định của filenames.npy.
        sorted_indices = np.argsort(
            -scores,
            kind="stable"
        )

        top_indices = sorted_indices[:TOP_K]

        top_names = filenames[top_indices]

        correct_index = filename_to_index[
            row.source_filename
        ]

        # Tìm vị trí ảnh nguồn trong Top 5
        positions = np.where(
            top_indices == correct_index
        )[0]

        rank = (
            int(positions[0]) + 1
            if len(positions) > 0
            else 0
        )

        rank1 = int(rank == 1)
        hit5 = int(rank > 0)

        rr5 = (
            1.0 / rank
            if rank > 0
            else 0.0
        )

        result = {

            "method": method_name,

            "dimensions": dimensions,

            "normalized": normalized,

            "query_filename": row.query_filename,

            "query_path": row.query_path,

            "source_filename": row.source_filename,

            "test_type": row.test_type,

            "parameter": row.parameter,

            "rank_in_top5": rank,

            "rank1": rank1,

            "hit5": hit5,

            "rr5": rr5,

            "source_cosine": float(
                scores[correct_index]
            ),

            "top1_filename": str(
                top_names[0]
            ),

            "top1_cosine": float(
                scores[top_indices[0]]
            )
        }

        # Lưu toàn bộ Top 5
        for k in range(TOP_K):

            result[f"top{k+1}_filename"] = str(
                top_names[k]
            )

            result[f"top{k+1}_cosine"] = float(
                scores[top_indices[k]]
            )

        results.append(result)

    result_df = pd.DataFrame(results)

    print(
        "Rank-1:",
        f"{result_df['rank1'].mean()*100:.2f}%"
    )

    print(
        "Hit@5:",
        f"{result_df['hit5'].mean()*100:.2f}%"
    )

    print(
        "MRR@5:",
        f"{result_df['rr5'].mean():.4f}"
    )

    return result_df

# ==========================================
# 8. HÀM TỔNG HỢP KẾT QUẢ
# ==========================================

def summarize(df):

    return {

        "queries": len(df),

        "rank1_count": int(
            df["rank1"].sum()
        ),

        "hit5_count": int(
            df["hit5"].sum()
        ),

        "rank1_percent": round(
            df["rank1"].mean() * 100, 2
        ),

        "hit5_percent": round(
            df["hit5"].mean() * 100, 2
        ),

        "mrr_at5": round(
            df["rr5"].mean(), 4
        )
    }


def save_table(df, filename):

    path = RESULT_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:", path)


def print_table(title, df):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(df.to_string(index=False))

# ==========================================
# 9. THỰC NGHIỆM 1 VÀ 2
# ==========================================

all_results = []

for method, indices in feature_groups.items():

    result = evaluate(

        method_name=method,

        queries=query_normalized[:, indices],

        database=features_normalized[:, indices],

        dimensions=len(indices),

        normalized=True
    )

    all_results.append(result)

ablation_details = pd.concat(
    all_results,
    ignore_index=True
)

# Kết quả của hệ thống hiện tại
baseline = ablation_details[
    ablation_details["method"]
    == "GLCM + HOG + Intensity"
    ].copy()

# ==========================================
# 10. TỔNG HỢP THEO LOẠI BIẾN ĐỔI
# ==========================================

retrieval_rows = []

for test_type in [
    "original",
    "rotation",
    "brightness",
    "noise"
]:

    group = baseline[
        baseline["test_type"] == test_type
        ]

    retrieval_rows.append({

        "test_type": test_type,

        **summarize(group)
    })

retrieval_rows.append({

    "test_type": "ALL",

    **summarize(baseline)
})

retrieval_summary = pd.DataFrame(
    retrieval_rows
)

print_table(
    "EXPERIMENT 1: RETRIEVAL PERFORMANCE",
    retrieval_summary
)

save_table(
    retrieval_summary,
    "retrieval_summary.csv"
)

# ==========================================
# 11. ĐÁNH GIÁ TỪNG BỘ ĐẶC TRƯNG
# ==========================================

ablation_rows = []

for method, indices in feature_groups.items():

    group = ablation_details[
        ablation_details["method"] == method
        ]

    ablation_rows.append({

        "method": method,

        "dimensions": len(indices),

        **summarize(group)
    })

ablation_summary = pd.DataFrame(
    ablation_rows
)

print_table(
    "EXPERIMENT 2: FEATURE ABLATION STUDY",
    ablation_summary
)

save_table(
    ablation_summary,
    "ablation_summary.csv"
)

# Tổng hợp riêng 300 ảnh đã biến đổi
# để tránh nhóm original làm tăng kết quả.

transformed_rows = []

for method, indices in feature_groups.items():

    group = ablation_details[
        (ablation_details["method"] == method)
        &
        (ablation_details["test_type"] != "original")
        ]

    transformed_rows.append({

        "method": method,

        "dimensions": len(indices),

        **summarize(group)
    })

transformed_summary = pd.DataFrame(
    transformed_rows
)

print_table(
    "ABLATION STUDY: TRANSFORMED IMAGES ONLY",
    transformed_summary
)

save_table(
    transformed_summary,
    "ablation_transformed.csv"
)

# ==========================================
# 12. THỰC NGHIỆM 3: STANDARD SCALER
# ==========================================

raw_result = evaluate(

    method_name="Raw features",

    queries=query_raw,

    database=features_raw,

    dimensions=1771,

    normalized=False
)

scaler_rows = []

for test_type in [
    "original",
    "rotation",
    "brightness",
    "noise",
    "ALL"
]:

    for method, df in [

        ("Without StandardScaler", raw_result),

        ("With StandardScaler", baseline)
    ]:

        group = (
            df
            if test_type == "ALL"
            else df[df["test_type"] == test_type]
        )

        scaler_rows.append({

            "test_type": test_type,

            "method": method,

            **summarize(group)
        })

scaler_summary = pd.DataFrame(
    scaler_rows
)

print_table(
    "EXPERIMENT 3: STANDARD SCALER",
    scaler_summary
)

save_table(
    scaler_summary,
    "scaler_summary.csv"
)

# ==========================================
# 13. LƯU KẾT QUẢ CHI TIẾT
# ==========================================

save_table(
    baseline,
    "retrieval_details.csv"
)

save_table(
    ablation_details,
    "ablation_details.csv"
)

save_table(
    raw_result,
    "raw_retrieval_details.csv"
)

# ==========================================
# 14. PHÂN TÍCH TRƯỜNG HỢP THẤT BẠI
# ==========================================

failures = baseline[
    baseline["hit5"] == 0
    ].copy()

failures = failures.sort_values(
    "source_cosine"
)

save_table(
    failures,
    "failure_cases.csv"
)

print("\n" + "=" * 70)
print("FAILURE CASES")
print("=" * 70)

print(
    "Number of failed queries:",
    len(failures)
)

if len(failures) > 0:

    print(
        failures[[
            "query_filename",
            "source_filename",
            "test_type",
            "source_cosine",
            "top1_filename",
            "top1_cosine"
        ]].head(10).to_string(index=False)
    )

# ==========================================
# 15. HOÀN THÀNH
# ==========================================

print("\n" + "=" * 70)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 70)

print("Total queries:", len(metadata))
print("Database size:", len(filenames))
print("Feature combinations:", len(feature_groups))
print("Results directory:", RESULT_DIR)
