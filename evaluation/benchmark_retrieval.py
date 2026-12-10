
from pathlib import Path
from time import perf_counter
from getpass import getpass
import sys
import json
import tempfile
import platform

import numpy as np
import pandas as pd
import joblib
import mysql.connector

from PIL import Image

# ==================================================
# 1. CAU HINH
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EVAL_DIR = DATA_DIR / "evaluation"
RESULT_DIR = EVAL_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0,
    str(BASE_DIR / "src" / "features")
)

from glcm import extract_glcm_features
from hog import extract_hog_features
from intensity import extract_intensity_features

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password":"12345678",
    "database": "fingerprint_db"
}

NUM_QUERIES = 10

# ==================================================
# 2. CHON ANH KIEM THU
# ==================================================

metadata = pd.read_csv(
    EVAL_DIR / "metadata.csv"
)

test_queries = metadata.sample(
    n=NUM_QUERIES,
    random_state=42
).reset_index(drop=True)

# ==================================================
# 3. TIEN XU LY ANH
# ==================================================

def preprocess_image(input_path, output_path):

    with Image.open(input_path) as source:
        image = source.convert("L")

    image.thumbnail(
        (128, 128),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "L",
        (128, 128),
        255
    )

    x = (128 - image.width) // 2
    y = (128 - image.height) // 2

    canvas.paste(image, (x, y))
    canvas.save(output_path, format="BMP")

# ==================================================
# 4. BENCHMARK MOT TRUY VAN
# ==================================================

def benchmark_query(input_path, processed_path):

    timings = {}

    total_start = perf_counter()

    # 4.1. Preprocessing

    start = perf_counter()

    preprocess_image(
        input_path,
        processed_path
    )

    timings["preprocessing"] = (
            perf_counter() - start
    )

    # 4.2. GLCM

    start = perf_counter()

    glcm = extract_glcm_features(
        str(processed_path)
    )

    glcm_vector = np.array([
        glcm["contrast"],
        glcm["dissimilarity"],
        glcm["homogeneity"],
        glcm["energy"],
        glcm["correlation"]
    ], dtype=np.float32)

    timings["glcm"] = (
            perf_counter() - start
    )

    # 4.3. HOG

    start = perf_counter()

    hog_vector = extract_hog_features(
        str(processed_path)
    )

    timings["hog"] = (
            perf_counter() - start
    )

    # 4.4. Intensity

    start = perf_counter()

    intensity = extract_intensity_features(
        str(processed_path)
    )

    intensity_vector = np.array([
        intensity["mean"],
        intensity["std"]
    ], dtype=np.float32)

    timings["intensity"] = (
            perf_counter() - start
    )

    # 4.5. Combine features

    start = perf_counter()

    query_features = np.concatenate([
        glcm_vector,
        hog_vector,
        intensity_vector
    ]).astype(np.float32).reshape(1, -1)

    assert query_features.shape == (1, 1771)

    timings["combine_features"] = (
            perf_counter() - start
    )

    # 4.6. StandardScaler

    start = perf_counter()

    scaler = joblib.load(
        DATA_DIR / "scaler.pkl"
    )

    query_vector = scaler.transform(
        query_features
    )[0].astype(np.float32)

    timings["standard_scaler"] = (
            perf_counter() - start
    )

    # 4.7. Connect MySQL

    start = perf_counter()

    connection = mysql.connector.connect(
        **DB_CONFIG
    )

    cursor = connection.cursor(
        dictionary=True
    )

    timings["mysql_connection"] = (
            perf_counter() - start
    )

    # 4.8. Execute SQL and fetch data

    sql = """
          SELECT
              fi.id,
              fi.filename,
              ff.glcm_contrast,
              ff.glcm_dissimilarity,
              ff.glcm_homogeneity,
              ff.glcm_energy,
              ff.glcm_correlation,
              ff.intensity_mean,
              ff.intensity_std,
              ff.hog_vector
          FROM fingerprint_images fi
                   JOIN fingerprint_features ff
                        ON fi.id = ff.image_id \
          """

    try:

        start = perf_counter()

        cursor.execute(sql)

        timings["sql_execute"] = (
                perf_counter() - start
        )

        start = perf_counter()

        rows = cursor.fetchall()

        timings["mysql_fetchall"] = (
                perf_counter() - start
        )

    finally:

        start = perf_counter()

        cursor.close()
        connection.close()

        timings["mysql_close"] = (
                perf_counter() - start
        )

    assert len(rows) == 6000

    # 4.9. Decode JSON and build feature lists

    start = perf_counter()

    database_features = []
    filenames = []

    for row in rows:

        glcm = [
            row["glcm_contrast"],
            row["glcm_dissimilarity"],
            row["glcm_homogeneity"],
            row["glcm_energy"],
            row["glcm_correlation"]
        ]

        hog = json.loads(
            row["hog_vector"]
        )

        intensity = [
            row["intensity_mean"],
            row["intensity_std"]
        ]

        vector = glcm + hog + intensity

        assert len(vector) == 1771

        database_features.append(vector)
        filenames.append(row["filename"])

    timings["json_decode_and_build"] = (
            perf_counter() - start
    )

    # 4.10. Convert to NumPy matrix

    start = perf_counter()

    database_features = np.asarray(
        database_features,
        dtype=np.float32
    )

    assert database_features.shape == (
        6000, 1771
    )

    timings["numpy_conversion"] = (
            perf_counter() - start
    )

    # 4.11. Cosine Similarity

    start = perf_counter()

    query_norm = np.linalg.norm(
        query_vector
    )

    database_norms = np.linalg.norm(
        database_features,
        axis=1
    )

    denominators = (
            database_norms * query_norm
    )

    similarities = np.full(
        len(filenames),
        -1.0,
        dtype=np.float64
    )

    valid = denominators > 0

    similarities[valid] = (
                                  database_features[valid]
                                  @ query_vector
                          ) / denominators[valid]

    timings["cosine_similarity"] = (
            perf_counter() - start
    )

    # 4.12. Sort Top 5

    start = perf_counter()

    query_filename = input_path.name.lower()

    for i, filename in enumerate(filenames):

        if filename.lower() == query_filename:
            similarities[i] = -1.0

    valid_indices = np.where(
        similarities > -1.0
    )[0]

    ranked_indices = valid_indices[
        np.argsort(
            similarities[valid_indices]
        )[::-1]
    ]

    top_indices = ranked_indices[:5]

    results = []

    for rank, index in enumerate(
            top_indices,
            start=1
    ):

        results.append({
            "rank": rank,
            "filename": filenames[index],
            "similarity": float(
                similarities[index]
            )
        })

    timings["sort_top5"] = (
            perf_counter() - start
    )

    # 4.13. Total

    timings["total"] = (
            perf_counter() - total_start
    )

    return timings, results

# ==================================================
# 5. THUC HIEN BENCHMARK
# ==================================================

print("\n" + "=" * 70)
print("FINGERPRINT MYSQL PERFORMANCE BENCHMARK")
print("=" * 70)

print("Operating system:", platform.platform())
print("Python:", platform.python_version())
print("Processor:", platform.processor())
print("Number of queries:", NUM_QUERIES)
print("Database size: 6000")
print("Feature dimensions: 1771")

records = []

with tempfile.TemporaryDirectory() as temp_dir:

    for i, row in enumerate(
            test_queries.itertuples(index=False),
            start=1
    ):

        input_path = BASE_DIR / row.query_path

        processed_path = (
                Path(temp_dir) / f"query_{i}.bmp"
        )

        print("\n" + "-" * 70)
        print(f"QUERY {i}/{NUM_QUERIES}")
        print("Image:", row.query_filename)
        print("Test type:", row.test_type)
        print("Processing...", flush=True)

        timings, results = benchmark_query(
            input_path,
            processed_path
        )

        for name, seconds in timings.items():

            print(
                f"{name:25s}: "
                f"{seconds:10.4f} s"
            )

        print("\nTop 1:", results[0]["filename"])
        print("Cosine:", results[0]["similarity"])

        records.append({
            "query_number": i,
            "query_filename": row.query_filename,
            "test_type": row.test_type,
            **timings,
            "top1_filename": results[0]["filename"],
            "top1_cosine": results[0]["similarity"]
        })

        # Save after each completed query

        pd.DataFrame(records).to_csv(
            RESULT_DIR / "benchmark_details.csv",
            index=False,
            encoding="utf-8-sig"
        )

# ==================================================
# 6. TONG HOP THOI GIAN
# ==================================================

df = pd.DataFrame(records)

stages = [
    "preprocessing",
    "glcm",
    "hog",
    "intensity",
    "combine_features",
    "standard_scaler",
    "mysql_connection",
    "sql_execute",
    "mysql_fetchall",
    "mysql_close",
    "json_decode_and_build",
    "numpy_conversion",
    "cosine_similarity",
    "sort_top5",
    "total"
]

summary_rows = []

mean_total = df["total"].mean()

for stage in stages:

    values = df[stage]

    summary_rows.append({
        "stage": stage,
        "mean_seconds": values.mean(),
        "median_seconds": values.median(),
        "min_seconds": values.min(),
        "max_seconds": values.max(),
        "std_seconds": values.std(ddof=0),
        "percentage": (
                values.mean() / mean_total * 100
        )
    })

summary = pd.DataFrame(summary_rows)

print("\n" + "=" * 90)
print("BENCHMARK SUMMARY")
print("=" * 90)

print(
    summary.round(4).to_string(index=False)
)

summary.to_csv(
    RESULT_DIR / "benchmark_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 7. XAC DINH DIEM NGHEN
# ==================================================

bottlenecks = summary[
    summary["stage"] != "total"
    ].sort_values(
    "mean_seconds",
    ascending=False
)

print("\n" + "=" * 70)
print("TOP 5 PERFORMANCE BOTTLENECKS")
print("=" * 70)

print(
    bottlenecks[[
        "stage",
        "mean_seconds",
        "percentage"
    ]].head(5).round(4).to_string(index=False)
)

print("\nAverage total:", round(mean_total, 4), "s")
print("Fastest query:", round(df["total"].min(), 4), "s")
print("Slowest query:", round(df["total"].max(), 4), "s")

print("\nSaved: benchmark_details.csv")
print("Saved: benchmark_summary.csv")

print("\nBENCHMARK COMPLETED")
