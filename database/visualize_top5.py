
import sys
import os
import json
import joblib
import numpy as np
import mysql.connector
import matplotlib.pyplot as plt

from PIL import Image


# ==========================================
# 1. IMPORT FEATURE EXTRACTION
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
# 2. DUONG DAN
# ==========================================
query_image = (
    r"D:\Fingerprint-CBIR\data\processed"
    r"\100__M_Left_index_finger.BMP"
)

processed_dir = r"D:\Fingerprint-CBIR\data\processed"
scaler_path = r"D:\Fingerprint-CBIR\data\scaler.pkl"


# ==========================================
# 3. MYSQL CONFIG
# ==========================================
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "12345678",
    "database": "fingerprint_db"
}


# ==========================================
# 4. KIEM TRA FILE
# ==========================================
if not os.path.exists(query_image):
    raise FileNotFoundError(
        f"Khong tim thay anh query: {query_image}"
    )

if not os.path.exists(scaler_path):
    raise FileNotFoundError(
        f"Khong tim thay scaler: {scaler_path}"
    )


# ==========================================
# 5. TRICH XUAT VA CHUAN HOA QUERY
# ==========================================
print("Dang trich xuat feature query...")

query_features = extract_all_features(query_image)
query_features = query_features.reshape(1, -1)

scaler = joblib.load(scaler_path)
query_vector = scaler.transform(query_features)[0]

print("Query feature shape:", query_vector.shape)


# ==========================================
# 6. LAY FEATURE TU MYSQL
# ==========================================
connection = mysql.connector.connect(**DB_CONFIG)
cursor = connection.cursor(dictionary=True)

try:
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

    cursor.execute(sql)
    rows = cursor.fetchall()

finally:
    cursor.close()
    connection.close()


# ==========================================
# 7. TAO MA TRAN FEATURE
# ==========================================
database_features = []
filenames = []

for row in rows:
    glcm_vector = [
        row["glcm_contrast"],
        row["glcm_dissimilarity"],
        row["glcm_homogeneity"],
        row["glcm_energy"],
        row["glcm_correlation"]
    ]

    hog_vector = json.loads(row["hog_vector"])

    intensity_vector = [
        row["intensity_mean"],
        row["intensity_std"]
    ]

    feature_vector = (
            glcm_vector + hog_vector + intensity_vector
    )

    database_features.append(feature_vector)
    filenames.append(row["filename"])


database_features = np.asarray(
    database_features,
    dtype=np.float32
)

print("Database feature shape:", database_features.shape)


# ==========================================
# 8. COSINE SIMILARITY
# ==========================================
query_norm = np.linalg.norm(query_vector)
database_norms = np.linalg.norm(
    database_features,
    axis=1
)

denominator = database_norms * query_norm

similarities = np.divide(
    database_features @ query_vector,
    denominator,
    out=np.full(len(rows), -1.0),
    where=denominator != 0
)


# ==========================================
# 9. LOAI CHINH ANH QUERY
# ==========================================
query_filename = os.path.basename(query_image)

for i, filename in enumerate(filenames):
    if filename == query_filename:
        similarities[i] = -1.0


top_indices = np.argsort(similarities)[::-1][:5]


# ==========================================
# 10. IN KET QUA
# ==========================================
print("\n========== TOP 5 ==========")

for rank, index in enumerate(top_indices, start=1):
    print(
        f"{rank}. {filenames[index]} "
        f"-> Similarity: {similarities[index]:.6f}"
    )


# ==========================================
# 11. HIEN THI QUERY + TOP 5
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
axes = axes.flatten()

# Anh query
query_img = Image.open(query_image).convert("L")
axes[0].imshow(query_img, cmap="gray")
axes[0].set_title("QUERY\n" + query_filename, fontsize=9)
axes[0].axis("off")

# Nam anh ket qua
for rank, index in enumerate(top_indices, start=1):
    filename = filenames[index]
    image_path = os.path.join(processed_dir, filename)

    axes[rank].axis("off")

    if os.path.exists(image_path):
        result_img = Image.open(image_path).convert("L")
        axes[rank].imshow(result_img, cmap="gray")

        axes[rank].set_title(
            f"TOP {rank}\n{filename}\n"
            f"Similarity: {similarities[index]:.6f}",
            fontsize=8
        )
    else:
        axes[rank].text(
            0.5, 0.5,
            f"Khong tim thay:\n{filename}",
            ha="center",
            va="center"
        )

fig.suptitle(
    "FINGERPRINT IMAGE RETRIEVAL - TOP 5",
    fontsize=14
)

plt.tight_layout()
plt.show()
