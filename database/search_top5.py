import sys
import os
import json
import joblib
import numpy as np
import mysql.connector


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
# 3. DATABASE
# ==========================================
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "12345678",
    "database": "fingerprint_db"
}


# ==========================================
# 4. KIỂM TRA FILE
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
# 5. TRÍCH XUẤT FEATURE QUERY
# ==========================================
print("======================================")
print("        FINGERPRINT IMAGE SEARCH")
print("======================================")

print()
print("Ảnh query:")
print(query_image)

print()
print("Đang trích xuất feature query...")

query_features = extract_all_features(query_image)

print("Đã trích xuất feature.")

print("Số chiều:", len(query_features))


# ==========================================
# 6. CHUẨN HÓA QUERY
# ==========================================
query_features = query_features.reshape(1, -1)

scaler = joblib.load(scaler_path)

query_features = scaler.transform(query_features)

query_vector = query_features[0]

print("Query vector:", query_vector.shape)


# ==========================================
# 7. KẾT NỐI MYSQL
# ==========================================
print()
print("Đang kết nối MySQL...")

try:

    connection = mysql.connector.connect(**DB_CONFIG)

    cursor = connection.cursor(dictionary=True)

    print("Kết nối MySQL thành công!")

except mysql.connector.Error as e:

    print("Lỗi kết nối MySQL:")
    print(e)

    sys.exit()


# ==========================================
# 8. LẤY FEATURE TỪ MYSQL
# ==========================================
print()
print("Đang lấy feature từ MySQL...")

query = """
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

cursor.execute(query)

rows = cursor.fetchall()

print("Số ảnh lấy được:", len(rows))


# ==========================================
# 9. TẠO MA TRẬN FEATURE
# ==========================================
database_features = []
filenames = []
ids = []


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
            glcm_vector
            + hog_vector
            + intensity_vector
    )

    database_features.append(feature_vector)

    filenames.append(row["filename"])

    ids.append(row["id"])


database_features = np.array(
    database_features,
    dtype=np.float32
)


# ==========================================
# 10. KIỂM TRA SHAPE
# ==========================================
print()
print("Database feature shape:")
print(database_features.shape)

print()
print("Query feature shape:")
print(query_vector.shape)


# ==========================================
# 11. TÍNH COSINE SIMILARITY
# ==========================================
print()
print("Đang tính Cosine Similarity...")


query_norm = np.linalg.norm(query_vector)

database_norms = np.linalg.norm(
    database_features,
    axis=1
)


similarities = (
                       database_features @ query_vector
               ) / (
                       database_norms * query_norm
               )

# ==========================================
# 12. LOẠI BỎ CHÍNH ẢNH QUERY
# ==========================================
query_filename = os.path.basename(query_image).lower()

for i, filename in enumerate(filenames):
    if filename.lower() == query_filename:
        similarities[i] = -1.0


# ==========================================
# 13. SẮP XẾP GIẢM DẦN
# ==========================================
top_indices = np.argsort(similarities)[::-1][:5]


# ==========================================
# 14. HIỂN THỊ TOP 5
# ==========================================
print()
print("======================================")
print("          TOP 5 ẢNH GIỐNG NHẤT")
print("======================================")

for rank, index in enumerate(top_indices, start=1):

    print(
        f"{rank}. "
        f"{filenames[index]} "
        f"-> Similarity: "
        f"{similarities[index]:.6f}"
    )


# ==========================================
# 15. ĐÓNG DATABASE
# ==========================================
cursor.close()
connection.close()

print()
print("Đã đóng kết nối MySQL.")

print()
print("Hoàn thành!")