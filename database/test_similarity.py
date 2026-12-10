import mysql.connector
import json
import numpy as np


# ==========================================
# 1. KẾT NỐI MYSQL
# ==========================================
conn = mysql.connector.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password="12345678",
    database="fingerprint_db"
)

cursor = conn.cursor()


# ==========================================
# 2. CHỌN ẢNH QUERY
# ==========================================
query_filename = "100__M_Left_index_finger.BMP"


# ==========================================
# 3. LẤY TOÀN BỘ FEATURE
# ==========================================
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
                      ON fi.id = ff.image_id
        ORDER BY fi.id \
        """

cursor.execute(query)
rows = cursor.fetchall()

print("Tổng số ảnh trong database:", len(rows))


# ==========================================
# 4. DỰNG FEATURE MATRIX
# ==========================================
features = []
filenames = []
ids = []

for row in rows:

    image_id = row[0]
    filename = row[1]

    glcm = list(row[2:7])

    intensity = list(row[7:9])

    hog = json.loads(row[9])

    vector = glcm + hog + intensity

    ids.append(image_id)
    filenames.append(filename)
    features.append(vector)


features = np.array(features, dtype=np.float32)


# ==========================================
# 5. TÌM VỊ TRÍ ẢNH QUERY
# ==========================================
query_index = filenames.index(query_filename)

query_vector = features[query_index]

print()
print("Ảnh query:", query_filename)
print("Query index:", query_index)
print("Query vector:", query_vector.shape)


# ==========================================
# 6. LOẠI QUERY KHỎI DATABASE
# ==========================================
search_features = np.delete(features, query_index, axis=0)
search_filenames = filenames[:query_index] + filenames[query_index + 1:]


print()
print("Số ảnh dùng để tìm kiếm:", len(search_features))


# ==========================================
# 7. COSINE SIMILARITY
# ==========================================
query_norm = np.linalg.norm(query_vector)
database_norms = np.linalg.norm(search_features, axis=1)

similarities = np.dot(search_features, query_vector) / (
        database_norms * query_norm
)


# ==========================================
# 8. SẮP XẾP GIẢM DẦN
# ==========================================
top_indices = np.argsort(similarities)[::-1][:5]


# ==========================================
# 9. IN TOP 5
# ==========================================
print()
print("==============================")
print("TOP 5 ẢNH GIỐNG NHẤT")
print("==============================")

for rank, index in enumerate(top_indices, start=1):

    filename = search_filenames[index]
    similarity = similarities[index]

    print(
        f"{rank}. {filename} "
        f"-> Similarity: {similarity:.6f}"
    )


# ==========================================
# 10. ĐÓNG KẾT NỐI
# ==========================================
cursor.close()
conn.close()