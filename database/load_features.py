import mysql.connector
import json
import numpy as np


# =========================
# 1. KẾT NỐI MYSQL
# =========================
conn = mysql.connector.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password="12345678",
    database="fingerprint_db"
)

cursor = conn.cursor()


# =========================
# 2. LẤY DỮ LIỆU
# =========================
query = """
        SELECT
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

print("Số dòng lấy được:", len(rows))


# =========================
# 3. DỰNG LẠI VECTOR
# =========================
features = []
filenames = []

for row in rows:

    filename = row[0]

    glcm = list(row[1:6])

    intensity = list(row[6:8])

    hog = json.loads(row[8])

    vector = glcm + hog + intensity

    filenames.append(filename)
    features.append(vector)


# =========================
# 4. CHUYỂN SANG NUMPY
# =========================
features = np.array(features, dtype=np.float32)
filenames = np.array(filenames)


# =========================
# 5. KIỂM TRA
# =========================
print()
print("Feature shape:", features.shape)
print("Filename shape:", filenames.shape)

print()
print("Số ảnh:", len(features))
print("Số feature mỗi ảnh:", features.shape[1])

print()
print("Tên ảnh đầu tiên:", filenames[0])
print("Vector đầu tiên có:", len(features[0]), "giá trị")

print()
print("5 feature đầu:")
print(features[0][:5])

print()
print("5 feature cuối:")
print(features[0][-5:])


# =========================
# 6. ĐÓNG KẾT NỐI
# =========================
cursor.close()
conn.close()