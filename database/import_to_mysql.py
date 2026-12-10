import json
from pathlib import Path

import mysql.connector
import numpy as np


# ============================================================
# 1. Xác định thư mục project
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = PROJECT_ROOT / "data"
PROCESSED_FOLDER = DATA_FOLDER / "processed"

FEATURE_FILE = DATA_FOLDER / "features_normalized.npy"
FILENAME_FILE = DATA_FOLDER / "filenames.npy"


# ============================================================
# 2. Load dữ liệu
# ============================================================

print("Đang đọc dữ liệu...")

features = np.load(FEATURE_FILE)
filenames = np.load(FILENAME_FILE)

print("Feature shape:", features.shape)
print("Filename shape:", filenames.shape)


# ============================================================
# 3. Kiểm tra dữ liệu
# ============================================================

if features.shape[0] != len(filenames):
    raise ValueError("Số feature và số filename không khớp!")

if features.shape[1] != 1771:
    raise ValueError(
        f"Số chiều feature không đúng: {features.shape[1]}"
    )

print("Dữ liệu hợp lệ.")
print()


# ============================================================
# 4. Kết nối MySQL
# ============================================================

connection = mysql.connector.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password="12345678",
    database="fingerprint_db"
)

cursor = connection.cursor()

print("Đã kết nối MySQL.")


# ============================================================
# 5. Kiểm tra database hiện tại
# ============================================================

cursor.execute("SELECT DATABASE();")

database_name = cursor.fetchone()[0]

print("Database:", database_name)


# ============================================================
# 6. Kiểm tra bảng có dữ liệu chưa
# ============================================================

cursor.execute("SELECT COUNT(*) FROM fingerprint_images;")
image_count = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(*) FROM fingerprint_features;")
feature_count = cursor.fetchone()[0]

print("Ảnh hiện có trong DB:", image_count)
print("Feature hiện có trong DB:", feature_count)

if image_count > 0 or feature_count > 0:
    cursor.close()
    connection.close()

    raise RuntimeError(
        "Database đã có dữ liệu. Không import tiếp để tránh tạo bản ghi trùng."
    )


# ============================================================
# 7. SQL INSERT
# ============================================================

insert_image_sql = """
                   INSERT INTO fingerprint_images
                       (filename, filepath, width, height, image_format)
                   VALUES (%s, %s, %s, %s, %s) \
                   """

insert_feature_sql = """
                     INSERT INTO fingerprint_features
                     (
                         image_id,
                         glcm_contrast,
                         glcm_dissimilarity,
                         glcm_homogeneity,
                         glcm_energy,
                         glcm_correlation,
                         intensity_mean,
                         intensity_std,
                         hog_vector
                     )
                     VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) \
                     """


# ============================================================
# 8. Import dữ liệu
# ============================================================

try:

    total = len(filenames)

    for index in range(total):

        filename = str(filenames[index])

        # ----------------------------------------------------
        # Feature vector 1771 chiều
        #
        # 0  -> 4      : GLCM (5)
        # 5  -> 1768   : HOG  (1764)
        # 1769 -> 1770 : Intensity (2)
        # ----------------------------------------------------

        feature_vector = features[index]

        glcm_contrast = float(feature_vector[0])
        glcm_dissimilarity = float(feature_vector[1])
        glcm_homogeneity = float(feature_vector[2])
        glcm_energy = float(feature_vector[3])
        glcm_correlation = float(feature_vector[4])

        hog_vector = feature_vector[5:1769]

        intensity_mean = float(feature_vector[1769])
        intensity_std = float(feature_vector[1770])

        # Chuyển HOG thành list Python để lưu JSON
        hog_json = json.dumps(
            hog_vector.astype(float).tolist()
        )

        # ----------------------------------------------------
        # Đường dẫn ảnh
        # ----------------------------------------------------

        relative_filepath = str(
            Path("data") / "processed" / filename
        )

        # ----------------------------------------------------
        # Insert ảnh
        # ----------------------------------------------------

        cursor.execute(
            insert_image_sql,
            (
                filename,
                relative_filepath,
                128,
                128,
                "BMP"
            )
        )

        image_id = cursor.lastrowid

        # ----------------------------------------------------
        # Insert feature
        # ----------------------------------------------------

        cursor.execute(
            insert_feature_sql,
            (
                image_id,
                glcm_contrast,
                glcm_dissimilarity,
                glcm_homogeneity,
                glcm_energy,
                glcm_correlation,
                intensity_mean,
                intensity_std,
                hog_json
            )
        )

        # ----------------------------------------------------
        # Commit mỗi 500 ảnh
        # ----------------------------------------------------

        if (index + 1) % 500 == 0:

            connection.commit()

            print(
                f"Đã import: {index + 1}/{total}"
            )

    # Commit phần còn lại
    connection.commit()

    print()
    print("======================================")
    print("IMPORT THÀNH CÔNG!")
    print("======================================")
    print("Tổng số ảnh:", total)
    print("Tổng số feature:", total)


except Exception as e:

    print()
    print("IMPORT THẤT BẠI!")
    print("Lỗi:", e)

    connection.rollback()

    raise


finally:

    cursor.close()
    connection.close()

    print()
    print("Đã đóng kết nối MySQL.")