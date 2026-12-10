
import sys
from pathlib import Path

import numpy as np
import mysql.connector
import json

ROOT = Path(r"D:\Fingerprint-CBIR")
sys.path.append(str(ROOT / "database"))

features = np.load(ROOT / "data" / "features_normalized.npy")
filenames = np.load(ROOT / "data" / "filenames.npy")

target = "270__M_Right_thumb_finger.BMP"

matches = [
    i for i, name in enumerate(filenames)
    if str(name).lower() == target.lower()
]

if not matches:
    raise ValueError(f"Khong tim thay {target} trong filenames.npy")

index = matches[0]
expected = features[index]

conn = mysql.connector.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password="12345678",
    database="fingerprint_db"
)

try:
    cur = conn.cursor(dictionary=True)
    cur.execute("""
                SELECT ff.*
                FROM fingerprint_images fi
                         JOIN fingerprint_features ff ON fi.id = ff.image_id
                WHERE fi.filename = %s
                """, (target,))
    row = cur.fetchone()
    cur.close()
finally:
    conn.close()

if row is None:
    raise ValueError(f"Khong tim thay {target} trong MySQL")

actual = np.concatenate([
    np.array([
        row["glcm_contrast"],
        row["glcm_dissimilarity"],
        row["glcm_homogeneity"],
        row["glcm_energy"],
        row["glcm_correlation"]
    ], dtype=np.float64),
    np.array(json.loads(row["hog_vector"]), dtype=np.float64),
    np.array([
        row["intensity_mean"],
        row["intensity_std"]
    ], dtype=np.float64)
])

print("Filename:", target)
print("Vector trong NPY:", expected.shape)
print("Vector trong MySQL:", actual.shape)
print("Sai lech lon nhat:", np.max(np.abs(expected - actual)))
print("Hai vector khop:", np.allclose(expected, actual, atol=1e-5))
