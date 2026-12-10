import sys
import os
import json
import tempfile
import subprocess
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
import mysql.connector
from PIL import Image, ImageTk


# ============================================================
# 1. DUONG DAN DU AN
# ============================================================
BASE_DIR = r"D:\Fingerprint-CBIR"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SCALER_PATH = os.path.join(BASE_DIR, "data", "scaler.pkl")
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "search_logs.jsonl")

FEATURE_DIR = os.path.join(BASE_DIR, "src", "features")
if FEATURE_DIR not in sys.path:
    sys.path.append(FEATURE_DIR)

from combine_feature import extract_all_features


# ============================================================
# 2. CAU HINH MYSQL
# ============================================================
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "12345678",
    "database": "fingerprint_db"
}


# ============================================================
# 3. CAC HAM HO TRO GHI LOG
# ============================================================
def json_safe(value):
    """Chuyen cac gia tri NumPy thanh kieu du lieu JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def save_search_log(log_data):
    """
    Ghi moi lan tim kiem thanh mot dong JSON trong:
    D:\\Fingerprint-CBIR\\logs\\search_logs.jsonl
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(
            json_safe(log_data),
            ensure_ascii=False
        ) + "\n")


# ============================================================
# 4. TIEN XU LY ANH QUERY
#    Dua anh ve 128x128, grayscale, giu ti le anh
# ============================================================
def preprocess_query(input_path):
    with Image.open(input_path) as source:
        image = source.convert("L")

    image.thumbnail((128, 128), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (128, 128), 255)

    x = (128 - image.width) // 2
    y = (128 - image.height) // 2
    canvas.paste(image, (x, y))

    temp = tempfile.NamedTemporaryFile(
        suffix=".BMP",
        dir=session_dir.name,
        delete=False
    )
    temp_path = temp.name
    temp.close()

    canvas.save(temp_path, format="BMP")
    return temp_path


# ============================================================
# 5. TIM TOP 5 ANH TUONG TU
# ============================================================
def search_top5(query_path, original_filename):
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Khong tim thay scaler.pkl tai: {SCALER_PATH}"
        )

    # 5.1. Trich xuat dac trung tho cua anh query
    query_features = np.asarray(
        extract_all_features(query_path),
        dtype=np.float32
    ).reshape(1, -1)

    if query_features.shape[1] != 1771:
        raise ValueError(
            f"Vector query co {query_features.shape[1]} chieu, "
            "nhung he thong can 1771 chieu."
        )

    # 5.2. Chuan hoa bang scaler da fit tren tap du lieu goc
    scaler = joblib.load(SCALER_PATH)
    query_vector = scaler.transform(query_features)[0].astype(np.float32)

    # 5.3. Doc vector da chuan hoa tu MySQL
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

    if not rows:
        raise RuntimeError("MySQL khong co du lieu anh!")

    database_features = []
    filenames = []
    image_ids = []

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

        feature_vector = glcm_vector + hog_vector + intensity_vector
        if len(feature_vector) != 1771:
            raise ValueError(
                f"Vector trong MySQL cua {row['filename']} co "
                f"{len(feature_vector)} chieu thay vi 1771."
            )

        database_features.append(feature_vector)
        filenames.append(row["filename"])
        image_ids.append(row["id"])

    database_features = np.asarray(database_features, dtype=np.float32)

    if database_features.shape[1] != len(query_vector):
        raise ValueError(
            f"So chieu khong khop: database "
            f"{database_features.shape[1]}, query {len(query_vector)}"
        )

    # 5.4. Tinh Cosine Similarity
    query_norm = np.linalg.norm(query_vector)
    database_norms = np.linalg.norm(database_features, axis=1)
    denominators = database_norms * query_norm

    similarities = np.full(len(filenames), -1.0, dtype=np.float64)
    valid = denominators > 0

    similarities[valid] = (
                                  database_features[valid] @ query_vector
                          ) / denominators[valid]

    # Loai anh cung ten voi query neu query trung ten file trong dataset.
    # Anh truy van ben ngoai dataset thong thuong se khong bi loai.
    query_filename = os.path.basename(original_filename).lower()
    for i, filename in enumerate(filenames):
        if filename.lower() == query_filename:
            similarities[i] = -1.0

            # Chi xep hang cac ket qua co diem hop le
    valid_indices = np.where(similarities > -1.0)[0]
    if len(valid_indices) == 0:
        raise RuntimeError("Khong co anh ung vien hop le de xep hang.")

    ranked_indices = valid_indices[
        np.argsort(similarities[valid_indices])[::-1]
    ]
    top_indices = ranked_indices[:5]

    results = []
    for rank, index in enumerate(top_indices, start=1):
        filename = filenames[index]
        image_path = os.path.join(PROCESSED_DIR, filename)
        results.append({
            "rank": rank,
            "image_id": int(image_ids[index]),
            "filename": filename,
            "similarity": float(similarities[index]),
            "image_path": image_path
        })

    # 5.5. Ghi ket qua trung gian phuc vu muc 4b
    raw_sample_indices = [0, 1, 2, 3, 4, 1769, 1770]
    log_data = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "query_filename": os.path.basename(original_filename),
        "query_processed_size": [128, 128],
        "feature_dimensions": int(query_features.shape[1]),
        "database_candidate_count": int(len(filenames)),
        "scaler_path": SCALER_PATH,
        "similarity_method": "cosine_similarity",
        "query_raw_feature_sample": {
            str(i): float(query_features[0, i])
            for i in raw_sample_indices
        },
        "query_normalized_feature_sample": {
            str(i): float(query_vector[i])
            for i in raw_sample_indices
        },
        "query_vector_norm": float(query_norm),
        "top5": results
    }
    save_search_log(log_data)

    return results, log_data


# ============================================================
# 6. GIAO DIEN
# ============================================================
root = tk.Tk()
root.title("Fingerprint Image Search")
root.geometry("1100x780")
root.minsize(850, 600)

selected_path = None
processed_path = None
image_references = []

session_dir = tempfile.TemporaryDirectory(
    prefix="fingerprint_"
)

title = ttk.Label(
    root,
    text="FINGERPRINT IMAGE SEARCH",
    font=("Arial", 20, "bold")
)
title.pack(pady=(15, 5))

description = ttk.Label(
    root,
    text="Chon anh van tay tu may tinh de tim 5 anh tuong tu nhat"
)
description.pack(pady=5)

control_frame = ttk.Frame(root)
control_frame.pack(pady=10)

status_label = ttk.Label(
    root,
    text="Chua chon anh",
    foreground="gray"
)
status_label.pack(pady=5)

query_frame = ttk.LabelFrame(root, text="Anh truy van")
query_frame.pack(fill="x", padx=20, pady=10)


query_frame.columnconfigure(0, weight=1)
query_frame.columnconfigure(1, weight=1)

ttk.Label(
    query_frame,
    text="Ảnh gốc",
    font=("Arial", 12, "bold")
).grid(row=0, column=0, pady=5)

ttk.Label(
    query_frame,
    text="Ảnh sau tiền xử lý",
    font=("Arial", 12, "bold")
).grid(row=0, column=1, pady=5)

query_image_label = ttk.Label(query_frame)
query_image_label.grid(row=1, column=0, pady=5)

processed_image_label = ttk.Label(query_frame)
processed_image_label.grid(row=1, column=1, pady=5)

original_info_label = ttk.Label(query_frame)
original_info_label.grid(row=2, column=0, pady=5)

processed_info_label = ttk.Label(query_frame)
processed_info_label.grid(row=2, column=1, pady=5)

feature_frame = ttk.Frame(query_frame)
feature_frame.grid(
    row=3,
    column=0,
    columnspan=2,
    pady=10
)


results_frame = ttk.LabelFrame(root, text="Top 5 anh tuong tu nhat")
results_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=(5, 8)
)

# Thanh thong tin log
log_status_label = ttk.Label(
    root,
    text=f"Log ket qua se duoc luu tai: {LOG_FILE}",
    foreground="gray",
    wraplength=1000
)
log_status_label.pack(pady=(0, 10))
# ============================================================
# 7. HIEN THI ANH
# ============================================================


def display_image(path, label, size):

    with Image.open(path) as source:
        image = source.convert("RGB")

    scale = min(
        size[0] / image.width,
        size[1] / image.height
    )

    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new("RGB", size, "white")

    x = (size[0] - new_width) // 2
    y = (size[1] - new_height) // 2

    canvas.paste(image, (x, y))

    photo = ImageTk.PhotoImage(canvas)

    label.configure(image=photo)
    label.image = photo

    image_references.append(photo)



def choose_image():
    global selected_path
    global processed_path
    global image_references

    path = filedialog.askopenfilename(
        title="Chọn ảnh vân tay",
        filetypes=[
            (
                "Fingerprint images",
                "*.bmp *.tif *.tiff *.png *.jpg *.jpeg *.webp"
            ),
            ("All files", "*.*")
        ]
    )

    if not path:
        return

    try:
        with Image.open(path) as source:
            original_format = source.format
            original_width, original_height = source.size
            original_mode = source.mode
            source.verify()

        new_processed_path = preprocess_query(path)

        selected_path = path
        processed_path = new_processed_path

        image_references.clear()

        # Hiển thị ảnh gốc
        display_image(
            selected_path,
            query_image_label,
            (180, 180)
        )

        # Hiển thị ảnh sau tiền xử lý
        display_image(
            processed_path,
            processed_image_label,
            (180, 180)
        )

        original_info_label.configure(
            text=(
                f"{original_format} | "
                f"{original_width} x {original_height} | "
                f"{original_mode}"
            )
        )

        processed_info_label.configure(
            text="BMP | 128 x 128 | Grayscale"
        )

        status_label.configure(
            text=f"Ảnh đã chọn: {os.path.basename(path)}",
            foreground="blue"
        )

        for widget in results_frame.winfo_children():
            widget.destroy()

        log_status_label.configure(
            text="Chưa thực hiện tìm kiếm",
            foreground="gray"
        )

    except Exception as e:
        selected_path = None
        processed_path = None

        for widget in results_frame.winfo_children():
            widget.destroy()

        query_image_label.configure(image="")
        processed_image_label.configure(image="")
        original_info_label.configure(text="")
        processed_info_label.configure(text="")

        status_label.configure(
            text="Không thể đọc ảnh",
            foreground="red"
        )

        messagebox.showerror("Lỗi đọc ảnh", str(e))


def launch_script(script_name, *args):

    script_path = os.path.join(
        SCRIPT_DIR,
        script_name
    )

    if not os.path.exists(script_path):
        messagebox.showerror(
            "Lỗi",
            f"Không tìm thấy file:\n{script_path}"
        )
        return

    try:
        subprocess.Popen(
            [sys.executable, script_path, *args],
            cwd=BASE_DIR
        )

    except Exception as e:
        messagebox.showerror("Lỗi chương trình", str(e))


def show_feature(script_name):

    if not processed_path or not os.path.exists(processed_path):
        messagebox.showwarning(
            "Chưa chọn ảnh",
            "Vui lòng chọn ảnh vân tay trước!"
        )
        return

    launch_script(script_name, processed_path)


def compare_result(result_path):

    if not processed_path or not os.path.exists(processed_path):
        messagebox.showwarning(
            "Chưa chọn ảnh",
            "Vui lòng chọn ảnh truy vấn trước!"
        )
        return

    if not os.path.exists(result_path):
        messagebox.showerror(
            "Lỗi",
            "Không tìm thấy ảnh kết quả!"
        )
        return

    launch_script(
        "compare_fingerprints.py",
        processed_path,
        result_path
    )


# ============================================================
# 8. HIEN THI CHI TIET TRUNG GIAN
# ============================================================
def show_intermediate_details(log_data):
    top5_lines = []
    for item in log_data["top5"]:
        top5_lines.append(
            f"Top {item['rank']}: {item['filename']} | "
            f"Cosine = {item['similarity']:.6f}"
        )

    raw = log_data["query_raw_feature_sample"]
    normalized = log_data["query_normalized_feature_sample"]

    detail_text = (
        f"Anh truy van: {log_data['query_filename']}\n"
        f"So chieu vector: {log_data['feature_dimensions']}\n"
        f"So anh trong CSDL: {log_data['database_candidate_count']}\n"
        f"Chuan hoa: StandardScaler (scaler.pkl)\n\n"
        "Mot so dac trung (chi so: gia tri tho -> gia tri chuan hoa):\n"
    )

    for key in raw:
        detail_text += (
            f"  [{key}] {raw[key]:.6f} -> {normalized[key]:.6f}\n"
        )

    detail_text += "\nKet qua xep hang:\n" + "\n".join(top5_lines)
    detail_text += f"\n\nFile log JSONL:\n{LOG_FILE}"

    messagebox.showinfo("Ket qua trung gian - Muc 4b", detail_text)


# ============================================================
# 9. XU LY TIM KIEM
# ============================================================
def run_search():
    if not selected_path:
        messagebox.showwarning(
            "Chua chon anh",
            "Vui long chon mot anh van tay truoc!"
        )
        return



    try:
        status_label.configure(
            text="Dang xu ly anh va tim kiem...",
            foreground="blue"
        )
        root.update_idletasks()

        results, log_data = search_top5(
            processed_path,
            os.path.basename(selected_path)
        )
        for widget in results_frame.winfo_children():
            widget.destroy()

        image_references.clear()


        for column in range(5):
            results_frame.columnconfigure(
                column,
                weight=1,
                uniform="result"
            )

        for rank, result in enumerate(results, start=1):

            card = ttk.Frame(
                results_frame,
                padding=8,
                relief="ridge"
            )

            card.grid(
                row=0,
                column=rank - 1,
                sticky="nsew",
                padx=5,
                pady=6
            )

            # 1. Hiển thị thứ hạng
            ttk.Label(
                card,
                text=f"TOP {rank}",
                font=("Arial", 13, "bold"),
                foreground="#1D4ED8"
            ).pack(pady=(0, 5))

            # 2. Hiển thị ảnh kết quả
            image_label = ttk.Label(card)
            image_label.pack(pady=3)

            if os.path.exists(result["image_path"]):
                display_image(
                    result["image_path"],
                    image_label,
                    (115, 115)
                )
            else:
                image_label.configure(
                    text="Không tìm thấy ảnh"
                )

            # 3. Hiển thị tên file
            ttk.Label(
                card,
                text=result["filename"],
                wraplength=140,
                justify="center"
            ).pack(pady=5)

            # 4. Hiển thị điểm Cosine
            ttk.Label(
                card,
                text=f"Cosine: {result['similarity']:.6f}",
                font=("Arial", 11, "bold"),
                foreground="#15803D"
            ).pack(pady=3)

            # 5. Nút so sánh chi tiết
            ttk.Button(
                card,
                text="So sánh chi tiết",
                command=lambda path=result["image_path"]:
                compare_result(path)
            ).pack(pady=(5, 0))

        status_label.configure(
            text=f"Tim thay {len(results)} ket qua",
            foreground="green"
        )
        log_status_label.configure(
            text=f"Da ghi log ket qua trung gian: {LOG_FILE}",
            foreground="green"
        )

        show_intermediate_details(log_data)

    except Exception as e:
        status_label.configure(
            text="Tim kiem that bai",
            foreground="red"
        )
        messagebox.showerror("Loi tim kiem", str(e))



# ============================================================
# 10. NUT BAM
# ============================================================
ttk.Button(
    control_frame,
    text="Chon anh tu may tinh",
    command=choose_image
).pack(side="left", padx=8)

ttk.Button(
    control_frame,
    text="Tim Top 5",
    command=run_search
).pack(side="left", padx=8)

ttk.Button(
    feature_frame,
    text="Xem GLCM",
    command=lambda: show_feature("visualize_features.py")
).pack(side="left", padx=8)

ttk.Button(
    feature_frame,
    text="Xem HOG",
    command=lambda: show_feature("visualize_hog.py")
).pack(side="left", padx=8)

ttk.Button(
    feature_frame,
    text="Xem Intensity",
    command=lambda: show_feature("visualize_intensity.py")
).pack(side="left", padx=8)


root.mainloop()