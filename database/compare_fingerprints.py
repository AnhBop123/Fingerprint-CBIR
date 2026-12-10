
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import pickle
import joblib
import sys
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from pathlib import Path
from tkinter import Tk, filedialog
from skimage.feature import graycomatrix, graycoprops, hog
from matplotlib.colors import LogNorm, PowerNorm


# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SCALER_PATH = DATA_DIR / "scaler.pkl"

FEATURE_NAMES = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation"
]

ANGLE_NAMES = ["0°", "45°", "90°", "135°"]


# ==========================================
# 2. CHỌN HAI ẢNH
# ==========================================

def select_images():
    # Nhận đường dẫn ảnh từ app.py
    if len(sys.argv) == 3:
        return sys.argv[1], sys.argv[2]

    # Chạy độc lập: chọn ảnh thủ công
    root = Tk()
    root.withdraw()

    filetypes = [
        (
            "Fingerprint images",
            "*.bmp *.png *.jpg *.jpeg *.tif *.tiff *.webp"
        ),
        ("All files", "*.*")
    ]

    try:
        path_a = filedialog.askopenfilename(
            title="Chọn ảnh A - Ảnh truy vấn",
            initialdir=str(DATA_DIR),
            filetypes=filetypes
        )

        if not path_a:
            raise SystemExit("Chưa chọn ảnh A!")

        path_b = filedialog.askopenfilename(
            title="Chọn ảnh B - Ảnh so sánh",
            initialdir=str(PROCESSED_DIR),
            filetypes=filetypes
        )

        if not path_b:
            raise SystemExit("Chưa chọn ảnh B!")

        return path_a, path_b

    finally:
        root.destroy()


path_a, path_b = select_images()

if not path_b:
    raise SystemExit("Chưa chọn ảnh B!")


# ==========================================
# 3. ĐỌC ẢNH
# ==========================================

def load_image(path):

    with Image.open(path) as source:

        original_size = source.size
        original_format = source.format
        original_mode = source.mode

        image = source.convert("L")

        # Tiền xử lý giống dataset
        image.thumbnail(
            (128, 128),
            Image.Resampling.LANCZOS
        )

        canvas = Image.new("L", (128, 128), 255)

        x = (128 - image.width) // 2
        y = (128 - image.height) // 2

        canvas.paste(image, (x, y))

        result = np.array(canvas, dtype=np.uint8)

    print("\nTHÔNG TIN ẢNH ĐẦU VÀO")
    print("Tên ảnh:", Path(path).name)
    print("Định dạng gốc:", original_format)
    print("Kích thước gốc:", original_size)
    print("Chế độ màu gốc:", original_mode)
    print("Kích thước sau xử lý:", result.shape)

    return result


# ==========================================
# 4. TRÍCH XUẤT GLCM
# ==========================================

def extract_glcm(image):

    quantized = (image // 16).astype(np.uint8)

    matrix = graycomatrix(
        quantized,
        distances=[1],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=16,
        symmetric=True,
        normed=True
    )

    vector = np.array([
        graycoprops(matrix, name).mean()
        for name in FEATURE_NAMES
    ], dtype=np.float32)

    return matrix, vector


# ==========================================
# 5. TRÍCH XUẤT HOG
# ==========================================

def extract_hog(image):

    vector, hog_image = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True
    )

    return vector.astype(np.float32), hog_image


# ==========================================
# 6. TRÍCH XUẤT INTENSITY
# ==========================================

def extract_intensity(image):

    mean = np.mean(image)
    std = np.std(image)

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    )

    vector = np.array(
        [mean, std],
        dtype=np.float32
    )

    return vector, histogram


# ==========================================
# 7. TỔNG HỢP ĐẶC TRƯNG
# ==========================================

def analyze_image(path):

    image = load_image(path)

    glcm_matrix, glcm_vector = extract_glcm(image)

    hog_vector, hog_image = extract_hog(image)

    intensity_vector, histogram = extract_intensity(image)

    combined = np.concatenate([
        glcm_vector,
        hog_vector,
        intensity_vector
    ])

    return {
        "image": image,
        "glcm_matrix": glcm_matrix,
        "glcm_vector": glcm_vector,
        "hog_vector": hog_vector,
        "hog_image": hog_image,
        "intensity_vector": intensity_vector,
        "histogram": histogram,
        "combined": combined
    }


a = analyze_image(path_a)
b = analyze_image(path_b)


# ==========================================
# 8. CHUẨN HÓA VECTOR
# ==========================================

if not SCALER_PATH.exists():
    raise FileNotFoundError(
        f"Không tìm thấy scaler: {SCALER_PATH}"
    )

with open(SCALER_PATH, "rb") as file:
    scaler = joblib.load(SCALER_PATH)

vector_a = scaler.transform(
    a["combined"].reshape(1, -1)
)[0].astype(np.float64)

vector_b = scaler.transform(
    b["combined"].reshape(1, -1)
)[0].astype(np.float64)


# ==========================================
# 9. TÍNH COSINE SIMILARITY
# ==========================================

def cosine_similarity(v1, v2):

    denominator = (
            np.linalg.norm(v1) *
            np.linalg.norm(v2)
    )

    if denominator == 0:
        return 0.0

    return np.dot(v1, v2) / denominator


total_similarity = cosine_similarity(
    vector_a,
    vector_b
)

groups = {
    "GLCM": slice(0, 5),
    "HOG": slice(5, 1769),
    "Intensity": slice(1769, 1771)
}

group_similarities = {}
contributions = {}

denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_b)
)

for name, index in groups.items():

    group_a = vector_a[index]
    group_b = vector_b[index]

    group_similarities[name] = cosine_similarity(
        group_a,
        group_b
    )

    contributions[name] = (
        np.dot(group_a, group_b) / denominator
        if denominator != 0 else 0.0
    )


# ==========================================
# 10. IN KẾT QUẢ SO SÁNH
# ==========================================

print("=" * 75)
print("SO SÁNH HAI ẢNH VÂN TAY")
print("=" * 75)

print("Ảnh A:", Path(path_a).name)
print("Ảnh B:", Path(path_b).name)

print("\nSO SÁNH GLCM - GIÁ TRỊ THÔ")

print(
    f"{'Feature':<18}"
    f"{'Image A':>14}"
    f"{'Image B':>14}"
    f"{'Difference':>14}"
)

for i, name in enumerate(FEATURE_NAMES):

    va = a["glcm_vector"][i]
    vb = b["glcm_vector"][i]

    print(
        f"{name:<18}"
        f"{va:>14.6f}"
        f"{vb:>14.6f}"
        f"{abs(va-vb):>14.6f}"
    )

print("\nSO SÁNH INTENSITY")

for i, name in enumerate(["Mean", "Std"]):

    va = a["intensity_vector"][i]
    vb = b["intensity_vector"][i]

    print(
        f"{name:<18}"
        f"{va:>14.6f}"
        f"{vb:>14.6f}"
        f"{abs(va-vb):>14.6f}"
    )

print("\nKÍCH THƯỚC VECTOR")

print("Ảnh A:", a["combined"].shape)
print("Ảnh B:", b["combined"].shape)

print("\nCOSINE RIÊNG TỪNG NHÓM")

for name, value in group_similarities.items():
    print(f"{name:<15}: {value:.6f}")

print("\nĐÓNG GÓP VÀO COSINE TỔNG HỢP")

for name, value in contributions.items():
    print(f"{name:<15}: {value:.6f}")

print("\nCosine tổng hợp:", total_similarity)

print(
    "Tổng đóng góp:",
    sum(contributions.values())
)

print(
    "Kiểm tra tính nhất quán:",
    np.isclose(
        total_similarity,
        sum(contributions.values())
    )
)


# ==========================================
# 11. HIỂN THỊ SO SÁNH GLCM
# ==========================================

fig1, axes1 = plt.subplots(
    2, 5,
    figsize=(17, 7),
    constrained_layout=True
)

all_glcm = np.concatenate([
    a["glcm_matrix"].ravel(),
    b["glcm_matrix"].ravel()
])

positive = all_glcm[all_glcm > 0]

vmin = positive.min()
vmax = positive.max()

if vmin == vmax:
    vmin = vmax / 10

norm = LogNorm(vmin=vmin, vmax=vmax)

for row, data in enumerate([a, b]):

    label = "Image A" if row == 0 else "Image B"

    axes1[row, 0].imshow(
        data["image"],
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes1[row, 0].set_title(label)
    axes1[row, 0].axis("off")

    for i in range(4):

        matrix = data["glcm_matrix"][:, :, 0, i]

        heatmap = axes1[row, i + 1].imshow(
            np.ma.masked_less_equal(matrix, 0),
            cmap="hot",
            norm=norm,
            interpolation="nearest"
        )

        axes1[row, i + 1].set_title(
            f"{label} - {ANGLE_NAMES[i]}"
        )

        axes1[row, i + 1].set_xlabel("Gray level j")
        axes1[row, i + 1].set_ylabel("Gray level i")

fig1.colorbar(
    heatmap,
    ax=axes1[:, 1:].ravel().tolist(),
    shrink=0.8
)

fig1.suptitle(
    "GLCM COMPARISON",
    fontsize=16,
    fontweight="bold"
)


# ==========================================
# 12. HIỂN THỊ SO SÁNH HOG
# ==========================================

fig2, axes2 = plt.subplots(
    2, 3,
    figsize=(15, 8),
    constrained_layout=True
)

hog_max = max(
    a["hog_image"].max(),
    b["hog_image"].max(),
    1e-12
)

feature_max = max(
    a["hog_vector"].max(),
    b["hog_vector"].max(),
    1e-12
)

for row, data in enumerate([a, b]):

    label = "Image A" if row == 0 else "Image B"

    axes2[row, 0].imshow(
        data["image"],
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes2[row, 0].set_title(label)
    axes2[row, 0].axis("off")

    axes2[row, 1].imshow(
        data["hog_image"],
        cmap="gray",
        norm=PowerNorm(
            gamma=0.4,
            vmin=0,
            vmax=hog_max
        )
    )

    axes2[row, 1].set_title(f"{label} - HOG")
    axes2[row, 1].axis("off")

    axes2[row, 2].plot(
        data["hog_vector"],
        linewidth=0.6
    )

    axes2[row, 2].set_title(
        f"{label} - HOG vector"
    )

    axes2[row, 2].set_xlabel("Feature index")
    axes2[row, 2].set_ylim(0, feature_max * 1.05)

fig2.suptitle(
    "HOG COMPARISON",
    fontsize=16,
    fontweight="bold"
)


# ==========================================
# 13. HIỂN THỊ SO SÁNH INTENSITY
# ==========================================

fig3, axes3 = plt.subplots(
    2, 2,
    figsize=(14, 8),
    constrained_layout=True
)

hist_max = max(
    a["histogram"].max(),
    b["histogram"].max()
)

for row, data in enumerate([a, b]):

    label = "Image A" if row == 0 else "Image B"

    axes3[row, 0].imshow(
        data["image"],
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes3[row, 0].set_title(label)
    axes3[row, 0].axis("off")

    axes3[row, 1].bar(
        np.arange(256),
        data["histogram"],
        width=1,
        color="steelblue"
    )

    mean, std = data["intensity_vector"]

    axes3[row, 1].axvline(
        mean,
        color="red",
        label=f"Mean = {mean:.4f}"
    )

    axes3[row, 1].set_title(
        f"{label} - Std = {std:.4f}"
    )

    axes3[row, 1].set_yscale("log")
    axes3[row, 1].set_xlim(-0.5, 255.5)
    axes3[row, 1].set_ylim(1, hist_max * 1.2)

    axes3[row, 1].set_xlabel("Gray level")
    axes3[row, 1].set_ylabel("Pixel count")
    axes3[row, 1].legend()

fig3.suptitle(
    "INTENSITY COMPARISON",
    fontsize=16,
    fontweight="bold"
)


# ==========================================
# 14. PHÂN TÍCH COSINE SIMILARITY
# ==========================================

fig4, axes4 = plt.subplots(
    2, 2,
    figsize=(14, 9),
    constrained_layout=True
)

axes4[0, 0].plot(
    a["combined"],
    label="Image A",
    alpha=0.8
)

axes4[0, 0].plot(
    b["combined"],
    label="Image B",
    alpha=0.7
)

axes4[0, 0].set_title("Raw feature vectors")
axes4[0, 0].set_xlabel("Feature index")
axes4[0, 0].legend()

axes4[0, 1].plot(
    vector_a,
    label="Image A",
    linewidth=0.7
)

axes4[0, 1].plot(
    vector_b,
    label="Image B",
    linewidth=0.7,
    alpha=0.7
)

axes4[0, 1].set_title("Standardized vectors")
axes4[0, 1].set_xlabel("Feature index")
axes4[0, 1].legend()

names = list(groups.keys())

bars1 = axes4[1, 0].bar(
    names,
    [group_similarities[n] for n in names],
    color=["steelblue", "seagreen", "darkorange"]
)

axes4[1, 0].set_title("Cosine by feature group")
axes4[1, 0].set_ylim(-1.15, 1.15)
axes4[1, 0].axhline(0, color="black", linewidth=0.8)
axes4[1, 0].bar_label(bars1, fmt="%.4f")

bars2 = axes4[1, 1].bar(
    names,
    [contributions[n] for n in names],
    color=["steelblue", "seagreen", "darkorange"]
)

axes4[1, 1].set_title(
    f"Contributions - Total cosine = {total_similarity:.4f}"
)

axes4[1, 1].set_ylim(-1.15, 1.15)
axes4[1, 1].axhline(0, color="black", linewidth=0.8)
axes4[1, 1].bar_label(bars2, fmt="%.4f")

fig4.suptitle(
    "FEATURE SIMILARITY ANALYSIS",
    fontsize=16,
    fontweight="bold"
)


# ==========================================
# 15. MA TRẬN CHÊNH LỆCH GLCM
# ==========================================

glcm_difference = np.abs(
    a["glcm_matrix"] - b["glcm_matrix"]
)

fig5, axes5 = plt.subplots(
    1, 4,
    figsize=(16, 5),
    constrained_layout=True
)

diff_max = max(
    glcm_difference.max(),
    1e-12
)

print("\nPHÂN TÍCH CHÊNH LỆCH GLCM")
print("=" * 60)

for i in range(4):

    matrix_diff = glcm_difference[:, :, 0, i]

    heatmap = axes5[i].imshow(
        matrix_diff,
        cmap="hot",
        norm=PowerNorm(
            gamma=0.4,
            vmin=0,
            vmax=diff_max
        ),
        interpolation="nearest"
    )

    axes5[i].set_title(
        f"Difference - {ANGLE_NAMES[i]}"
    )

    axes5[i].set_xlabel("Gray level j")
    axes5[i].set_ylabel("Gray level i")

    print(
        f"Hướng {ANGLE_NAMES[i]}:"
        f" Mean difference = {matrix_diff.mean():.6f}"
        f" | Max difference = {matrix_diff.max():.6f}"
    )

fig5.colorbar(
    heatmap,
    ax=axes5.ravel().tolist(),
    shrink=0.8,
    label="Absolute difference"
)

fig5.suptitle(
    "GLCM DIFFERENCE MAP",
    fontsize=16,
    fontweight="bold"
)

# ==========================================
# 16. BẢN ĐỒ CHÊNH LỆCH HOG
# ==========================================


# ==========================================
# 16. BẢN ĐỒ CHÊNH LỆCH HOG
# ==========================================

from matplotlib.patches import Rectangle, Patch

hog_blocks_a = a["hog_vector"].reshape(7, 7, 36)
hog_blocks_b = b["hog_vector"].reshape(7, 7, 36)

# Tính khoảng cách Euclidean của từng block
hog_difference = np.linalg.norm(
    hog_blocks_a - hog_blocks_b,
    axis=2
)

# ------------------------------------------
# 16.1. Sai khác lớn nhất trên toàn ảnh
# ------------------------------------------

max_row, max_col = np.unravel_index(
    np.argmax(hog_difference),
    hog_difference.shape
)

max_value = hog_difference[max_row, max_col]

# ------------------------------------------
# 16.2. Sai khác lớn nhất vùng trung tâm
# ------------------------------------------

# Bỏ hàng và cột block ngoài cùng
center_difference = hog_difference[1:6, 1:6]

center_row, center_col = np.unravel_index(
    np.argmax(center_difference),
    center_difference.shape
)

# Chuyển về tọa độ trong ma trận 7 x 7
center_row += 1
center_col += 1

center_value = hog_difference[
    center_row, center_col
]

# ------------------------------------------
# 16.3. In kết quả phân tích
# ------------------------------------------

print("\nPHÂN TÍCH CHÊNH LỆCH HOG")
print("=" * 60)

print("Kích thước bản đồ:", hog_difference.shape)
print("Số Block:", hog_difference.size)

print(
    "Chênh lệch trung bình toàn ảnh:",
    f"{hog_difference.mean():.6f}"
)

print(
    "Chênh lệch lớn nhất toàn ảnh:",
    f"{max_value:.6f}"
)

print(
    "Vị trí lớn nhất toàn ảnh:",
    f"Hàng {max_row + 1}, Cột {max_col + 1}"
)

print(
    "Chênh lệch trung bình vùng trung tâm:",
    f"{center_difference.mean():.6f}"
)

print(
    "Chênh lệch lớn nhất vùng trung tâm:",
    f"{center_value:.6f}"
)

print(
    "Vị trí lớn nhất vùng trung tâm:",
    f"Hàng {center_row + 1}, Cột {center_col + 1}"
)

print("\nMA TRẬN CHÊNH LỆCH HOG 7 x 7:")

print(
    np.array2string(
        hog_difference,
        precision=4,
        suppress_small=True
    )
)

# ------------------------------------------
# 16.4. Khởi tạo biểu đồ
# ------------------------------------------

fig6, axes6 = plt.subplots(
    1, 3,
    figsize=(15, 6),
    constrained_layout=True
)

# ------------------------------------------
# 16.5. Hiển thị hai ảnh vân tay
# ------------------------------------------

for i, data in enumerate([a, b]):

    axes6[i].imshow(
        data["image"],
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes6[i].set_title(
        "Image A" if i == 0 else "Image B"
    )

    # Ô đỏ: sai khác lớn nhất toàn ảnh
    if max_value > 1e-8:

        red_rectangle = Rectangle(
            (
                max_col * 16 - 0.5,
                max_row * 16 - 0.5
            ),
            32,
            32,
            linewidth=2.5,
            edgecolor="red",
            facecolor="none"
        )

        axes6[i].add_patch(red_rectangle)

    # Ô xanh: sai khác lớn nhất vùng trung tâm
    if center_value > 1e-8:

        green_rectangle = Rectangle(
            (
                center_col * 16 - 0.5,
                center_row * 16 - 0.5
            ),
            32,
            32,
            linewidth=2.5,
            edgecolor="limegreen",
            linestyle="--",
            facecolor="none"
        )

        axes6[i].add_patch(green_rectangle)

    axes6[i].set_xlim(-0.5, 127.5)
    axes6[i].set_ylim(127.5, -0.5)

    axes6[i].axis("off")

# ------------------------------------------
# 16.6. Hiển thị bản đồ sai khác HOG
# ------------------------------------------

heatmap = axes6[2].imshow(
    hog_difference,
    cmap="YlOrRd",
    vmin=0,
    vmax=max(hog_difference.max(), 1e-12),
    interpolation="nearest"
)

axes6[2].set_title("HOG block difference")
axes6[2].set_xlabel("Block column")
axes6[2].set_ylabel("Block row")

axes6[2].set_xticks(range(7))
axes6[2].set_yticks(range(7))

axes6[2].set_xticklabels(range(1, 8))
axes6[2].set_yticklabels(range(1, 8))

# Ghi giá trị vào từng ô
for row in range(7):

    for col in range(7):

        value = hog_difference[row, col]

        axes6[2].text(
            col,
            row,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color=(
                "white"
                if value > hog_difference.max() * 0.6
                else "black"
            )
        )

# Đánh dấu ô lớn nhất toàn ảnh
if max_value > 1e-8:

    axes6[2].add_patch(
        Rectangle(
            (max_col - 0.5, max_row - 0.5),
            1,
            1,
            linewidth=2.5,
            edgecolor="red",
            facecolor="none"
        )
    )

# Đánh dấu ô lớn nhất vùng trung tâm
if center_value > 1e-8:

    axes6[2].add_patch(
        Rectangle(
            (center_col - 0.5, center_row - 0.5),
            1,
            1,
            linewidth=2.5,
            edgecolor="limegreen",
            linestyle="--",
            facecolor="none"
        )
    )

fig6.colorbar(
    heatmap,
    ax=axes6[2],
    shrink=0.8,
    label="Euclidean distance"
)

# ------------------------------------------
# 16.7. Tiêu đề và chú thích
# ------------------------------------------

fig6.suptitle(
    "HOG SPATIAL DIFFERENCE MAP\n"
    f"Global max: {max_value:.4f} "
    f"(Row {max_row + 1}, Col {max_col + 1})"
    "   |   "
    f"Central max: {center_value:.4f} "
    f"(Row {center_row + 1}, Col {center_col + 1})",
    fontsize=14,
    fontweight="bold"
)

legend_handles = [

    Patch(
        facecolor="none",
        edgecolor="red",
        linewidth=2,
        label="Maximum difference - entire image"
    ),

    Patch(
        facecolor="none",
        edgecolor="limegreen",
        linewidth=2,
        linestyle="--",
        label="Maximum difference - central region"
    )
]

axes6[0].legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(1.05, -0.03),
    fontsize=9,
    frameon=False
)

# ==========================================
# 17. SO SÁNH HISTOGRAM CHỒNG LỚP
# ==========================================

gray_levels = np.arange(256)

hist_a = (
        a["histogram"] / a["histogram"].sum()
)

hist_b = (
        b["histogram"] / b["histogram"].sum()
)

hist_difference = np.abs(hist_a - hist_b)

mean_a, std_a = a["intensity_vector"]
mean_b, std_b = b["intensity_vector"]

print("\nPHÂN TÍCH HISTOGRAM")
print("=" * 60)

print("Chênh lệch Mean:", abs(mean_a - mean_b))
print("Chênh lệch Std:", abs(std_a - std_b))

print(
    "Tổng chênh lệch histogram:",
    hist_difference.sum()
)

print(
    "Mức xám khác biệt lớn nhất:",
    np.argmax(hist_difference)
)

fig7, axes7 = plt.subplots(
    2, 1,
    figsize=(13, 8),
    constrained_layout=True
)

# Histogram chồng lớp

axes7[0].step(
    gray_levels,
    np.ma.masked_less_equal(hist_a, 0),
    where="mid",
    color="steelblue",
    label="Image A"
)

axes7[0].step(
    gray_levels,
    np.ma.masked_less_equal(hist_b, 0),
    where="mid",
    color="darkorange",
    label="Image B"
)

axes7[0].axvline(
    mean_a,
    color="steelblue",
    linestyle="--",
    label=f"Mean A = {mean_a:.4f}"
)

axes7[0].axvline(
    mean_b,
    color="darkorange",
    linestyle="--",
    label=f"Mean B = {mean_b:.4f}"
)

axes7[0].set_yscale("log")
axes7[0].set_xlim(-0.5, 255.5)

axes7[0].set_title("Overlapping gray level histograms")
axes7[0].set_xlabel("Gray level")
axes7[0].set_ylabel("Relative frequency")

axes7[0].legend()
axes7[0].grid(alpha=0.2)

# Biểu đồ chênh lệch histogram

axes7[1].bar(
    gray_levels,
    hist_difference,
    width=1,
    color="darkred"
)

axes7[1].set_xlim(-0.5, 255.5)

axes7[1].set_title("Absolute histogram difference")
axes7[1].set_xlabel("Gray level")
axes7[1].set_ylabel("Absolute difference")

axes7[1].grid(alpha=0.2)

fig7.suptitle(
    "INTENSITY HISTOGRAM DIFFERENCE",
    fontsize=16,
    fontweight="bold"
)


# ==========================================
# 18. HIỂN THỊ 7 BIỂU ĐỒ TRONG MỘT CỬA SỔ
# ==========================================

def show_all_figures():

    # Lấy toàn bộ Figure đã tạo
    figures = [
        plt.figure(number)
        for number in plt.get_fignums()
    ]

    # Đóng các cửa sổ Matplotlib riêng lẻ
    plt.close("all")

    # Tạo cửa sổ tổng hợp
    window = tk.Tk()
    window.title("Fingerprint Comparison - So sánh chi tiết")
    window.geometry("1200x850")
    window.state("zoomed")

    # Tiêu đề
    ttk.Label(
        window,
        text="FINGERPRINT COMPARISON",
        font=("Arial", 20, "bold")
    ).pack(pady=(15, 5))

    ttk.Label(
        window,
        text="Kết quả so sánh chi tiết hai ảnh vân tay",
        font=("Arial", 11)
    ).pack(pady=(0, 10))

    # Khung chứa vùng cuộn
    container = ttk.Frame(window)
    container.pack(
        fill="both",
        expand=True,
        padx=10,
        pady=5
    )

    canvas = tk.Canvas(
        container,
        background="white",
        highlightthickness=0
    )

    scrollbar = ttk.Scrollbar(
        container,
        orient="vertical",
        command=canvas.yview
    )

    scroll_frame = ttk.Frame(canvas)

    canvas.configure(
        yscrollcommand=scrollbar.set
    )

    scrollbar.pack(
        side="right",
        fill="y"
    )

    canvas.pack(
        side="left",
        fill="both",
        expand=True
    )

    frame_id = canvas.create_window(
        (0, 0),
        window=scroll_frame,
        anchor="nw"
    )

    # Cập nhật vùng cuộn
    def update_scroll_region(event=None):
        canvas.configure(
            scrollregion=canvas.bbox("all")
        )

    scroll_frame.bind(
        "<Configure>",
        update_scroll_region
    )

    # Căn chiều rộng theo cửa sổ
    def resize_frame(event):
        canvas.itemconfigure(
            frame_id,
            width=event.width
        )

    canvas.bind(
        "<Configure>",
        resize_frame
    )

    # Cuộn bằng con lăn chuột
    def on_mousewheel(event):
        canvas.yview_scroll(
            -int(event.delta / 120),
            "units"
        )

    window.bind_all(
        "<MouseWheel>",
        on_mousewheel
    )

    # Đưa từng Figure vào cửa sổ
    figure_canvases = []

    for index, figure in enumerate(figures, start=1):

        section = ttk.LabelFrame(
            scroll_frame,
            text=f"BIỂU ĐỒ {index}/{len(figures)}",
            padding=10
        )

        section.pack(
            fill="x",
            expand=True,
            padx=15,
            pady=10
        )

        # Điều chỉnh kích thước theo màn hình
        screen_width = window.winfo_screenwidth()

        target_width = min(
            1400,
            screen_width - 100
        )

        old_width, old_height = figure.get_size_inches()

        ratio = old_height / old_width

        figure.set_size_inches(
            target_width / figure.dpi,
            target_width * ratio / figure.dpi
        )

        figure_canvas = FigureCanvasTkAgg(
            figure,
            master=section
        )

        figure_canvas.draw()

        figure_canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        figure_canvases.append(figure_canvas)

    window.update_idletasks()
    update_scroll_region()

    window.mainloop()


show_all_figures()


