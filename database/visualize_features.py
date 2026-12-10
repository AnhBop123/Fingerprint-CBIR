
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import sys

from skimage.feature import graycomatrix, graycoprops
from tkinter import Tk, filedialog
from pathlib import Path
from matplotlib.colors import LogNorm



# ==========================================
# 1. CHỌN ẢNH ĐÃ TIỀN XỬ LÝ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def select_image():

    # Nhận đường dẫn ảnh từ app.py
    if len(sys.argv) == 2:
        return sys.argv[1]

    # Chọn ảnh thủ công khi chạy độc lập
    root = Tk()
    root.withdraw()

    try:
        path = filedialog.askopenfilename(
            title="Chọn ảnh vân tay đã tiền xử lý",
            initialdir=str(PROCESSED_DIR),
            filetypes=[
                (
                    "Fingerprint images",
                    "*.bmp *.png *.jpg *.jpeg *.tif *.tiff *.webp"
                ),
                ("All files", "*.*")
            ]
        )

        if not path:
            raise SystemExit("Chưa chọn ảnh!")

        return path

    finally:
        root.destroy()


image_path = select_image()


# ==========================================
# 2. ĐỌC ẢNH GRAYSCALE
# ==========================================

image = np.array(
    Image.open(image_path).convert("L")
)

if image.shape != (128, 128):
    print("Vui lòng chọn ảnh đã tiền xử lý 128x128!")
    raise SystemExit


# ==========================================
# 3. LƯỢNG TỬ HÓA 256 -> 16 MỨC XÁM
# ==========================================

quantized = (image // 16).astype(np.uint8)


# ==========================================
# 4. TẠO MA TRẬN GLCM
# ==========================================

angles = [
    0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4
]

angle_names = ["0°", "45°", "90°", "135°"]

glcm = graycomatrix(
    quantized,
    distances=[1],
    angles=angles,
    levels=16,
    symmetric=True,
    normed=True
)


# ==========================================
# 5. TÍNH ĐẶC TRƯNG GLCM
# ==========================================

feature_names = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation"
]

feature_results = {}

for name in feature_names:

    values = graycoprops(glcm, name)[0]

    feature_results[name] = {
        "values": values,
        "mean": values.mean()
    }


# ==========================================
# 6. IN KẾT QUẢ TRUNG GIAN
# ==========================================

print("=" * 80)
print("KẾT QUẢ TRÍCH XUẤT ĐẶC TRƯNG GLCM")
print("=" * 80)

print("Tên ảnh:", Path(image_path).name)
print("Kích thước ảnh:", image.shape)
print("Kích thước GLCM:", glcm.shape)

print("Mức xám ban đầu:", 256)
print("Mức xám sau lượng tử hóa:", 16)
print("Khoảng cách:", 1)
print("Số hướng:", 4)

print("\nBẢNG ĐẶC TRƯNG THEO TỪNG HƯỚNG\n")

print(
    f"{'Feature':<18}"
    f"{'0°':>12}"
    f"{'45°':>12}"
    f"{'90°':>12}"
    f"{'135°':>12}"
    f"{'Mean':>12}"
)

print("-" * 78)

for name, result in feature_results.items():

    values = result["values"]
    mean = result["mean"]

    print(
        f"{name:<18}"
        f"{values[0]:>12.6f}"
        f"{values[1]:>12.6f}"
        f"{values[2]:>12.6f}"
        f"{values[3]:>12.6f}"
        f"{mean:>12.6f}"
    )

print("\nVECTOR GLCM CUỐI CÙNG:")

glcm_vector = np.array([
    feature_results[name]["mean"]
    for name in feature_names
], dtype=np.float32)

print(glcm_vector)
print("Số chiều:", len(glcm_vector))


# ==========================================
# 7. HIỂN THỊ ẢNH VÀ 4 MA TRẬN GLCM
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(14, 9),
    constrained_layout=True
)

axes = axes.flatten()

# Ảnh grayscale

axes[0].imshow(
    image,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0].set_title("1. Grayscale - 256 levels")
axes[0].axis("off")


# Ảnh lượng tử hóa

axes[1].imshow(
    quantized,
    cmap="gray",
    vmin=0,
    vmax=15
)

axes[1].set_title("2. Quantized - 16 levels")
axes[1].axis("off")


# Dùng cùng thang màu cho cả 4 ma trận

vmax = glcm.max()

for i in range(4):

    matrix = glcm[:, :, 0, i]

    ax = axes[i + 2]

    heatmap = ax.imshow(
        np.ma.masked_less_equal(matrix, 0),
        cmap="hot",
        norm=LogNorm(
            vmin=glcm[glcm > 0].min(),
            vmax=vmax
        ),
        interpolation="nearest"
    )



    ax.set_title(
        f"GLCM - {angle_names[i]}"
    )

    ax.set_xlabel("Gray level j")
    ax.set_ylabel("Gray level i")

    ax.set_xticks(range(0, 16, 2))
    ax.set_yticks(range(0, 16, 2))

    fig.colorbar(
        heatmap,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )


fig.suptitle(
    "FINGERPRINT GLCM FEATURE EXTRACTION",
    fontsize=16,
    fontweight="bold"
)

plt.show()
