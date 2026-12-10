
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import sys

from skimage.feature import hog
from tkinter import Tk, filedialog
from pathlib import Path
from matplotlib.colors import PowerNorm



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
# 2. ĐỌC ẢNH
# ==========================================

image = np.array(
    Image.open(image_path).convert("L")
)

if image.shape != (128, 128):
    print("Vui lòng chọn ảnh 128x128!")
    raise SystemExit

image_float = image.astype(np.float64)


# ==========================================
# 3. TÍNH GRADIENT
# ==========================================

gx = np.zeros_like(image_float)
gy = np.zeros_like(image_float)

gx[:, 1:-1] = (
        image_float[:, 2:] -
        image_float[:, :-2]
)

gy[1:-1, :] = (
        image_float[2:, :] -
        image_float[:-2, :]
)

# Độ lớn gradient
magnitude = np.hypot(gx, gy)

# Hướng gradient từ 0 đến 180 độ
orientation = (
        np.degrees(np.arctan2(gy, gx)) % 180
)


# ==========================================
# 4. TRÍCH XUẤT HOG
# ==========================================

hog_blocks, hog_image = hog(
    image,
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    visualize=True,
    feature_vector=False
)

hog_vector = hog_blocks.ravel()


# ==========================================
# 5. KIỂM TRA VECTOR HOG
# ==========================================

reference_vector = hog(
    image,
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys"
)

is_equal = np.allclose(
    hog_vector,
    reference_vector
)


# ==========================================
# 6. IN KẾT QUẢ TRUNG GIAN
# ==========================================

print("=" * 60)
print("KẾT QUẢ TRÍCH XUẤT ĐẶC TRƯNG HOG")
print("=" * 60)

print("Tên ảnh:", Path(image_path).name)
print("Kích thước ảnh:", image.shape)

print("\nTHÔNG SỐ HOG")
print("Kích thước Cell: 16 x 16")
print("Kích thước Block: 2 x 2 Cell")
print("Số Bin: 9")
print("Số Cell: 8 x 8 = 64")
print("Số Block: 7 x 7 = 49")
print("Số đặc trưng mỗi Block: 36")

print("\nKẾT QUẢ GRADIENT")
print("Shape Gx:", gx.shape)
print("Shape Gy:", gy.shape)
print("Shape Magnitude:", magnitude.shape)
print("Shape Orientation:", orientation.shape)

print("\nKẾT QUẢ VECTOR HOG")
print("Shape trước khi làm phẳng:",
      hog_blocks.shape)

print("Shape sau khi làm phẳng:",
      hog_vector.shape)

print("Số chiều:", len(hog_vector))

print("\n36 giá trị của Block đầu tiên:")
print(hog_blocks[0, 0].ravel())

print("\n20 giá trị đầu tiên của vector:")
print(hog_vector[:20])

print("\nGiá trị nhỏ nhất:", hog_vector.min())
print("Giá trị lớn nhất:", hog_vector.max())

print("\nVector khớp phương pháp cũ:", is_equal)


# ==========================================
# 7. HIỂN THỊ KẾT QUẢ TRUNG GIAN
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9),
    constrained_layout=True
)

axes = axes.flatten()


# Ảnh gốc đã tiền xử lý

axes[0].imshow(
    image,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0].set_title("1. Input image")
axes[0].axis("off")


# Độ lớn gradient

axes[1].imshow(
    magnitude,
    cmap="gray"
)

axes[1].set_title("2. Gradient magnitude")
axes[1].axis("off")


# Hướng gradient

masked_orientation = np.ma.masked_where(
    magnitude == 0,
    orientation
)

angle_plot = axes[2].imshow(
    masked_orientation,
    cmap="hsv",
    vmin=0,
    vmax=180
)

axes[2].set_title("3. Gradient orientation")
axes[2].axis("off")

fig.colorbar(
    angle_plot,
    ax=axes[2],
    fraction=0.046,
    pad=0.04,
    label="Degrees"
)


# Chia Cell

axes[3].imshow(
    image,
    cmap="gray",
    vmin=0,
    vmax=255
)

for position in range(0, 129, 16):

    axes[3].axhline(
        position - 0.5,
        color="red",
        linewidth=0.7
    )

    axes[3].axvline(
        position - 0.5,
        color="red",
        linewidth=0.7
    )

axes[3].set_xlim(-0.5, 127.5)
axes[3].set_ylim(127.5, -0.5)

axes[3].set_title("4. Cell grid - 8 x 8")
axes[3].axis("off")


# Hình ảnh biểu diễn HOG

axes[4].imshow(
    hog_image,
    cmap="gray",
    norm=PowerNorm(gamma=0.4)
)

axes[4].set_title("5. HOG visualization")
axes[4].axis("off")


# Vector đặc trưng cuối cùng

axes[5].plot(
    hog_vector,
    linewidth=0.7
)

axes[5].set_title("6. HOG feature vector")
axes[5].set_xlabel("Feature index")
axes[5].set_ylabel("Feature value")
axes[5].grid(alpha=0.2)


fig.suptitle(
    "FINGERPRINT HOG FEATURE EXTRACTION",
    fontsize=16,
    fontweight="bold"
)

plt.show()
