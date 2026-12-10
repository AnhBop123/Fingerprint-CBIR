
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import sys

from tkinter import Tk, filedialog
from pathlib import Path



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
# 2. ĐỌC ẢNH MỨC XÁM
# ==========================================

image = np.array(
    Image.open(image_path).convert("L")
)

if image.shape != (128, 128):
    print("Vui lòng chọn ảnh 128x128!")
    raise SystemExit

pixels = image.astype(np.float64).ravel()


# ==========================================
# 3. TÍNH HISTOGRAM
# ==========================================

histogram = np.bincount(
    image.ravel(),
    minlength=256
)

gray_levels = np.arange(256)

total_pixels = pixels.size

relative_frequency = histogram / total_pixels


# ==========================================
# 4. TÍNH ĐẶC TRƯNG INTENSITY
# ==========================================

mean = np.mean(pixels)
std = np.std(pixels)

intensity_vector = np.array(
    [mean, std],
    dtype=np.float32
)


# ==========================================
# 5. KIỂM CHỨNG BẰNG HISTOGRAM
# ==========================================

mean_from_histogram = np.sum(
    gray_levels * relative_frequency
)

std_from_histogram = np.sqrt(
    np.sum(
        (gray_levels - mean_from_histogram) ** 2
        * relative_frequency
    )
)

is_equal = np.allclose(
    [mean, std],
    [mean_from_histogram, std_from_histogram]
)


# ==========================================
# 6. IN KẾT QUẢ TRUNG GIAN
# ==========================================

print("=" * 60)
print("KẾT QUẢ TRÍCH XUẤT ĐẶC TRƯNG INTENSITY")
print("=" * 60)

print("Tên ảnh:", Path(image_path).name)
print("Kích thước:", image.shape)
print("Tổng số pixel:", total_pixels)

print("\nTHỐNG KÊ MỨC XÁM")

print("Mức xám nhỏ nhất:", image.min())
print("Mức xám lớn nhất:", image.max())

print("Số pixel đen (0):", histogram[0])
print("Số pixel trắng (255):", histogram[255])

print("Số mức xám thực tế xuất hiện:",
      np.count_nonzero(histogram))

print("Mức xám xuất hiện nhiều nhất:",
      np.argmax(histogram))

print("\nĐẶC TRƯNG INTENSITY")

print("Mean:", mean)
print("Std:", std)

print("\nKIỂM CHỨNG TỪ HISTOGRAM")

print("Mean từ histogram:", mean_from_histogram)
print("Std từ histogram:", std_from_histogram)
print("Kết quả trùng khớp:", is_equal)

print("\nVECTOR INTENSITY:")
print(intensity_vector)
print("Số chiều:", len(intensity_vector))


# ==========================================
# 7. HIỂN THỊ KẾT QUẢ TRUNG GIAN
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9),
    constrained_layout=True
)

# Hình 1: Ảnh đầu vào

axes[0, 0].imshow(
    image,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 0].set_title("1. Input image")
axes[0, 0].axis("off")


# Hình 2: Histogram số lượng pixel

axes[0, 1].bar(
    gray_levels,
    histogram,
    width=1,
    color="steelblue"
)

axes[0, 1].set_title("2. Gray level histogram")
axes[0, 1].set_xlabel("Gray level")
axes[0, 1].set_ylabel("Pixel count")
axes[0, 1].set_xlim(0, 255)


# Hình 3: Histogram thang logarithm

axes[1, 0].bar(
    gray_levels,
    histogram,
    width=1,
    color="darkorange"
)

axes[1, 0].set_yscale("log")
axes[1, 0].set_title("3. Histogram - Log scale")
axes[1, 0].set_xlabel("Gray level")
axes[1, 0].set_ylabel("Pixel count (log)")
axes[1, 0].set_xlim(0, 255)


# Hình 4: Biểu diễn Mean và Std

axes[1, 1].bar(
    gray_levels,
    relative_frequency,
    width=1,
    color="gray",
    alpha=0.7
)

axes[1, 1].axvline(
    mean,
    color="red",
    linewidth=2,
    label=f"Mean = {mean:.4f}"
)

axes[1, 1].axvspan(
    max(0, mean - std),
    min(255, mean + std),
    color="orange",
    alpha=0.2,
    label=f"Std = {std:.4f}"
)

axes[1, 1].set_title("4. Mean and standard deviation")
axes[1, 1].set_xlabel("Gray level")
axes[1, 1].set_ylabel("Relative frequency")
axes[1, 1].set_xlim(0, 255)
axes[1, 1].legend()

fig.suptitle(
    "FINGERPRINT INTENSITY FEATURE EXTRACTION",
    fontsize=16,
    fontweight="bold"
)

plt.show()
