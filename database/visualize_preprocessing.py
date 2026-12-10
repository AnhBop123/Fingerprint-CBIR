
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
from tkinter import Tk, filedialog


# ==========================================
# 1. CHỌN ẢNH VÂN TAY GỐC
# ==========================================

root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Chọn ảnh vân tay gốc",
    filetypes=[
        ("Fingerprint images",
         "*.bmp *.png *.jpg *.jpeg *.tif *.tiff"),
        ("All files", "*.*")
    ]
)

root.destroy()

if not image_path:
    print("Chưa chọn ảnh!")
    raise SystemExit


# ==========================================
# 2. ĐỌC ẢNH GỐC
# ==========================================

with Image.open(image_path) as source:
    original = source.copy()


# ==========================================
# 3. CHUYỂN ẢNH SANG GRAYSCALE
# ==========================================

gray = original.convert("L")


# ==========================================
# 4. ĐIỀU CHỈNH KÍCH THƯỚC
# ==========================================

target_size = (128, 128)

resized = gray.copy()

resized.thumbnail(
    target_size,
    Image.Resampling.LANCZOS
)


# ==========================================
# 5. CĂN GIỮA TRONG KHUNG 128x128
# ==========================================

canvas = Image.new("L", target_size, 255)

x = (128 - resized.width) // 2
y = (128 - resized.height) // 2

canvas.paste(resized, (x, y))


# ==========================================
# 6. IN KẾT QUẢ TRUNG GIAN
# ==========================================

print("=" * 50)
print("KẾT QUẢ TIỀN XỬ LÝ ẢNH")
print("=" * 50)

print("Tên ảnh:", Path(image_path).name)

print("\n1. Ảnh gốc")
print("Kích thước:", original.size)
print("Chế độ màu:", original.mode)

print("\n2. Ảnh mức xám")
print("Kích thước:", gray.size)
print("Chế độ màu:", gray.mode)

print("\n3. Ảnh sau điều chỉnh kích thước")
print("Kích thước:", resized.size)

print("\n4. Ảnh sau căn giữa")
print("Kích thước:", canvas.size)
print("Chế độ màu:", canvas.mode)
print("Vị trí đặt ảnh:", (x, y))

print("Lề trái:", x)
print("Lề phải:", 128 - resized.width - x)
print("Lề trên:", y)
print("Lề dưới:", 128 - resized.height - y)


# ==========================================
# 7. HIỂN THỊ KẾT QUẢ TRUNG GIAN
# ==========================================

fig, axes = plt.subplots(1, 4, figsize=(15, 5))

images = [original, gray, resized, canvas]

titles = [
    "1. Original image",
    "2. Grayscale",
    "3. Resized image",
    "4. Centered image"
]

for ax, image, title in zip(axes, images, titles):

    if image.mode == "L":
        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )
    else:
        ax.imshow(image.convert("RGB"))

    ax.set_title(
        f"{title}\n"
        f"{image.width} x {image.height}\n"
        f"Mode: {image.mode}",
        fontsize=11
    )

    ax.axis("off")

fig.suptitle(
    "FINGERPRINT IMAGE PREPROCESSING",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()
plt.show()
