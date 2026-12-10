
from PIL import Image
from pathlib import Path

# Thư mục chứa ảnh CrossMatch gốc
input_folder = Path(r"D:\Fingerprint-CBIR\data\query_samples")

# Thư mục lưu ảnh đã tiền xử lý
output_folder = Path(r"D:\Fingerprint-CBIR\data\query_processed")

target_size = (128, 128)
output_folder.mkdir(parents=True, exist_ok=True)

count = 0

for file in input_folder.iterdir():
    if not file.is_file() or file.suffix.lower() not in (".tif", ".tiff"):
        continue

    try:
        with Image.open(file) as image:
            # Chuyển sang ảnh xám
            image = image.convert("L")

            # Giữ nguyên tỷ lệ, thu nhỏ trong khung 128x128
            image.thumbnail(target_size, Image.Resampling.LANCZOS)

            # Nền trắng, đặt ảnh chính giữa
            canvas = Image.new("L", target_size, 255)
            x = (128 - image.width) // 2
            y = (128 - image.height) // 2
            canvas.paste(image, (x, y))

            # Giữ tên file, đổi phần mở rộng sang BMP
            output_path = output_folder / f"{file.stem}.BMP"
            canvas.save(output_path, format="BMP")

            print(f"Đã xử lý: {file.name} -> {output_path.name}")
            count += 1

    except Exception as e:
        print(f"Lỗi: {file.name}: {e}")

print(f"\nĐã xử lý thành công: {count} ảnh")
