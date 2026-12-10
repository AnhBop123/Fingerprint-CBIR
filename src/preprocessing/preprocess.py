from PIL import Image
import os

input_folder = "../../data/raw/SOCOFing/Real"
output_folder = "../../data/processed"

target_size = (128, 128)

os.makedirs(output_folder, exist_ok=True)

files = os.listdir(input_folder)

count = 0

for file in files:
    input_path = os.path.join(input_folder, file)

    try:
        image = Image.open(input_path)

        image = image.convert("L")

        image.thumbnail(target_size, Image.Resampling.LANCZOS)

        canvas = Image.new("L", target_size, 255)

        x = (128 - image.width) // 2
        y = (128 - image.height) // 2

        canvas.paste(image, (x, y))

        output_path = os.path.join(output_folder, file)

        canvas.save(output_path)

        count += 1

    except Exception as e:
        print("Lỗi:", file, e)

print("Đã xử lý:", count, "ảnh")