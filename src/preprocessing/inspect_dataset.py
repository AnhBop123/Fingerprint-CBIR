from PIL import Image
import os

folder = "../../data/raw/SOCOFing/Real"

files = os.listdir(folder)

different_images = []

for file in files:
    path = os.path.join(folder, file)

    try:
        image = Image.open(path)

        if image.size != (96, 103):
            different_images.append(
                (file, image.size, image.mode)
            )

    except Exception as e:
        print("Lỗi:", file, e)

print("Số ảnh khác kích thước:", len(different_images))

for item in different_images:
    print(item)