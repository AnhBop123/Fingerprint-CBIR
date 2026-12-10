from PIL import Image
import os

folder = "../../data/processed"

files = os.listdir(folder)

sizes = {}
modes = {}

for file in files:
    path = os.path.join(folder, file)

    try:
        image = Image.open(path)

        sizes[image.size] = sizes.get(image.size, 0) + 1
        modes[image.mode] = modes.get(image.mode, 0) + 1

    except Exception as e:
        print("Lỗi:", file, e)

print("Tổng số file:", len(files))

print("\nKích thước:")
for size, count in sizes.items():
    print(size, ":", count)

print("\nMode:")
for mode, count in modes.items():
    print(mode, ":", count)