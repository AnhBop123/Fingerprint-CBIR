
import os

folder = r"D:\Fingerprint-CBIR\data\raw\SOCOFing\Real"

image_extensions = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")

files = [
    f for f in os.listdir(folder)
    if os.path.isfile(os.path.join(folder, f))
       and f.lower().endswith(image_extensions)
]

print("Số lượng ảnh trong dataset:", len(files))
