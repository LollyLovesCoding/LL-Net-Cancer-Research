from pathlib import Path
from PIL import Image
import numpy as np

folder = Path("rulers/nodule")
threshold = 55
cube_size_mm = 20.0

png_paths = sorted(folder.glob("*.png"))
num_slices = len(png_paths)

height = width = None

areas_mm2 = []

for png_path in png_paths:

    pixels = np.array(Image.open(png_path).convert("L"))
    height, width = pixels.shape
    mask = pixels > threshold
    bright = int(mask.sum())

    dx = cube_size_mm / width
    dy = cube_size_mm / height

    areas_mm2.append(bright * dx * dy)

areas_mm2 = np.array(areas_mm2)

print("Max area (mm^2):", round(areas_mm2.max(), 2))
print("Sqrt of max area (mm):", round(np.sqrt(areas_mm2.max()), 2))
