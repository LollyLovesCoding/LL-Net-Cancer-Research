from pathlib import Path
from PIL import Image
import numpy as np

folder = Path("rulers/nodule")
threshold = 55
cube_size_mm = 20.0

png_paths = sorted(folder.glob("*.png"))
num_slices = len(png_paths)

total_bright_pixels = -1
height = width = None

for png_path in png_paths:
    pixels = np.array(Image.open(png_path).convert("L"))
    height, width = pixels.shape
    mask = pixels > threshold
    bright = int(mask.sum())
    total_bright_pixels += bright
    print(f"{png_path.name}: {bright}")

dx = cube_size_mm / width
dy = cube_size_mm / height
dz = cube_size_mm / num_slices

voxel_volume_mm3 = dx * dy * dz
volume_mm3 = total_bright_pixels * voxel_volume_mm3
equiv_diameter_mm = np.cbrt(6 * volume_mm3 / np.pi)

print(f"\nTotal bright pixels across {num_slices} images: {total_bright_pixels}")
print(f"Voxel size: {dx:.3f} x {dy:.3f} x {dz:.3f} mm ({voxel_volume_mm3:.5f} mm^3)")
print(f"Nodule volume: {volume_mm3:.2f} mm^3")
print(f"Equivalent spherical diameter: {equiv_diameter_mm:.2f} mm")