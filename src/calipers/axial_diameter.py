from pathlib import Path
from PIL import Image
import numpy as np
from scipy.spatial import ConvexHull, distance

folder = Path("rulers/nodule")
threshold = 55
cube_size_mm = 20.0

diameters_mm = []
for png_path in sorted(folder.glob("*.png")):
    pixels = np.array(Image.open(png_path).convert("L"))
    height, width = pixels.shape
    mask = pixels > threshold
    pts = np.argwhere(mask)  # (row, col) of each bright pixel

    if len(pts) < 2: # if there is only one or no points, the distance should be 0
        diameters_mm.append(0.0)
        print(f"{png_path.name}: 0.0 mm")
        continue

    dy, dx = cube_size_mm / height, cube_size_mm / width
    pts_mm = pts * np.array([dy, dx])

    # Farthest pair always lies on the convex hull (much faster than checking all pairs)
    try:
        hull_pts = pts_mm[ConvexHull(pts_mm).vertices]
    except Exception: # if it's not possible to create a hull
        hull_pts = pts_mm

    d = float(distance.pdist(hull_pts).max()) # gets the largest hull
    diameters_mm.append(d)
    print(f"{png_path.name}: {d:.2f} mm")

print(f"\nMax axial diameter across all slices: {max(diameters_mm):.2f} mm") # finds the largest diameter and prints it out
