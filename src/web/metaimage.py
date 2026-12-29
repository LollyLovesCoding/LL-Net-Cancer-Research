from functools import lru_cache
import math
from pathlib import Path
from threading import Lock

import numpy as np
import SimpleITK as sitk

from catalog import safe_path


class ImagingError(ValueError):
    pass


_volume_lock = Lock()


@lru_cache(maxsize=128)
def paired_raw(root, relative):
    path = safe_path(Path(root), relative)
    fields = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            if key.strip() in fields:
                raise ImagingError(f"Duplicate MetaImage header field: {path.name}")
            fields[key.strip()] = value.strip()
    types = {"MET_SHORT": "i2", "MET_USHORT": "u2", "MET_UCHAR": "u1", "MET_CHAR": "i1",
             "MET_INT": "i4"}
    filename = fields.get("ElementDataFile", "")
    if (fields.get("NDims") != "3" or fields.get("BinaryData", "True").lower() != "true"
            or fields.get("CompressedData", "False").lower() != "false"
            or fields.get("HeaderSize", "0") != "0"
            or fields.get("ElementNumberOfChannels", "1") != "1"
            or fields.get("ElementType") not in types
            or not filename or "\\" in filename or Path(filename).name != filename or not filename.lower().endswith(".raw")):
        raise ImagingError(f"Only scalar, uncompressed local MHD/RAW pairs are supported: {path.name}")
    size = [int(v) for v in fields.get("DimSize", "").split()]
    if len(size) != 3 or min(size) <= 0:
        raise ImagingError(f"Invalid MHD dimensions: {path.name}")
    raw = safe_path(Path(root), path.parent / filename)
    byte_order = fields.get("BinaryDataByteOrderMSB", fields.get("ElementByteOrderMSB", "False")).lower()
    if byte_order not in {"true", "false"}:
        raise ImagingError(f"Invalid MHD byte order: {path.name}")
    dtype = np.dtype((">" if byte_order == "true" else "<") + types[fields["ElementType"]])
    if raw.stat().st_size != math.prod(size) * dtype.itemsize:
        raise ImagingError(f"RAW byte count does not match MHD dimensions: {raw.name}")
    return {"file": str(raw.relative_to(Path(root).resolve())), "size": size, "dtype": dtype.str}


@lru_cache(maxsize=64)
def volume_header(root, relative):
    path = safe_path(Path(root), relative)
    if path.suffix.lower() == ".mhd":
        paired_raw(root, relative)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    try:
        reader.ReadImageInformation()
    except RuntimeError as exc:
        raise ImagingError(f"Cannot read MetaImage header: {path.name}: {exc}") from exc
    size, spacing = list(reader.GetSize()), list(reader.GetSpacing())
    origin, direction = list(reader.GetOrigin()), list(reader.GetDirection())
    if (reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1
            or len(size) != 3 or min(size) < 1 or len(spacing) != 3
            or not np.isfinite(spacing + origin + direction).all() or min(spacing) <= 0
            or not np.allclose(np.asarray(direction).reshape(3, 3).T
                               @ np.asarray(direction).reshape(3, 3), np.eye(3), atol=1e-5)):
        raise ImagingError(f"Unsupported MetaImage dimensions or geometry: {path.name}")
    return {"size": size, "spacing": spacing, "origin": origin, "direction": direction,
            "pixel_type": sitk.GetPixelIDValueAsString(reader.GetPixelID()),
            "format": "MetaImage", "units": "HU"}


@lru_cache(maxsize=1)
def _volume(path):
    try:
        image = sitk.ReadImage(path)
    except RuntimeError as exc:
        raise ImagingError(f"Cannot decode MetaImage CT: {Path(path).name}: {exc}") from exc
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ImagingError("Only scalar 3D MetaImage CT is supported.")
    return image


def volume_slice(root, relative, index):
    header = volume_header(str(root), relative)
    if not 0 <= index < header["size"][2]:
        raise ImagingError("Slice index is outside this CT volume")
    if Path(relative).suffix.lower() == ".mhd":
        raw = paired_raw(str(root), relative)
        dtype = np.dtype(raw["dtype"])
        width, height, _ = raw["size"]
        with safe_path(Path(root), raw["file"]).open("rb") as stream:
            stream.seek(index * width * height * dtype.itemsize)
            pixels = np.fromfile(stream, dtype=dtype, count=width * height)
        if pixels.size != width * height:
            raise ImagingError("RAW slice is incomplete; restart after checking the source files.")
        return pixels.reshape(height, width)
    with _volume_lock:
        image = _volume(str(safe_path(Path(root), relative)))
        if list(image.GetSize()) != header["size"]:
            raise ImagingError("MetaImage changed after indexing; restart with --reindex.")
        pixels = np.array(sitk.GetArrayViewFromImage(image)[index], copy=True)
    return pixels


def physical_index(header, point):
    direction = np.asarray(header["direction"]).reshape(3, 3)
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ImagingError("Invalid physical nodule coordinates")
    return np.linalg.solve(direction, point - header["origin"]) / header["spacing"]


def slice_position(header, index):
    return (np.asarray(header["origin"]) + np.asarray(header["direction"]).reshape(3, 3)[:, 2]
            * header["spacing"][2] * index).tolist()
