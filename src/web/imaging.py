"""On-demand DICOM slices and bounded compressed MetaImage volume rendering."""

from functools import lru_cache
import io
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pydicom

from catalog import safe_path
from collections_extra import DL_CACHE
from xml_annotations import annotation_map
from collection_annotations import series_annotations, pixel_points
from metaimage import ImagingError, slice_position, volume_slice


SLICE_TAGS = [
    "SOPInstanceUID", "SeriesInstanceUID", "InstanceNumber", "ImagePositionPatient",
    "ImageOrientationPatient", "NumberOfFrames", "FrameOfReferenceUID", "Modality", "SamplesPerPixel",
]


@lru_cache(maxsize=24)
def ordered_slices(root, folder, series_uid, pid):
    paths = sorted(p for p in safe_path(Path(root), folder).iterdir()
                   if p.suffix.lower() in {".dcm", ".dicom"})
    if not paths:
        raise ImagingError("Series contains no DICOM files; rebuild the catalog")
    slices = []
    annotations, _ = series_annotations(root, pid, series_uid)
    for path in paths:
        header = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=SLICE_TAGS)
        if str(header.SeriesInstanceUID) != series_uid:
            raise ImagingError("Mixed DICOM series in one folder; cannot safely display")
        frames = int(header.get("NumberOfFrames", 1))
        if frames != 1 and (frames < 1 or header.get("Modality") != "NM"):
            raise ImagingError("Multi-frame DICOM is not supported by this viewer")
        position = [float(v) for v in header.get("ImagePositionPatient", [])]
        orientation = [float(v) for v in header.get("ImageOrientationPatient", [])]
        item = {
            "path": str(path), "sop_uid": str(header.SOPInstanceUID),
            "instance": int(header.get("InstanceNumber") or 0),
            "color": header.get("SamplesPerPixel", 1) == 3,
            "position": position, "orientation": orientation,
            "annotation": annotations.get(str(header.SOPInstanceUID)),
        }
        if frames == 1:
            slices.append(item)
        else:
            slices.extend(dict(item, frame=i, position=[]) for i in range(frames))
    if any("frame" in item for item in slices):
        slices.sort(key=lambda s: (s["instance"], s["sop_uid"], s.get("frame", 0)))
        return slices, "NM · Instance and stored frame order, not spatial slice numbers"
    spatial = all(len(s["position"]) == 3 and len(s["orientation"]) == 6
                  and np.isfinite(s["position"] + s["orientation"]).all()
                  for s in slices)
    if spatial:
        orientation = np.asarray(slices[0]["orientation"])
        normal = np.cross(orientation[:3], orientation[3:])
        spatial = bool(np.linalg.norm(normal) > 0.99 and
                       all(np.allclose(s["orientation"], orientation, atol=1e-4) for s in slices))
    if spatial:
        for item in slices:
            item["location"] = float(np.dot(item["position"], normal))
        slices.sort(key=lambda s: (s["location"], s["instance"], s["sop_uid"]))
        ordering = "Sorted along the slice normal in DICOM patient coordinates"
    else:
        slices.sort(key=lambda s: (s["instance"], s["sop_uid"]))
        ordering = "Inconsistent geometry. Ordered by InstanceNumber, not suitable for registration."
    return slices, ordering


_volume_lock = Lock()


@lru_cache(maxsize=1)
def nifti_volume(path, member):
    import nibabel as nib

    def read(file):
        image = nib.load(file)
        if len(image.shape) != 3:
            raise ImagingError("Only single-channel 3D NIfTI volumes are supported.")
        axes = nib.orientations
        transform = axes.ornt_transform(axes.io_orientation(image.affine), axes.axcodes2ornt("LPS"))
        spacing = np.array(image.header.get_zooms())[transform[:, 0].argsort()]
        pixels = axes.apply_orientation(np.asarray(image.dataobj), transform)
        return pixels.T, tuple(map(float, spacing))

    try:
        if member:
            with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(path) as archive:
                local = Path(temp) / "ct.nii.gz"
                with archive.open(member) as source, local.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                return read(local)
        return read(path)
    except (OSError, nib.filebasedimages.ImageFileError, zipfile.BadZipFile, KeyError) as exc:
        raise ImagingError("Unable to read the NIfTI volume. Check the source file and rebuild the index.") from exc


@lru_cache(maxsize=4)
def segmentation(path):
    ds = pydicom.dcmread(path)
    if ds.get("Modality") != "SEG":
        raise ImagingError("Segmentation file is not a DICOM SEG object.")
    return ds


def manifest_details(root, series):
    fmt = series["format"]
    annotated = []
    representative = []
    if fmt == "nifti":
        with _volume_lock:
            image, spacing = nifti_volume(safe_path(root, series["file"]), series.get("member"))
            count = len(image)
            ordering = f"NIfTI · Reoriented to LPS without resampling · spacing {spacing} mm"
    elif fmt == "crop":
        count = series["count"]
        ordering = "DeepLesion crop · Cached order. Approximate HU after clipping and pooling."
    else:
        ds = segmentation(safe_path(root, series["file"]))
        count = int(ds.get("NumberOfFrames", 1))
        # Byte-aligned binary frames can be checked without unpacking the full mask.
        size = ds.Rows * ds.Columns
        if ds.BitsAllocated == 1 and size % 8 == 0 and not ds.file_meta.TransferSyntaxUID.is_compressed:
            packed = np.frombuffer(ds.PixelData, dtype=np.uint8, count=count * (size // 8)).reshape(count, -1)
            annotated = np.flatnonzero(packed.any(axis=1)).tolist()
            if annotated:
                representative = [annotated[len(annotated) // 2]]
        ordering = "DICOM SEG · Stored frame order, not CT slice numbers. Segments: " + ", ".join(
            str(s.SegmentLabel) for s in ds.get("SegmentSequence", []))
    return {"uid": series["uid"], "format": fmt, "count": count, "ordering": ordering,
            "annotation_groups": {}, "annotation_warnings": [], "representative_indices": representative,
            "annotated_indices": annotated, "slices": [{"instance": i + 1, "position": [], "boxes": [], "marks": []}
                                               for i in range(count)]}


def volume_preview(root, series, index, center, width):
    fmt = series["format"]
    spacing = []
    if fmt == "nifti":
        with _volume_lock:
            image, voxel_spacing = nifti_volume(safe_path(root, series["file"]), series.get("member"))
            if not 0 <= index < len(image):
                raise ImagingError("NIfTI slice index is out of range.")
            pixels = image[index].astype(np.float32)
            spacing = voxel_spacing[:2][::-1]
    elif fmt == "crop":
        if not 0 <= index < series["count"]:
            raise ImagingError("Crop slice index is out of range.")
        images = np.load(DL_CACHE / "images.npy", mmap_mode="r")
        pixels = images[series["crop_index"], index].astype(np.float32) * (1400 / 255) - 1000
    else:
        ds = segmentation(safe_path(root, series["file"]))
        if not 0 <= index < int(ds.get("NumberOfFrames", 1)):
            raise ImagingError("Segmentation frame index is out of range.")
        pixels = pydicom.pixels.pixel_array(ds, index=index).astype(np.float32)
    if not np.isfinite(pixels).all():
        raise ImagingError("Slice contains invalid pixels.")
    if center is None:
        center, width = (0.5, 1) if fmt == "seg" else (40, 350)
    gray = window_pixels(pixels, center, width)
    units = {"seg": "mask", "crop": "approx-HU", "nifti": "HU"}[fmt]
    return encode_image(Image.fromarray(gray), spacing), {
        "center": center, "width": width, "units": units, "color": False,
        "min": float(pixels.min()), "max": float(pixels.max())}


def series_details(root, patient, series):
    if series.get("format") in {"nifti", "crop", "seg"}:
        return manifest_details(root, series)
    if "cstl_points" in patient:
        from cstl import volume_details
        return volume_details(patient, series)
    if series.get("format") == "mhd":
        return lndb_details(patient, series)
    if series.get("format") == "mha":
        return metaimage_details(patient, series)
    slices, ordering = ordered_slices(str(root), series["folder"], series["uid"], patient["id"])
    _, warnings = series_annotations(str(root), patient["id"], series["uid"])
    groups = {}
    representative = {r["sop_uid"]: r for r in patient.get("representative_slices", [])}
    representative_indices = [i for i, s in enumerate(slices) if s["sop_uid"] in representative]
    representative_warnings = []
    if representative and not representative_indices:
        representative_warnings.append("No representative-slice SOP UID was found for this series; no slice-index or nearby-coordinate substitute was used.")
    for index in representative_indices:
        actual = slices[index]
        expected = representative[actual["sop_uid"]]
        if (actual["instance"] != expected["instance"] or len(actual["position"]) != 3
                or not np.allclose(actual["position"], expected["position"], rtol=0, atol=0.02)):
            representative_warnings.append("The representative-slice SOP UID matched, but the source index or coordinates differ from DICOM; check the original fields.")
    for item in slices:
        for mark in (item["annotation"] or {}).get("marks", []):
            groups[mark["group"]] = mark["label"].split(" ", 1)[0] if "world_points" not in mark else mark["label"]
    return {
        "uid": series["uid"], "count": len(slices), "ordering": ordering, "color": slices[0]["color"],
        "annotation_warnings": warnings,
        "annotation_groups": groups,
        "representative_indices": representative_indices,
        "representative_warnings": representative_warnings,
        "annotated_indices": [i for i, s in enumerate(slices) if s["annotation"]],
        "slices": [{"instance": s["instance"], "position": s["position"],
                    "sop_uid": s["sop_uid"],
                    "boxes": s["annotation"]["boxes"] if s["annotation"] else [],
                    "marks": [{"label": m["label"], "group": m["group"], "excluded": m.get("excluded", False)}
                              for m in (s["annotation"] or {}).get("marks", [])]}
                   for s in slices],
    }


def metaimage_details(patient, series):
    header = series["geometry"]
    marks, groups = {}, {}
    for observation in patient["luna25_observations"]:
        if observation["SeriesInstanceUID"] != series["uid"]:
            continue
        label = (f"{observation['NoduleID']} · {observation['StudyDate']} · "
                 f"label={observation['label']} "
                 + ("Benign" if observation["label"] == 0 else "Malignant"))
        group = observation["AnnotationID"]
        groups[group] = label
        if observation["localization_valid"]:
            marks.setdefault(observation["slice_index"], []).append({
                "points": [observation["continuous_index"][:2]], "label": label, "group": group,
                "color_index": observation["label"],
            })
    return {
        "uid": series["uid"], "format": "mha", "count": series["count"],
        "ordering": "MHA Stored z order (zero-based), without synthetic DICOM identifiers. "
                    "Physical coordinates are mapped to the closest slice using origin, direction and spacing.",
        "annotation_groups": groups, "annotation_warnings": patient["data_warnings"],
        "representative_indices": [], "representative_warnings": [],
        "annotated_indices": sorted(marks),
        "slices": [{"instance": None, "position": slice_position(header, i), "sop_uid": None,
                    "boxes": [], "marks": marks.get(i, [])} for i in range(series["count"])],
    }


def lndb_details(patient, series):
    groups, marks = {}, {}
    for finding in patient["lndb_findings"]:
        groups[finding["group"]] = finding["label"]
        if finding["localization_valid"]:
            marks.setdefault(finding["slice_index"], []).append({
                "points": [finding["continuous_index"][:2]], "label": finding["label"],
                "group": finding["group"], "color_index": (finding["reader"] - 1) if finding["reader"] else 2,
            })
    return {
        "uid": series["uid"], "format": "mhd", "count": series["count"],
        "ordering": "MHD stored z index (zero-based); physical coordinates are projected using the full direction matrix, origin and spacing."
                    "Annotation navigation targets the center slice; segmentations may span neighboring slices.",
        "annotation_groups": groups, "annotation_warnings": patient["data_warnings"],
        "representative_indices": [], "representative_warnings": [], "annotated_indices": sorted(marks),
        "slices": [{"instance": None, "position": slice_position(series["geometry"], i), "sop_uid": None,
                    "boxes": [], "marks": marks.get(i, [])} for i in range(series["count"])],
    }


def draw_lndb_masks(image, root, patient, index, group):
    from lndb import COLORS
    selected = [f for f in patient["lndb_findings"] if f["kind"] == "reader" and f["mask_file"]
                and (not group or f["group"] == group)]
    by_file = {}
    for finding in selected:
        by_file.setdefault(finding["mask_file"], []).append(finding)
    pixels, regions = np.array(image), 0
    for relative, findings in by_file.items():
        labels = volume_slice(root, relative, index)
        if labels.shape != pixels.shape[:2]:
            raise ImagingError("LNDb segmentation shape does not match CT; rebuild the index.")
        for finding in findings:
            mask = labels == finding["finding_id"]
            if not mask.any():
                continue
            regions += 1
            padded = np.pad(mask, 1)
            interior = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                        & padded[1:-1, :-2] & padded[1:-1, 2:])
            pixels[mask & ~interior] = COLORS[(finding["reader"] - 1) % len(COLORS)]
    image.paste(Image.fromarray(pixels))
    return regions


def window_pixels(pixels, center, width, invert=False):
    if not np.isfinite([center, width]).all() or width < 1:
        raise ImagingError("Window center must be finite; width must be at least 1")
    if width == 1:
        output = (pixels > center - 0.5).astype(np.float32)
    else:
        output = np.clip((pixels - (center - 0.5)) / (width - 1) + 0.5, 0, 1)
    if invert:
        output = 1 - output
    return np.rint(output * 255).astype(np.uint8)


def hot_color(gray):
    value = gray.astype(np.float32) / 255
    return np.stack([np.clip(value * 3, 0, 1),
                     np.clip(value * 3 - 1, 0, 1),
                     np.clip(value * 3 - 2, 0, 1)], axis=-1).__mul__(255).astype(np.uint8)


def render_slice(root, patient, series, index, center=None, width=None, boxes=True, group=None):
    if series.get("format") in {"nifti", "crop", "seg"}:
        return volume_preview(root, series, index, center, width)
    if series.get("format") in {"mha", "mhd"}:
        pixels = volume_slice(root, series["file"], index)
        if not np.isfinite(pixels).all():
            raise ImagingError("MetaImage slice contains non-finite intensity values")
        if center is None:
            center, width = -700.0, 1400.0
        image = Image.fromarray(window_pixels(pixels.astype(np.float32), center, width)).convert("RGB")
        marks = series_details(root, patient, series)["slices"][index]["marks"] if boxes else []
        regions = draw_lndb_masks(image, root, patient, index, group) if boxes and "lndb_findings" in patient else 0
        draw_annotations(image, {"boxes": [], "marks": marks}, group)
        info = {"center": float(center), "width": float(width), "units": "HU",
                "min": float(pixels.min()), "max": float(pixels.max()), "color": False}
        if "lndb_findings" in patient:
            info["mask_regions"] = regions
        return encode_image(image, series["pixel_spacing"]), info
    slices, _ = ordered_slices(str(root), series["folder"], series["uid"], patient["id"])
    if not 0 <= index < len(slices):
        raise ImagingError("Slice index is outside this series")
    item = slices[index]
    ds = pydicom.dcmread(item["path"])
    try:
        raw = pydicom.pixels.pixel_array(ds, index=item["frame"]) if "frame" in item else ds.pixel_array
    except (RuntimeError, NotImplementedError) as exc:
        raise ImagingError(f"DICOM decoder unavailable: {exc}") from exc
    modality = series["modality"]
    if series["is_color"] or item["color"]:
        if raw.ndim != 3 or raw.shape[-1] != 3 or raw.dtype != np.uint8:
            raise ImagingError("Only 8-bit RGB secondary capture is supported for color images")
        if center is not None:
            raise ImagingError("RGB secondary capture has no HU window; use its original display")
        image = Image.fromarray(raw)
        info = {"center": None, "width": None, "units": "RGB",
                "min": float(raw.min()), "max": float(raw.max()), "color": True}
    else:
        if raw.ndim != 2 or ds.get("PhotometricInterpretation") not in {"MONOCHROME1", "MONOCHROME2"}:
            raise ImagingError("Unsupported single-frame pixel format")
        pixels = raw.astype(np.float32) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        valid = np.isfinite(pixels)
        if "PixelPaddingValue" in ds:
            padding = int(ds.PixelPaddingValue)
            padding_end = int(ds.get("PixelPaddingRangeLimit", padding))
            valid &= ~((raw >= min(padding, padding_end)) & (raw <= max(padding, padding_end)))
        if not valid.any():
            raise ImagingError("Slice has no valid non-padding pixels")
        if center is None:
            if modality == "CT":
                center, width = -700.0, 1400.0
            else:
                low, high = np.percentile(pixels[valid], [1, 99.5])
                width = max(float(high - low), 1.0)
                center = float(low + width / 2)
        display_pixels = np.where(valid, pixels, center - width)
        gray = window_pixels(display_pixels, center, width,
                             ds.PhotometricInterpretation == "MONOCHROME1")
        gray[~valid] = 0
        image = Image.fromarray(hot_color(gray) if modality == "PT" else gray).convert("RGB")
        info = {"center": float(center), "width": float(width),
                "units": "HU" if modality == "CT" else str(ds.get("Units", "unknown")) or "stored",
                "min": float(pixels[valid].min()), "max": float(pixels[valid].max()),
                "color": False}
    annotation = item["annotation"]
    if boxes and annotation:
        draw_annotations(image, annotation, group, ds)
    spacing = [float(v) for v in ds.get("PixelSpacing", [])]
    return encode_image(image, spacing), info


def draw_annotations(image, annotation, group, ds=None):
    if "size" in annotation and annotation["size"] != image.size:
        raise ImagingError("XML image dimensions do not match DICOM pixels")
    draw = ImageDraw.Draw(image)
    for box in annotation["boxes"]:
        draw.rectangle(tuple(v - 1 for v in box["box"]), outline=(52, 235, 160), width=2)
    colors = [(52, 235, 160), (255, 200, 70), (90, 190, 255), (245, 120, 205), (255, 140, 80)]
    for mark in annotation.get("marks", []):
        if group and mark["group"] != group:
            continue
        try:
            points = pixel_points(mark, ds) if ds is not None else mark["points"]
        except ValueError as exc:
            raise ImagingError(f"{mark['label']}: {exc}; disable annotations to inspect original pixels") from exc
        color = (255, 90, 70) if mark.get("excluded") else colors[mark["color_index"] % len(colors)]
        if len(points) == 1:
            x, y = points[0]
            draw.line([(x - 5, y), (x + 5, y)], fill=color, width=2)
            draw.line([(x, y - 5), (x, y + 5)], fill=color, width=2)
        else:
            draw.line(points + ([points[0]] if mark.get("closed", True) else []), fill=color, width=2)


def encode_image(image, spacing):
    if len(spacing) == 2 and all(np.isfinite(spacing)) and min(spacing) > 0:
        # Preserve physical aspect ratio for non-square pixels in either format.
        scale = min(spacing)
        size = (round(image.width * spacing[1] / scale),
                round(image.height * spacing[0] / scale))
        if max(size) > 2048:
            factor = 2048 / max(size)
            size = tuple(max(1, round(v * factor)) for v in size)
        if size != image.size:
            image = image.resize(size, Image.Resampling.BILINEAR)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
