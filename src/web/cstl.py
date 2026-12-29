"""Read-only CSTL release indexing: task views are not independent patients or nodules."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import math
from pathlib import Path, PurePosixPath
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image
import openpyxl

from catalog import safe_path
from metaimage import ImagingError, paired_raw, physical_index, slice_position, volume_header


CLASSES = {
    "1": "Invasive adenocarcinoma", "2": "Minimally invasive adenocarcinoma", "3": "Adenocarcinoma in situ",
    "4": "Other malignant subtype", "5": "Inflammation", "6": "Other benign subtype",
}
VARIANTS = {"original": "Original", "horizontal": "Horizontal flip", "horizontal_vertical": "Horizontal and vertical flip",
            "rotate": "Rotation", "vertical": "Vertical flip"}
SCAN = re.compile(r"[1-9]\d*(?:_\d{8})?")
ASSET = re.compile(r"(?P<scan>[1-9]\d*(?:_\d{8})?)(?:_(?P<variant>horizontal_vertical|horizontal|vertical|rotate))?_(?P<slice>\d+)")


def paths(root):
    if (root / "classification").is_dir():
        return root / "classification" / "class_dataset", root / "detection_2d" / "1.25mm_2D_detection", {
            spacing: root / "detection_3d" / spacing for spacing in ("1.25mm", "5mm")}
    source = root / "data" / "12582356"
    return source / "class_dataset", source / "1.25mm_2D_detection", {
        spacing: source for spacing in ("1.25mm", "5mm")}


def source_files(root):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {
        ".bmp", ".xml", ".txt", ".csv", ".xlsx", ".mhd", ".raw", ".zip", ".md", ".json"})


def scan_patient(scan):
    if not SCAN.fullmatch(scan):
        raise ValueError(f"Invalid CSTL scan identifier: {scan}")
    return f"CSTL-{int(scan.split('_')[0]):04d}"


def asset_identity(stem):
    match = ASSET.fullmatch(stem)
    if not match:
        raise ValueError(f"Invalid CSTL image identifier: {stem}")
    return match["scan"], int(match["slice"]), match["variant"] or "original"


def listed_images(path, simple=False):
    result = []
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        name = line.strip() if simple else line.split()[0].replace("\\", "/").rsplit("/", 1)[-1]
        stem = name[:-4] if name.lower().endswith(".bmp") else name
        asset_identity(stem)
        if simple and stem in seen:
            raise ValueError(f"Duplicate CSTL split entry: {path.name}/{stem}")
        result.append(stem)
        seen.add(stem)
    return result


def build_cstl(root):
    root = Path(root).resolve()
    classification, detection, volumes = paths(root)
    patients = {}

    def patient(scan):
        pid = scan_patient(scan)
        if pid not in patients:
            patients[pid] = {
                "id": pid, "clinical": {"source_patient_id": scan.split("_")[0]}, "series": [],
                "annotation_files": 0, "annotation_warnings": [], "data_warnings": [],
                "missing_series": [], "dicom_demographics": [], "xml_members": {}, "tables": [],
                "cstl_assets": [], "cstl_points": [], "cstl_masks": [], "cstl_missing_2d": [],
                "cstl_split_duplicates": [],
            }
        return patients[pid]

    for spacing, folder in volumes.items():
        prefix = "1.25mm_3D_detection_mhd_" if spacing == "1.25mm" else "5mm_3D_detection_mhd"
        files = sorted(p for directory in folder.glob(prefix + "*") if directory.is_dir()
                       for p in directory.glob("*.mhd"))
        seen = set()
        for file in files:
            scan = file.stem
            if scan in seen:
                raise ValueError(f"Duplicate CSTL {spacing} CT: {scan}")
            seen.add(scan)
            p = patient(scan)
            relative = str(file.relative_to(root))
            try:
                pair = paired_raw(str(root), relative)
            except FileNotFoundError:
                p["data_warnings"].append(f"{relative} has no paired RAW file and is unavailable as CT.")
                p["missing_series"].append({"uid": scan, "modality": "CT"})
                continue
            geometry = volume_header(str(root), relative)
            p["series"].append({
                "uid": f"CSTL-{spacing}-{scan}", "source_scan_id": scan, "nominal_spacing": spacing,
                "study_uid": "", "modality": "CT", "format": "mhd", "file": relative,
                "folder": str(file.parent.relative_to(root)), "description": f"{spacing} · {scan}",
                "number": str(len(p["series"]) + 1), "count": geometry["size"][2],
                "source_file_count": 2, "source_files": [relative, pair["file"]],
                "files": [file.name, Path(pair["file"]).name],
                "rows": geometry["size"][1], "columns": geometry["size"][0],
                "pixel_spacing": [geometry["spacing"][1], geometry["spacing"][0]],
                "slice_spacing": geometry["spacing"][2], "thickness": None,
                "units": "HU", "is_color": False, "rois": [], "segments": [], "geometry": geometry,
            })
        table = folder / (prefix + "3") / "annotations.csv"
        with table.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing CSTL 3D annotation columns: {table}")
            for line, row in enumerate(reader, 2):
                scan = row["seriesuid"].strip()
                p = patient(scan)
                series = next((s for s in p["series"] if s["source_scan_id"] == scan
                               and s["nominal_spacing"] == spacing), None)
                point = [float(row[k]) for k in ("coordX", "coordY", "coordZ")]
                diameter = float(row["diameter_mm"])
                if not np.isfinite(point + [diameter]).all() or diameter <= 0:
                    raise ValueError(f"Invalid CSTL 3D annotation: {table.name}:{line}")
                index = physical_index(series["geometry"], point).tolist() if series else None
                valid = index is not None and bool(np.all(
                    (np.array(index) >= -.5) & (np.array(index) < np.array(series["geometry"]["size"]) - .5)))
                p["cstl_points"].append({
                    "scan": scan, "nominal_spacing": spacing, "series_uid": series["uid"] if series else None,
                    "group": f"{spacing}-row-{line}", "source_file": str(table.relative_to(root)),
                    "source_line": line, "physical_point": point, "continuous_index": index,
                    "diameter_mm": diameter, "localization_valid": valid,
                    "slice_index": int(math.floor(index[2] + .5)) if valid else None, "raw": row,
                })
                if not valid:
                    p["data_warnings"].append(f"{spacing} CSV row {line} has no CT or coordinates outside the volume; no match was inferred.")

    splits = {split: set(listed_images(detection / "ImageSets" / "Main" / (split + ".txt"), True))
              for split in ("train", "val")}
    if splits["train"] & splits["val"]:
        raise ValueError("CSTL ImageSets train/val contain duplicate image identifiers.")
    legacy_rows = {split: listed_images(detection / (split + ".txt")) for split in ("train", "val")}
    legacy = {split: set(rows) for split, rows in legacy_rows.items()}
    for split, rows in legacy_rows.items():
        for stem, count in Counter(rows).items():
            if count > 1:
                scan, _, _ = asset_identity(stem)
                patient(scan)["cstl_split_duplicates"].append({"source": split + ".txt", "stem": stem, "count": count})
    image_paths = sorted((detection / "JPEGImages").glob("*.bmp"))
    stems = {file.stem for file in image_paths}
    declared = splits["train"] | splits["val"]
    if stems - declared:
        raise ValueError("CSTL local 2D images are absent from both ImageSets lists.")
    workbook = openpyxl.load_workbook(detection / "VOC_CT.xlsx", read_only=True, data_only=True)
    try:
        rows = iter(workbook.active.values)
        if tuple(next(rows)[:5]) != ("id", "xmin", "ymin", "xmax", "ymax"):
            raise ValueError("Unexpected CSTL VOC_CT.xlsx columns.")
        workbook_ids = {str(row[0]).strip() for row in rows if row[0] is not None}
    finally:
        workbook.close()
    missing = (declared | legacy["train"] | legacy["val"] | workbook_ids) - stems
    for stem in sorted(missing):
        scan, _, _ = asset_identity(stem)
        patient(scan)["cstl_missing_2d"].append({
            "stem": stem, "sources": [name for name, ids in [
                ("ImageSets/train", splits["train"]), ("ImageSets/val", splits["val"]),
                ("train.txt", legacy["train"]), ("val.txt", legacy["val"]), ("VOC_CT.xlsx", workbook_ids)]
                if stem in ids]})
    for file in image_paths:
        scan, number, variant = asset_identity(file.stem)
        p = patient(scan)
        xml = detection / "Annotations" / (file.stem + ".xml")
        yolo = detection / "labels" / (file.stem + ".txt")
        tree = ET.parse(xml).getroot()
        filename = tree.findtext("filename", "")
        if filename not in {file.stem, file.name}:
            raise ValueError(f"CSTL XML filename does not match image: {xml.name}")
        with Image.open(file) as image:
            size = list(image.size)
        if size != [int(tree.findtext("size/width")), int(tree.findtext("size/height"))]:
            raise ValueError(f"CSTL XML dimensions do not match image: {xml.name}")
        boxes = []
        for obj in tree.findall("object"):
            box = [float(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            if (obj.findtext("name") != "nodule" or not np.isfinite(box).all()
                    or not 1 <= box[0] < box[2] <= size[0] or not 1 <= box[1] < box[3] <= size[1]):
                raise ValueError(f"Invalid CSTL VOC nodule box: {xml.name}")
            boxes.append(box)
        yolo_rows = [line.split() for line in yolo.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        agreement = len(yolo_rows) == len(boxes)
        for record, box in zip(yolo_rows, boxes):
            if len(record) != 5 or record[0] != "0":
                raise ValueError(f"Invalid CSTL YOLO row: {yolo.name}")
            cx, cy, width, height = map(float, record[1:])
            actual = [(cx - width / 2) * size[0], (cy - height / 2) * size[1],
                      (cx + width / 2) * size[0], (cy + height / 2) * size[1]]
            if not np.isfinite(actual).all():
                raise ValueError(f"Non-finite CSTL YOLO coordinates: {yolo.name}")
            agreement = agreement and bool(np.allclose(np.array(box) - 1, actual, atol=.01, rtol=0))
        p["cstl_assets"].append({
            "kind": "detection_2d", "file": str(file.relative_to(root)), "name": file.name,
            "scan": scan, "filename_slice": number, "variant": variant, "size": size,
            "split": "train" if file.stem in splits["train"] else "val", "class_code": None,
            "boxes": boxes, "xml": str(xml.relative_to(root)), "yolo": str(yolo.relative_to(root)),
            "label_formats_agree": agreement,
            "legacy_splits": [split for split, ids in legacy.items() if file.stem in ids],
        })
    for split in ("train", "validate"):
        for directory in sorted((classification / split).iterdir()):
            if not directory.is_dir():
                continue
            if directory.name not in CLASSES:
                raise ValueError(f"Unknown CSTL classification folder: {directory.name}")
            for file in sorted(directory.glob("*.bmp")):
                scan, number, variant = asset_identity(file.stem)
                with Image.open(file) as image:
                    size = list(image.size)
                patient(scan)["cstl_assets"].append({
                    "kind": "classification", "file": str(file.relative_to(root)), "name": file.name,
                    "scan": scan, "filename_slice": number, "variant": variant, "size": size,
                    "split": split, "class_code": directory.name, "boxes": [], "xml": None, "yolo": None,
                    "label_formats_agree": None, "legacy_splits": [],
                })

    mask_zip = volumes["1.25mm"] / "1.25mm_3D_detection_mhd_2" / "lung_mask.zip"
    with zipfile.ZipFile(mask_zip) as archive:
        for member in sorted(name for name in archive.namelist() if name.endswith(".mhd")):
            name = PurePosixPath(member)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("Unsafe CSTL archived mask path.")
            p = patient(name.stem)
            fields = {}
            for line in archive.read(member).decode("utf-8-sig").splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    if key.strip() in fields:
                        raise ValueError(f"Duplicate archived MHD field: {member}")
                    fields[key.strip()] = value.strip()
            geometry = {key: [float(v) for v in fields[field].split()] for key, field in [
                ("size", "DimSize"), ("origin", "Offset"), ("spacing", "ElementSpacing"),
                ("direction", "TransformMatrix")]}
            if any(len(geometry[key]) != length for key, length in (
                    ("size", 3), ("origin", 3), ("spacing", 3), ("direction", 9))):
                raise ValueError(f"Invalid archived mask geometry: {member}")
            # MetaImage serializes TransformMatrix column-major; SimpleITK returns row-major.
            geometry["direction"] = np.array(geometry["direction"]).reshape(3, 3).T.ravel().tolist()
            if (not all(np.isfinite(values).all() for values in geometry.values())
                    or any(v <= 0 or not v.is_integer() for v in geometry["size"])
                    or min(geometry["spacing"]) <= 0):
                raise ValueError(f"Invalid archived mask dimensions: {member}")
            raw = fields["ElementDataFile"]
            if PurePosixPath(raw).name != raw or not raw.endswith(".raw"):
                raise ValueError(f"Unsafe archived mask payload: {member}")
            payload = archive.getinfo(str(name.parent / raw))
            if fields.get("ElementType") != "MET_SHORT" or payload.file_size != math.prod(geometry["size"]) * 2:
                raise ValueError(f"Unsupported or incomplete archived lung mask: {member}")
            series = next((s for s in p["series"] if s["source_scan_id"] == name.stem
                           and s["nominal_spacing"] == "1.25mm"), None)
            match = series is not None and all(len(geometry[k]) == len(series["geometry"][k])
                                               and np.allclose(geometry[k], series["geometry"][k], rtol=0, atol=1e-5)
                                               for k in geometry)
            p["cstl_masks"].append({
                "scan": name.stem, "archive": str(mask_zip.relative_to(root)), "header_member": member,
                "raw_member": str(name.parent / raw), "raw_bytes": payload.file_size,
                "geometry": geometry, "geometry_matches_ct": bool(match),
                "role": "lung_field_not_nodule_segmentation", "overlay_enabled": False,
            })

    for p in patients.values():
        classification_rows = [a for a in p["cstl_assets"] if a["kind"] == "classification"]
        labels = sorted({a["class_code"] for a in classification_rows})
        p["clinical"].update(class_labels=labels,
                             classification_images=len(classification_rows),
                             detection_images=sum(a["kind"] == "detection_2d" for a in p["cstl_assets"]))
        p["diagnosis"] = " / ".join(f"{code} {CLASSES[code]}" for code in labels) or "No classification-subset label"
        p["annotation_files"] = len(p["cstl_points"]) + p["clinical"]["detection_images"]
        if len(labels) > 1:
            p["data_warnings"].append("Classification images for this case have multiple labels. Without distinct nodule IDs, they are not reduced to one patient diagnosis.")
        class_splits = {a["split"] for a in classification_rows}
        if len(class_splits) > 1:
            p["data_warnings"].append("This case ID appears in both classification train and validation splits, creating a risk of case-level data leakage.")
        if p["cstl_missing_2d"]:
            p["data_warnings"].append(f"{len(p['cstl_missing_2d'])} 2D entries from the source manifest or workbook have no local BMP/XML; source records are retained.")
        if p["cstl_split_duplicates"]:
            p["data_warnings"].append("The top-level split manifest contains duplicate image entries. Duplicates are retained without increasing the distinct-image count.")
        if any(a["label_formats_agree"] is False for a in p["cstl_assets"]):
            p["data_warnings"].append("Some YOLO and VOC coordinates differ. The original VOC boxes are shown without silently changing labels.")
        for index, asset in enumerate(p["cstl_assets"]):
            asset["index"] = index
    documents = [str(file.relative_to(root)) for file in source_files(root)
                 if file.suffix.lower() in {".csv", ".xlsx", ".md", ".json", ".zip"}
                 or file.name in {"READ_ME.txt", "train.txt", "val.txt"}]
    return {
        "root": str(root), "built_at": datetime.now(timezone.utc).isoformat(),
        "patients": sorted(patients.values(), key=lambda p: p["id"]), "documents": documents,
        "other_modalities": {}, "orphan_annotation_ids": [],
        "warnings": [
            "These are classification, 2D detection and 3D detection views at two slice spacings from one CSTL release; package IDs are not train splits.",
            "2D data includes augmented copies and the original split risks leakage. Classification images are not unique patients, and 3D CSV rows are not unique nodules.",
            "Complete case-level pathology reports, cross-image nodule IDs, demographics and PET are not available locally; none are fabricated.",
        ],
    }


def cstl_summary(patients):
    assets = [a for p in patients for a in p["cstl_assets"]]
    classification = [a for a in assets if a["kind"] == "classification"]
    detection = [a for a in assets if a["kind"] == "detection_2d"]
    points = [r for p in patients for r in p["cstl_points"]]
    masks = [m for p in patients for m in p["cstl_masks"]]
    families = defaultdict(set)
    for asset in detection:
        families[(asset["scan"], asset["filename_slice"])].add(asset["split"])
    return {
        "classification_images": len(classification), "detection_images": len(detection),
        "classes": {f"{code} {name}": sum(a["class_code"] == code for a in classification)
                    for code, name in CLASSES.items()},
        "classification_splits": dict(Counter(a["split"] for a in classification)),
        "detection_splits": dict(Counter(a["split"] for a in detection)),
        "variants": dict(Counter(VARIANTS[a["variant"]] for a in detection)),
        "base_images": len(families), "leaking_families": sum(len(splits) > 1 for splits in families.values()),
        "classification_patient_overlap": sum(len({a["split"] for a in p["cstl_assets"]
                                                     if a["kind"] == "classification"}) > 1 for p in patients),
        "multilabel_patients": sum(len(p["clinical"]["class_labels"]) > 1 for p in patients),
        "volumes": dict(Counter(s["nominal_spacing"] for p in patients for s in p["series"])),
        "points": dict(Counter(r["nominal_spacing"] for r in points)),
        "localized": sum(r["localization_valid"] for r in points),
        "missing_2d": sum(len(p["cstl_missing_2d"]) for p in patients),
        "legacy_duplicate_rows": sum(r["count"] - 1 for p in patients for r in p["cstl_split_duplicates"]),
        "legacy_split_disagreements": sum(a["legacy_splits"] != [a["split"]] for a in detection),
        "label_format_disagreements": sum(a["label_formats_agree"] is False for a in detection),
        "masks": len(masks), "matched_mask_geometry": sum(m["geometry_matches_ct"] for m in masks),
        "archived_mask_bytes": sum(m["raw_bytes"] for m in masks),
    }


def volume_details(patient, series):
    records = [r for r in patient["cstl_points"] if r["series_uid"] == series["uid"]]
    marks = defaultdict(list)
    groups = {}
    for row in records:
        label = f"{row['nominal_spacing']} CSV rows {row['source_line']} · Original diameter {row['diameter_mm']:g} mm"
        groups[row["group"]] = label
        if row["localization_valid"]:
            marks[row["slice_index"]].append({
                "points": [row["continuous_index"][:2]], "group": row["group"], "label": label,
                "color_index": 0 if row["nominal_spacing"] == "1.25mm" else 1,
            })
    return {
        "uid": series["uid"], "format": "mhd", "count": series["count"],
        "ordering": "Original MHD z index (zero-based), projected with the direction matrix. Adjacent CSV rows can describe one lesion.",
        "annotation_groups": groups, "annotation_warnings": patient["data_warnings"],
        "representative_indices": [], "representative_warnings": [], "annotated_indices": sorted(marks),
        "slices": [{"instance": None, "position": slice_position(series["geometry"], i), "sop_uid": None,
                    "boxes": [], "marks": marks.get(i, [])} for i in range(series["count"])],
    }


def render_asset(root, asset, boxes=True):
    from imaging import draw_annotations
    with Image.open(safe_path(root, asset["file"])) as original:
        image = original.convert("RGB")
    if list(image.size) != asset["size"]:
        raise ImagingError("CSTL BMP changed after indexing; restart the browser.")
    if boxes:
        draw_annotations(image, {"boxes": [{"box": box} for box in asset["boxes"]], "marks": []}, None)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
