"""LUNA25 nodule-level labels and exact series-referenced MetaImage volumes."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import re

import numpy as np

from metaimage import physical_index, volume_header


CSV_FILE = Path("luna25_data") / "14673658" / "LUNA25_Public_Training_Development_Data.csv"
IMAGE_DIR = Path("luna25_data") / "14223624" / "luna25_images"
BLOCK_DIR = Path("luna25_data") / "14223624" / "luna25_nodule_blocks" / "image"


def build_luna25(root):
    root = Path(root).resolve()
    patients, series_rows = defaultdict(list), defaultdict(list)
    annotation_ids, nodule_labels, series_patients = set(), {}, {}
    required = {"PatientID", "SeriesInstanceUID", "StudyDate", "CoordX", "CoordY", "CoordZ",
                "LesionID", "AnnotationID", "NoduleID", "label", "Age_at_StudyDate", "Gender"}
    with (root / CSV_FILE).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("LUNA25 CSV is missing required columns")
        for row in reader:
            pid, uid = row["PatientID"], row["SeriesInstanceUID"]
            if (not re.fullmatch(r"\d+", pid) or not re.fullmatch(r"\d+(?:\.\d+)+", uid)
                    or not re.fullmatch(r"\d+_\d+_\d{8}", row["AnnotationID"])
                    or not re.fullmatch(re.escape(pid) + r"_\d+", row["NoduleID"])
                    or row["label"] not in {"0", "1"} or row["Gender"] not in {"Male", "Female"}):
                raise ValueError(f"Invalid LUNA25 identifier or categorical value: {row}")
            datetime.strptime(row["StudyDate"], "%Y%m%d")
            values = [float(row[key]) for key in ("CoordX", "CoordY", "CoordZ", "Age_at_StudyDate")]
            if not all(math.isfinite(value) for value in values) or not 0 < values[3] < 130:
                raise ValueError(f"Invalid LUNA25 coordinates or age: {row['AnnotationID']}")
            if row["AnnotationID"] in annotation_ids:
                raise ValueError(f"Duplicate LUNA25 observation: {row['AnnotationID']}")
            annotation_ids.add(row["AnnotationID"])
            previous = nodule_labels.setdefault(row["NoduleID"], row["label"])
            if previous != row["label"]:
                raise ValueError(f"Inconsistent LUNA25 nodule labels: {row['NoduleID']}")
            if series_patients.setdefault(uid, pid) != pid:
                raise ValueError(f"LUNA25 series shared by different patients: {uid}")
            patients[pid].append(row)
            series_rows[uid].append(row)
    if not patients:
        raise ValueError("LUNA25 CSV has no patient observations")
    available = {p.stem: p for p in (root / IMAGE_DIR).glob("*.mha")}
    result, missing_volumes, missing_blocks, outside_points = [], 0, 0, 0
    for pid, rows in sorted(patients.items()):
        rows.sort(key=lambda row: (row["StudyDate"], row["AnnotationID"]))
        baseline = [r for r in rows if r["StudyDate"] == rows[0]["StudyDate"]]
        ages = {float(r["Age_at_StudyDate"]) for r in baseline}
        sexes = {r["Gender"] for r in rows}
        nodules = {r["NoduleID"]: int(r["label"]) for r in rows}
        counts = Counter(nodules.values())
        diagnosis = ("Contains benign and malignant nodules" if len(counts) == 2 else
                     "Malignant nodule labels only" if 1 in counts else "Benign nodule labels only")
        patient = {
            "id": pid, "clinical": {
                "sex": {"Male": "M", "Female": "F"}[next(iter(sexes))] if len(sexes) == 1 else None,
                "age": next(iter(ages)) if len(ages) == 1 else None,
                "baseline_study_date": rows[0]["StudyDate"],
                "nodule_total": len(nodules), "benign_nodules": counts[0], "malignant_nodules": counts[1],
                "observation_count": len(rows),
            }, "diagnosis": diagnosis, "series": [], "dicom_demographics": [],
            "annotation_files": len(rows), "annotation_warnings": [], "xml_members": {},
            "data_warnings": [], "missing_series": [],
            "tables": [{"title": CSV_FILE.name + " (all nodule and follow-up source rows)", "rows": rows}],
            "luna25_observations": [],
        }
        if len(ages) != 1 or len(sexes) != 1:
            patient["data_warnings"].append("Demographic values conflict, so summary fields are left blank. Review the original CSV rows.")
        for uid in sorted({r["SeriesInstanceUID"] for r in rows},
                          key=lambda value: (series_rows[value][0]["StudyDate"], value)):
            observations = series_rows[uid]
            path = available.get(uid)
            if path is None:
                missing_volumes += 1
                patient["missing_series"].append({"uid": uid, "modality": "CT"})
                patient["data_warnings"].append(f"The CT volume referenced by the CSV is not available locally as MHA: {uid}")
                header = None
            else:
                header = volume_header(str(root), str(path.relative_to(root)))
                dates = sorted({row["StudyDate"] for row in observations})
                patient["series"].append({
                    "uid": uid, "study_uid": "", "modality": "CT", "format": "mha",
                    "description": "LUNA25 CT · " + " / ".join(dates), "number": str(len(patient["series"]) + 1),
                    "folder": str(IMAGE_DIR), "file": str(path.relative_to(root)),
                    "count": header["size"][2], "source_file_count": 1,
                    "rows": header["size"][1], "columns": header["size"][0],
                    "pixel_spacing": [header["spacing"][1], header["spacing"][0]],
                    "thickness": None, "slice_spacing": header["spacing"][2],
                    "units": "HU", "is_color": False, "files": [path.name],
                    "study_dates": dates, "rois": [], "segments": [], "geometry": header,
                })
            for row in observations:
                block = BLOCK_DIR / (row["AnnotationID"] + ".npy")
                block_exists = (root / block).is_file()
                block_metadata = BLOCK_DIR.parent / "metadata" / block.name
                missing_blocks += not block_exists
                point = [float(row[key]) for key in ("CoordX", "CoordY", "CoordZ")]
                index = physical_index(header, point).tolist() if header is not None else None
                valid = index is not None and bool(np.all(
                    (np.asarray(index) >= -.5) & (np.asarray(index) < np.asarray(header["size"]) - .5)))
                if index is not None and not valid:
                    outside_points += 1
                    patient["data_warnings"].append(
                        f"Physical coordinates for {row['AnnotationID']} fall outside the referenced CT; no coordinate transform or flip was inferred.")
                patient["luna25_observations"].append({
                    **row, "label": int(row["label"]), "physical_point": point,
                    "continuous_index": index, "slice_index": int(np.floor(index[2] + .5)) if valid else None,
                    "localization_valid": valid, "block_file": str(block) if block_exists else None,
                    "block_metadata_file": str(block_metadata) if (root / block_metadata).is_file() else None,
                })
        result.append(patient)
    warnings = []
    if missing_volumes:
        warnings.append(f"{missing_volumes} CSV-referenced CT volumes were not found locally; corresponding cases and labels are retained.")
    if missing_blocks:
        warnings.append(f"{missing_blocks} observations lack an NPY nodule block with the same AnnotationID.")
    if outside_points:
        warnings.append(f"{outside_points} nodule coordinates fall outside the referenced CT; no coordinate flip was inferred.")
    extra = len(available.keys() - series_rows.keys())
    if extra:
        warnings.append(f"{extra} MHA volumes have no exact CSV series reference; patient ownership was not inferred.")
    return {
        "root": str(root), "built_at": datetime.now(timezone.utc).isoformat(), "patients": result,
        "warnings": warnings, "other_modalities": {}, "orphan_annotation_ids": [],
        "documents": [str(CSV_FILE)],
    }
