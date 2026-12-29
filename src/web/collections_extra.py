"""Manifest-based indexes for local TCIA, NIfTI, lesion and segmentation collections."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from catalog import safe_path


TCIA = ("ACRIN-NSCLC-FDG-PET", "Anti-PD-1_Lung", "CPTAC-LSCC", "CPTAC-LUAD", "QIN-LUNG-CT")
NOTES = {
    **{key: "Local DICOM matched to the TCIA manifest. Series descriptions and cohort names are not diagnoses. No external clinical table is linked." for key in TCIA},
    "NSCLC-Radiogenomics": "Clinical records are linked to local CT and SEG by Case ID. This is distinct from NSCLC-Radiomics-Genomics.",
    "BAMF-AIMI": "Grouped by source cohort and case ID. AI and corrected masks are shown as separate frames, not original CTs or pathology.",
    "KiTS23": "Kidney tumor CT and pathology. NIfTI volumes are matched by case ID and decompressed on first use.",
    "TotalSegmentator": "Browse CT, source records and organ mask lists by scan ID. Scans are not unique patients.",
    "DeepLesion": "Lesions from DL_info.csv are grouped by patient ID. Only matched cached crops are shown, not full CT volumes. Original image coordinates do not apply to crops.",
}
COLLECTIONS = {
    key: {"name": key, "note": note, "manifest": True}
    for key, note in NOTES.items()
}
UNKNOWN = "No diagnostic ground truth"
DL_CACHE = Path.home() / ".cache/ABCD_Search1204/deeplesion"


def patient(pid):
    return {"id": pid, "series": [], "tables": [], "clinical": None, "diagnosis": UNKNOWN,
            "annotation_files": 0, "annotation_warnings": [], "data_warnings": [], "missing_series": []}


def demographics(age, sex):
    sex = str(sex).lower()
    return {"age": float(age) if str(age).replace(".", "", 1).isdigit() else None,
            "sex": {"male": "M", "female": "F", "m": "M", "f": "F"}.get(sex)}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def dicom_catalog(root, rg):
    patients = {}
    if rg:
        for path in root.glob("NSCLCR01*.csv"):
            for row in csv_rows(path):
                pid = row["Case ID"].strip()
                p = patients[pid] = patient(pid)
                p["tables"].append({"title": path.name, "rows": [row]})
                p["clinical"] = dict(demographics(row.get("Age at Histological Diagnosis"), row.get("Gender")),
                                     t_stage=row.get("Pathological T stage"), n_stage=row.get("Pathological N stage"),
                                     m_stage=row.get("Pathological M stage"), smoking=row.get("Smoking status"))
                p["diagnosis"] = (row.get("Histology ") or row.get("Histology") or "").strip() or UNKNOWN
        mapping = json.loads((root / "seg_to_ct.json").read_text(encoding="utf-8"))
        sources = [("ct", "ct_series.json"), ("seg", "seg_series.json")]
    else:
        sources = [("dicom", "series.json")]
    for base, name in sources:
        for row in json.loads((root / name).read_text(encoding="utf-8-sig")):
            pid, uid, modality = row["PatientID"], row["SeriesInstanceUID"], row["Modality"]
            if base == "ct" and mapping.get(pid) != uid:
                continue
            p = patients.setdefault(pid, patient(pid))
            folder = Path(base) / pid if rg else Path(base) / pid / uid
            directory = safe_path(root, folder)
            if not directory.is_dir():
                p["missing_series"].append({"uid": uid, "modality": modality})
                continue
            count = int(row.get("ImageCount") or 0)
            files = []
            if modality == "SEG" or not count or not (directory / ".done").is_file():
                files = sorted(f.name for f in directory.iterdir() if f.suffix.lower() in {".dcm", ".dicom"})
                count = len(files)
            if not count:
                p["missing_series"].append({"uid": uid, "modality": modality})
                continue
            series = {"uid": uid, "modality": modality, "number": row.get("SeriesNumber"),
                      "study_uid": row.get("StudyInstanceUID"), "description": row.get("SeriesDescription"),
                      "folder": folder.as_posix(), "count": count, "is_color": False,
                      "files": files, "units": row.get("Units", "")}
            if modality == "SEG":
                series.update(format="seg", file=(folder / files[0]).as_posix())
                p["annotation_files"] += count
            p["series"].append(series)
            p["tables"].append({"title": f"{modality} · {uid}", "rows": [row]})
    return patients


def bamf(root):
    patients = {}
    for path in sorted(root.glob("*/qa-results.csv")):
        for row in csv_rows(path):
            pid = f"{row['Collection']}--{row['PatientID']}"
            p = patients.setdefault(pid, patient(pid))
            p["tables"].append({"title": path.parent.name + " · QA", "rows": [row]})
            for col, sub, label in (("AISegmentation", "ai-segmentations-dcm", "AI"),
                                    ("CorrectedSegmentation", "qa-segmentations-dcm", "Corrected")):
                name = row.get(col)
                if not name:
                    continue
                file = Path(path.parent.name, sub, name).as_posix()
                if any(s["file"] == file for s in p["series"]):
                    continue
                if not safe_path(root, file).is_file():
                    p["data_warnings"].append(f"Segmentation file not found: {name}")
                    continue
                n = len(p["series"]) + 1
                p["series"].append({"uid": f"seg-{n}", "modality": "SEG", "number": n, "format": "seg",
                                    "description": f"{label} · {path.parent.name} · {name}", "file": file,
                                    "is_color": False, "count": 1})
                p["annotation_files"] += 1
    return patients


def volume(uid, description, fmt, **fields):
    return {"uid": uid, "modality": "CT", "description": description, "format": fmt,
            "is_color": False, "count": 0, "source_file_count": 1, "number": 1, **fields}


def kits(root):
    patients = {}
    for row in json.loads((root / "kits23.json").read_text(encoding="utf-8")):
        pid = row["case_id"]
        p = patients[pid] = patient(pid)
        p["clinical"] = dict(demographics(row.get("age_at_nephrectomy"), row.get("gender")),
                             t_stage=row.get("pathology_t_stage"), n_stage=row.get("pathology_n_stage"),
                             m_stage=row.get("pathology_m_stage"), grade=row.get("tumor_isup_grade"))
        p["diagnosis"] = row.get("tumor_histologic_subtype") or UNKNOWN
        p["tables"].append({"title": "KiTS23", "rows": [row]})
    for path in sorted((root / "images").glob("*.nii.gz")):
        pid = path.name.removesuffix(".nii.gz")
        p = patients.setdefault(pid, patient(pid))
        p["series"].append(volume(pid, "Kidney CT", "nifti", file=path.relative_to(root).as_posix()))
    return patients


def total(root):
    patients = {}
    archive = next(root.glob("Totalsegmentator*.zip"), None)
    masks = defaultdict(list)
    if archive:
        with zipfile.ZipFile(archive) as z:
            names = set(z.namelist())
            meta = next(n for n in names if Path(n).name == "meta.csv")
            prefix = meta.removesuffix("meta.csv")
            rows = list(csv.DictReader(io.StringIO(z.read(meta).decode("utf-8-sig")), delimiter=";"))
            for name in names:
                if "/segmentations/" in name and name.endswith(".nii.gz"):
                    masks[Path(name).parts[-3]].append(Path(name).name)
    else:
        with (root / "meta.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
    for row in rows:
        pid = row["image_id"]
        p = patients[pid] = patient(pid)
        p["clinical"] = demographics(row.get("age"), row.get("gender"))
        p["tables"].append({"title": "meta.csv", "rows": [row]})
        file = f"{pid}/ct.nii.gz"
        if archive:
            if prefix + file in names:
                p["series"].append(volume(pid, row.get("study_type"), "nifti", file=archive.name, member=prefix + file))
        elif safe_path(root, file).is_file():
            p["series"].append(volume(pid, row.get("study_type"), "nifti", file=file))
            masks[pid] = [f.name for f in safe_path(root, pid + "/segmentations").glob("*.nii.gz")]
        if masks[pid]:
            p["annotation_files"] = len(masks[pid])
            p["tables"].append({"title": "Mask list", "rows": [{"files": ", ".join(sorted(masks[pid]))}]})
    return patients


def deep_lesion(root):
    patients = {}
    for row in csv_rows(root / "DL_info.csv"):
        pid = row["Patient_index"].zfill(6)
        p = patients.setdefault(pid, patient(pid))
        if not p["tables"]:
            p["tables"].append({"title": "DL_info.csv · Lesion records", "rows": []})
        p["tables"][0]["rows"].append(row)
        p["annotation_files"] += 1
    if root == Path(__file__).resolve().parents[1] / "datasets/DeepLesion" and (DL_CACHE / "images.npy").is_file():
        names = json.loads((DL_CACHE / "meta.json").read_text(encoding="utf-8"))["file_names"]
        images = np.load(DL_CACHE / "images.npy", mmap_mode="r")
        if images.shape != (len(names), 20, 64, 64) or images.dtype != np.uint8:
            raise ValueError("DeepLesion crop cache does not match its index.")
        for index, name in enumerate(names):
            p = patients.get(name.split("_")[0])
            if p and any(r["File_name"] == name for r in p["tables"][0]["rows"]):
                s = volume(f"crop-{index}", f"Lesion crop · {name}", "crop", crop_index=index)
                s.update(count=20, number=len(p["series"]) + 1)
                p["series"].append(s)
    return patients


def build_manifest(root, key):
    readers = {"BAMF-AIMI": bamf, "KiTS23": kits, "TotalSegmentator": total, "DeepLesion": deep_lesion}
    records = readers[key](root) if key in readers else dicom_catalog(root, key == "NSCLC-Radiogenomics")
    for p in records.values():
        p["series"].sort(key=lambda s: -s["count"])
    return {"root": str(root), "built_at": datetime.now(timezone.utc).isoformat(), "warnings": [],
            "patients": sorted(records.values(), key=lambda p: p["id"])}
