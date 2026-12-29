"""Read the local TCIA collection without modifying its source files."""

from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re

import openpyxl
import pydicom
from xml_annotations import annotation_map


LOG = logging.getLogger(__name__)
SOURCE = "https://www.cancerimagingarchive.net/collection/lung-pet-ct-dx/"
DIAGNOSES = {
    "A": {"name": "Adenocarcinoma", "english": "Adenocarcinoma"},
    "B": {"name": "Small cell carcinoma", "english": "Small Cell Carcinoma"},
    "E": {"name": "Large cell carcinoma", "english": "Large Cell Carcinoma"},
    "G": {"name": "Squamous cell carcinoma", "english": "Squamous Cell Carcinoma"},
}
FIELDS = {
    "Sex": "sex", "Age": "age", "weight (kg)": "weight",
    "T-Stage": "t_stage", "N-Stage": "n_stage", "M-Stage": "m_stage",
    "Histopathological grading": "grade", "Smoking History": "smoking",
}
TAGS = [
    "PatientID", "Modality", "StudyInstanceUID", "SeriesInstanceUID",
    "SeriesDescription", "SeriesNumber", "Rows", "Columns", "PixelSpacing",
    "SliceThickness", "Units", "NumberOfFrames", "PhotometricInterpretation",
    "SOPClassUID", "SamplesPerPixel",
]
VERSION = 4


def patient_id(value):
    value = str(value).strip().removeprefix("Lung_Dx-")
    if not re.fullmatch(r"[ABEG]\d{4}", value):
        raise ValueError(f"Unrecognized collection patient identifier: {value!r}")
    return value


def clean(value):
    return value.strip() if isinstance(value, str) else value


def read_clinical(path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["Clinical Data"]
        rows = sheet.iter_rows(values_only=True)
        headers = [str(h).strip().replace("\uff2d", "M") if h is not None else ""
                   for h in next(rows)]
        required = {"NewPatientID", *FIELDS}
        if not required.issubset(headers):
            raise ValueError(f"Clinical workbook missing columns: {required - set(headers)}")
        result = {}
        for row in rows:
            if not any(v is not None for v in row):
                continue
            record = dict(zip(headers, row))
            pid = patient_id(record["NewPatientID"])
            if pid in result:
                raise ValueError(f"Duplicate clinical record: {pid}")
            result[pid] = {key: clean(record[name]) for name, key in FIELDS.items()}
        return result
    finally:
        workbook.close()


def safe_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path is outside the dataset directory")
    return path


def build_catalog(root):
    root = Path(root).resolve()
    clinical_path = root / "statistics-clinical-20201221.xlsx"
    clinical = read_clinical(clinical_path)
    dicom_root = root / "lung_pet_ct_dx"
    if not dicom_root.is_dir():
        raise FileNotFoundError(f"DICOM directory not found: {dicom_root}")
    annotation_root = (root / "Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020"
                       / "Annotation")
    patients = {}
    warnings = []
    other_modalities = Counter()
    for directory in sorted(dicom_root.glob("Lung_Dx-*")):
        if not directory.is_dir():
            continue
        pid = patient_id(directory.name)
        patients[pid] = {
            "id": pid, "clinical": clinical.get(pid), "series": [],
            "annotation_files": len(list((annotation_root / pid).glob("*.xml"))),
        }
        for folder, _, filenames in os.walk(directory):
            files = sorted(f for f in filenames
                           if Path(f).suffix.lower() in {".dcm", ".dicom"})
            if not files:
                continue
            header = pydicom.dcmread(Path(folder) / files[0], stop_before_pixels=True,
                                    specific_tags=TAGS)
            if patient_id(header.PatientID) != pid:
                raise ValueError(f"DICOM PatientID does not match directory: {pid}")
            modality = str(header.get("Modality", "UNKNOWN"))
            if modality not in {"CT", "PT"}:
                other_modalities[modality] += len(files)
                continue
            uid = str(header.SeriesInstanceUID)
            if not Path(folder).name.endswith(uid):
                raise ValueError(f"Expected a single SeriesInstanceUID per folder: {folder}")
            if any(s["uid"] == uid for s in patients[pid]["series"]):
                raise ValueError(f"Duplicate series directory for {pid}: {uid}")
            patients[pid]["series"].append({
                "uid": uid, "study_uid": str(header.StudyInstanceUID),
                "modality": modality,
                "description": str(header.get("SeriesDescription", "")),
                "number": str(header.get("SeriesNumber", "")),
                "folder": str(Path(folder).relative_to(root)),
                "count": len(files),
                "rows": int(header.get("Rows", 0)),
                "columns": int(header.get("Columns", 0)),
                "pixel_spacing": [float(v) for v in header.get("PixelSpacing", [])],
                "thickness": float(header.SliceThickness) if "SliceThickness" in header else None,
                "units": str(header.get("Units", "")),
                "frames_per_file": int(header.get("NumberOfFrames", 1)),
                "transfer_syntax": str(header.file_meta.TransferSyntaxUID),
                "sop_class": str(header.SOPClassUID),
                "is_color": int(header.get("SamplesPerPixel", 1)) > 1,
            })
        patients[pid]["series"].sort(key=lambda s: (s["modality"], s["is_color"], -s["count"], s["uid"]))
        if len(patients) % 50 == 0:
            LOG.info("Indexed %d patient directories", len(patients))
    if not patients:
        raise ValueError("No Lung_Dx-* patient directories found")
    for pid in clinical.keys() - patients.keys():
        patients[pid] = {"id": pid, "clinical": clinical[pid],
                         "series": [],
                         "annotation_files": len(list((annotation_root / pid).glob("*.xml")))}
        warnings.append(f"{pid}: clinical record exists, but no image directory was found.")
    for pid, record in patients.items():
        if record["clinical"] is None:
            warnings.append(f"{pid}: images exist, but no matching clinical record was found.")
        valid_annotations, annotation_warnings = annotation_map(str(root), pid)
        record["valid_annotation_files"] = len(valid_annotations)
        record["annotation_warnings"] = annotation_warnings
        if annotation_warnings:
            warnings.append(f"{pid}: {len(annotation_warnings)} XML files are invalid; "
                            "their tumor boxes will not be drawn; the original images remain available.")
    annotation_ids = {p.name for p in annotation_root.iterdir() if p.is_dir()} \
        if annotation_root.is_dir() else set()
    orphan_ids = sorted(annotation_ids - patients.keys())
    if not annotation_root.is_dir():
        warnings.append("XML annotation directory not found; tumor boxes are unavailable.")
    return {
        "version": VERSION, "root": str(root),
        "clinical_mtime": clinical_path.stat().st_mtime_ns,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "patients": sorted(patients.values(), key=lambda p: p["id"]),
        "other_modalities": dict(other_modalities),
        "orphan_annotation_ids": orphan_ids, "warnings": warnings,
        "source": SOURCE,
    }


def load_catalog(root, cache, rebuild=False):
    root, cache = Path(root).resolve(), Path(cache)
    if cache.exists() and not rebuild:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            LOG.warning("Catalog cache is damaged; rebuilding", exc_info=True)
        else:
            if (data.get("version") == VERSION and data.get("root") == str(root)
                    and data.get("clinical_mtime") ==
                    (root / "statistics-clinical-20201221.xlsx").stat().st_mtime_ns):
                return data
            LOG.info("Catalog source/version changed; rebuilding")
    data = build_catalog(root)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(cache)
    return data


def filter_patients(patients, args):
    query = args.get("q", "").strip().casefold().removeprefix("lung_dx-")
    diagnosis, sex, pet = (args.get(k, "") for k in ("diagnosis", "sex", "pet"))
    result = []
    for patient in patients:
        clinical = patient["clinical"] or {}
        has_pet = any(s["modality"] == "PT" for s in patient["series"])
        if query and query not in patient["id"].casefold():
            continue
        if diagnosis and patient.get("diagnosis_key", patient["id"][0]) != diagnosis:
            continue
        if sex and clinical.get("sex") != sex:
            continue
        if pet and has_pet != (pet == "yes"):
            continue
        result.append(patient)
    return result


def summarize(patients):
    def categories(key):
        return dict(sorted(Counter(
            str((p["clinical"] or {}).get(key)) if (p["clinical"] or {}).get(key) is not None
            else "Missing" for p in patients
        ).items()))

    series = [s for p in patients for s in p["series"]]
    ages = [(p["clinical"] or {}).get("age") for p in patients]
    ages = [v for v in ages if isinstance(v, (int, float))]
    weights = [(p["clinical"] or {}).get("weight") for p in patients]
    weights = [v for v in weights if isinstance(v, (int, float))]
    bins = {"<40": 0, "40–49": 0, "50–59": 0, "60–69": 0, "70–79": 0, "≥80": 0, "Missing": 0}
    for p in patients:
        age = (p["clinical"] or {}).get("age")
        key = ("Missing" if age is None else "<40" if age < 40 else "40–49" if age < 50
               else "50–59" if age < 60 else "60–69" if age < 70 else "70–79" if age < 80 else "≥80")
        bins[key] += 1
    return {
        "total": len(patients),
        "clinical_patients": sum(p["clinical"] is not None for p in patients),
        "imaging_patients": sum(bool(p["series"]) for p in patients),
        "matched_patients": sum(p["clinical"] is not None and bool(p["series"]) for p in patients),
        "diagnosis": dict(Counter(p.get("diagnosis", DIAGNOSES.get(p["id"][0], {}).get("name", "Not provided"))
                                  for p in patients)),
        "sex": categories("sex"), "age_bins": bins,
        "t_stage": categories("t_stage"), "n_stage": categories("n_stage"),
        "m_stage": categories("m_stage"), "grade": categories("grade"),
        "smoking": categories("smoking"),
        "ct_patients": sum(any(s["modality"] == "CT" for s in p["series"]) for p in patients),
        "pet_patients": sum(any(s["modality"] == "PT" for s in p["series"]) for p in patients),
        "ct_series": sum(s["modality"] == "CT" for s in series),
        "pet_series": sum(s["modality"] == "PT" for s in series),
        "color_ct_series": sum(s["modality"] == "CT" and s["is_color"] for s in series),
        "ct_files": sum(s.get("source_file_count", s["count"]) for s in series if s["modality"] == "CT"),
        "ct_slices": sum(s["count"] for s in series if s["modality"] == "CT"),
        "pet_files": sum(s["count"] for s in series if s["modality"] == "PT"),
        "annotated_patients": sum(p["annotation_files"] > 0 for p in patients),
        "representative_patients": sum(bool(p.get("representative_slices")) for p in patients),
        "annotation_files": sum(p["annotation_files"] for p in patients),
        "invalid_annotation_files": sum(len(p["annotation_warnings"]) for p in patients),
        "age_mean": round(sum(ages) / len(ages), 1) if ages else None,
        "age_range": [min(ages), max(ages)] if ages else None,
        "weight_mean": round(sum(weights) / len(weights), 1) if weights else None,
        "missing": {key: sum((p["clinical"] or {}).get(key) is None for p in patients)
                    for key in FIELDS.values()},
        "by_diagnosis_sex": {
            label: {
                sex: sum(p.get("diagnosis", DIAGNOSES.get(p["id"][0], {}).get("name", "Not provided")) == label
                         and (p["clinical"] or {}).get("sex") == sex for p in patients)
                for sex in ("M", "F", "O", None)
            } for label in sorted({p.get("diagnosis", DIAGNOSES.get(p["id"][0], {}).get("name", "Not provided"))
                                   for p in patients})
        },
    }
