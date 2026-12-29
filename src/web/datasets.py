"""Collection adapters; source identifiers and clinical truth remain separate."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile

import openpyxl
import pydicom
import xlrd

from catalog import DIAGNOSES, TAGS, load_catalog
from collections_extra import COLLECTIONS as EXTRA, DL_CACHE, build_manifest


LOG = logging.getLogger(__name__)
VERSION = 5
COLLECTIONS = {
    "lung_pet_ct_dx": {
        "name": "Lung-PET-CT-Dx", "source": "https://www.cancerimagingarchive.net/collection/lung-pet-ct-dx/",
        "note": "Histology comes from case IDs. The timing and basis of TNM staging are unspecified. PET intensity is not SUV.",
    },
    "NSCLC-Radiomics": {
        "name": "NSCLC-Radiomics", "source": "https://www.cancerimagingarchive.net/collection/nsclc-radiomics/",
        "note": "Clinical CSV takes precedence; differing DICOM ages are shown separately. Survival times and event codes are preserved as recorded; "
                "units are not inferred. RTSTRUCT includes tumors and normal organs; SEG metadata and source files are provided.",
    },
    "TCIA_LIDC-IDRI": {
        "name": "LIDC-IDRI", "source": "https://www.cancerimagingarchive.net/collection/lidc-idri/",
        "note": "Most cases lack patient-level diagnostic labels. XML malignancy scores are subjective reader assessments, not pathology; "
                "different readers and XML versions are not counted as distinct nodules. Diagnosis-table Nodule 1–5 cannot be reliably mapped to XML IDs.",
    },
    "LungCT-Diagnosis": {
        "name": "LungCT-Diagnosis", "source": "https://www.cancerimagingarchive.net/collection/lungct-diagnosis/",
        "note": "Study Cohort 1 is a lung adenocarcinoma cohort, not a benign/malignant classification. TNM Pathology in the clinical table is a stage group, "
                "not separate T/N/M values; the paper allows clinical stage when pathology stage is missing. Survival time is in months, "
                "Vital Status codes are 1=ALIVE, 0=DEAD. Representative slices are not tumor boxes or segmentation masks.",
    },
    "NSCLC-Radiomics-Genomics": {
        "name": "NSCLC-Radiomics-Genomics",
        "source": "https://www.cancerimagingarchive.net/collection/nsclc-radiomics-genomics/",
        "note": "LUNG3 is an independent cohort; histology and pT/pN/pM come from Lung3.metadata.xls; "
                "capitalization and X unknown-stage codes are retained; overall stage is not inferred. Clinical sex takes precedence; only CT DICOM ages in years are converted. "
                "Sample, CEL filename and platform metadata do not imply an expression matrix or genetic results.",
    },
    "LUNA25": {
        "name": "LUNA25", "source": "https://zenodo.org/records/14673658",
        "note": "Low-dose CT nodule labels: 0=benign, 1=malignant. Labels are nodule-level, not patient histology. "
                "A NoduleID may have repeated follow-up observations; CSV row counts are not distinct nodule counts. "
                "Coordinates use MHA origin, spacing and direction; crosshairs mark centers, not boxes or masks.",
    },
    "LNDb": {
        "name": "LNDb", "source": "https://zenodo.org/records/8348419",
        "note": "CT cases, reader nodule/non-nodule annotations, segmentations and structured report fields. "
                "Malignancy scores are not pathology; Fleischner codes are not cancer stages. "
                "testNodules coordinates have no nodule-class ground truth; sample submission predictions are not annotations.",
    },
    "CSTL": {
        "name": "CSTL · Pathology-linked lung nodules", "directory": "12582356",
        "source": "https://zenodo.org/records/12582356",
        "note": "One release contains six-class images, 2D detection and 3D CT at two spacings; views and augmentations are not separate patients. "
                "Classification labels are retained per image, not generalized to patient diagnoses. The original split risks leakage; lung masks are not tumor segmentations.",
    },
    **EXTRA,
}
DIAGNOSIS_CODES = {
    "0": "Unknown (source code 0)", "1": "Benign or nonmalignant disease",
    "2": "Malignant: primary lung cancer", "3": "Malignant: metastatic tumor",
}
METHOD_CODES = {
    "0": "Unknown", "1": "Stable on imaging follow-up for 2 years", "2": "Biopsy",
    "3": "Surgical resection", "4": "Progression or treatment response",
}


def scalar(value):
    if isinstance(value, str):
        value = value.strip()
        if value in {"", "NA", "N/A", "NaN"}:
            return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value.is_integer():
            return int(value)
    return value


def xml_series(tree):
    header = tree.find("{*}ResponseHeader")
    if header is None:
        return None
    for name in ("SeriesInstanceUid", "SeriesInstanceUID", "CXRSeriesInstanceUid"):
        value = header.findtext("{*}" + name)
        if value:
            return value.strip()
    return None


def lidc_xml_index(path):
    index, warnings = defaultdict(list), []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".xml"):
                continue
            try:
                uid = xml_series(ET.fromstring(archive.read(name)))
            except ET.ParseError as exc:
                warnings.append(f"XML {name} is invalid: {exc}")
                continue
            if not uid:
                warnings.append(f"XML {name} has no series UID; no association was inferred.")
                continue
            index[uid].append(name)
    return dict(index), warnings


def read_nsclc(root):
    path = root / "NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv"
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"PatientID", "age", "gender", "Histology", "clinical.T.Stage",
                    "Clinical.N.Stage", "Clinical.M.Stage", "Overall.Stage",
                    "Survival.time", "deadstatus.event"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"NSCLC clinical columns missing: {required - set(reader.fieldnames or [])}")
        for row in reader:
            pid = row["PatientID"].strip()
            if pid in result or not re.fullmatch(r"LUNG1-\d+", pid):
                raise ValueError(f"Invalid or duplicate NSCLC patient: {pid}")
            raw = {k: scalar(v) for k, v in row.items()}
            result[pid] = {
                "clinical": {
                    "age": float(raw["age"]) if raw["age"] is not None else None,
                    "sex": {"male": "M", "female": "F"}.get(raw["gender"]),
                    "t_stage": raw["clinical.T.Stage"], "n_stage": raw["Clinical.N.Stage"],
                    "m_stage": raw["Clinical.M.Stage"], "overall_stage": raw["Overall.Stage"],
                    "survival_time": raw["Survival.time"], "death_event": raw["deadstatus.event"],
                },
                "diagnosis": raw["Histology"] or "Histology unavailable",
                "tables": [{"title": path.name, "rows": [raw]}],
            }
    return result


def read_lidc(root):
    result = {}
    path = root / "tcia-diagnosis-data-2012-04-20.xls"
    book = xlrd.open_workbook(str(path))
    sheet = book.sheet_by_index(0)
    headers = [str(v).strip() for v in sheet.row_values(0)]
    for i in range(1, sheet.nrows):
        values = [scalar(v) for v in sheet.row_values(i)]
        pid = values[0]
        if not pid:
            continue
        if not re.fullmatch(r"LIDC-IDRI-\d+", str(pid)) or pid in result:
            raise ValueError(f"Invalid or duplicate LIDC diagnosis patient: {pid}")
        code = str(values[1]) if values[1] is not None else ""
        method = str(values[2]) if values[2] is not None else ""
        result[pid] = {
            "clinical": {"diagnosis_code": code, "diagnosis_method": method,
                         "primary_tumor_site": values[3]},
            "diagnosis": DIAGNOSIS_CODES.get(code, f"Unrecognized diagnosis code {code}" if code else "No diagnostic ground truth"),
            "tables": [{"title": path.name, "rows": [dict(zip(headers, values))]}],
        }
    path = root / "lidc-idri-nodule-counts-6-23-2015.xlsx"
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        headers = [str(v).strip() for v in next(rows)[:4]]
        counts = Counter()
        for row in rows:
            pid = scalar(row[0])
            if not pid:
                continue
            if not re.fullmatch(r"LIDC-IDRI-\d+", str(pid)):
                raise ValueError(f"Invalid LIDC nodule-count patient: {pid}")
            counts[pid] += 1
            record = result.setdefault(pid, {"clinical": {}, "diagnosis": "No diagnostic ground truth", "tables": []})
            keys = ("nodule_total", "nodules_ge3", "nodules_lt3")
            record["clinical"].update(dict(zip(keys, map(scalar, row[1:4])))
                                      if counts[pid] == 1 else dict.fromkeys(keys))
            record["clinical"]["nodule_count_rows"] = counts[pid]
            table = next((t for t in record["tables"] if t["title"] == path.name), None)
            if table is None:
                table = {"title": path.name, "rows": []}
                record["tables"].append(table)
            table["rows"].append(dict(zip(headers, map(scalar, row[:4]))))
    finally:
        book.close()
    return result


def read_genomics(root):
    path = root / "Lung3.metadata.xls"
    book = xlrd.open_workbook(str(path))
    sheet = book.sheet_by_index(0)
    headers = [str(v).strip() for v in sheet.row_values(0)]
    fields = {
        "sex": "characteristics.tag.gender",
        "t_stage": "characteristics.tag.stage.primary.tumor",
        "n_stage": "characteristics.tag.stage.nodes",
        "m_stage": "characteristics.tag.stage.mets",
        "grade": "characteristics.tag.grade",
        "tumor_max_diameter": "characteristics.tag.tumor.size.maximumdiameter",
        "tumor_location": "source.location",
        "primary_vs_metastatic": "characteristics.tag.primaryVSmets",
        "sample_title": "title", "organism": "organism", "cel_file": "CEL.file",
        "molecule_tested": "molecule tested", "labeling": "label", "genomics_platform": "platform",
    }
    required = {"sample.name", "characteristics.tag.histology", *fields.values()}
    if len(set(headers)) != len(headers) or not required.issubset(headers):
        raise ValueError("Lung3 metadata columns missing or duplicated")
    result = {}
    for i in range(1, sheet.nrows):
        values = [scalar(v) for v in sheet.row_values(i)]
        if all(v is None for v in values):
            continue
        raw = dict(zip(headers, values))
        pid = raw["sample.name"]
        if not re.fullmatch(r"LUNG3-\d+", str(pid)) or pid in result:
            raise ValueError(f"Invalid or duplicate Lung3 sample: {pid}")
        clinical = {key: None if raw[column] == "Not Available" else raw[column]
                    for key, column in fields.items()}
        if clinical["sex"] not in {None, "M", "F", "O"}:
            raise ValueError(f"Unrecognized Lung3 gender for {pid}: {clinical['sex']}")
        diameter = clinical["tumor_max_diameter"]
        if diameter is not None:
            diameter = float(diameter)
            if not math.isfinite(diameter) or diameter <= 0:
                raise ValueError(f"Invalid Lung3 tumor diameter for {pid}")
            clinical["tumor_max_diameter"] = diameter
        clinical["source_patient_id"] = pid
        result[pid] = {
            "clinical": clinical,
            "diagnosis": raw["characteristics.tag.histology"] or "Histology unavailable",
            "tables": [{"title": path.name, "rows": [raw]}],
        }
    return result


def read_lungct(root):
    document = root / "LungCT-Diagnosis_SurvivalData_journal.pone_.0118261.s010.docx"
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(document) as archive:
        tree = ET.fromstring(archive.read("word/document.xml"))
    tables = []
    for table in tree.findall(".//w:tbl", namespace):
        tables.append([
            ["".join(n.text or "" for n in cell.findall(".//w:t", namespace)).strip()
             for cell in row.findall("w:tc", namespace)]
            for row in table.findall("w:tr", namespace)
        ])
    clinical = [table for table in tables if table and table[0] == [
        "Patient Identifier", "TNM Pathology", "Vital Status", "Survival Time(months)",
        "ConvexityScore", "Entropy Ratio Score"]]
    if len(clinical) != 1:
        raise ValueError("LungCT clinical DOCX must contain exactly one recognized patient table")
    result = {}
    for row in clinical[0][1:]:
        if not any(row):
            continue
        if len(row) != 6 or not re.fullmatch(r"Patient_\d{3}", row[0]):
            raise ValueError(f"Invalid LungCT clinical row: {row}")
        pid = row[0].replace("Patient_", "R_", 1)
        if pid in result:
            raise ValueError(f"Duplicate LungCT clinical patient: {pid}")
        raw = dict(zip(clinical[0][0], row))
        if row[2] not in {"1 (ALIVE)", "0 (DEAD)"}:
            raise ValueError(f"Unrecognized LungCT vital status for {pid}: {row[2]}")
        values = [float(row[i]) for i in (3, 4, 5)]
        if not all(math.isfinite(v) for v in values) or values[0] < 0:
            raise ValueError(f"Invalid LungCT survival/feature values for {pid}")
        result[pid] = {
            "clinical": {
                "source_patient_id": row[0], "overall_stage": scalar(row[1]),
                "survival_time": values[0], "survival_time_unit": "months",
                "vital_status": row[2], "convexity_score": values[1], "entropy_ratio_score": values[2],
            },
            "diagnosis": "Individual histology unavailable",
            "tables": [{"title": document.name + " / Table D", "rows": [raw]}],
            "representative_slices": [],
        }
    path = root / "Representative-Tumor-Slices.xlsx"
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    seen = set()
    try:
        headers = ["TCIA Patient ID", "TCIA SOP Instance UID", "Instance Number",
                   "Image Position Patient (X\\\\Y\\\\Z)"]
        rows = iter(book["Sheet1"].values)
        for row in rows:
            if [scalar(v) for v in row[:4]] == headers:
                break
        else:
            raise ValueError("LungCT representative-slice workbook header not found")
        for row in rows:
            if not any(v is not None for v in row):
                continue
            pid, uid, instance, position = map(scalar, row[:4])
            if not re.fullmatch(r"R_\d{3}", str(pid)) or pid in seen:
                raise ValueError(f"Invalid or duplicate LungCT representative patient: {pid}")
            if not re.fullmatch(r"\d+(?:\.\d+)+", str(uid)):
                raise ValueError(f"Invalid LungCT representative SOP UID: {uid}")
            coordinates = [float(v.strip()) for v in re.split(r"\\+", str(position))]
            if (len(coordinates) != 3 or not all(math.isfinite(v) for v in coordinates)
                    or not isinstance(instance, int) or instance < 1):
                raise ValueError(f"Invalid LungCT representative geometry for {pid}")
            seen.add(pid)
            record = result.setdefault(pid, {"clinical": None, "diagnosis": "Individual histology unavailable",
                                             "tables": [], "representative_slices": []})
            record["representative_slices"].append({"sop_uid": uid, "instance": instance,
                                                     "position": coordinates})
            record["tables"].append({"title": path.name, "rows": [dict(zip(headers, row[:4]))]})
    finally:
        book.close()
    return result


def scan_images(root, subdirectory, records):
    patients = {}
    tags = TAGS + ["PatientSex", "PatientAge", "SOPInstanceUID",
                   "FrameOfReferenceUID", "SegmentSequence", "StructureSetROISequence"]
    pattern = {"nsclc_radiomics": r"LUNG1-\d+", "lidc_idri": r"LIDC-IDRI-\d+",
               "lungct_diagnosis": r"R_\d{3}",
               "nsclc_radiomics_genomics": r"LUNG3-\d+"}[subdirectory]
    if not (root / subdirectory).is_dir():
        raise FileNotFoundError(root / subdirectory)
    for directory in sorted((root / subdirectory).iterdir()):
        if not directory.is_dir():
            continue
        pid = directory.name
        if not re.fullmatch(pattern, pid):
            raise ValueError(f"Unexpected patient directory: {directory}")
        record = records.get(pid, {})
        patient = {"id": pid, "clinical": record.get("clinical"), "series": [],
                   "diagnosis": record.get("diagnosis", "No diagnostic ground truth"),
                   "tables": record.get("tables", []), "dicom_demographics": [],
                   "annotation_files": 0, "annotation_warnings": [], "xml_members": {}, "data_warnings": []}
        patient["representative_slices"] = record.get("representative_slices", [])
        seen = set()
        for folder, _, filenames in os.walk(directory):
            files = sorted(f for f in filenames if Path(f).suffix.lower() in {".dcm", ".dicom"})
            if not files:
                continue
            header = pydicom.dcmread(Path(folder) / files[0], stop_before_pixels=True, specific_tags=tags)
            if str(header.PatientID).strip() != pid:
                raise ValueError(f"DICOM PatientID mismatch: {folder}")
            uid = str(header.SeriesInstanceUID)
            if uid in seen:
                raise ValueError(f"Duplicate series directory: {pid} {uid}")
            seen.add(uid)
            modality = str(header.get("Modality", "UNKNOWN"))
            series = {
                "uid": uid, "study_uid": str(header.StudyInstanceUID), "modality": modality,
                "description": str(header.get("SeriesDescription", "")),
                "number": str(header.get("SeriesNumber", "")), "folder": str(Path(folder).relative_to(root)),
                "count": len(files), "rows": int(header.get("Rows", 0)), "columns": int(header.get("Columns", 0)),
                "pixel_spacing": [float(v) for v in header.get("PixelSpacing", [])],
                "thickness": float(header.SliceThickness) if "SliceThickness" in header else None,
                "units": str(header.get("Units", "")), "frames_per_file": int(header.get("NumberOfFrames", 1)),
                "transfer_syntax": str(header.file_meta.TransferSyntaxUID),
                "sop_class": str(header.SOPClassUID), "is_color": int(header.get("SamplesPerPixel", 1)) > 1,
                "files": files if modality in {"RTSTRUCT", "SEG"} else [],
                "segments": [{"number": int(s.SegmentNumber), "label": str(s.SegmentLabel)}
                             for s in header.get("SegmentSequence", [])],
                "rois": [{"number": int(s.ROINumber), "label": str(s.ROIName)}
                         for s in header.get("StructureSetROISequence", [])],
            }
            patient["series"].append(series)
            demographic = {"sex": str(header.get("PatientSex", "")) or None,
                           "age": str(header.get("PatientAge", "")) or None}
            if demographic not in patient["dicom_demographics"]:
                patient["dicom_demographics"].append(demographic)
            if modality in {"RTSTRUCT", "SEG"}:
                patient["annotation_files"] += len(files)
        patient["series"].sort(key=lambda s: (s["modality"], s["is_color"], -s["count"], s["uid"]))
        if subdirectory in {"lidc_idri", "lungct_diagnosis", "nsclc_radiomics_genomics"}:
            c = dict(patient["clinical"] or {})
            # Only CT demographics are used as the display fallback; never overwrite clinical tables.
            ct = next((s for s in patient["series"] if s["modality"] == "CT"), None)
            if ct:
                h = pydicom.dcmread(root / ct["folder"] / next(
                    f.name for f in (root / ct["folder"]).iterdir() if f.suffix.lower() in {".dcm", ".dicom"}),
                    stop_before_pixels=True, specific_tags=["PatientAge", "PatientSex"])
                sex = str(h.get("PatientSex", "")) or None
                if c.get("sex") is not None and sex is not None and c["sex"] != sex:
                    patient["data_warnings"].append(
                        "Clinical sex differs from DICOM PatientSex. The clinical table is used in the sidebar and statistics; the original DICOM value is retained separately.")
                if c.get("sex") is None:
                    c["sex"] = sex
                age = str(h.get("PatientAge", ""))
                if c.get("age") is None:
                    c["age"] = int(age[:3]) if re.fullmatch(r"\d{3}Y", age) else None
            patient["clinical"] = c or None
        patients[pid] = patient
        if len(patients) % 100 == 0:
            LOG.info("%s: indexed %d patients", subdirectory, len(patients))
    for pid in records.keys() - patients.keys():
        record = records[pid]
        patients[pid] = {"id": pid, **record, "series": [], "dicom_demographics": [],
                         "annotation_files": 0, "annotation_warnings": [], "xml_members": {}, "data_warnings": []}
    return sorted(patients.values(), key=lambda p: p["id"])


def build_collection(root, key):
    if key in EXTRA:
        return {"version": VERSION, **build_manifest(Path(root).resolve(), key)}
    if key == "CSTL":
        from cstl import build_cstl
        return {"version": VERSION, "source": COLLECTIONS[key]["source"], **build_cstl(root)}
    root = Path(root).resolve()
    if key == "LNDb":
        from lndb import build_lndb
        return {"version": VERSION, "source": COLLECTIONS[key]["source"], **build_lndb(root)}
    if key == "LUNA25":
        from luna25 import build_luna25
        return {"version": VERSION, "source": COLLECTIONS[key]["source"], **build_luna25(root)}
    reader, subdirectory = {
        "NSCLC-Radiomics": (read_nsclc, "nsclc_radiomics"),
        "TCIA_LIDC-IDRI": (read_lidc, "lidc_idri"),
        "LungCT-Diagnosis": (read_lungct, "lungct_diagnosis"),
        "NSCLC-Radiomics-Genomics": (read_genomics, "nsclc_radiomics_genomics"),
    }[key]
    clinical = reader(root)
    patients = scan_images(root, subdirectory, clinical)
    warnings = []
    status_path = root / "metadata" / "completion_status.csv"
    statuses = {}
    if status_path.is_file():
        with status_path.open(encoding="utf-8-sig", newline="") as source:
            statuses = {row["SeriesInstanceUID"]: row["completion_status"] for row in csv.DictReader(source)}
    metadata_path = root / "metadata" / "metadata.csv"
    manifest = defaultdict(list)
    if metadata_path.is_file():
        with metadata_path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                row = {k: scalar(v) for k, v in row.items()}
                uid = row["SeriesInstanceUID"]
                if uid in statuses:
                    row["completion_status"] = statuses[uid]
                manifest[row["PatientID"]].append(row)
    for p in patients:
        if key == "LungCT-Diagnosis":
            if p["series"]:
                p["diagnosis"] = "Adenocarcinoma (study cohort label)"
            p["data_warnings"].append(
                "Clinical IDs Patient_### map to R_### with the same three digits; original IDs are retained."
                "Representative slices are matched by SOP UID, not file order or Instance Number alone.")
        rows = manifest.get(p["id"], [])
        if rows:
            p["tables"].append({"title": "metadata.csv (combined with completion_status.csv)", "rows": rows})
        local = {s["uid"] for s in p["series"]}
        missing = [r for r in rows if r["SeriesInstanceUID"] not in local]
        incomplete = [r for r in rows if r.get("completion_status") not in {None, "success", "complete", "completed"}]
        p["missing_series"] = [{"uid": r["SeriesInstanceUID"], "modality": r["Modality"]} for r in missing]
        if missing:
            p["data_warnings"].append(f"The download manifest lists {len(missing)} series without local DICOM files; they are not considered fully downloaded.")
        if incomplete:
            p["data_warnings"].append(f"The download-status table does not mark {len(incomplete)} series complete; check the source status.")
        if (p["clinical"] or {}).get("nodule_count_rows", 0) > 1:
            p["data_warnings"].append("The official nodule table has multiple rows for some patients. All are retained; series ownership and a single nodule count are not inferred, selected, summed or averaged.")
    for label, condition in (
            ("Manifest series missing local files", lambda p: bool(p["missing_series"])),
            ("Download status is incomplete", lambda p: any("status table" in w for w in p["data_warnings"])),
            ("Nodule-count table has multiple rows; not merged", lambda p: (p["clinical"] or {}).get("nodule_count_rows", 0) > 1)):
        count = sum(condition(p) for p in patients)
        if count:
            warnings.append(f"{count} patients: {label}; see the case pages.")
    if key == "TCIA_LIDC-IDRI":
        xml_index, xml_warnings = lidc_xml_index(root / "LIDC-XML-only.zip")
        warnings.extend(xml_warnings)
        matched = set()
        for patient in patients:
            series_types = {r["SeriesInstanceUID"]: r["Modality"] for r in manifest.get(patient["id"], [])}
            series_types.update({s["uid"]: s["modality"] for s in patient["series"]})
            for uid, modality in series_types.items():
                members = xml_index.get(uid, [])
                if members:
                    patient["xml_members"][uid] = members
                    patient["annotation_files"] += len(members)
                    matched.add(uid)
                if len(members) > 1:
                    patient["annotation_warnings"].append(
                        f"{modality} series has {len(members)} XML files. Versions are retained separately; reader results are not merged.")
        missing = sorted(set(xml_index) - matched)
        if missing:
            warnings.append(f"{len(missing)} XML series UIDs have no patient-manifest or local-image match; patients are not inferred from filenames.")
    for p in patients:
        if not p["series"]:
            warnings.append(f"{p['id']}: table records only; no local images.")
    documents = (["LungCT-Diagnosis_SurvivalData_journal.pone_.0118261.s010.docx",
                  "Representative-Tumor-Slices.xlsx"] if key == "LungCT-Diagnosis" else [])
    if key == "NSCLC-Radiomics-Genomics":
        documents = ["Lung3.metadata.xls"]
    return {"version": VERSION, "root": str(root), "built_at": datetime.now(timezone.utc).isoformat(),
            "patients": patients, "warnings": warnings, "other_modalities": {},
            "orphan_annotation_ids": [], "source": COLLECTIONS[key]["source"], "documents": documents}


def fingerprint(root, key=None):
    if key in EXTRA:
        paths = [*root.glob("*.json"), *root.glob("*.csv"), *root.glob("*.zip"), *root.glob("*/qa-results.csv")]
        paths.extend(p for p in root.iterdir() if p.is_dir())
        if key == "DeepLesion":
            paths.extend(DL_CACHE / name for name in ("images.npy", "meta.json") if (DL_CACHE / name).is_file())
        return {"manifest_schema": 1, **{str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}}
    if key == "CSTL" or root.name == "12582356":
        from cstl import source_files
        return {"cstl_schema": 2, **{str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns]
                                    for p in source_files(root)}}
    if key == "LNDb" or root.name == "LNDb":
        from lndb import source_files
        return {"lndb_schema": 2, **{
            str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns] for p in source_files(root)}}
    if key == "LUNA25" or root.name == "LUNA25":
        from luna25 import CSV_FILE, IMAGE_DIR, BLOCK_DIR
        files = [root / CSV_FILE, *(root / IMAGE_DIR).glob("*.mha"), *(root / BLOCK_DIR).glob("*.npy"),
                 *(root / BLOCK_DIR.parent / "metadata").glob("*.npy")]
        return {str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns]
                for p in files if p.is_file()}
    files = list(root.glob("*.csv")) + list(root.glob("*.xls*")) + list(root.glob("*.zip")) + list(root.glob("*.docx"))
    files += list((root / "metadata").glob("*.csv"))
    return {str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns] for p in files}


def load_collection(root, key, cache, rebuild=False):
    root, cache = Path(root).resolve(), Path(cache)
    stamp = fingerprint(root, key)
    if cache.exists() and not rebuild:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            LOG.warning("Invalid collection cache: %s; rebuilding", cache)
        else:
            if data.get("version") == VERSION and data.get("root") == str(root) and data.get("fingerprint") == stamp:
                return data
    data = build_collection(root, key)
    data["fingerprint"] = stamp
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(cache)
    return data


def decorate(catalog, key):
    catalog.update(key=key, **COLLECTIONS[key])
    for p in catalog["patients"]:
        if key in EXTRA:
            p["diagnosis_source"] = ("Histology as recorded in the local clinical table." if p["diagnosis"] != "No diagnostic ground truth"
                                     else "No linked histology. Labels are not inferred from cohort names or annotations.")
        elif key == "lung_pet_ct_dx":
            p["diagnosis"] = DIAGNOSES[p["id"][0]]["name"]
            p["diagnosis_source"] = "Histology from the official TCIA case ID, not an AI prediction."
        elif key == "NSCLC-Radiomics":
            p["diagnosis_source"] = "Histology from the clinical CSV. Missing values are not inferred."
        elif key == "NSCLC-Radiomics-Genomics":
            p["diagnosis_source"] = "Histology from Lung3.metadata.xls. Mixed types are preserved. These are not genetic results or model predictions."
        elif key == "LungCT-Diagnosis":
            p["diagnosis_source"] = (
                "Grove et al. (2015) describe imaging Cohort 1 as primary lung adenocarcinoma;"
                "this is a cohort-level source, not a local case-level pathology report." if p["series"]
                else "Clinical table only, no linked imaging or individual histology. The imaging cohort label is not applied.")
        elif key == "LUNA25":
            p["diagnosis_source"] = (
                "LUNA25 CSV labels: 0=benign, 1=malignant. This summarizes the patient's nodule labels only;"
                "these are not patient-level histology, a diagnosis for the entire patient or an AI prediction.")
        elif key == "LNDb":
            p["diagnosis_source"] = "No patient pathology provided. Nodule status describes imaging findings. Malignancy scores are reader opinions, not diagnoses."
        elif key == "CSTL":
            p["diagnosis_source"] = "Image classes from class_dataset/READ_ME.txt and folders, not a patient diagnosis or scan report."
        else:
            p["diagnosis_source"] = "Patient diagnosis XLS. Labels may be missing or based on evidence other than pathology."
        p["diagnosis_key"] = p["id"][0] if key == "lung_pet_ct_dx" else p["diagnosis"]
        p["has_diagnosis"] = ((p["clinical"] or {}).get("diagnosis_code") in {"1", "2", "3"}
                              if key == "TCIA_LIDC-IDRI" else
                              key not in {"LUNA25", "LNDb", "CSTL"} and
                              p["diagnosis"] not in {"Histology unavailable", "Individual histology unavailable", "No diagnostic ground truth"})
        p.setdefault("tables", [])
        p.setdefault("dicom_demographics", [])
        p.setdefault("xml_members", {})
        p.setdefault("data_warnings", [])
        p.setdefault("representative_slices", [])
    catalog.setdefault("documents", [])
    catalog["diagnoses"] = (DIAGNOSES if key == "lung_pet_ct_dx" else {
        name: {"name": name} for name in sorted({p["diagnosis"] for p in catalog["patients"]})})
    return catalog


def load_all(root, cache, reindex=False):
    root = Path(root).resolve()
    # An explicit legacy single-collection root remains supported.
    if (root / "statistics-clinical-20201221.xlsx").is_file():
        return {"lung_pet_ct_dx": decorate(load_catalog(root, cache / "catalog.json", reindex), "lung_pet_ct_dx")}
    result = {}
    for key in COLLECTIONS:
        directory = root / COLLECTIONS[key].get("directory", key)
        if not directory.is_dir():
            continue
        catalog = (load_catalog(directory, cache / "catalog.json", reindex) if key == "lung_pet_ct_dx"
                   else load_collection(directory, key, cache / f"{key}.json", reindex))
        result[key] = decorate(catalog, key)
    if not result:
        raise FileNotFoundError(f"No supported dataset found: {root}; use --data-root for your datasets directory")
    return result


def extra_summary(patients):
    from lndb import lndb_summary
    from cstl import cstl_summary
    def counts(key):
        return dict(sorted(Counter(str((p["clinical"] or {}).get(key, "Missing"))
                                   if (p["clinical"] or {}).get(key) is not None else "Missing"
                                   for p in patients).items()))
    survival = [float((p["clinical"] or {})["survival_time"]) for p in patients
                if (p["clinical"] or {}).get("survival_time") is not None]
    diameters = [float(p["clinical"]["tumor_max_diameter"]) for p in patients
                 if (p["clinical"] or {}).get("tumor_max_diameter") is not None]
    observations = [r for p in patients for r in p.get("luna25_observations", [])]
    nodules = {r["NoduleID"]: r["label"] for r in observations}
    return {
        "cstl": cstl_summary([p for p in patients if "cstl_assets" in p]),
        "lndb": lndb_summary([p for p in patients if "lndb_findings" in p]),
        "luna25": {
            "observations": len(observations), "nodules": len(nodules),
            "nodule_labels": dict(Counter("Benign 0" if value == 0 else "Malignant 1" for value in nodules.values())),
            "observation_labels": dict(Counter("Benign 0" if r["label"] == 0 else "Malignant 1" for r in observations)),
            "blocks": sum(r["block_file"] is not None for r in observations),
            "localized": sum(r["localization_valid"] for r in observations),
        },
        "modalities": dict(Counter(s["modality"] for p in patients for s in p["series"])),
        "overall_stage": counts("overall_stage"), "death_event": counts("death_event"),
        "diagnosis_method": {f"{k} · {METHOD_CODES.get(k, 'Not provided')}": v
                             for k, v in counts("diagnosis_method").items()},
        "nodule_total": counts("nodule_total"),
        "vital_status": counts("vital_status"),
        "tumor_location": counts("tumor_location"),
        "genomics_platform": counts("genomics_platform"),
        "primary_vs_metastatic": counts("primary_vs_metastatic"),
        "tumor_diameter": {"n": len(diameters), "min": min(diameters) if diameters else None,
                           "max": max(diameters) if diameters else None,
                           "median": statistics.median(diameters) if diameters else None},
        "diagnosis_truth": dict(Counter("Has patient diagnosis-table record" if (p["clinical"] or {}).get("diagnosis_code")
                                       is not None else "No patient diagnosis-table record" for p in patients)),
        "table_patients": sum(any(not t["title"].startswith("metadata.csv") for t in p["tables"]) for p in patients),
        "survival": {"n": len(survival), "min": min(survival) if survival else None,
                     "max": max(survival) if survival else None,
                     "median": statistics.median(survival) if survival else None},
    }
