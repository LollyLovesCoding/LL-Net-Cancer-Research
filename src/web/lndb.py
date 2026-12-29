"""LNDb CT records, separate reader findings and unlabelled test coordinates."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import re

import numpy as np

from metaimage import physical_index, paired_raw, volume_header


BASE = Path("lndb_data") / "8348419"
COLORS = [(52, 235, 160), (255, 200, 70), (90, 190, 255), (245, 120, 205), (255, 140, 80)]


def source_files(root):
    return sorted(p for p in (Path(root) / BASE).rglob("*")
                  if p.is_file() and p.suffix.lower() in {".csv", ".mhd", ".raw", ".pdf", ".txt"}
                  and "submission" not in p.relative_to(Path(root) / BASE).parts)


def integer(value):
    number = float(value)
    if not math.isfinite(number) or not number.is_integer() or not 0 <= number <= 9999:
        raise ValueError(f"Invalid LNDb integer identifier/code: {value}")
    return int(number)


def read_rows(root, filename, required):
    with (root / BASE / filename).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing LNDb columns in {filename}")
        return list(reader)


def index_rows(rows, key="LNDbID"):
    result = defaultdict(list)
    for row in rows:
        result[integer(row[key])].append(row)
    return result


def local_volumes(root, pattern):
    result = {}
    for path in (root / BASE).rglob("*.mhd"):
        match = re.fullmatch(pattern, path.name)
        if match:
            key = tuple(map(int, match.groups()))
            if key in result:
                raise ValueError(f"Duplicate LNDb volume identifier: {path.name}")
            result[key] = str(path.relative_to(root))
    return result


def available_pair(root, relative, warnings):
    try:
        raw = paired_raw(str(root), relative)
    except FileNotFoundError:
        warnings.append(f"{relative} has no paired RAW file and was not read as a complete volume.")
        return None, None
    return volume_header(str(root), relative), raw


def build_lndb(root):
    root = Path(root).resolve()
    train = read_rows(root, Path("trainset_csv") / "trainCTs.csv", ["LNDbID", "RadN"])
    test = read_rows(root, "testCTs.csv", ["LNDbID"])
    roles = {}
    for split, rows in (("train", train), ("test", test)):
        for row in rows:
            identifier = integer(row["LNDbID"])
            if identifier == 0 or identifier in roles:
                raise ValueError(f"Duplicate or overlapping LNDb split ID: {identifier}")
            roles[identifier] = split
    acquisition = index_rows(read_rows(root, "LNDbAcqParams.csv", ["LNDbID", "SliceThickness"]))
    readers = index_rows(read_rows(root, Path("trainset_csv") / "trainNodules.csv",
                                  ["LNDbID", "RadID", "FindingID", "Nodule", "x", "y", "z", "Volume", "Text"]))
    merged = index_rows(read_rows(root, Path("trainset_csv") / "trainNodules_gt.csv",
                                 ["LNDbID", "FindingID", "AgrLevel", "Nodule", "RadID", "RadFindingID"]))
    candidates = index_rows(read_rows(root, "testNodules.csv", ["LNDbID", "FindingID", "x", "y", "z"]))
    characteristics = read_rows(root, "chars_trainNodules.csv", ["LNDbID", "RadID", "FindingID", "malignancy"])
    characteristic_keys = set()
    for row in characteristics:
        key = tuple(integer(row[k]) for k in ("LNDbID", "RadID", "FindingID"))
        if key in characteristic_keys:
            raise ValueError(f"Duplicate LNDb reader characteristic: {key}")
        characteristic_keys.add(key)
    characteristic_rows = index_rows(characteristics)
    tables = [
        ("LNDbAcqParams.csv", acquisition),
        ("chars_trainNodules.csv (separate source table; cross-table RadID mapping not inferred)", characteristic_rows),
        ("trainset_csv/trainNodules_gt.csv", merged),
        ("allNods.csv", index_rows(read_rows(root, "allNods.csv", ["LNDbID", "FindingID"]))),
        ("report.csv", index_rows(read_rows(root, "report.csv", ["num_report"]), "num_report")),
        ("trainset_csv/trainFleischner.csv", index_rows(read_rows(
            root, Path("trainset_csv") / "trainFleischner.csv", ["LNDbID", "Fleischner"]))),
        ("rad2Fleischner.csv", index_rows(read_rows(root, "rad2Fleischner.csv", ["LNDbID", "FindingID"]))),
        ("text2Fleischner.csv", index_rows(read_rows(root, "text2Fleischner.csv", ["LNDbID", "FindingID"]))),
    ]
    ct_files = local_volumes(root, r"LNDb-(\d{4})\.mhd")
    mask_files = local_volumes(root, r"LNDb-(\d{4})_rad(\d+)\.mhd")
    ids = set(roles) | set(acquisition) | {key[0] for key in ct_files}
    for _, mapping in tables:
        ids.update(mapping)
    ids.update(readers)
    ids.update(candidates)
    for identifier in ids:
        if identifier not in roles:
            raise ValueError(f"LNDb ID is absent from train/test CT lists: {identifier}")
    if set(readers) - {i for i in ids if roles[i] == "train"} or set(candidates) - {
            i for i in ids if roles[i] == "test"}:
        raise ValueError("LNDb reader labels and unlabelled test coordinates cross official splits.")
    patients = []
    for identifier in sorted(ids):
        pid, split = f"LNDb-{identifier:04d}", roles[identifier]
        findings = merged.get(identifier, [])
        seen = set()
        for row in findings:
            finding = integer(row["FindingID"])
            if finding in seen or row["Nodule"] not in {"0", "1"}:
                raise ValueError(f"Duplicate or invalid LNDb merged finding: {pid}/{finding}")
            seen.add(finding)
        patient = {
            "id": pid, "diagnosis": "No patient-level pathology", "clinical": {
                "source_patient_id": pid, "split": split,
                "nodule_total": sum(r["Nodule"] == "1" for r in findings) if split == "train" else None,
                "non_nodule_findings": sum(r["Nodule"] == "0" for r in findings) if split == "train" else None,
                "reader_annotations": len(readers.get(identifier, [])),
                "test_candidate_count": len(candidates.get(identifier, [])),
            }, "series": [], "tables": [], "annotation_files": len(readers.get(identifier, [])),
            "annotation_warnings": [], "data_warnings": [], "missing_series": [],
            "dicom_demographics": [], "xml_members": {},
            "lndb_findings": [], "lndb_merged": findings, "lndb_masks": [],
            "lndb_characteristics": characteristic_rows.get(identifier, []),
        }
        header_file = ct_files.get((identifier,))
        header = None
        if header_file:
            header, raw = available_pair(root, header_file, patient["data_warnings"])
        if header is not None:
            patient["series"].append({
                "uid": pid, "study_uid": "", "modality": "CT", "format": "mhd",
                "description": f"LNDb {split} CT", "number": "1", "folder": str(Path(header_file).parent),
                "file": header_file, "source_files": [header_file, raw["file"]],
                "files": [Path(header_file).name, Path(raw["file"]).name],
                "count": header["size"][2], "source_file_count": 2,
                "rows": header["size"][1], "columns": header["size"][0],
                "pixel_spacing": [header["spacing"][1], header["spacing"][0]],
                "thickness": acquisition[identifier][0].get("SliceThickness") if acquisition.get(identifier) else None,
                "slice_spacing": header["spacing"][2], "units": "HU", "is_color": False,
                "rois": [], "segments": [], "geometry": header,
            })
        if header is None:
            patient["missing_series"].append({"uid": pid, "modality": "CT"})
            patient["data_warnings"].append("The local MHD/RAW CT volume is unavailable; source records are retained and masks or nodule crops are not substituted for CT.")
        for (scan_id, reader), relative in sorted(mask_files.items()):
            if scan_id != identifier:
                continue
            geometry, raw = available_pair(root, relative, patient["data_warnings"])
            valid = header is not None and geometry is not None and all(np.allclose(
                geometry[key], header[key], rtol=0, atol=1e-5)
                for key in ("size", "origin", "spacing", "direction"))
            patient["lndb_masks"].append({"reader": reader, "file": relative, "raw_file": raw["file"] if raw else None,
                                           "geometry_matches_ct": valid})
            if header is not None and not valid:
                patient["data_warnings"].append(f"Reader {reader} mask geometry does not match CT; it was not resampled or aligned by inference.")
        mask_by_reader = {m["reader"]: m for m in patient["lndb_masks"] if m["geometry_matches_ct"]}
        seen = set()
        raw_reader_rows = readers.get(identifier, [])
        for kind, rows in (("reader", raw_reader_rows), ("candidate", candidates.get(identifier, []))):
            for row in rows:
                reader = integer(row["RadID"]) if kind == "reader" else None
                finding = integer(row["FindingID"])
                key = (reader, finding)
                if key in seen or finding == 0 or (kind == "reader" and row["Nodule"] not in {"0", "1"}):
                    raise ValueError(f"Duplicate or invalid LNDb finding: {pid}/{key}")
                seen.add(key)
                point = [float(row[k]) for k in ("x", "y", "z")]
                if not np.isfinite(point).all():
                    raise ValueError(f"Non-finite LNDb coordinates: {pid}/{key}")
                index = physical_index(header, point).tolist() if header else None
                valid = index is not None and bool(np.all(
                    (np.asarray(index) >= -.5) & (np.asarray(index) < np.asarray(header["size"]) - .5)))
                group = f"rad{reader}-finding{finding}" if reader is not None else f"candidate-{finding}"
                label = (f"Reader {reader} / Finding {finding} · "
                         + ("Nodule" if row["Nodule"] == "1" else "Non-nodule")
                         if kind == "reader" else f"Test candidate {finding} (no class ground truth)")
                patient["lndb_findings"].append({
                    "kind": kind, "reader": reader, "finding_id": finding,
                    "nodule": integer(row["Nodule"]) if kind == "reader" else None,
                    "group": group, "label": label, "physical_point": point, "continuous_index": index,
                    "localization_valid": valid, "slice_index": int(np.floor(index[2] + .5)) if valid else None,
                    "raw": row, "characteristics": {},
                    "characteristic_link": "unverified_reader_id_convention; raw scores shown separately",
                    "mask_file": mask_by_reader.get(reader, {}).get("file") if kind == "reader" else None,
                })
                if index is not None and not valid:
                    patient["data_warnings"].append(f"Coordinates for {group} are outside the CT; no clipping or coordinate flip was applied.")
        for title, mapping in tables:
            if mapping.get(identifier):
                patient["tables"].append({"title": title, "rows": mapping[identifier]})
        patient["tables"].append({"title": "Official CT split", "rows": [{"LNDbID": identifier, "split": split}]})
        patients.append(patient)
    missing = sum(not p["series"] for p in patients)
    return {"root": str(root), "built_at": datetime.now(timezone.utc).isoformat(), "patients": patients,
            "warnings": ([f"Of {len(patients)} CT case records, {len(patients) - missing} have complete local CT, "
                          f"and {missing} do not; complete metadata does not mean all images are extracted."] if missing else []) + [
                          "chars_trainNodules.csv uses a different RadID convention from image annotations; its source features are listed per CT, "
                          "without guessing reader or mask matches from row order or identical numbers."],
            "other_modalities": {}, "orphan_annotation_ids": [],
            "documents": [str(p.relative_to(root)) for p in source_files(root) if p.suffix.lower() != ".raw"
                          and p.suffix.lower() != ".mhd"]}


def lndb_summary(patients):
    merged = [r for p in patients for r in p.get("lndb_merged", [])]
    findings = [r for p in patients for r in p.get("lndb_findings", [])]
    readers = [r for r in findings if r["kind"] == "reader"]
    masks = [m for p in patients for m in p.get("lndb_masks", [])]
    characteristics = [r for p in patients for r in p.get("lndb_characteristics", [])]
    return {
        "splits": dict(Counter(p["clinical"]["split"] for p in patients)),
        "availability": dict(Counter("With local CT" if p["series"] else "No local CT" for p in patients)),
        "merged_findings": len(merged), "merged_nodules": sum(r["Nodule"] == "1" for r in merged),
        "merged_labels": dict(Counter("Nodule 1" if r["Nodule"] == "1" else "Non-nodule 0" for r in merged)),
        "agreement": dict(Counter(r["AgrLevel"] for r in merged)),
        "reader_observations": len(readers),
        "reader_labels": dict(Counter("Nodule 1" if r["nodule"] == 1 else "Non-nodule 0" for r in readers)),
        "characteristic_rows": len(characteristics),
        "malignancy": dict(sorted(Counter(r.get("malignancy", "") or "Missing" for r in characteristics).items())),
        "candidates": sum(r["kind"] == "candidate" for r in findings),
        "localized": sum(r["localization_valid"] for r in findings),
        "masks": sum(m["raw_file"] is not None for m in masks),
        "matched_masks": sum(m["geometry_matches_ct"] for m in masks),
        "fleischner": dict(Counter(str(row["Fleischner"]) for p in patients for t in p["tables"]
                                   if t["title"] == "trainset_csv/trainFleischner.csv" for row in t["rows"])),
    }
