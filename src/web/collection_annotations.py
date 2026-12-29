"""Exact SOP-referenced LIDC and RTSTRUCT annotations, without registration guesses."""

from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pydicom

from datasets import lidc_xml_index
from xml_annotations import annotation_map


def text(node, name, default=""):
    return node.findtext("{*}" + name, default)


@lru_cache(maxsize=4)
def archive_index(root):
    return lidc_xml_index(Path(root) / "LIDC-XML-only.zip")


@lru_cache(maxsize=20)
def lidc_annotations(root, uid):
    index, index_warnings = archive_index(root)
    result, records, warnings = defaultdict(list), [], list(index_warnings)
    members = index.get(uid, [])
    if len(members) > 1:
        warnings.append("Multiple XML files exist for this series. All versions are retained and can be reviewed separately; they are not merged.")
    with zipfile.ZipFile(Path(root) / "LIDC-XML-only.zip") as archive:
        for source_index, member in enumerate(members):
            tree = ET.fromstring(archive.read(member))
            sessions = [n for n in tree if n.tag.rsplit("}", 1)[-1] in {"readingSession", "CXRreadingSession"}]
            for reader, session in enumerate(sessions, 1):
                group = f"xml{source_index}-reader{reader}"
                for node in session:
                    kind = node.tag.rsplit("}", 1)[-1]
                    if kind not in {"unblindedReadNodule", "nonNodule", "unblindedRead"}:
                        continue
                    identifier = text(node, "noduleID") or text(node, "nonNoduleID")
                    characteristics = node.find("{*}characteristics")
                    values = ({n.tag.rsplit("}", 1)[-1]: n.text for n in characteristics}
                              if characteristics is not None else {})
                    label = f"V{source_index + 1}/R{reader} {kind} {identifier}"
                    record = {"source": member, "reader": reader, "group": group,
                              "id": identifier, "kind": kind, "characteristics": values, "rois": []}
                    for roi in list(node.findall("{*}roi")) + ([node] if kind == "nonNodule" else []):
                        sop = text(roi, "imageSOP_UID")
                        points = []
                        locations = roi.findall("{*}edgeMap") + roi.findall("{*}locus")
                        try:
                            for point in locations:
                                points.append([float(text(point, "xCoord")), float(text(point, "yCoord"))])
                            if not sop or not points or not np.isfinite(points).all():
                                raise ValueError("missing SOP UID or invalid coordinates")
                        except ValueError as exc:
                            warnings.append(f"{member} / {label}: {exc}; not drawn.")
                            continue
                        mark = {"points": points, "label": label, "group": group,
                                "excluded": text(roi, "inclusion").upper() == "FALSE",
                                "color_index": reader - 1}
                        result[sop].append(mark)
                        record["rois"].append({"sop_uid": sop, "inclusion": text(roi, "inclusion"),
                                               "point_count": len(points)})
                    records.append(record)
    return dict(result), records, warnings


@lru_cache(maxsize=12)
def rt_annotations(root, pid):
    result, records, warnings = defaultdict(list), [], []
    directory = Path(root) / "nsclc_radiomics" / pid
    for folder, _, names in os.walk(directory):
        files = sorted(n for n in names if Path(n).suffix.lower() in {".dcm", ".dicom"})
        if not files:
            continue
        head = pydicom.dcmread(Path(folder) / files[0], stop_before_pixels=True, specific_tags=["Modality"])
        if head.get("Modality") != "RTSTRUCT":
            continue
        for filename in files:
            ds = pydicom.dcmread(Path(folder) / filename, stop_before_pixels=True)
            rois = {int(r.ROINumber): r for r in ds.get("StructureSetROISequence", [])}
            for roi in ds.get("ROIContourSequence", []):
                number = int(roi.ReferencedROINumber)
                definition = rois.get(number)
                label = str(definition.ROIName) if definition is not None else f"ROI {number}"
                group = f"{ds.SOPInstanceUID}-roi{number}"
                record = {"source": str((Path(folder) / filename).relative_to(root)),
                          "id": number, "kind": "RTSTRUCT", "group": group,
                          "label": label, "contours": len(roi.get("ContourSequence", []))}
                records.append(record)
                for contour in roi.get("ContourSequence", []):
                    refs = contour.get("ContourImageSequence", [])
                    if not refs or contour.get("ContourGeometricType") not in {"CLOSED_PLANAR", "POINT", "OPEN_PLANAR"}:
                        warnings.append(f"{label}: contour lacks an exact SOP reference or uses unsupported geometry; location was not inferred.")
                        continue
                    points = np.asarray(contour.get("ContourData", []), dtype=float)
                    if (points.size % 3 or points.size == 0 or not np.isfinite(points).all()
                            or points.size // 3 != int(contour.NumberOfContourPoints)):
                        warnings.append(f"{label}: invalid contour coordinates; not drawn.")
                        continue
                    for ref in refs:
                        result[str(ref.ReferencedSOPInstanceUID)].append({
                            "world_points": points.reshape(-1, 3).tolist(), "label": label,
                            "group": group, "color_index": number % 4,
                            "closed": contour.ContourGeometricType == "CLOSED_PLANAR",
                            "frame_uid": str(definition.get("ReferencedFrameOfReferenceUID", ""))
                            if definition is not None else "",
                        })
    return dict(result), records, sorted(set(warnings))


def series_annotations(root, pid, uid):
    directory = Path(root)
    if (directory / "LIDC-XML-only.zip").is_file():
        marks, _, warnings = lidc_annotations(str(directory), uid)
        return {sop: {"marks": items, "boxes": []} for sop, items in marks.items()}, warnings
    if (directory / "NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv").is_file():
        marks, _, warnings = rt_annotations(str(directory), pid)
        return {sop: {"marks": items, "boxes": []} for sop, items in marks.items()}, warnings
    return annotation_map(root, pid)


def review_annotations(root, patient):
    if (Path(root) / "LIDC-XML-only.zip").is_file():
        records, warnings = [], []
        for uid in patient["xml_members"]:
            _, items, messages = lidc_annotations(str(root), uid)
            records.extend(items)
            warnings.extend(messages)
        return records, sorted(set(warnings))
    if (Path(root) / "NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv").is_file():
        _, records, warnings = rt_annotations(str(root), patient["id"])
        return records, warnings
    return [], patient.get("annotation_warnings", [])


def pixel_points(mark, ds):
    if "world_points" not in mark:
        points = np.asarray(mark["points"], dtype=float)
    else:
        if mark["frame_uid"] and str(ds.get("FrameOfReferenceUID", "")) != mark["frame_uid"]:
            raise ValueError("RTSTRUCT and image FrameOfReferenceUID differ")
        position = np.asarray(ds.get("ImagePositionPatient", []), dtype=float)
        orientation = np.asarray(ds.get("ImageOrientationPatient", []), dtype=float)
        spacing = np.asarray(ds.get("PixelSpacing", []), dtype=float)
        if (position.size != 3 or orientation.size != 6 or spacing.size != 2
                or not np.isfinite(np.concatenate([position, orientation, spacing])).all()
                or min(spacing) <= 0):
            raise ValueError("Referenced CT has incomplete geometry")
        delta = np.asarray(mark["world_points"]) - position
        normal = np.cross(orientation[:3], orientation[3:])
        if not np.isclose(np.linalg.norm(normal), 1, atol=1e-4) or np.max(np.abs(delta @ normal)) > 0.1:
            raise ValueError("RTSTRUCT contour is not on its referenced image plane")
        points = np.column_stack((delta @ orientation[:3] / spacing[1],
                                  delta @ orientation[3:] / spacing[0]))
    if (not np.isfinite(points).all() or np.any(points < -0.5)
            or np.any(points[:, 0] > int(ds.Columns) - 0.5)
            or np.any(points[:, 1] > int(ds.Rows) - 0.5)):
        raise ValueError("Annotation coordinates are outside referenced image")
    return [tuple(p) for p in points]
