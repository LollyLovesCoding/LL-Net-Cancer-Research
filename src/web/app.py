"""Local, read-only multi-collection lung imaging workbench."""

import argparse
import csv
import io
import logging
import math
import sys
from pathlib import Path

from flask import Flask, Response, abort, g, has_request_context, jsonify, redirect, render_template, request, send_file, url_for
from werkzeug.exceptions import HTTPException, SecurityError

from catalog import filter_patients, safe_path, summarize
from datasets import COLLECTIONS, decorate, extra_summary, load_all, METHOD_CODES
from collection_annotations import review_annotations
from imaging import ImagingError, render_slice, series_details
from cstl import CLASSES as CSTL_CLASSES, VARIANTS as CSTL_VARIANTS
import pydicom
import zipfile


HERE = Path(__file__).resolve().parent
DIGITAL_CALIPER_CASE_ID = "106364"
DIGITAL_CALIPER_DIRECTORY = Path(
    "/mnt/c/02_Personal/AI/datasets/LUNA25/luna25_data/14223624/"
    "digital_caliper/106364"
)


def create_app(root=None, cache=None, reindex=False, catalog_data=None):
    root = Path(root or HERE.parent / "datasets").resolve()
    default_cache = HERE / ".cache" / ("wsl" if sys.platform == "linux" else "")
    catalogs = ({"lung_pet_ct_dx": decorate(catalog_data, "lung_pet_ct_dx")} if catalog_data is not None
                else load_all(root, Path(cache or default_cache), reindex))
    app = Flask(__name__)
    app.config.update(TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"],
                      JSON_SORT_KEYS=False, MAX_CONTENT_LENGTH=1024)
    app.json.ensure_ascii = False
    app.config["CATALOGS"] = catalogs
    app.config["CATALOG"] = next(iter(catalogs.values()))
    app.config["DIGITAL_CALIPER_DIRECTORY"] = DIGITAL_CALIPER_DIRECTORY
    lookups = {key: {p["id"]: p for p in c["patients"]} for key, c in catalogs.items()}

    @app.before_request
    def select_dataset():
        default_dataset = "LUNA25" if "LUNA25" in catalogs else next(iter(catalogs))
        key = request.args.get("dataset", default_dataset)
        g.catalog = catalogs.get(key, next(iter(catalogs.values())))
        g.dataset = g.catalog["key"]
        g.root = Path(g.catalog["root"])
        if key not in catalogs:
            if key in COLLECTIONS and "LUNA25" in catalogs:
                return redirect(url_for("index", dataset="LUNA25"))
            abort(404, description="Dataset not found.")

    @app.url_defaults
    def dataset_urls(endpoint, values):
        if has_request_context() and endpoint != "static":
            values.setdefault("dataset", g.get("dataset", next(iter(catalogs))))

    @app.template_filter("value")
    def value(v):
        return "Not provided" if v is None or v == "" else v

    def filters():
        result = {key: request.args.get(key, "") for key in ("q", "diagnosis", "sex", "pet", "annotation", "truth")}
        result["dataset"] = g.dataset
        if g.catalog.get("manifest"):
            result["local"] = request.args.get("local", "")
            if result["local"] not in {"", "yes", "no"}:
                abort(400, description="Invalid local-image filter.")
        if g.dataset == "LNDb":
            result.update(split=request.args.get("split", ""), local=request.args.get("local", ""))
            if result["split"] not in {"", "train", "test"} or result["local"] not in {"", "yes", "no"}:
                abort(400, description="Invalid LNDb split or local CT filter.")
        if g.dataset == "CSTL":
            result["view"] = request.args.get("view", "")
            result["class_code"] = request.args.get("class_code", "")
            if result["view"] not in {"", "classification", "detection_2d", "1.25mm", "5mm"}:
                abort(400, description="Invalid CSTL task view.")
            if result["class_code"] not in {"", *CSTL_CLASSES}:
                abort(400, description="Invalid CSTL image-class label.")
        if result["diagnosis"] not in {"", *g.catalog["diagnoses"]}:
            abort(400, description="Invalid diagnosis filter.")
        if result["sex"] not in {"", "M", "F", "O"} or result["pet"] not in {"", "yes", "no"}:
            abort(400, description="Invalid sex or PET filter.")
        if result["annotation"] not in {"", "yes", "no"} or result["truth"] not in {"", "yes", "no"}:
            abort(400, description="Invalid annotation or diagnostic-label filter.")
        return result

    def selection():
        args = filters()
        selected = filter_patients(g.catalog["patients"], args)
        if args["annotation"]:
            selected = [p for p in selected if bool(p["annotation_files"]) == (args["annotation"] == "yes")]
        if args["truth"]:
            selected = [p for p in selected if p["has_diagnosis"] == (args["truth"] == "yes")]
        if g.dataset == "LNDb":
            if args["split"]:
                selected = [p for p in selected if p["clinical"]["split"] == args["split"]]
        if args.get("local"):
            selected = [p for p in selected if bool(p["series"]) == (args["local"] == "yes")]
        if g.dataset == "CSTL" and args["view"]:
            view = args["view"]
            selected = [p for p in selected if (
                any(a["kind"] == view for a in p["cstl_assets"]) if view in {"classification", "detection_2d"}
                else any(s["nominal_spacing"] == view for s in p["series"]))]
        if g.dataset == "CSTL" and args["class_code"]:
            selected = [p for p in selected if args["class_code"] in p["clinical"]["class_labels"]]
        return selected, args

    def get_series(pid, uid):
        patient = lookups[g.dataset].get(pid)
        if patient is None:
            abort(404, description="Case not found.")
        series = next((s for s in patient["series"] if s["uid"] == uid), None)
        if series is None:
            abort(404, description="This series does not belong to the case.")
        return patient, series

    def xml_sources(patient):
        if g.dataset == "lung_pet_ct_dx":
            directory = (g.root / "Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020"
                         / "Annotation" / patient["id"])
            return [str(p.relative_to(g.root)) for p in sorted(directory.glob("*.xml"))]
        return [member for members in patient["xml_members"].values() for member in members]

    @app.context_processor
    def context():
        catalog = g.get("catalog", next(iter(catalogs.values())))
        return {"diagnoses": catalog["diagnoses"], "catalog": catalog, "catalogs": catalogs,
                "dataset": catalog["key"], "method_codes": METHOD_CODES,
                "cstl_classes": CSTL_CLASSES, "cstl_variants": CSTL_VARIANTS}

    @app.after_request
    def response_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc):
        if isinstance(exc, SecurityError):
            return jsonify(error="Invalid Host header"), 400
        if request.path.startswith("/api/"):
            return jsonify(error=exc.description), exc.code
        return render_template("error.html", message=exc.description, code=exc.code), exc.code

    @app.errorhandler(ImagingError)
    def image_error(exc):
        app.logger.warning("Imaging request failed: %s", exc)
        return jsonify(error=str(exc)), 422

    @app.errorhandler(500)
    def internal_error(exc):
        message = "An error occurred while reading the data. Check the server log; source files are not modified."
        if request.path.startswith("/api/"):
            return jsonify(error=message), 500
        return render_template("error.html", message=message, code=500), 500

    @app.get("/")
    def index():
        selected, args = selection()
        try:
            page = int(request.args.get("page", 1))
        except ValueError:
            abort(400, description="Page number must be an integer.")
        pages = max(1, math.ceil(len(selected) / 15))
        if not 1 <= page <= pages:
            abort(404, description="Page out of range.")
        return render_template("index.html", active="cases", filters=args,
                               patients=selected[(page - 1) * 15:page * 15],
                               summary=summarize(selected), page=page, pages=pages)

    @app.get("/datasets")
    def dataset_overview():
        return render_template("datasets.html", active="datasets", filters={},
                               summaries={k: {**summarize(c["patients"]), **extra_summary(c["patients"])}
                                          for k, c in catalogs.items()})

    @app.get("/learn")
    def learn():
        return render_template("learn.html", active="learn", filters={})

    @app.get("/case/<pid>")
    def case(pid):
        selected, args = selection()
        ids = [p["id"] for p in selected]
        if pid not in ids:
            abort(404, description="Case not found or excluded by filters.")
        index = ids.index(pid)
        patient = lookups[g.dataset][pid]
        clinical = patient["clinical"] or {}
        modalities = ["CT", "PT"] + sorted({s["modality"] for s in patient["series"]} & {"DX", "CR"})
        if g.catalog.get("manifest"):
            present = {s["modality"] for s in patient["series"]}
            modalities = [m for m in ("CT", "PT", "MR", "DX", "CR", "SEG", "NM", "OT") if m in present]
        groups = {m: [s for s in patient["series"] if s["modality"] == m] for m in modalities}
        chosen = {}
        for modality in modalities:
            key = modality.lower()
            uid = request.args.get(key)
            if uid and not any(s["uid"] == uid for s in groups[modality]):
                abort(400, description="The selected series does not belong to this case or modality.")
            chosen[modality] = uid or (groups[modality][0]["uid"] if groups[modality] else "")
        annotations, warnings = review_annotations(g.root, patient)
        xml_files = xml_sources(patient)
        auxiliary = [s for s in patient["series"] if s["modality"] not in modalities]
        return render_template(
            "case.html", active="cases", patient=patient, clinical=clinical,
            filters=args, groups=groups, chosen=chosen, position=index + 1,
            total=len(ids), previous=ids[index - 1] if index else None,
            next_patient=ids[index + 1] if index + 1 < len(ids) else None,
            modalities=modalities, annotations=annotations, annotation_warnings=warnings,
            xml_files=xml_files, auxiliary=auxiliary,
        )

    @app.get("/stats")
    def stats():
        selected, args = selection()
        summary = {**summarize(selected), **extra_summary(selected)}
        return render_template("stats.html", active="stats", filters=args, summary=summary)

    @app.get("/api/patients/<pid>/series/<uid>")
    def api_series(pid, uid):
        patient, series = get_series(pid, uid)
        return jsonify(series_details(g.root, patient, series))

    @app.get("/api/patients/<pid>/series/<uid>/slices/<int:index>.png")
    def api_image(pid, uid, index):
        patient, series = get_series(pid, uid)
        center, width = request.args.get("center"), request.args.get("width")
        if (center is None) != (width is None):
            abort(400, description="Window center and width must be provided together.")
        if center is not None:
            try:
                center, width = float(center), float(width)
            except ValueError:
                abort(400, description="Window center and width must be numeric.")
            if not math.isfinite(center) or not math.isfinite(width) or not 1 <= width <= 1e12:
                abort(400, description="Window center must be finite and width must be between 1 and 1e12.")
        box_value = request.args.get("boxes", "1")
        if box_value not in {"0", "1"}:
            abort(400, description="Invalid annotation toggle.")
        group = request.args.get("group") or None
        if group and group not in series_details(g.root, patient, series)["annotation_groups"]:
            abort(400, description="Invalid annotation group.")
        image, info = render_slice(g.root, patient, series, index, center, width, box_value == "1", group)
        response = Response(image, mimetype="image/png")
        if not info["color"]:
            response.headers["X-Window-Center"] = str(info["center"])
            response.headers["X-Window-Width"] = str(info["width"])
        response.headers["X-Pixel-Units"] = info["units"]
        response.headers["X-Display-Type"] = "color" if info["color"] else "monochrome"
        if "mask_regions" in info:
            response.headers["X-Mask-Regions"] = str(info["mask_regions"])
        response.headers["X-Pixel-Min"] = str(info["min"])
        response.headers["X-Pixel-Max"] = str(info["max"])
        return response

    @app.get("/export.csv")
    def export():
        selected, _ = selection()
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["patient_id", "nodule_label_summary_not_patient_diagnosis" if g.dataset == "LUNA25"
                         else ("classification_label_summary_not_patient_diagnosis" if g.dataset == "CSTL"
                               else ("diagnosis_unavailable" if g.dataset == "LNDb" else "diagnosis")), "sex", "age", "weight_kg",
                         "T_stage", "N_stage", "M_stage", "grade", "smoking_code",
                         "CT_series", "PET_series", "annotation_observations" if g.dataset == "LUNA25"
                         else ("annotation_records_not_unique_nodules" if g.dataset == "CSTL"
                               else ("reader_annotation_rows" if g.dataset == "LNDb" else "annotation_files")),
                         "overall_stage", "survival_time_raw", "death_event_raw",
                         "patient_diagnosis_code", "diagnosis_method_code", "primary_tumor_site",
                         "nodule_total", "nodules_ge3mm", "nodules_lt3mm",
                         "source_patient_id", "survival_time_unit", "vital_status_raw",
                         "convexity_score", "entropy_ratio_score", "representative_sop_uids",
                         "diagnosis_source", "tumor_max_diameter_raw", "tumor_location",
                         "primary_vs_metastatic", "sample_title", "organism", "cel_file",
                         "molecule_tested", "labeling", "genomics_platform",
                         "baseline_study_date", "benign_nodules", "malignant_nodules", "observation_count",
                         "dataset_split", "non_nodule_findings", "test_candidate_coordinates"] + (
                             ["classification_images", "detection_2d_images", "annotation_3d_rows"]
                             if g.dataset == "CSTL" else []))
        for p in selected:
            c = p["clinical"] or {}
            row = [p["id"], p["diagnosis"],
                   *[c.get(k, "") for k in ("sex", "age", "weight", "t_stage", "n_stage", "m_stage", "grade", "smoking")],
                   sum(s["modality"] == "CT" for s in p["series"]),
                   sum(s["modality"] == "PT" for s in p["series"]), p["annotation_files"],
                   *[c.get(k, "") for k in ("overall_stage", "survival_time", "death_event",
                                          "diagnosis_code", "diagnosis_method", "primary_tumor_site",
                                          "nodule_total", "nodules_ge3", "nodules_lt3")],
                   *[c.get(k, "") for k in ("source_patient_id", "survival_time_unit", "vital_status",
                                          "convexity_score", "entropy_ratio_score")],
                   ";".join(s["sop_uid"] for s in p["representative_slices"]), p["diagnosis_source"],
                   *[c.get(k, "") for k in ("tumor_max_diameter", "tumor_location",
                                          "primary_vs_metastatic", "sample_title", "organism",
                                          "cel_file", "molecule_tested", "labeling", "genomics_platform",
                                          "baseline_study_date", "benign_nodules", "malignant_nodules",
                                          "observation_count", "split", "non_nodule_findings", "test_candidate_count")]]
            if g.dataset == "CSTL":
                row.extend([c["classification_images"], c["detection_images"], len(p["cstl_points"])])
            writer.writerow(["'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for v in row])
        return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename={g.dataset}.csv"})

    @app.get("/nodules.csv")
    def nodule_export():
        if g.dataset == "CSTL":
            selected, _ = selection()
            output = io.StringIO(newline="")
            columns = ["case_id", "scan", "nominal_spacing", "source_file", "source_line", "physical_point",
                       "diameter_mm", "continuous_index", "slice_index", "localization_valid"]
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            for patient in selected:
                for point in patient["cstl_points"]:
                    writer.writerow({key: patient["id"] if key == "case_id" else point[key] for key in columns})
            return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                            headers={"Content-Disposition": "attachment; filename=CSTL-3D-annotation-rows-not-unique-nodules.csv"})
        if g.dataset == "LNDb":
            selected, _ = selection()
            output = io.StringIO(newline="")
            columns = ["case_id", "split", "kind", "reader", "finding_id", "nodule", "physical_point",
                       "continuous_index", "slice_index", "localization_valid", "mask_file", "characteristic_link"]
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            for patient in selected:
                for finding in patient["lndb_findings"]:
                    row = {**{key: finding[key] for key in columns if key in finding},
                           "case_id": patient["id"], "split": patient["clinical"]["split"]}
                    writer.writerow({key: "'" + val if isinstance(val, str) and val.lstrip().startswith(
                        ("=", "+", "-", "@")) else val for key, val in row.items()})
            return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                            headers={"Content-Disposition": "attachment; filename=LNDb-reader-findings-and-unlabelled-candidates.csv"})
        if g.dataset != "LUNA25":
            abort(404, description="This dataset has no LUNA25 nodule-observation table.")
        selected, _ = selection()
        columns = ["PatientID", "SeriesInstanceUID", "StudyDate", "NoduleID", "LesionID",
                   "AnnotationID", "label", "Age_at_StudyDate", "Gender", "CoordX", "CoordY", "CoordZ",
                   "continuous_index", "slice_index", "localization_valid"]
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for patient in selected:
            for row in patient["luna25_observations"]:
                writer.writerow({key: "'" + val if isinstance(val, str) and val.lstrip().startswith(
                    ("=", "+", "-", "@")) else val for key, val in row.items()})
        return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=LUNA25-observations.csv"})

    @app.get("/reader-characteristics.csv")
    def reader_characteristics():
        if g.dataset != "LNDb":
            abort(404, description="This dataset has no LNDb reader-characteristics table.")
        selected, _ = selection()
        output = io.StringIO(newline="")
        columns = ["LNDbID", "RadID", "FindingID", "calcification", "internalStructure",
                   "lobulation", "malignancy", "margin", "sphericity", "spiculation", "subtlety"]
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for patient in selected:
            for row in patient["lndb_characteristics"]:
                writer.writerow({key: "'" + val if isinstance(val, str) and val.lstrip().startswith(
                    ("=", "+", "-", "@")) else val for key, val in row.items() if key in columns})
        return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=LNDb-unlinked-reader-characteristics.csv"})

    @app.get("/cstl-assets.csv")
    def cstl_export():
        if g.dataset != "CSTL":
            abort(404, description="This dataset has no CSTL image manifest.")
        selected, _ = selection()
        columns = ["case_id", "kind", "scan", "name", "filename_slice", "variant", "split", "class_code",
                   "file", "xml", "yolo", "legacy_splits", "label_formats_agree"]
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for patient in selected:
            for asset in patient["cstl_assets"]:
                writer.writerow({key: patient["id"] if key == "case_id" else asset[key] for key in columns})
        return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=CSTL-task-image-manifest.csv"})

    def get_cstl_asset(pid, asset_index):
        patient = lookups[g.dataset].get(pid)
        if g.dataset != "CSTL" or patient is None or not 0 <= asset_index < len(patient["cstl_assets"]):
            abort(404, description="CSTL case image not found.")
        return patient["cstl_assets"][asset_index]

    @app.get("/api/patients/<pid>/cstl-assets/<int:asset_index>.png")
    def cstl_image(pid, asset_index):
        from cstl import render_asset
        asset = get_cstl_asset(pid, asset_index)
        boxes = request.args.get("boxes", "1")
        if boxes not in {"0", "1"}:
            abort(400, description="Invalid annotation toggle.")
        return Response(render_asset(g.root, asset, boxes == "1"), mimetype="image/png",
                        headers={"X-Pixel-Units": "8-bit display; not HU"})

    @app.get("/api/patients/<pid>/cstl-assets/<int:asset_index>/<kind>")
    def cstl_asset_file(pid, asset_index, kind):
        asset = get_cstl_asset(pid, asset_index)
        if kind not in {"bmp", "xml", "yolo"}:
            abort(400, description="Invalid CSTL image sidecar type.")
        relative = asset["file" if kind == "bmp" else kind]
        if relative is None:
            abort(404, description="This image has no annotation file of that type.")
        path = safe_path(g.root, relative)
        return send_file(path, as_attachment=True, download_name=path.name)

    @app.get("/api/patients/<pid>/cstl-masks/<int:mask_index>/header")
    def cstl_mask_header(pid, mask_index):
        patient = lookups[g.dataset].get(pid)
        if g.dataset != "CSTL" or patient is None or not 0 <= mask_index < len(patient["cstl_masks"]):
            abort(404, description="CSTL lung-mask header not found.")
        mask = patient["cstl_masks"][mask_index]
        with zipfile.ZipFile(safe_path(g.root, mask["archive"])) as archive:
            content = archive.read(mask["header_member"])
        return Response(content, mimetype="text/plain; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{Path(mask["header_member"]).name}"'})

    @app.get("/api/patients/<pid>/nodules/<int:observation_index>/block")
    def nodule_block(pid, observation_index):
        patient = lookups[g.dataset].get(pid)
        if patient is None or g.dataset != "LUNA25":
            abort(404, description="LUNA25 nodule block not found for this case.")
        observations = patient["luna25_observations"]
        if not 0 <= observation_index < len(observations):
            abort(404, description="Nodule-observation index is out of range.")
        kind = request.args.get("kind", "image")
        if kind not in {"image", "metadata"}:
            abort(400, description="Invalid nodule-block file type.")
        relative = observations[observation_index]["block_file" if kind == "image" else "block_metadata_file"]
        if relative is None:
            abort(404, description="No local nodule-block file is available for this observation.")
        path = safe_path(g.root, relative)
        return send_file(path, as_attachment=True, download_name=path.name)

    @app.get("/api/patients/<pid>/record")
    def patient_record(pid):
        patient = lookups[g.dataset].get(pid)
        if patient is None:
            abort(404, description="Case not found.")
        annotations, warnings = review_annotations(g.root, patient)
        return jsonify(dataset=g.dataset, patient=patient, annotations=annotations, warnings=warnings)

    @app.get("/api/digital-caliper/<pid>/result")
    def digital_caliper_result(pid):
        if pid != DIGITAL_CALIPER_CASE_ID:
            abort(404, description="No digital-caliper result is available for this case.")
        result_path = Path(app.config["DIGITAL_CALIPER_DIRECTORY"]) / "result.csv"
        if not result_path.is_file():
            abort(404, description="Digital-caliper result file not found.")
        with result_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != ["item", "value"]:
                abort(500, description="Invalid digital-caliper CSV format.")
            rows = {}
            allowed = {*(f"c{i}" for i in range(1, 6)), "nn", "result"}
            for row in reader:
                key = (row.get("item") or "").strip()
                value = (row.get("value") or "").strip()
                if key not in allowed or key in rows or not value:
                    abort(500, description="Invalid digital-caliper CSV content.")
                rows[key] = value
        if rows.keys() != allowed:
            abort(500, description="Digital-caliper CSV is missing a required field.")

        data = {}
        for key in (*[f"c{i}" for i in range(1, 6)], "nn"):
            try:
                value = float(rows[key])
            except ValueError:
                abort(500, description=f"Digital-caliper field {key} is not a valid number.")
            if not math.isfinite(value):
                abort(500, description=f"Digital-caliper field {key} is not finite.")
            data[key] = value
        result = rows["result"].lower()
        if result not in {"malignant", "benign"}:
            abort(500, description="Digital-caliper result must be malignant or benign.")
        data["result"] = result
        return jsonify(data)

    @app.get("/api/digital-caliper/<pid>/3d-view/frame_<frame>.png")
    def digital_caliper_image(pid, frame):
        if (
            pid != DIGITAL_CALIPER_CASE_ID
            or len(frame) != 3
            or not frame.isascii()
            or not frame.isdigit()
        ):
            abort(404, description="No 3D digital-caliper plot is available for this case.")
        frame_number = int(frame)
        if not 1 <= frame_number <= 16:
            abort(404, description="No 3D digital-caliper plot is available for this case.")
        image_path = (
            Path(app.config["DIGITAL_CALIPER_DIRECTORY"])
            / "3d_view"
            / f"frame_{frame_number:03d}.png"
        )
        if not image_path.is_file():
            abort(404, description="3D digital-caliper plot not found.")
        return send_file(image_path, mimetype="image/png", conditional=True)

    @app.get("/api/patients/<pid>/masks/<int:mask_index>/<kind>")
    def lndb_mask(pid, mask_index, kind):
        patient = lookups[g.dataset].get(pid)
        if g.dataset != "LNDb" or patient is None or not 0 <= mask_index < len(patient["lndb_masks"]):
            abort(404, description="Reader mask not found for this LNDb case.")
        if kind not in {"header", "raw"}:
            abort(400, description="Invalid mask file type.")
        mask = patient["lndb_masks"][mask_index]
        relative = mask["file" if kind == "header" else "raw_file"]
        if relative is None:
            abort(404, description="No paired RAW file is available for this reader mask.")
        path = safe_path(g.root, relative)
        return send_file(path, as_attachment=True, download_name=path.name)

    @app.get("/api/patients/<pid>/series/<uid>/files/<int:file_index>")
    def series_file(pid, uid, file_index):
        _, series = get_series(pid, uid)
        if series.get("format") in {"seg", "nifti", "crop"}:
            if file_index != 0:
                abort(404, description="File index is out of range.")
            if series["format"] == "seg":
                path = safe_path(g.root, series["file"])
                if request.args.get("download") == "1":
                    return send_file(path, as_attachment=True, download_name=path.name)
                return Response(pydicom.dcmread(path, stop_before_pixels=True).to_json(), mimetype="application/json")
            if request.args.get("download") == "1":
                abort(404, description="This volume is available for preview only.")
            return jsonify(series)
        if series.get("format") in {"mha", "mhd"}:
            files = series.get("source_files", [series["file"]])
            if not 0 <= file_index < len(files):
                abort(404, description="Volume source-file index is out of range.")
            path = safe_path(g.root, files[file_index])
            if request.args.get("download") == "1":
                return send_file(path, as_attachment=True, download_name=path.name)
            if file_index:
                return jsonify(file=files[file_index], bytes=path.stat().st_size, role="MHD paired RAW voxel data")
            from metaimage import volume_header
            return jsonify(series_uid=uid, file=series["file"], **volume_header(str(g.root), series["file"]))
        folder = safe_path(g.root, series["folder"])
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".dcm", ".dicom"})
        if not 0 <= file_index < len(files):
            abort(404, description="File index is out of range.")
        path = safe_path(g.root, files[file_index].relative_to(g.root))
        if request.args.get("download") == "1":
            return send_file(path, as_attachment=True, download_name=path.name)
        header = pydicom.dcmread(path, stop_before_pixels=True)
        return Response(header.to_json(), mimetype="application/json")

    @app.get("/api/patients/<pid>/xml/<int:file_index>")
    def xml_file(pid, file_index):
        patient = lookups[g.dataset].get(pid)
        if patient is None:
            abort(404, description="Case not found.")
        files = xml_sources(patient)
        if not 0 <= file_index < len(files):
            abort(404, description="XML file index is out of range.")
        if g.dataset == "lung_pet_ct_dx":
            return send_file(safe_path(g.root, files[file_index]), as_attachment=True)
        with zipfile.ZipFile(g.root / "LIDC-XML-only.zip") as archive:
            data = archive.read(files[file_index])
        return Response(data, mimetype="application/xml",
                        headers={"Content-Disposition": f'attachment; filename="{Path(files[file_index]).name}"'})

    @app.get("/health")
    def health():
        return jsonify(status="ok", patients=len(g.catalog["patients"]),
                       datasets={k: len(c["patients"]) for k, c in catalogs.items()})

    @app.get("/sources/<int:file_index>")
    def source_document(file_index):
        documents = g.catalog["documents"]
        if not 0 <= file_index < len(documents):
            abort(404, description="Source file not found for this dataset.")
        path = safe_path(g.root, documents[file_index])
        return send_file(path, as_attachment=True, download_name=path.name)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=HERE.parent / "datasets")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reindex", action="store_true", help="Rebuild local metadata catalog")
    parser.add_argument("--index-only", action="store_true", help="Build catalog and exit")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    app = create_app(args.data_root, reindex=args.reindex)
    if args.index_only:
        for key, catalog in app.config["CATALOGS"].items():
            data = summarize(catalog["patients"])
            logging.info("%s ready: %d patients, %d CT series, %d PET series",
                         key, data["total"], data["ct_series"], data["pet_series"])
        return
    from waitress import serve
    logging.info("Open http://127.0.0.1:%d (local access only)", args.port)
    serve(app, host="127.0.0.1", port=args.port, threads=4)


if __name__ == "__main__":
    main()
