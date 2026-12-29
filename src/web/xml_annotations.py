from functools import lru_cache
import logging
from pathlib import Path
import xml.etree.ElementTree as ET


LOG = logging.getLogger(__name__)


@lru_cache(maxsize=24)
def annotation_map(root, pid):
    directory = (Path(root) / "Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020"
                 / "Annotation" / pid)
    result, warnings = {}, []
    for path in sorted(directory.glob("*.xml")):
        try:
            annotation = ET.parse(path).getroot()
            size = (int(annotation.findtext("size/width")),
                    int(annotation.findtext("size/height")))
            if min(size) < 1:
                raise ValueError("Invalid annotation image dimensions")
            boxes = []
            for item in annotation.findall("object"):
                box = [int(item.findtext(f"bndbox/{key}"))
                       for key in ("xmin", "ymin", "xmax", "ymax")]
                if not (1 <= box[0] <= box[2] <= size[0]
                        and 1 <= box[1] <= box[3] <= size[1]):
                    raise ValueError("Bounding box outside annotation image")
                boxes.append({"label": item.findtext("name", ""), "box": box})
            result[path.stem] = {"size": size, "boxes": boxes}
        except (ET.ParseError, ValueError, TypeError) as exc:
            message = f"{path.name}: invalid annotation; tumor boxes from this file were excluded ({exc})."
            LOG.warning("%s: invalid annotation %s: %s", pid, path.name, exc)
            warnings.append(message)
    return result, warnings
