"""Rearrange only known CSTL release packages without modifying their contents."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


PACKAGES = {
    "class_dataset": Path("classification") / "class_dataset",
    "1.25mm_2D_detection": Path("detection_2d") / "1.25mm_2D_detection",
    **{f"1.25mm_3D_detection_mhd_{i}": Path("detection_3d") / "1.25mm" / f"1.25mm_3D_detection_mhd_{i}"
       for i in range(4)},
    **{f"5mm_3D_detection_mhd{i}": Path("detection_3d") / "5mm" / f"5mm_3D_detection_mhd{i}"
       for i in range(4)},
}


def inventory(path):
    return {str(p.relative_to(path)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(path.rglob("*")) if p.is_file()} if path.is_dir() else {
                path.name: [path.stat().st_size, path.stat().st_mtime_ns]}


def organize(root, apply=False):
    root = Path(root).resolve()
    source = root / "data" / "12582356"
    manifest = root / "organization_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["status"] == "complete":
            for item in previous["moves"]:
                target = root / item["to"]
                if inventory(target) != item["files"]:
                    raise ValueError(f"Organized package changed: {target}")
            return previous
        raise ValueError("An incomplete organization manifest exists; inspect it before moving more files.")
    moves = []
    for name, destination in PACKAGES.items():
        for original, target in ((source / name, root / destination),
                                 (source / (name + ".zip"), root / "archives" / (name + ".zip"))):
            if not original.exists() or target.exists():
                raise ValueError(f"Source missing or destination already exists: {original} -> {target}")
            moves.append({"from": str(original.relative_to(root)), "to": str(target.relative_to(root)),
                          "files": inventory(original)})
    expected = {Path(item["from"]).name for item in moves}
    if {p.name for p in source.iterdir()} != expected:
        raise ValueError("Unexpected files in the source package directory; no files moved.")
    result = {"status": "planned", "created_at": datetime.now(timezone.utc).isoformat(),
              "source": "https://zenodo.org/records/12582356",
              "verification": "Relative file names, byte sizes and modification times preserved; no content rewritten.",
              "moves": moves}
    if not apply:
        return result
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in moves:
        original, target = root / item["from"], root / item["to"]
        target.parent.mkdir(parents=True, exist_ok=True)
        original.rename(target)
        if inventory(target) != item["files"]:
            raise ValueError(f"Post-move inventory mismatch: {target}; inspect organization_manifest.json")
        item["completed"] = True
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["status"] = "complete"
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    source.rmdir()
    source.parent.rmdir()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "datasets" / "12582356")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    result = organize(args.root, args.apply)
    for item in result["moves"]:
        print(f"{item['from']} -> {item['to']} ({len(item['files'])} files)")
    print(result["status"], "- originals retained; nested lung-mask ZIP is not expanded.")


if __name__ == "__main__":
    main()
