# /// script
# requires-python = ">=3.10"
# dependencies = ["nibabel", "numpy", "pandas"]
# ///
"""Collect every ANALYZE scan into one folder, from normal folders or .zip files.

Scans are copied unchanged as C001_MPR1.img + C001_MPR1.hdr (or C001_1, C001_2, ...).
Originals are not changed. Keep each .img together with its .hdr.
The input can be a folder, a .zip, or a folder that contains .zip files.

Usage:  uv run extract_images.py "path/to/Thesis.zip" "path/to/images"
"""
import hashlib
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np
import pandas as pd


def find_scans(source, parents):
    """Yield (folder names, file name, label, function that returns a readable .img path)."""
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            folders = parents + path.relative_to(source).parts[:-1]
            if path.name.startswith("._") or not path.is_file():
                continue
            if path.suffix.lower() == ".img":
                yield folders, path.stem, str(path), lambda tmp, p=path: p
            elif path.suffix.lower() == ".zip":
                yield from find_in_zip(path, folders + (path.stem,), str(path))
    else:
        yield from find_in_zip(source, parents, str(source))


def find_in_zip(zip_path, parents, label):
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        def broken(tmp):
            raise zipfile.BadZipFile("this .zip is damaged or incomplete")
        yield parents, Path(label).stem, label, broken
        return
    with archive:
        by_name = {n.lower(): n for n in archive.namelist()}
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if "__MACOSX" in path.parts or path.name.startswith("._"):
                continue
            folders = parents + path.parts[:-1]
            where = f"{label} > {name}"
            if path.suffix.lower() == ".img":
                def unpack(tmp, name=name):           # unpack only this one scan
                    hdr = by_name.get(name[:-4].lower() + ".hdr")
                    if hdr is None:
                        raise FileNotFoundError("no matching .hdr file")
                    for member, out in ((name, "scan.img"), (hdr, "scan.hdr")):
                        with archive.open(member) as a, open(Path(tmp) / out, "wb") as b:
                            shutil.copyfileobj(a, b)
                    return Path(tmp) / "scan.img"
                yield folders, path.stem, where, unpack
            elif path.suffix.lower() == ".zip":       # a zip inside the zip
                with tempfile.TemporaryDirectory() as tmp:
                    inner = Path(tmp) / "inner.zip"
                    with archive.open(name) as a, open(inner, "wb") as b:
                        shutil.copyfileobj(a, b)
                    yield from find_in_zip(inner, folders + (path.stem,), where)


def tidy(folders):
    """Drop ANALYZE folders and doubled names such as C001/C001."""
    clean = []
    for f in folders:
        if f.lower() != "analyze" and (not clean or f.lower() != clean[-1].lower()):
            clean.append(f)
    return clean


def person_and_scan(folders, shared):
    """('Thesis', 'C001', 'MPR1') -> ('C001', 'MPR1');  ('Thesis', 'C001') -> ('C001', '')"""
    for i, f in enumerate(folders):                   # a folder named like C001
        if re.fullmatch(r"[A-Z]{1,2}[-_ ]?\d{2,}", f, re.I) and not f.lower().startswith("mp"):
            return f, "-".join(folders[i + 1:]).replace("_", "-")
    rest = folders[shared:] or folders[-1:]           # otherwise skip folders all scans share
    return rest[0], "-".join(rest[1:]).replace("_", "-")


def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: uv run extract_images.py "path/to/Thesis" "path/to/images"')
    source, dest = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    if not source.exists():
        sys.exit(f"Not found: {source}\nCheck the first path.")
    if source.is_file() and source.suffix.lower() != ".zip":
        sys.exit(f"The first path must be a folder or a .zip file: {source}")
    if dest == source or source in dest.parents:
        sys.exit("Choose an output folder outside the input folder.")
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"The output folder is not empty: {dest}\nChoose a new folder name.")
    dest.mkdir(parents=True, exist_ok=True)

    top = (source.stem if source.is_file() else source.name,)
    layouts = [tidy(folders) for folders, *_ in find_scans(source, top)]
    if not layouts:
        sys.exit(f"No scans (.img files) found in {source}")
    shared = 0
    while all(len(f) > shared for f in layouts) and len({f[shared].lower() for f in layouts}) == 1:
        shared += 1

    rows, used, seen, counter = [], set(), set(), {}
    for n, (folders, stem, label, get) in enumerate(find_scans(source, top), 1):
        person, scan = person_and_scan(tidy(folders), shared)
        row = {"person": person, "scan": scan, "file": "", "shape": "",
               "original": label, "error": ""}
        with tempfile.TemporaryDirectory() as tmp:
            try:
                img_path = get(tmp)
                hdr_path = next((p for p in (img_path.with_suffix(".hdr"),
                                             img_path.with_suffix(".HDR")) if p.exists()), None)
                if hdr_path is None:
                    raise FileNotFoundError("no matching .hdr file")
                image = nib.load(hdr_path)            # check that the scan really opens
                data = np.asanyarray(image.dataobj)
                key = (person.lower(), scan.lower(), hashlib.sha256(data.tobytes()).hexdigest())
                row["shape"] = "x".join(map(str, data.squeeze().shape))
                del data, image
            except Exception as e:                    # one bad file must not stop the rest
                key, img_path = None, None
                row["error"] = f"{type(e).__name__}: {e}"
            if key and key in seen:                   # e.g. both zipped and unzipped
                print(f"[{n}] {person} {scan}: same scan again, skipped")
                continue
            if not scan:                              # several images in one person's folder
                counter[person.lower()] = counter.get(person.lower(), 0) + 1
                row["scan"] = scan = str(counter[person.lower()])
            name, extra = f"{person}_{scan}", 2
            while name.lower() in used:
                name, extra = f"{person}_{scan}-{extra}", extra + 1
            used.add(name.lower())
            if img_path:
                seen.add(key)
                shutil.copyfile(img_path, dest / f"{name}.img")
                shutil.copyfile(hdr_path, dest / f"{name}.hdr")
                row["file"] = f"{name}.img"
        rows.append(row)
        print(f"[{n}] {name}: {row['error'] or 'ok'}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(dest / "images.csv", index=False)
    ok, bad = table[table["error"] == ""], table[table["error"] != ""]
    print(f"\n{len(ok)} scans saved from {ok['person'].nunique()} people, {len(bad)} failed.")
    print("Scans per person:", ok["person"].value_counts().value_counts().to_dict(),
          "(scans: number of people)")
    print("Example:", ok["original"].iloc[0] if len(ok) else "-", "->",
          ok["file"].iloc[0] if len(ok) else "-")
    for reason, count in bad["error"].str.split(":").str[0].value_counts().items():
        print(f"Failed, {reason}: {count}, e.g. {bad.loc[bad['error'].str.startswith(reason), 'original'].iloc[0]}")


if __name__ == "__main__":
    main()
