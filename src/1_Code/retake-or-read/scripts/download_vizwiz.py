#!/usr/bin/env python3
"""Download the VizWiz Image Quality Issues files this project uses (SRS DR-01).

Standard library only, so it runs before anything is installed.

    python scripts/download_vizwiz.py                      # labels, training and validation photos
    python scripts/download_vizwiz.py --only annotations   # labels only (small)
    python scripts/download_vizwiz.py --dest /data/vizwiz --delete-zips

The result is the layout that config/experiment.yaml expects:

    data/vizwiz/annotations/train.json
    data/vizwiz/annotations/val.json
    data/vizwiz/train/VizWiz_train_00000000.jpg ...
    data/vizwiz/val/VizWiz_val_00000000.jpg ...

The official test split is not downloaded: its labels are withheld, so the project
cannot use it. An interrupted download resumes where it stopped. Zip files already in
<dest>/zips are reused, so files fetched by other means can be put there.

Source: https://vizwiz.org/tasks-and-datasets/image-quality-issues/
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://vizwiz.cs.colorado.edu/VizWiz_final"
SOURCES = {
    "annotations": f"{BASE}/image_quality/annotations.zip",
    "train": f"{BASE}/images/train.zip",
    "val": f"{BASE}/images/val.zip",
}
EXPECTED_IMAGES = {"train": 23_431, "val": 7_750}  # SRS DR-01
FLAW_KEYS = {"BLR", "BRT", "DRK", "FRM", "NON", "OBS", "OTH", "ROT"}
USER_AGENT = "retake-or-read-downloader/1.0"
CHUNK = 1024 * 1024


def human(size: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1000
    return f"{size:.1f} GB"


def remote_size(url: str, timeout: float = 60.0) -> int | None:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else None
    except (OSError, http.client.HTTPException, ValueError):
        return None


def download(
    url: str, target: Path, *, retries: int = 8, timeout: float = 60.0, retry_wait: float = 5.0
) -> Path:
    """Download ``url`` to ``target``, resuming a partial file. Returns ``target``."""
    if target.is_file():
        print(f"  already here: {target.name} ({human(target.stat().st_size)})")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    total = remote_size(url, timeout)
    if total is not None:
        print(f"  size: {human(total)}")
        free = shutil.disk_usage(target.parent).free
        have = partial.stat().st_size if partial.exists() else 0
        if free < (total - have) * 1.05:
            raise SystemExit(
                f"Not enough free disk space for {target.name}: need {human(total - have)}, have {human(free)}."
            )

    for attempt in range(1, retries + 1):
        have = partial.stat().st_size if partial.exists() else 0
        if total is not None and have == total:
            break
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=timeout
            ) as response:
                resumed = response.status == 206
                if have and not resumed:
                    have = 0  # the server ignored the range: start again
                if total is None:
                    length = response.headers.get("Content-Length")
                    total = (int(length) + have) if length else None
                last_report = 0.0
                with open(partial, "ab" if resumed else "wb") as handle:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        handle.write(block)
                        have += len(block)
                        now = time.monotonic()
                        if now - last_report > 2.0:
                            last_report = now
                            share = f" of {human(total)} ({100 * have / total:.0f}%)" if total else ""
                            print(
                                f"\r  {target.name}: {human(have)}{share}   ",
                                end="",
                                file=sys.stderr,
                                flush=True,
                            )
            print(file=sys.stderr)
            if total is None or have == total:
                break
            print(f"  connection closed early at {human(have)}; resuming", file=sys.stderr)
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 416 and have:
                break  # nothing left to fetch: the partial file is already complete
            print(f"\n  attempt {attempt} of {retries} failed: {error!r}", file=sys.stderr)
            if attempt == retries:
                raise SystemExit(
                    f"Could not download {url}.\nDownload it another way and put it at {target}, then run this script again."
                ) from None
            time.sleep(min(60.0, retry_wait * attempt))
    size = partial.stat().st_size
    if total is not None and size != total:
        raise SystemExit(
            f"{target.name} is incomplete: {human(size)} of {human(total)}. Run the script again to resume."
        )
    partial.replace(target)
    return target


def looks_like_labels(records: object) -> bool:
    return (
        isinstance(records, list)
        and bool(records)
        and isinstance(records[0], dict)
        and isinstance(records[0].get("image"), str)
        and isinstance(records[0].get("flaws"), dict)
        and set(records[0]["flaws"]) >= FLAW_KEYS
        and "unrecognizable" in records[0]
    )


def extract_annotations(archive: Path, out_dir: Path) -> dict[str, int]:
    """Write train.json and val.json. Their place inside the zip does not matter."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with zipfile.ZipFile(archive) as bundle:
        for split in ("train", "val"):
            members = [
                m for m in bundle.infolist() if not m.is_dir() and Path(m.filename).name == f"{split}.json"
            ]
            chosen = None
            for member in members:
                if member.file_size > 200 * 1024 * 1024:
                    continue
                try:
                    records = json.loads(bundle.read(member))
                except (ValueError, UnicodeDecodeError):
                    continue
                if looks_like_labels(records):
                    chosen = (member, records)
                    break
            if chosen is None:
                raise SystemExit(f"{archive.name} holds no {split}.json with image quality votes.")
            member, records = chosen
            (out_dir / f"{split}.json").write_bytes(bundle.read(member))
            counts[split] = len(records)
            print(f"  {split}.json: {len(records):,} labelled photos (from {member.filename})")
    return counts


def extract_images(archive: Path, out_dir: Path, split: str) -> int:
    """Extract the photos of one split into one flat folder.

    Only names of the form VizWiz_<split>_<8 digits>.jpg are written, by base name, so
    nothing in the archive can place a file outside ``out_dir``.
    """
    pattern = re.compile(rf"VizWiz_{split}_\d{{8}}\.jpg")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = present = 0
    with zipfile.ZipFile(archive) as bundle:
        members = [
            m for m in bundle.infolist() if not m.is_dir() and pattern.fullmatch(Path(m.filename).name)
        ]
        for index, member in enumerate(members, 1):
            target = out_dir / Path(member.filename).name
            if target.is_file() and target.stat().st_size == member.file_size:
                present += 1
            else:
                temporary = target.with_name(target.name + ".tmp")
                with bundle.open(member) as source, open(temporary, "wb") as handle:
                    shutil.copyfileobj(source, handle, CHUNK)
                temporary.replace(target)
                written += 1
            if index % 1000 == 0 or index == len(members):
                print(
                    f"\r  {split}: {index:,} of {len(members):,} photos   ",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
    print(file=sys.stderr)
    print(f"  {split}: {written:,} photos written, {present:,} already there")
    return written + present


def verify(dest: Path) -> bool:
    """Compare what is on disk with the counts in the SRS and with the label files."""
    ok = True
    for split, expected in EXPECTED_IMAGES.items():
        labels_path = dest / "annotations" / f"{split}.json"
        folder = dest / split
        labelled = None
        if labels_path.is_file():
            labelled = [record["image"] for record in json.loads(labels_path.read_text(encoding="utf-8"))]
            flag = "ok" if len(labelled) == expected else f"EXPECTED {expected:,}"
            ok &= len(labelled) == expected
            print(f"  {split} labels: {len(labelled):,}  [{flag}]")
        else:
            print(f"  {split} labels: not downloaded")
        if folder.is_dir():
            photos = {path.name for path in folder.glob("*.jpg")}
            flag = "ok" if len(photos) == expected else f"EXPECTED {expected:,}"
            ok &= len(photos) == expected
            print(f"  {split} photos: {len(photos):,}  [{flag}]")
            if labelled is not None:
                missing = [name for name in labelled if name not in photos]
                if missing:
                    ok = False
                    print(
                        f"  {split}: {len(missing):,} labelled photos have no file, for example {missing[0]}"
                    )
        else:
            print(f"  {split} photos: not downloaded")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the VizWiz Image Quality Issues labels and photos."
    )
    parser.add_argument("--dest", default="data/vizwiz", help="target folder (default: data/vizwiz)")
    parser.add_argument(
        "--only", nargs="+", choices=sorted(SOURCES), help="download only these parts (default: all three)"
    )
    parser.add_argument(
        "--delete-zips", action="store_true", help="delete each zip file after it has been extracted"
    )
    parser.add_argument("--verify-only", action="store_true", help="only check what is already in --dest")
    args = parser.parse_args(argv)

    dest = Path(args.dest)
    if not args.verify_only:
        for part in args.only or ("annotations", "train", "val"):
            print(f"{part}: {SOURCES[part]}")
            archive = download(SOURCES[part], dest / "zips" / f"{part}.zip")
            if part == "annotations":
                extract_annotations(archive, dest / "annotations")
            else:
                extract_images(archive, dest / part, part)
            if args.delete_zips:
                archive.unlink()
    print("Check:")
    complete = verify(dest)
    print(
        "Everything is in place. Next: rr manifest" if complete else "Not complete yet. See the lines above."
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
