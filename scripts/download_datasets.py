#!/usr/bin/env python3
"""
Download and verify the real-world benchmark datasets for:
  "Learning When to Trust: Calibrated Failure Prediction for Vanishing-Point
   Camera Orientation and Horizon Estimation from a Single Image"

Datasets:
  1. York Urban Database (YorkUrbanDB): 102 calibrated urban images with ground-truth
     3D orthogonal Manhattan vanishing points & camera rotation matrices.
  2. LaMAR2k (ETH Zurich / GeoCalib ECCV 2024): 2,000 real AR smartphone/HoloLens
     indoor & outdoor images with ground-truth camera intrinsics & gravity vectors.
  3. MegaDepth2k (ETH Zurich / GeoCalib ECCV 2024): 2,000 in-the-wild SfM outdoor
     images with ground-truth camera intrinsics & gravity vectors (same Flickr-SfM
     paradigm as Horizon Lines in the Wild, HLW).
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
import zipfile
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

ETH_BASE = "https://cvg-data.inf.ethz.ch/GeoCalib_ECCV2024"

YORK_PAGE_URLS = [
    "https://www.elderlab.yorku.ca/resources/york-urban-line-segment-database-yorkurbandb/",
    "https://www.elderlab.yorku.ca/resources/york-urban-line-segment-database/",
    "https://www.elderlab.yorku.ca/YorkUrbanDB/",
]

YORK_DIRECT_CANDIDATES = [
    "https://www.elderlab.yorku.ca/YorkUrbanDB/YorkUrbanDB.zip",
    "https://www.dropbox.com/sh/qgsh2audfi8aajd/AAAQrKM0wLe_LepwlC1rzFMxa/YorkUrbanDB.zip?dl=1",
]


def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> bool:
    """Stream-download a URL to dest with progress printing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if status >= 400:
                print(f"  [WARN] HTTP {status} for {url}")
                return False
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            last_pct = -5
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = int(100 * downloaded / total_bytes)
                        if pct >= last_pct + 10:
                            print(
                                f"  ... {pct:3d}% ({downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB)",
                                flush=True,
                            )
                            last_pct = pct
            if downloaded < 10_000:
                print(f"  [WARN] Downloaded file too small ({downloaded} bytes) from {url}")
                tmp.unlink(missing_ok=True)
                return False
            tmp.rename(dest)
            print(f"  [OK] Saved {dest.name} ({downloaded / 1e6:.1f} MB)")
            return True
    except Exception as exc:
        print(f"  [WARN] Failed {url}: {exc}")
        tmp.unlink(missing_ok=True)
        return False


def is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting {zip_path.name} -> {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"  [OK] Extracted {zip_path.name}")


def discover_york_urls() -> list[str]:
    urls: list[str] = []
    for page in YORK_PAGE_URLS:
        try:
            req = urllib.request.Request(
                page, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            matches = re.findall(
                r'https?://[^\s"\'<>]+?YorkUrbanDB[^\s"\'<>]*?\.zip',
                html,
                flags=re.IGNORECASE,
            )
            for m in matches:
                if m not in urls:
                    urls.append(m)
        except Exception:
            continue
    for cand in YORK_DIRECT_CANDIDATES:
        if cand not in urls:
            urls.append(cand)
    return urls


def fetch_york(data_root: Path, keep_zip: bool = False) -> bool:
    target_dir = data_root / "york_urban"
    if target_dir.exists() and list(target_dir.rglob("*.jpg")):
        n_imgs = len(list(target_dir.rglob("*.jpg")))
        print(f"[SKIP] YorkUrbanDB already present ({n_imgs} jpgs in {target_dir})")
        return True

    zip_path = data_root / "YorkUrbanDB.zip"
    if not is_valid_zip(zip_path):
        print("[1/3] Downloading York Urban Database (YorkUrbanDB)...")
        urls = discover_york_urls()
        success = False
        for u in urls:
            print(f"  Trying: {u}")
            if download_file(u, zip_path) and is_valid_zip(zip_path):
                success = True
                break
            zip_path.unlink(missing_ok=True)
        if not success:
            print("[ERROR] Could not download YorkUrbanDB.zip from any source.")
            return False

    extract_zip(zip_path, target_dir)
    if not keep_zip:
        zip_path.unlink(missing_ok=True)
    n_imgs = len(list(target_dir.rglob("*.jpg")))
    print(f"[DONE] YorkUrbanDB ready: {n_imgs} images")
    return n_imgs > 0


def fetch_eth_dataset(name: str, data_root: Path, keep_zip: bool = False) -> bool:
    target_dir = data_root / name
    existing_imgs = list(target_dir.rglob("*.jpg")) + list(target_dir.rglob("*.png"))
    if target_dir.exists() and len(existing_imgs) > 100:
        print(f"[SKIP] {name} already present ({len(existing_imgs)} images in {target_dir})")
        return True

    zip_path = data_root / f"{name}.zip"
    url = f"{ETH_BASE}/{name}.zip"
    if not is_valid_zip(zip_path):
        print(f"Downloading {name} from {url} ...")
        if not download_file(url, zip_path) or not is_valid_zip(zip_path):
            print(f"[ERROR] Failed to download valid {name}.zip")
            zip_path.unlink(missing_ok=True)
            return False

    extract_zip(zip_path, data_root)
    # Handle cases where zip extracts into data_root/<name> or data_root directly
    if not target_dir.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
    if not keep_zip:
        zip_path.unlink(missing_ok=True)
    imgs = list(target_dir.rglob("*.jpg")) + list(target_dir.rglob("*.png"))
    print(f"[DONE] {name} ready: {len(imgs)} images")
    return len(imgs) > 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download CVP benchmark datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["york_urban", "lamar2k", "megadepth2k"],
        choices=["york_urban", "lamar2k", "megadepth2k"],
        help="Which datasets to download.",
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    args.data_root.mkdir(parents=True, exist_ok=True)
    ok = True
    for ds in args.datasets:
        if ds == "york_urban":
            ok = fetch_york(args.data_root, keep_zip=args.keep_zip) and ok
        else:
            ok = fetch_eth_dataset(ds, args.data_root, keep_zip=args.keep_zip) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
