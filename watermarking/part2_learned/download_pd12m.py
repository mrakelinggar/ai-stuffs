"""Download a small, fixed subset of PD12M for training and testing the Part 2 watermark network.

PD12M (https://huggingface.co/datasets/Spawning/PD12M) is a set of 12.4 million images labelled
CC0 or Public Domain Mark. Its list of images (the metadata) is split into 125 Parquet files of
about 19 MB / 100,000 rows each. We read only the first one, pick colour-photo rows, and download
just the images we need.

Each image is shrunk on arrival so its short side is 512 px (shape kept, never enlarged) and saved
as JPEG quality 95. The full-size original is never written to disk.

    uv run python -m part2_learned.download_pd12m                       # 25,000 images
    uv run python -m part2_learned.download_pd12m --n 300 --n-val 20 --n-test 20   # quick test

Images go to data/pd12m/images/<id>.jpg (git-ignored). The list of saved image IDs, with each one's
split (train / val / test), goes to part2_learned/pd12m_ids.csv (committed), so anyone can rebuild
the same set.
Rerunning skips images that are already on disk.
"""
import argparse
import csv
import io
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pd12m"
IDS_CSV = Path(__file__).with_name("pd12m_ids.csv")
SHARD_URL = "https://huggingface.co/datasets/Spawning/PD12M/resolve/main/metadata/pd12m.000.parquet"

SHORT_SIDE = 512          # stored size; training takes random 256x256 crops from these
MAX_ASPECT = 2.0          # skip panoramas and very tall scans
JPEG_QUALITY = 95         # the originals are JPEGs already; 95 adds very little extra damage
SOURCES = {"Wikimedia Commons", "iNaturalist"}   # mostly photos; museum sources are mostly artworks
LICENCES = {"https://creativecommons.org/publicdomain/zero/1.0/",
            "https://creativecommons.org/publicdomain/mark/1.0/"}
# Wikimedia Commons also holds many scans of artworks and documents. Each row has a caption written
# by an AI captioning model ("The image shows a painting of ..."); we drop rows whose caption names
# a non-photo, plus black-and-white photos, so the set is colour photos. Checked by eye on a sample.
NOT_PHOTO = re.compile(
    r"\b(painting|drawing|engraving|etching|lithograph|illustration|print|sketch|map|envelope|stamps?|"
    r"banknote|coin|medal|stained glass|book|paper|document|text|manuscript|poster|postcard|"
    r"black and white|old photo|sepia|cartoon|diagram|logo)\b", re.IGNORECASE)
MAX_PIXELS = 40_000_000   # skip huge scans: slow to download and decode, rare (~4% of a sample)
SEED = 0


def candidates() -> list[dict]:
    """Rows from the first metadata file that fit our rules, shuffled in a fixed order."""
    shard = DATA / "meta" / "pd12m.000.parquet"
    if not shard.exists():
        shard.parent.mkdir(parents=True, exist_ok=True)
        print("downloading the image list (about 19 MB) ...")
        urllib.request.urlretrieve(SHARD_URL, shard)
    rows = pq.read_table(shard).to_pylist()
    keep = [r for r in rows
            if r["source"] in SOURCES and r["license"] in LICENCES and r["mime_type"] == "image/jpeg"
            and min(r["width"], r["height"]) >= SHORT_SIDE
            and max(r["width"], r["height"]) / min(r["width"], r["height"]) <= MAX_ASPECT
            and r["width"] * r["height"] <= MAX_PIXELS
            and not NOT_PHOTO.search(r["caption"] or "")]
    keep.sort(key=lambda r: r["id"])           # same order on every machine, then a seeded shuffle
    random.Random(SEED).shuffle(keep)
    print(f"{len(keep):,} of {len(rows):,} rows fit the rules")
    return keep


def fetch(row: dict, out: Path) -> bool:
    """Download one image, shrink it so the short side is 512 px, save it. False if anything fails."""
    if out.exists():
        return True
    try:
        with urllib.request.urlopen(row["url"], timeout=60) as resp:
            raw = resp.read()
        img = Image.open(io.BytesIO(raw))
        scale = SHORT_SIDE / min(img.size)
        size = (round(img.width * scale), round(img.height * scale))
        img.draft("RGB", size)                 # lets the JPEG decoder skip detail we'll throw away
        img = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, quality=JPEG_QUALITY)
        return True
    except Exception as e:                    # dead links, broken files: skip and take the next row
        print(f"  skipped {row['id']}: {type(e).__name__}")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=25_000, help="total images to keep")
    ap.add_argument("--n-val", type=int, default=1_000, help="of which, validation (checked during training)")
    ap.add_argument("--n-test", type=int, default=1_000, help="of which, held out for the final scorecard")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = ap.parse_args()

    rows = candidates()
    saved, next_row = set(), 0
    with ThreadPoolExecutor(args.workers) as ex:
        while len(saved) < args.n:                 # top up until N succeed (some links fail)
            batch = rows[next_row: next_row + args.n - len(saved)]
            if not batch:
                raise SystemExit(f"only {len(saved):,} images available; lower --n")
            next_row += len(batch)
            jobs = {ex.submit(fetch, r, DATA / "images" / f"{r['id']}.jpg"): r["id"] for r in batch}
            for job in as_completed(jobs):
                if job.result():
                    saved.add(jobs[job])
            print(f"  {len(saved):,} / {args.n:,} saved")

    # Split by position in the shuffled list (not download order), so it's the same on every run.
    kept = [r for r in rows[:next_row] if r["id"] in saved]
    splits = ["test"] * args.n_test + ["val"] * args.n_val + ["train"] * (args.n - args.n_test - args.n_val)
    with open(IDS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "source", "license", "orig_width", "orig_height", "url"])
        for r, split in zip(kept, splits):
            w.writerow([r["id"], split, r["source"], r["license"], r["width"], r["height"], r["url"]])
    print("wrote", IDS_CSV.relative_to(ROOT))


if __name__ == "__main__":
    main()
