"""Prepare AVISNet training windows. Run in the birdnet environment:
    python data_processing/prepare_mels.py

Rerun with the same output directory to resume. Train from manifest.csv, not a
glob of images: new recordings can displace old windows at the 1000-window cap.
Input is XC audio grouped into scientific-name folders. No audio is copied.
"""
import argparse
import csv
import fcntl
import json
import logging
import sqlite3
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from run_birdnet import FORMATS, ROOT, analyze, digest

from avisnet_mel import RATE, spectrogram

OPTIONS = ["--birdnet", "2.4", "--overlap", "2", "--sensitivity", "1.5",
           "--min_conf", "0.3", "--rtype", "csv", "--no-split_tables"]
LABELS = Path.home() / ".local/share/birdnet/acoustic-models/v2.4/tf/labels/en_us.txt"
SPLITS = {"train": 0.6, "validation": 0.2, "test": 0.2}


def select_windows(rows):
    """Greedy confidence-first selection; touching half-open windows are OK."""
    kept = []
    for start, end, confidence in sorted(rows, key=lambda r: (-r[2], r[0], r[1])):
        i = bisect_left(kept, (start,))
        if i and kept[i - 1][1] > start or i < len(kept) and kept[i][0] < end:
            continue
        kept.insert(i, (start, end, confidence))
    return kept


def load_image(path, size=224):
    """Runtime MobileNet RGB input, [0,1]; augment training batches only."""
    with Image.open(path) as image:
        resized = image.resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(resized.convert("RGB"), dtype=np.float32) / 255


def write_images(source, missing):
    ffmpeg = Path(sys.executable).with_name("ffmpeg")
    audio = subprocess.run([str(ffmpeg) if ffmpeg.exists() else "ffmpeg", "-nostdin",
                            "-v", "error", "-i", str(source), "-map", "0:a:0", "-ac", "1",
                            "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                           check=True, stdout=subprocess.PIPE)
    wave = np.frombuffer(audio.stdout, dtype="<f4")
    for start, target in missing:
        offset = round(start * RATE)
        clip = wave[offset:offset + 3 * RATE]
        if not len(clip) or not np.isfinite(clip).all():
            raise ValueError(f"Invalid audio at {start}s in {source}")
        # Match the fixed model input for a partial final detection.
        clip = np.pad(clip, (0, 3 * RATE - len(clip)))
        mel = spectrogram(clip)
        if mel.shape != (128, 224) or not np.isfinite(mel).all():
            raise ValueError(f"Invalid mel at {start}s in {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            Image.fromarray(np.rint(mel * 255).astype("uint8")).save(tmp, format="PNG")
        Path(tmp.name).replace(target)


def add_esc50(args, writer):
    """One centered three-second window per five-second, human-labelled clip."""
    folds = {1: "train", 2: "train", 3: "train", 4: "validation", 5: "test"}
    groups = {}
    clips = []
    candidates = defaultdict(list)
    with (args.esc50 / "meta/esc50.csv").open(newline="") as metadata:
        for row in csv.DictReader(metadata):
            if row["category"] in {"crow", "chirping_birds"}:
                continue
            source = args.esc50 / "audio" / row["filename"]
            group = "ESC50:" + row["src_file"]
            fold = int(row["fold"])
            # A few original source IDs span official folds. Keep all takes
            # together; prefer the held-out fold over moving it into training.
            groups[group] = max(groups.get(group, fold), fold)
            clips.append((source, group))
    for source, group in clips:
        split = folds[groups[group]]
        candidates[split].append((digest(source.name), source, group, 1.))
    # XC Soundscape is a recording type, not evidence of a bird-free interval.
    # Reviewers list only windows without an identifiable target bird.
    reviews = args.data_root.parent / "sonus_other_windows.csv"
    if reviews.exists():
        seen_windows = set()
        with reviews.open(newline="") as reviewed:
            for row in csv.DictReader(reviewed):
                source = args.data_root / "Sonus_naturalis" / row["filename"]
                if source.parent != args.data_root / "Sonus_naturalis" or not source.is_file():
                    raise ValueError(f"Unknown soundscape: {source}")
                start = float(row["start_s"])
                if not np.isfinite(start) or start < 0 or (source, start) in seen_windows:
                    raise ValueError(f"Invalid or duplicate reviewed window: {row}")
                seen_windows.add((source, start))
                bucket = int(digest(source.stem), 16) % 5
                split = folds[bucket + 1]
                rank = digest([source.name, start])
                candidates[split].append((rank, source, source.stem, start))
    for split, clips in candidates.items():
        for _, source, group, start in sorted(clips)[:1000]:
            stat = source.stat()
            key = digest([source.name, stat.st_size, stat.st_mtime_ns, "center-v1"])
            if not group.startswith("ESC50:"):
                key = digest([key, "reviewed", start])
            rel = Path("images/other") / key / (source.stem + ".png")
            if not (args.output / rel).is_file():
                write_images(source, [(start, args.output / rel)])
            writer.writerow(["other", split, group, source, start, start + 3., "", rel])


def refresh_esc50(args):
    """Merge into a published manifest without running bird inference again."""
    manifest = args.output / "manifest.csv"
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        temp = Path(work) / "manifest.csv"
        with manifest.open(newline="") as src, temp.open("w", newline="") as dest:
            reader = csv.DictReader(src)
            writer = csv.writer(dest)
            writer.writerow(reader.fieldnames)
            for row in reader:
                if not (row["xc_id"].startswith("ESC50:") or Path(row["source"]).parent.name == "Sonus_naturalis"):
                    writer.writerow([row[k] for k in reader.fieldnames])
            add_esc50(args, writer)
        temp.replace(manifest)


def process(args, db):
    labels = {line.split("_", 1)[0].strip() for line in
              args.labels.read_text(encoding="utf-8-sig").splitlines()}
    db.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, species TEXT, split TEXT, fingerprint TEXT, windows TEXT)")
    folders = sorted(p for p in args.data_root.iterdir() if p.is_dir())
    if not folders:
        raise ValueError("No species folders found")
    config = digest([OPTIONS, version("birdnet-analyzer"), "focal-0.5-v1"])
    seen = set()
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        manifest = Path(work) / "manifest.csv"
        report = Path(work) / "species_without_labels.txt"
        with manifest.open("w", newline="") as out, report.open("w") as exceptions:
            writer = csv.writer(out)
            writer.writerow(["species", "split", "xc_id", "source", "start_s", "end_s", "confidence", "image"])
            exceptions.write("species\treason\n")
            for folder in folders:
                if folder.name == "Sonus_naturalis":
                    continue  # Reviewed background windows are added alongside ESC-50.
                species = folder.name.replace("_", " ")
                files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS),
                               key=lambda p: digest(p.stem))
                if species not in labels:
                    exceptions.write(f"{species}\tnot_in_birdnet_2.4_label_list\n")
                    continue
                saved = {r[0]: r[1:] for r in db.execute(
                    "SELECT id,split,fingerprint,windows FROM records WHERE species=?", (species,))}
                counts = Counter(saved[p.stem][0] for p in files if p.stem in saved)
                splits, keys, pending, windows = {}, {}, [], {}
                for p in files:
                    if p.stem in seen:
                        raise ValueError(f"Duplicate recording ID: {p.stem}")
                    seen.add(p.stem)
                    st = p.stat()
                    keys[p] = digest([str(p), st.st_size, st.st_mtime_ns, config])
                    if p.stem in saved:
                        split, previous, rows = saved[p.stem]
                        if previous == keys[p]:
                            windows[p] = json.loads(rows)
                    else:
                        total = sum(counts.values()) + 1
                        split = max(SPLITS, key=lambda s: total * SPLITS[s] - counts[s])
                        counts[split] += 1
                    splits[p] = split
                    if p not in windows:
                        pending.append(p)

                logging.info("%s: %d recordings, %d need inference", species, len(files), len(pending))
                for i in range(0, len(pending), args.batch_size):
                    batch = pending[i:i + args.batch_size]
                    focal = analyze(batch, args, OPTIONS, subset=True)
                    candidates = defaultdict(list)
                    with focal.open(newline="") as raw:
                        for r in csv.DictReader(raw):
                            candidates[r["xc_id"]].append(tuple(float(r[k]) for k in
                                                                ("start_s", "end_s", "confidence")))
                    with db:
                        for p in batch:
                            windows[p] = select_windows(candidates[p.stem])
                            db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?,?)",
                                       (p.stem, species, splits[p], keys[p], json.dumps(windows[p])))
                if not any(windows.values()):
                    reason = "no_positive_pseudo_labels" if files else "no_audio_files"
                    exceptions.write(f"{species}\t{reason}\n")

                by_split = defaultdict(list)
                for p in files:
                    for start, end, score in windows[p]:
                        rank = digest(["sample-v1", p.stem, start])
                        by_split[splits[p]].append((rank, p, start, end, score))
                for split, candidates in by_split.items():
                    missing = defaultdict(list)
                    for _, p, start, end, score in sorted(candidates)[:1000]:
                        rel = Path("images") / folder.name / keys[p] / f"{p.stem}_{start:g}.png"
                        if not (args.output / rel).is_file():
                            missing[p].append((start, args.output / rel))
                        writer.writerow([species, split, p.stem, p, start, end, score, rel])
                    for p, jobs in missing.items():
                        write_images(p, jobs)
            add_esc50(args, writer)
        manifest.replace(args.output / manifest.name)
        report.replace(args.output / report.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/audio/data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/avisnet")
    parser.add_argument("--labels", type=Path, default=LABELS, help="BirdNET 2.4 scientific_common label file")
    parser.add_argument("--batch-size", type=int, default=16, help="Recordings per inference checkpoint")
    parser.add_argument("--esc50", type=Path, default=ROOT / "data/esc50/ESC-50-master")
    parser.add_argument("--esc50-only", action="store_true", help="Add ESC-50 to the published bird manifest")
    args = parser.parse_args()
    args.esc50 = args.esc50.resolve()
    if args.batch_size < 1 or (not args.esc50_only and not args.labels.is_file()):
        parser.error("Provide a positive --batch-size and an installed BirdNET 2.4 --labels file")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.label_conf = 0.5
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.esc50_only:
            refresh_esc50(args)
            return
        with sqlite3.connect(args.output / "recordings.sqlite") as db:
            process(args, db)


if __name__ == "__main__":
    main()
