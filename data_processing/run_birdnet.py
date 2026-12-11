"""Run BirdNET on XC audio without modifying the source recordings.

Examples (from the project root, in the birdnet environment):
  python data_processing/run_birdnet.py
  python data_processing/run_birdnet.py --species "Psilopogon nuchalis" --n_workers 4
  python data_processing/run_birdnet.py --audio data/audio/data/Psilopogon_nuchalis/XC34162.mp3
"""
import argparse
import csv
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".aif", ".aiff", ".m4a", ".aac"}


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:20]


def prepare(source, staging):
    """Read healthy recordings in place; decode only a failing input to scratch."""
    import soundfile as sf

    try:
        with sf.SoundFile(source) as audio:
            # read(), unlike padded block iterators, exposes the actual EOF.
            total = 0
            while True:
                chunk = audio.read(65536, dtype="float32")
                if not len(chunk):
                    break
                total += len(chunk)
            valid = total > 0 and total == audio.frames
    except (RuntimeError, OSError):
        valid = False
    if valid:
        return source

    logging.info("Re-decoding %s to PCM", source)
    ffmpeg = Path(sys.executable).with_name("ffmpeg")
    pcm = staging / (source.stem + ".wav")
    subprocess.run([str(ffmpeg) if ffmpeg.is_file() else "ffmpeg", "-nostdin",
                    "-v", "error", "-i", str(source), "-map", "0:a:0", "-ac", "1",
                    "-ar", "48000", "-c:a", "pcm_f32le", str(pcm)], check=True)
    if sf.info(pcm).frames <= 0:
        raise ValueError(f"No decodable audio: {source}")
    return pcm


def analyze(files, args, options, *, subset=False):
    species = files[0].parent.name
    sources = {p.stem: p for p in files}
    if len(sources) != len(files):
        raise ValueError(f"Duplicate recording stems in {species}")
    selection = digest([(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files])
    run = digest([selection, version("birdnet-analyzer"), options])
    output = args.output / "results" / species / run
    output.mkdir(parents=True, exist_ok=True)
    logging.info("%s: %d files -> %s", species, len(files), output)
    with tempfile.TemporaryDirectory(prefix="birdnet-input-") as tmpdir:
        staging = Path(tmpdir)
        prepared = [prepare(p, staging) for p in files]
        if len(files) == 1:
            inputs = prepared[0]
        elif not subset and prepared == files:
            inputs = files[0].parent
        else:
            inputs = staging
            for source in prepared:
                if source.parent != staging:
                    (staging / source.name).symlink_to(source)
        subprocess.run([sys.executable, "-m", "birdnet_analyzer.analyze", str(inputs),
                        "-o", str(output), *options], check=True)

    table = output / "BirdNET_CombinedTable.csv"
    with (table.open(encoding="utf-8-sig", newline="") as raw,
          tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False, newline="") as normalized,
          tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False, newline="") as tmp):
        reader = csv.DictReader(raw)
        detections = csv.DictWriter(normalized, fieldnames=reader.fieldnames)
        detections.writeheader()
        writer = csv.writer(tmp)
        writer.writerow(["xc_id", "source", "species", "start_s", "end_s", "confidence"])
        for row in reader:
            stem = Path(row["File"]).stem
            row["File"] = str(sources[stem])
            detections.writerow(row)
            if (row["Scientific name"] == species.replace("_", " ")
                    and float(row["Confidence"]) >= args.label_conf):
                writer.writerow([stem, sources[stem], row["Scientific name"],
                                 row["Start (s)"], row["End (s)"], row["Confidence"]])
    Path(normalized.name).replace(table)
    focal = output / f"focal_windows_{args.label_conf:g}.csv"
    Path(tmp.name).replace(focal)
    return focal


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False, epilog="Additional BirdNET flags pass through, e.g. --n_workers 4 -b 8 --verbose.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--species", action="append", help="Species folder or scientific name (repeatable)")
    group.add_argument("--audio", type=Path, help="One recording in a species folder")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/audio/data")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "outputs/birdnet-full")
    parser.add_argument("--birdnet", default="2.4")
    parser.add_argument("--sensitivity", type=float, default=1.5)
    parser.add_argument("--overlap", type=float, default=2)
    parser.add_argument("--min_conf", "--min-conf", type=float, default=0.3)
    parser.add_argument("--label-conf", type=float, default=0.5)
    parser.add_argument("--rtype", nargs="+", default=["csv"], help="CSV plus optional additional formats")
    args, extra = parser.parse_known_args()
    if extra[:1] == ["--"]:
        extra = extra[1:]
    if "--split_tables" in extra:
        parser.error("Focal-window extraction requires a combined CSV; omit --split_tables.")
    if not args.min_conf <= args.label_conf <= 1:
        parser.error("--label-conf must be between --min_conf and 1")
    args.output = args.output.resolve()
    options = ["--birdnet", args.birdnet, "--overlap", str(args.overlap), "--sensitivity",
               str(args.sensitivity), "--min_conf", str(args.min_conf), "--rtype",
               *dict.fromkeys(["csv", *args.rtype]), "--no-split_tables", *extra]
    root = args.data_root.resolve()
    if args.audio:
        p = args.audio.resolve()
        if not p.is_file() or p.suffix.lower() not in FORMATS:
            parser.error(f"Not a supported audio file: {p}")
        batches = [[p]]
    else:
        folders = ([root / s.replace(" ", "_") for s in args.species] if args.species
                   else sorted(p for p in root.iterdir() if p.is_dir()))
        batches = []
        for folder in folders:
            if not folder.is_dir():
                parser.error(f"No species folder: {folder}")
            files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
            if files:
                batches.append(files)
    if not batches:
        parser.error("No audio files selected")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    failed = []
    for files in batches:
        try:
            analyze(files, args, options)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            logging.error("%s: %s", files[0].parent.name, exc)
            failed.append(files[0].parent.name)
    if failed:
        sys.exit("Failed species: " + ", ".join(failed))


if __name__ == "__main__":
    main()
