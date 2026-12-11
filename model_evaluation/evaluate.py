"""Evaluate an exported Taiwan AVISNet run; see README.md."""
import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_processing"))
from avisnet_mel import RATE, spectrogram


def resized(image, size):
    return np.asarray(image.resize((size, size), Image.Resampling.BICUBIC).convert("RGB"),
                      np.float32) / 255


def classification(truth, predicted, labels):
    per_class = {}
    for i, label in enumerate(labels):
        y, p = truth[:, i], predicted[:, i]
        tp = int(np.count_nonzero(y & p))
        support, detected = int(y.sum()), int(p.sum())
        if support or detected:
            per_class[label] = dict(support=support, tp=tp, fp=detected-tp, fn=support-tp,
                                    precision=tp/max(1, detected), recall=tp/max(1, support),
                                    f1=2*tp/(support+detected))
    macro = {k: float(np.mean([v[k] for v in per_class.values()])) if per_class else 0.
             for k in ("precision", "recall", "f1")}
    return dict(macro=macro, per_species=per_class)


def average_precision(y, scores):
    # Group tied scores at one operating point, including ties at zero.
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order)-1]
    hits = y[order].cumsum()[ends]
    return float(np.sum(np.diff(np.r_[0, hits]) * hits/(ends+1)) / hits[-1])


def sound_metrics(truth, scores, labels, event_threshold, community_threshold):
    best = scores.argmax(axis=1)
    peak = scores.max(axis=1)
    predictions = np.zeros_like(truth)
    index = np.arange(len(best))
    predictions[index, best] = peak >= event_threshold
    birds = np.array([s != "other" for s in labels])
    names = [s for s in labels if s != "other"]
    events = classification(truth[:, birds], predictions[:, birds], names)
    ap = {s: average_precision(truth[:, i], scores[:, i]) for i, s in enumerate(labels)
          if birds[i] and truth[:, i].any()}
    events.update(mAP=float(np.mean(list(ap.values()))), AP=ap)
    predictions[index, best] = peak >= community_threshold
    actual = truth[:, birds].any(axis=0)
    found = predictions[:, birds].any(axis=0)
    community = classification(actual[None, :], found[None, :], names)
    community.update(correct_species=int((actual & found).sum()), detected_richness=int(found.sum()),
                     annotated_richness=int(actual.sum()))
    return dict(seconds=len(scores), vocalization=events, dataset=community)


def focal(model, size, labels, manifest, batch_size):
    splits, rows, excluded = {}, [], Counter()
    with manifest.open(newline="") as f:
        for r in csv.DictReader(f):
            if splits.setdefault(r["xc_id"], r["split"]) != r["split"]:
                raise ValueError(f"Recording crosses splits: {r['xc_id']}")
            if r["split"] == "test":
                if r["species"] in labels:
                    rows.append(r)
                else:
                    excluded[r["species"]] += 1
    if not rows:
        raise ValueError("No in-vocabulary test windows")
    scores = []
    for i in range(0, len(rows), batch_size):
        images = []
        for row in rows[i:i+batch_size]:
            with Image.open(manifest.parent / row["image"]) as im:
                images.append(resized(im, size))
        scores.extend(model(np.stack(images), training=False).numpy())
    scores = np.asarray(scores)
    truth = np.array([labels.index(r["species"]) for r in rows])
    eye = np.eye(len(labels), dtype=bool)
    window = classification(eye[truth], eye[scores.argmax(1)], labels)
    window["accuracy"] = float((scores.argmax(1) == truth).mean())
    sums, targets = {}, {}
    for r, target, score in zip(rows, truth, scores):
        # ESC-50 can group multiple files under one original Freesound ID.
        key = r["source"]
        if targets.setdefault(key, target) != target:
            raise ValueError(f"Conflicting focal labels: {key}")
        sums[key] = sums.get(key, 0) + score
    preds = np.array([sums[k].argmax() for k in targets])
    actual = np.array(list(targets.values()))
    recording = classification(eye[actual], eye[preds], labels)
    recording.update(count=len(actual), accuracy=float((preds == actual).mean()))
    return dict(windows=len(rows), excluded_windows=dict(excluded), window=window, recording=recording)


def annotations(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        f.seek(0)
        if "Begin Time (s)" in first:
            entries = ((r["Begin Time (s)"], r["End Time (s)"], r["Species"])
                       for r in csv.DictReader(f, delimiter="\t"))
        else:
            entries = (line.rstrip().split("\t", 2) for line in f
                       if line.strip() and not line.startswith("\\"))
        events = set()
        for start, end, name in entries:
            a, b = float(start), float(end)
            if not 0 <= a < b or not math.isfinite(b):
                raise ValueError(f"Invalid annotation interval in {path}: {a}, {b}")
            events.add((a, b, name.strip().replace("_", " ")))
        return events


def wabad_files(root, labels):
    texts = defaultdict(list)
    wavs = {}
    for p in sorted(root.rglob("*")):
        if "__MACOSX" in p.parts or p.name.startswith("."):
            continue
        if p.suffix.lower() == ".txt":
            texts[p.stem].append(p)
        elif p.suffix.lower() == ".wav":
            if p.stem in wavs:
                raise ValueError(f"Ambiguous WABAD filename: {p.stem}")
            wavs[p.stem] = p
    selected = {}
    for stem, wav in wavs.items():
        if not texts[stem]:
            raise ValueError(f"Missing WABAD annotation for {wav}")
        path = min(texts[stem], key=lambda p: ("raven" not in str(p).lower(), str(p)))
        events = [(a,b,s) for a,b,s in annotations(path) if s in labels and s != "other"]
        if events:
            selected[wav] = events
    if not selected:
        raise ValueError(f"No annotated WAVs overlapping model labels in {root}")
    return selected, len(wavs)


def soundscape(model, size, labels, files, batch_size):
    truths, scores, lengths = [], [], {}
    ffmpeg = Path(sys.executable).with_name("ffmpeg")
    for path, events in files.items():
        decoded = subprocess.run([str(ffmpeg) if ffmpeg.exists() else "ffmpeg", "-v", "error",
                                  "-nostdin", "-i", str(path), "-ac", "1", "-ar", str(RATE),
                                  "-f", "f32le", "pipe:1"], check=True, stdout=subprocess.PIPE)
        wave = np.frombuffer(decoded.stdout, dtype="<f4")
        if not wave.size or not np.isfinite(wave).all():
            raise ValueError(f"Invalid audio: {path}")
        n = math.ceil(len(wave)/RATE)
        lengths[path.stem] = n
        truth = np.zeros((n, len(labels)), dtype=bool)
        for start, end, name in events:
            if start >= len(wave)/RATE:
                raise ValueError(f"Annotation starts beyond audio: {path}, {start}")
            truth[math.floor(start):math.ceil(end), labels.index(name)] = True
        truths.append(truth)
        for first in range(0, n, batch_size):
            images = []
            for second in range(first, min(n, first+batch_size)):
                clip = wave[second*RATE:(second+3)*RATE]
                mel = spectrogram(np.pad(clip, (0, 3*RATE-len(clip))))
                images.append(resized(Image.fromarray(np.rint(mel*255).astype("uint8")), size))
            scores.append(model(np.stack(images), training=False).numpy())
    return np.concatenate(truths), np.concatenate(scores), lengths


def birdnet(files, lengths, labels, python, label_file):
    """Run official analyzer on the identical audio; preserve its sensitivity semantics."""
    offsets, count = {}, 0
    for stem, n in lengths.items():
        offsets[stem] = count
        count += n
    scores = np.zeros((count, len(labels)), np.float32)
    indices = {s:i for i,s in enumerate(labels) if s != "other"}
    relevant = [line for line in label_file.read_text(encoding="utf-8-sig").splitlines()
                if line.partition("_")[0] in indices]
    if not relevant:
        raise ValueError("No model species match BirdNET's supplied label list")
    paths = list(files)
    for first in range(0, len(paths), 32):
        with tempfile.TemporaryDirectory(prefix="wabad-birdnet-") as tmp:
            inputs, output = Path(tmp)/"audio", Path(tmp)/"results"
            inputs.mkdir()
            for path in paths[first:first+32]:
                (inputs/path.name).symlink_to(path.resolve())
            slist = Path(tmp)/"species_list.txt"
            slist.write_text("\n".join(relevant) + "\n")
            subprocess.run([python, "-m", "birdnet_analyzer.analyze", str(inputs), "-o", str(output),
                            "--birdnet", "2.4", "--overlap", "2", "--sensitivity", "1.5",
                            "--slist", str(slist), "--min_conf", "0.00001", "--rtype", "csv", "--no-split_tables", "--strict"],
                           check=True)
            with (output/"BirdNET_CombinedTable.csv").open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    name = r["Scientific name"]
                    if name in indices:
                        stem = Path(r["File"]).stem
                        t = float(r["Start (s)"])
                        if not t.is_integer() or not 0 <= t < lengths[stem]:
                            raise ValueError(f"Unexpected BirdNET timestamp: {stem}, {t}")
                        scores[offsets[stem]+int(t), indices[name]] = float(r["Confidence"])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT/"outputs/avisnet/manifest.csv")
    parser.add_argument("--wabad", type=Path, default=ROOT/"data/wabad")
    parser.add_argument("--dataset", choices=["focal","wabad","both"], default="both")
    parser.add_argument("--birdnet", action="store_true", help="Also run BirdNET on selected WABAD files")
    parser.add_argument("--birdnet-python", default=sys.executable)
    parser.add_argument("--birdnet-labels", type=Path, default=Path.home() /
                        ".local/share/birdnet/acoustic-models/v2.4/tf/labels/en_us.txt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--event-threshold", type=float, default=.3)
    parser.add_argument("--dataset-threshold", type=float, default=.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or not all(0 < t <= 1 for t in (args.event_threshold,args.dataset_threshold)):
        parser.error("Thresholds must be in (0,1] and batch size positive")
    if args.dataset == "focal" and args.birdnet:
        parser.error("--birdnet is a WABAD comparison")
    import tensorflow as tf
    model_path = args.run/"model.keras"
    config = json.loads((args.run/"run.json").read_text())
    labels = json.loads((args.run/"labels.json").read_text())
    model = tf.keras.models.load_model(model_path, compile=False)
    size = int(config["size"])
    if (model.input_shape[1:] != (size,size,3) or model.output_shape[-1] != len(labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Training config, label list and model shapes disagree")
    sample = tf.zeros((1,size,size,3))
    model(sample, training=False).numpy()
    times = []
    for _ in range(30):
        start = time.perf_counter()
        model(sample, training=False).numpy()
        times.append((time.perf_counter()-start)*1000)
    report = dict(run=str(args.run), labels=labels, tensorflow=tf.__version__, host=platform.node(),
                  devices=[d.name for d in tf.config.list_logical_devices()], size_mib=model_path.stat().st_size/2**20,
                  latency_ms_batch1_median=float(np.median(times)), latency_repetitions=len(times),
                  tensorflow_intra_threads=tf.config.threading.get_intra_op_parallelism_threads(),
                  tensorflow_inter_threads=tf.config.threading.get_inter_op_parallelism_threads())
    if args.dataset in ("both","focal"):
        checksum = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        if checksum != config["manifest_sha256"]:
            raise ValueError("Use the manifest snapshot matching the training run's manifest_sha256")
        report["manifest_sha256"] = checksum
        report["focal"] = focal(model,size,labels,args.manifest,args.batch_size)
    if args.dataset in ("both","wabad"):
        files, total = wabad_files(args.wabad, labels)
        truth, scores, lengths = soundscape(model,size,labels,files,args.batch_size)
        report["wabad"] = dict(root=str(args.wabad), recordings_found=total,
                               evaluated_recordings=list(lengths), event_threshold=args.event_threshold,
                               dataset_threshold=args.dataset_threshold,
                               avisnet=sound_metrics(truth,scores,labels,args.event_threshold,args.dataset_threshold))
        if args.birdnet:
            baseline = birdnet(files,lengths,labels,args.birdnet_python,args.birdnet_labels)
            report["wabad"]["birdnet"] = sound_metrics(truth,baseline,labels,.3,.5)
    output = args.output or args.run/f"evaluation-{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
    Path(tmp.name).replace(output)
    print(output)


if __name__ == "__main__":
    main()
