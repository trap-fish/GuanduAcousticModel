"""Extract unthresholded BirdNET v2.4 logits for stage-one distillation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # TensorFlow 2.14 training environment
    from tensorflow.lite.python.interpreter import Interpreter

from train import ROOT, records, smoke_subset


DEFAULT = Path.home() / ".local/share/birdnet/acoustic-models/v2.4/tf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/avisnet/manifest.csv")
    parser.add_argument("--model", type=Path, help="BirdNET 2.4 FP32 TFLite file")
    parser.add_argument("--labels", type=Path, default=DEFAULT / "labels/en_us.txt")
    parser.add_argument("--min-images", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", nargs="?", type=int, const=10, metavar="CLASSES",
                        help="Extract only the training dry-run subset")
    args = parser.parse_args()
    rows = records(args.manifest)
    if args.dry_run is not None:
        rows = smoke_subset(rows, args.manifest, args.dry_run, args.min_images)
    counts = Counter(r["species"] for r in rows if r["split"] == "train")
    labels = sorted(s for s, n in counts.items() if args.dry_run is not None or n >= args.min_images)
    if len(labels) < 2:
        parser.error("Fewer than two eligible training species")
    extract(rows, labels, args.output, args.model, args.labels)


def extract(rows, labels, output, model=None, label_file=DEFAULT / "labels/en_us.txt"):
    if model is None:
        model = DEFAULT / "model-fp32.tflite"
    labels = [s for s in labels if s != "other"]
    names = [line.partition("_")[0] for line in label_file.read_text(encoding="utf-8-sig").splitlines()]
    indices = [names.index(species) for species in labels]
    interpreter = Interpreter(model_path=str(model), num_threads=4)
    interpreter.allocate_tensors()
    inp, = interpreter.get_input_details()
    out, = interpreter.get_output_details()
    if (tuple(inp["shape"]) != (1, 144000) or tuple(out["shape"]) != (1, len(names))
            or inp["dtype"] != np.float32 or out["dtype"] != np.float32):
        raise ValueError("Expected BirdNET 2.4 FP32 waveform classifier and matching ordered labels")
    groups = defaultdict(list)
    for r in rows:
        if r["species"] in labels:
            groups[r["source"]].append(r)
    images, scores = [], []
    ffmpeg = Path(sys.executable).with_name("ffmpeg")
    for source, windows in groups.items():
        audio = subprocess.run([str(ffmpeg) if ffmpeg.exists() else "ffmpeg", "-nostdin",
                                "-v","error","-i",source,"-map","0:a:0","-ac","1",
                                "-ar","48000","-f","f32le","pipe:1"], check=True, stdout=subprocess.PIPE)
        wave = np.frombuffer(audio.stdout, dtype="<f4")
        for r in windows:
            start = round(float(r["start_s"]) * 48000)
            clip = wave[start:start+144000]
            if not len(clip) or not np.isfinite(clip).all():
                raise ValueError(f"Invalid window in {source} at {r['start_s']}")
            frame = np.pad(clip, (0, 144000-len(clip)))[None, :]
            interpreter.set_tensor(inp["index"], frame)
            interpreter.invoke()
            # The official 2.4 FP32 classifier exposes pre-sigmoid logits directly.
            scores.append(interpreter.get_tensor(out["index"])[0, indices])
            images.append(r["image"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        np.savez(tmp, teacher_version="2.4", images=images, labels=labels, teacher_species=[names[i] for i in indices], logits=np.stack(scores))
    Path(tmp.name).replace(output)


if __name__ == "__main__":
    main()
