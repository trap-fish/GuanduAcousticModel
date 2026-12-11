"""Train Taiwan AVISNet from the preprocessing manifest (see README.md)."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
K = tf.keras


def records(manifest):
    rows = []
    splits = {}
    images = set()
    with manifest.open(newline="") as src:
        for r in csv.DictReader(src):
            split = r["split"]
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Unknown split: {split}")
            if splits.setdefault(r["xc_id"], split) != split:
                raise ValueError(f"Recording crosses splits: {r['xc_id']}")
            if r["image"] in images:
                raise ValueError(f"Duplicate window: {r['image']}")
            images.add(r["image"])
            if split != "test":
                rows.append(r)
    return rows


def smoke_subset(rows, manifest, limit, min_images=50):
    """Use only published train/validation windows whose images are ready."""
    if limit < 2:
        raise ValueError("--dry-run needs at least two classes")
    full_counts = Counter(r["species"] for r in rows if r["split"] == "train")
    groups = {}
    for row in rows:
        if full_counts[row["species"]] < min_images:
            continue
        split = row["split"]
        if split not in ("train", "validation"):
            continue
        windows = groups.setdefault(row["species"], {"train": [], "validation": []})[split]
        cap = 8 if split == "train" else 4
        if len(windows) < cap and (manifest.parent / row["image"]).is_file():
            windows.append(row)
    eligible = sorted(s for s, group in groups.items() if group["train"] and group["validation"])
    chosen = eligible[:limit]
    if len(chosen) < 2:
        raise ValueError("Need completed train and validation images for at least two species")
    return [row for species in chosen for split in ("train", "validation")
            for row in groups[species][split]]


class Windows(K.utils.Sequence):
    def __init__(self, rows, labels, args, shuffle=False, teacher=None):
        super().__init__()
        self.rows = rows
        self.classes = {name: i for i, name in enumerate(labels)}
        self.args = args
        self.teacher = teacher
        self.rng = np.random.default_rng(args.seed)
        self.indices = np.arange(len(rows))
        self.recordings = {}
        if shuffle:
            for i, row in enumerate(rows):
                groups = self.recordings.setdefault(row["species"], defaultdict(list))
                groups[row["xc_id"]].append(i)
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.rows) / self.args.batch_size)

    def on_epoch_end(self):
        if self.shuffle:
            draws = []
            for groups in self.recordings.values():
                # Preserve this species' epoch budget but divide it evenly among
                # recordings. Randomize who receives the remaining draws.
                windows = list(groups.values())
                budget = sum(map(len, windows))
                quota, remainder = divmod(budget, len(windows))
                for rank, group in enumerate(self.rng.permutation(len(windows))):
                    candidates = windows[group]
                    count = quota + int(rank < remainder)
                    draws.extend(self.rng.choice(candidates, count, replace=count > len(candidates)))
            self.indices = self.rng.permutation(draws)

    def __getitem__(self, i):
        inputs, targets = [], []
        for j in self.indices[i*self.args.batch_size:(i+1)*self.args.batch_size]:
            row = self.rows[j]
            with Image.open(self.args.manifest.parent / row["image"]) as im:
                resized = im.resize((self.args.size, self.args.size), Image.Resampling.BICUBIC)
                image = np.asarray(resized.convert("RGB"), np.float32) / 255
            if self.shuffle:
                # Mask short frequency/time bands only in training batches.
                for axis in (0, 1):
                    width = int(self.rng.integers(0, self.args.size // 16 + 1))
                    start = int(self.rng.integers(0, self.args.size - width + 1))
                    image.swapaxes(0, axis)[start:start + width] = 0
            inputs.append(image)
            target = [self.classes[row["species"]]]
            if self.teacher is not None:
                if row["species"] == "other":
                    target.extend([0.] * (len(self.classes) - 1))
                else:
                    target.extend(self.teacher[row["image"]])
            targets.append(target)
        return np.stack(inputs), np.asarray(targets, np.float32)


def augment(x):
    # Training only: shift/stretch the axes without reversing time or frequency.
    x = K.layers.RandomTranslation(.05, .05, fill_mode="constant")(x)
    x = K.layers.RandomZoom(.08, .08, fill_mode="constant")(x)
    x = K.layers.RandomContrast(.1)(x)
    return K.layers.GaussianNoise(.015)(x)


def build(size, count):
    x = K.Input((size, size, 3))
    base = K.applications.MobileNet(input_shape=(size, size, 3), alpha=1.,
                                    include_top=False, weights="imagenet")
    base.trainable = False
    h = K.layers.GlobalAveragePooling2D()(base(augment(x)))
    h = K.layers.BatchNormalization()(h)
    h = K.layers.Dense(128, activation="relu", name="embedding")(h)
    logits = K.layers.Dense(count, name="logits")(K.layers.Dropout(.3)(h))
    return K.Model(x, logits), base


def hard_loss(target, logits):
    return tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=tf.cast(target[:, 0], tf.int32), logits=logits)


def distillation_loss(target, logits, other_index):
    hard = hard_loss(target, logits)
    if other_index is not None:
        bird_indices = [i for i in range(logits.shape[-1]) if i != other_index]
        logits = tf.gather(logits, bird_indices, axis=1)
    temperature = 2.
    teacher = tf.nn.log_softmax(target[:, 1:] / temperature)
    student = tf.nn.log_softmax(logits / temperature)
    divergence = tf.reduce_sum(tf.exp(teacher) * (teacher - student), axis=-1)
    mixed = .5 * hard + .5 * temperature**2 * divergence
    if other_index is not None:
        return tf.where(tf.equal(target[:, 0], float(other_index)), hard, mixed)
    return mixed


def fit(model, train, val, args, phase, epochs, distilled=False):
    schedule = K.optimizers.schedules.ExponentialDecay(
        args.lr, 2 * len(train), args.decay, staircase=True)
    def kd_loss(target, logits):
        return distillation_loss(target, logits, train.classes.get("other"))

    model.compile(optimizer=K.optimizers.Adam(schedule),
                  loss=kd_loss if distilled else hard_loss, metrics=[hard_loss], jit_compile=False)
    callbacks = [K.callbacks.CSVLogger(str(args.output / f"{phase}.csv")),
                 K.callbacks.ModelCheckpoint(str(args.output / f"{phase}.weights.h5"),
                                             monitor="val_hard_loss", mode="min", save_best_only=True,
                                             save_weights_only=True)]
    if phase != "head":
        callbacks.append(K.callbacks.EarlyStopping(monitor="val_hard_loss", mode="min",
                                                   patience=args.patience))
    model.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks)
    model.load_weights(args.output / f"{phase}.weights.h5")


def inference_model(model):
    return K.Model(model.input, K.layers.Softmax(name="probabilities")(model.output))


def teacher_rows(path, labels, rows):
    with np.load(path, allow_pickle=False) as archive:
        names = archive["labels"].tolist()
        indices = [names.index(s) for s in labels if s != "other"]
        logits = archive["logits"]
        keys = archive["images"].tolist()
        if logits.shape != (len(keys), len(names)) or not np.isfinite(logits).all():
            raise ValueError("Invalid teacher logits")
        mapping = dict(zip(keys, logits[:, indices]))
    if any(r["image"] not in mapping for r in rows if r["species"] != "other"):
        raise ValueError("Missing teacher windows; regenerate teacher targets for this manifest")
    return mapping


def extend(args, train, val, labels):
    base = K.models.load_model(args.base_run / "model.keras", compile=False)
    old = json.loads((args.base_run / "labels.json").read_text())
    if not set(old) <= set(labels) or set(old) == set(labels):
        raise ValueError("Expected base species plus at least one new species with training support")
    labels = old + sorted(set(labels) - set(old))
    args.size = base.input_shape[1]
    extractor = K.Model(base.input, base.get_layer("embedding").output)
    support = Windows(train, labels, args)
    sums = np.zeros((len(labels), 128), np.float64)
    # Compute equal-recording-weighted prototypes exactly rather than
    # estimating their means from a randomly sampled support epoch.
    recording_sizes = Counter((r["species"], r["xc_id"]) for r in train)
    counts = np.array([sum(species == label for species, _ in recording_sizes)
                       for label in labels])
    for i in range(len(support)):
        x, target = support[i]
        indices = target[:, 0].astype(int)
        features = extractor(x, training=False).numpy()
        batch_rows = train[i * args.batch_size:(i + 1) * args.batch_size]
        sizes = np.array([recording_sizes[r["species"], r["xc_id"]] for r in batch_rows])
        np.add.at(sums, indices, features / sizes[:, None])
    centers = (sums / counts[:, None]).astype(np.float32)
    h = extractor.output
    layer = K.layers.Dense(len(labels), name="extended_logits")
    model = K.Model(extractor.input, layer(h))
    if args.method == "prototype":
        # softmax(-||x-c||²) = softmax(2 x.c - ||c||²): common term cancels.
        layer.set_weights([2 * centers.T, -np.sum(centers**2, axis=1)])
    else:
        weights, bias = base.get_layer("logits").get_weights()
        new = centers[len(old):]
        norm = np.linalg.norm(new, axis=1, keepdims=True)
        if np.any(norm == 0):
            raise ValueError("Cannot imprint a zero prototype")
        new = new / norm * np.linalg.norm(weights, axis=0).mean()
        layer.set_weights([np.column_stack([weights, new.T]),
                           np.concatenate([bias, np.zeros(len(new), np.float32)])])
        if args.imprint_epochs:
            if not val:
                raise ValueError("Imprint fine-tuning requires validation windows")
            model.trainable = True
            fit(model, Windows(train, labels, args, shuffle=True), Windows(val, labels, args),
                args, "imprint", args.imprint_epochs)
    return model, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/avisnet/manifest.csv")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--method", choices=["supervised","kd","prototype","imprint"], default="kd")
    parser.add_argument("--size", type=int, choices=[128,224], default=224)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--base-run", type=Path)
    parser.add_argument("--min-images", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50, help="Maximum full-network fine-tuning epochs")
    parser.add_argument("--imprint-epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--decay", type=float, default=.9)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", nargs="?", type=int, const=10, metavar="CLASSES",
                        help="Smoke train up to N classes (default 10), one epoch per phase")
    args = parser.parse_args()
    fewshot = args.method in {"prototype","imprint"}
    if fewshot != bool(args.base_run) or (args.teacher and args.method != "kd"):
        parser.error("--teacher is only for KD; prototype/imprint require --base-run")
    if min(args.min_images, args.batch_size, args.epochs, args.lr, args.decay) <= 0:
        parser.error("Counts, learning rate and decay must be positive")
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        parser.error("Training requires a TensorFlow-visible GPU; refusing CPU fallback")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    K.utils.set_random_seed(args.seed)
    rows = records(args.manifest)
    if args.dry_run is not None:
        if fewshot:
            parser.error("--dry-run supports supervised and KD stage-one training")
        rows = smoke_subset(rows, args.manifest, args.dry_run, args.min_images)
        args.epochs = 1
    counts = Counter(r["species"] for r in rows if r["split"] == "train")
    labels = sorted(s for s,n in counts.items() if fewshot or args.dry_run is not None or n >= args.min_images)
    if len(labels) < 2:
        parser.error("Fewer than two eligible training species")
    selected = [r for r in rows if r["species"] in labels]
    train = [r for r in selected if r["split"] == "train"]
    val = [r for r in selected if r["split"] == "validation"]
    args.output.mkdir(parents=True, exist_ok=False)
    if fewshot:
        model, labels = extend(args, train, val, labels)
    else:
        if not val:
            parser.error("No validation windows for the eligible species")
        if args.method == "kd" and args.teacher is None:
            from teacher_targets import extract
            args.teacher = args.output / "teacher.npz"
            extract(selected, labels, args.teacher)
        teacher = teacher_rows(args.teacher, labels, selected) if args.teacher else None
        training = Windows(train, labels, args, shuffle=True, teacher=teacher)
        validation = Windows(val, labels, args, teacher=teacher)
        model, base = build(args.size, len(labels))
        fit(model, training, validation, args, "head", 1 if args.dry_run else 10, teacher is not None)
        base.trainable = True
        fit(model, training, validation, args, "finetune", args.epochs, teacher is not None)
    inference_model(model).save(args.output / "model.keras")
    (args.output / "labels.json").write_text(json.dumps(labels, indent=2))
    config = dict(vars(args), tensorflow=tf.__version__, train_counts=Counter(r["species"] for r in train),
                  training_sampling="equal_recording_within_species_v1",
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    (args.output / "run.json").write_text(json.dumps(config, default=str, indent=2))


if __name__ == "__main__":
    main()
