# Taiwan AVISNet training

Run from the project root with Python 3.11 and [training dependencies](requirements.txt).
Use a separate environment if the BirdNET analyzer requires a different TensorFlow
version. The distillation helper also needs FFmpeg, the local BirdNET 2.4 FP32 TFLite
waveform classifier, and its matching ordered label file. The student starts with
Keras ImageNet MobileNet v1 weights (downloaded on first use unless cached).
The reference checkout is not used at runtime. On the project server the existing
birdnet environment uses TensorFlow 2.22.0 with its matching CUDA libraries
(`python -m pip install 'tensorflow[and-cuda]==2.22.0'`); do not downgrade that
environment with the separate paper-version requirements. Select an available
GPU with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index>`.


## Stage 1: common species

Each invocation produces **one** experiment. Use a new output directory for each.
The default manifest is `outputs/avisnet/manifest.csv`; override with `--manifest`.
Count the 50-image minimum on training windows only. The manifest's recording
splits are preserved: validation selects checkpoints; test images are never loaded.
XC recordings are assigned within each species toward 60/20/20 and never split
across partitions. These are recording targets, not guaranteed window percentages.

ESC-50 contributes the hard-labelled `other` class. Exclude `crow` and
`chirping_birds`; use the middle three seconds of each five-second clip and the
same mel transform as for birds. Folds 1–3/4/5 supply train/validation/test;
when a Freesound source spans folds, keep all takes in its highest fold. Apply
the existing 1,000-window cap to each split. To merge these images into an
existing bird manifest without reprocessing birds, run
`python data_processing/prepare_mels.py --esc50-only` from the project root.

Supervised training uses hard labels for all classes. KD uses the same hard loss
over all classes, plus bird-only distillation on bird examples. ESC-50 examples
use hard loss alone: there is no matching background logit from the teacher.
Teacher extraction uses train and validation bird windows, never the test set.

```bash
python model_training/train.py --method supervised --size 224 --output outputs/models/supervised224
python model_training/train.py --method supervised --size 128 --output outputs/models/supervised128
```

Training requires a visible TensorFlow GPU. KD is the default; without --teacher, it generates teacher.npz in the run directory using the installed TFLite teacher on CPU, then trains the student on GPU. To reuse targets across runs, extract teacher **logits** on the exact
three-second audio windows first. The scalar focal confidence and thresholded
detection CSVs are not teacher vectors. Unthresholded logits are projected to
the ordered stage-one Taiwan species list before temperature softmax. Reuse the
same archive across resolutions, not across different manifests or teacher models.

```bash
python model_training/teacher_targets.py --output outputs/teacher.npz
python model_training/train.py --method kd --teacher outputs/teacher.npz --size 224 --output outputs/models/kd224
```

The classifier uses global average pooling, batch normalization, a 128-unit
ReLU embedding, dropout 0.3 and a species classifier. Input is bicubically resized
RGB in [0,1], as in the reference inference pipeline. Augmentation is training-only.
Both methods train the head for 10 epochs, restore its best validation checkpoint,
then unfreeze the backbone. KD combines hard cross-entropy and temperature-scaled
KL (T=2, equal weights). Each phase uses Adam at 0.0005, decayed every two epochs,
batch size 32. Where the skill does not specify details, the local defaults are
decay factor 0.9, fine-tuning ceiling 50 epochs, patience 5, and seed 42.
Validation hard-label cross-entropy selects the checkpoint in both methods.

## Stage 2: few-shot alternatives

Use a stage-one run as the base. Both alternatives use **training windows only**
as support and inherit the base resolution. Species without training windows
cannot be added by either method; they need curated support audio first.

```bash
python model_training/train.py --method prototype --base-run outputs/models/supervised224 --output outputs/models/proto224
python model_training/train.py --method imprint --base-run outputs/models/supervised224 --output outputs/models/imprint224
```

Prototype inference uses a softmax over negative squared distances to per-species
mean embeddings. Imprinting preserves the base classifier columns and adds
normalized novel-class means scaled to the mean base-column norm, with new biases
initialized to zero. Set `--imprint-epochs N` to fine-tune the expanded model on
all supported training classes; zero exports the imprinted classifier as-is.

Each completed run saves a standard Keras probability model, ordered species
labels, manifest digest and configuration. Fitted phases also save their best
weights and epoch logs. Keep the input manifest with the run for reproducibility.
