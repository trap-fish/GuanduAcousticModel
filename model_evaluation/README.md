# Evaluate a Taiwan AVISNet run

Use a completed training run (supervised, KD, prototype or imprint) and the **same manifest snapshot** used for training. No fitting, augmentation, downloads or edge-device testing takes place. Use the training environment with SciPy and FFmpeg available. Extract [WABAD site archives](https://zenodo.org/records/17293588) under `data/wabad/`, preserving the WAVs and same-stem Raven or Audacity TXT annotations. Use `--wabad` for another location. NIPS4BPlus is not used.

```bash
python model_evaluation/evaluate.py --run outputs/models/supervised224 --dataset focal
python model_evaluation/evaluate.py --run outputs/models/supervised224 --dataset wabad --birdnet
```

Omit `--dataset` to run both. Each invocation writes one JSON report inside the run directory; use `--output` for a separate comparison. All probabilities come from the exported Keras model, with its own image resolution and ordered labels.

- **Focal:** scores only held-out manifest windows; reports excluded out-of-vocabulary counts, top-1 accuracy and macro/per-class precision, recall and F1 at window and source-recording level. Recording prediction sums probabilities over its retained test windows. These are curated clips, not an unfiltered whole-file benchmark. Includes the trained background class if present.
- **WABAD:** evaluates entire recordings with at least one annotated model bird, including intervals with no target bird. Exact scientific names are matched; the cohort can differ between models with different vocabularies. Compare recording lists before comparing scores. Unsupported annotations are not counted as misses. The background class may win a prediction but is not a species.
- **Time alignment:** a three-second input starting at second t votes on [t,t+1); pad the input with zeros at EOF. Any positive-duration overlap with the one-second bin counts as presence, including simultaneous species. An exact end boundary does not label the next bin. These are bin-level scores, not counts of independent calls.
- **Metrics:** use thresholded top-1 predictions for macro precision/recall/F1; average over species present or predicted at that operating point. mAP uses all class scores, groups ties and averages AP over birds with support. Dataset metrics compare the union of annotated and detected species across the cohort. Student defaults are 0.3 (vocalization) and 0.5 (dataset); override via `--event-threshold` and `--dataset-threshold`. Choose alternatives on validation data, not WABAD.
- **BirdNET comparison:** `--birdnet` runs the installed 2.4 analyzer on the identical WABAD recordings, restricted to model bird names, with overlap 2 s, sensitivity 1.5 and fixed evaluation thresholds 0.3/0.5. Scores below the analyzer export floor (0.00001) are treated as zero for AP. Temporary batches bound disk usage. Use `--birdnet-python` and `--birdnet-labels` for a separate analyzer installation. A species unsupported by BirdNET cannot be detected by the baseline.
- **Efficiency:** serialized Keras file size in MiB and median batch-one forward latency from 30 synchronized repetitions after warm-up, on the development host. Timing excludes file I/O, decoding and spectrogram creation.
