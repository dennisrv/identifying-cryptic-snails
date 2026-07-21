# CLAUDE.md

Guidance for working in this repository. The codebase is the deep-learning code accompanying a
paper on identifying cryptic freshwater snail species (genus *Radomaniola*) from images plus
morphometric/tabular "measurement" data, using multimodal siamese / metric-learning networks.
The repo is scoped to the classification experiments the paper reports: an earlier GCD
(Generalized Category Discovery) line of work, a JEPA training style and a ViT backbone were
removed as unused — see git history if you need them back.

## Running things

Use the **`bio2` conda environment** (use `conda activate bio2` to activate) as the Python interpreter.

There is **no package install** — the repo root must be on `PYTHONPATH` so that `src` and
`experiments` import as top-level packages:

```bash
conda activate bio2
PYTHONPATH=$(pwd) python experiments/crossval.py --device cuda:0 --epochs 20 --batch_size 64 --folds 5 --repeats 5
```

- **Classification experiments** are the entrypoints in `experiments/*.py`
  (`crossval.py`, `new_site.py`, `iterative_retrain.py`, `reduced_size_retrain.py`,
  `online_embeddings.py`). Each subclasses `ExperimentBase` and is launched
  via the class method `Experiment.run_experiment()` in its `__main__` block. **Transductive SSL is now
  a per-run option, not a separate experiment:** strategies that hold out data (`Holdout`,
  `RetrainingHoldout`, `ReducedSizeFullRetrainingHoldout`) expose that data on each `DataSplit` as
  `unlabeled_indices`, and a `TrainingRun` flagged `include_unlabeled_train_data` trains on it
  *unlabeled* (the `-(x+1)` encoding), while runs without the flag train on the identical labeled split.
  `ExperimentBase` therefore emits, on the *same splits*, the supervised runs plus each SSL run in two
  variants — labeled-only and `+unlabeled` (the latter only when the splits carry a pool). So `new_site`
  is the merged home of the old "variant A" transductive SSL (a held-out site's images stay in training
  unlabeled so a pluggable BYOL/DINO/contrastive loss sees the target-site appearance distribution), and
  the retraining experiments get the same paired comparison for free. (The old `self_supervised_site.py`
  was folded into `new_site.py`.)
- Common CLI args are defined in `experiments/__init__.py:get_commandline_args`
  (`--device`, `--epochs`, `--batch_size`, `--folds`, `--repeats`, `--name`, `--random_state`,
  `--collect_results`). `--folds` is the k of the k-fold CV; `--repeats` re-runs the whole k-fold
  with a different shuffle, so total splits = `repeats * folds`. `collect_results` lives in the same
  file. (The old `experiments/utils/` package was removed; its duplicate dataset-preprocessing
  helpers are gone and the only tabular preprocessing now lives in `RadomaniolaDataModule`.)
- **Hardcoded data path:** `ExperimentBase.run_experiment` expects data under
  `/home/data2/radomaniola` (image folders like `processed`/`cropped`, an `.xlsx` of measurements,
  and a cophenetic-distances `.txt`). Change these when running elsewhere. Dataset itself is on Zenodo
  (see README).
- Tests: `PYTHONPATH=$(pwd) python -m pytest`. The suite is small but current and has grown with the
  recent work — `tests/utils/datasets`, `tests/utils/logging` (incl. `test_metrics.py`),
  `tests/utils/models` (`test_model_config.py`, `test_multimodal_dropout.py`), and `tests/utils/training`
  (`test_validation_selection.py`, `test_embedding_knn.py`, `test_sampler_balancing.py`,
  `test_self_supervised_classification.py`, `test_test_metrics_summary.py`, `test_trainer_state.py`, …).
  Previously-stale modules targeting a removed API (`TrainingConfiguration`,
  `ClassificationTraining(epochs=...)`, `CrossValidation(k=...)`, `ResNetSpec`/`EfficientNetSpec` imports)
  were deleted. Coverage is partial — passing tests confirm specific components, not the whole pipeline.
- The README is current as of this branch; if README and code ever disagree on a path, trust the code.

## Working with Jupyter notebooks

These rules apply ONLY when the task involves a Jupyter notebook (a `.ipynb` file).
For regular Python scripts, `.py` modules, and general shell tasks, behave normally
and run code in the terminal — do NOT route those through Jupyter.

When working on a `.ipynb` notebook:

- A JupyterLab server (shared with PyCharm) is exposed via the Jupyter MCP server.
- Connect to the target notebook first with `use_notebook`. If none is connected,
  do that before running anything — do not fall back to terminal python for notebook work.
- Add and run code as new cells via `insert_execute_code_cell`, so the work stays
  visible and reproducible inside the notebook.
- Re-run existing cells with `execute_cell`; edit cells with `edit_cell_source` /
  `overwrite_cell_source`.
- Use `execute_code` only for throwaway checks that shouldn't persist as a cell.
- Still use Bash for non-Python shell tasks (git, file ops, installs) even during
  notebook work.

## Core architecture

Note the two similarly-scoped packages: **`src/training/`** is the training *framework* (the `Trainer`,
`TrainingRun`, callbacks, validation strategies, and the pluggable training styles under
`src/training/styles/`), while the top-level **`experiments/`** package holds the paper experiments that
*configure* that framework. (`src/training/` was called `src/experiments/` and `src/training/styles/` was
`src/experiments/training/` — old paths in stale notebooks or branches refer to these.)

The system composes four orthogonal pieces, wired together by a `Trainer` that owns the training loop:

1. **Model (`ModelSpec` → `nn.Module`)** — `src/models/`
2. **Training style (`TrainingBase`)** — *how* the model is trained — `src/training/styles/`
3. **Validation strategy (`ValidationStrategy` → `DataSplit`s)** — *how* data is split — `src/training/validation/`
4. **Data module (`SnailDataModule`)** — loads images+measurements into GPU tensors — `src/datasets/`

A `TrainingRun` (`src/training/training_run.py`) bundles a list of model specs + one training style +
one trainer + dataset + splits, then trains every (model_spec × split) combination, attaching callbacks.
`ExperimentBase` (`experiments/experiment_base.py`) builds the `TrainingRun`s for an
experiment (baseline classification runs and embedding/metric-learning runs).

### The Spec/Network pattern (important, used everywhere)

Every model has two classes: a serializable **`*Spec`** (config object) and the **`*Network`** (`nn.Module`)
it builds. Specs subclass `ModelSpec` (`src/models/model_spec.py`):

- `spec.build()` constructs the network; `build(n_outputs=...)` builds from a `deepcopy` with those
  fields overridden, so the original spec is left untouched (it no longer mutates `self` in place).
- `ModelSpec.__init_subclass__` wraps every subclass `__init__` to record its constructor args into
  `self._init_params`. This powers `to_params_dict()` / `from_params_dict()` JSON (de)serialization,
  including **nested specs** (e.g. a `MultimodalSpec` containing a backbone spec). So: a spec must be
  fully reconstructible from its `__init__` arguments — don't compute essential state outside `__init__`.
- Subclasses are looked up by class name via `_existing_configs_by_name`, so spec class names are part
  of the on-disk format. Saved as `model.conf.json` (the config that rebuilds the `model.weights.pt`
  weights; the two live in sibling `run_metadata/` and `model_snapshots/` subtrees — see Results layout).
- Each spec defines a **`name` property** that becomes a directory-name component in results/logs paths
  (e.g. `embedding_classifier(multimodal(mobilenetv3_small_100.lamb_in1k,emb=128,feats=18))`).
  Changing `name` changes output paths.

Specs: `EmbeddingClassifierSpec` (encoder + MLP head), `MultimodalSpec` (image backbone + tabular branch),
backbone specs `MobileNetSpec`/`MobileNetTimmSpec`/`EfficientNet`/`ResNetSpec` (mostly `TimmSpec`
wrappers around `timm.create_model`). `train_from_layer="blocks.5"` freezes everything before that named
layer (partial fine-tuning); `freeze_pretrained_weights` freezes the whole backbone; `prepend_batch_norm`
prepends a `BatchNorm2d(3)` so the **model normalizes its own image inputs** (see the normalization gotcha
under Data conventions). `TimmSpec` now builds with `num_classes=n_outputs` directly (the backbone's own
head produces the embedding) rather than `num_classes=0` + a separate head.

- **`MultimodalSpec`** (`src/models/multimodal.py`): the tabular branch is *upscaled* (a Linear →
  BatchNorm → SiLU → Dropout block) to `image_embedding_dim // 2` before being concatenated with the image
  embedding, so the numeric measurements aren't swamped by the much larger image vector. Only the first
  `n_numerical_features` (6) tabular columns are BatchNorm'd; one-hot categoricals pass through. Fields:
  `image_embedding_dim`, `num_tabular_features`, `hidden_dim`, `norm_outputs`, and **modality dropout**
  `p_drop_image` / `p_drop_tabular` — per-sample, training-only zeroing of one (never both) post-encoding
  modality so neither branch can atrophy (a no-op at inference, so saved models are unaffected). Note the
  spec field is `image_embedding_dim` (renamed from `image_embedding_dimension`) and `norm_outputs`
  (renamed from `normalize_outputs`).

### Trainer and the callback/hook model

`Trainer` (`src/training/trainer.py`) holds only **static config** (`epochs`, `batch_size`, `device`,
`optimizer_config`, and the model-selection criterion `monitor_metric` / `monitor_mode`) and runs the
loop. **Per-run mutable state lives in a `TrainState`** dataclass (`src/training/train_state.py`) built
by `Trainer.setup`: `current_epoch`, `total_epochs`, `optimizer`, `lr_scheduler`, `weight_decay_scheduler`,
dataloaders (`train_dataloader` / `test_dataloader` / optional `val_dataloader`), `current_phase`
(`"train"`/`"val"`/`"test"`), `model_spec` (the *wrapped* spec), `dataset`, `split`, `training_style`.
Hooks receive `(state, model)` — the loop and the hooks share the one mutable `TrainState` instance, so
the loop advances `state.current_epoch`/`state.current_phase` and any field a hook reassigns is visible to
the loop.

- **Validation set + best-model selection (key change).** The loop's behaviour now branches on
  `split.has_validation`:
    - *Without* a validation set (legacy; retraining, etc.): each epoch trains then evaluates the
      **test** set, and the final model is the last-epoch model. Hooks fire `on_train_start` → per epoch
      `on_train_epoch_end` / `on_test_epoch_end` → `on_train_end`.
    - *With* a validation set: each epoch evaluates the **validation** set (firing
      `on_validation_epoch_end`), the Trainer snapshots the weights with the best validation
      `monitor_metric` (`_track_best`, respecting `monitor_mode`), and **only after training** restores
      those best weights and evaluates the **test** set exactly once. So reported `test/*` metrics describe
      the *selected* model, not the last epoch. If `monitor_metric` is absent from the style's validation
      metrics, selection is skipped and the last-epoch model is kept (logged once).
- **Post-hoc calibration (temperature scaling).** In the *with-validation* path only, after restoring the
  best-val weights and **before** the single test eval, the Trainer calls `training_style.fit_calibration`
  (`TrainingBase` default no-op). The classification styles override it to fit a `TemperatureScaler`
  (`src/models/temperature.py`, Guo et al. 2017) on the **validation** set via LBFGS on plain NLL. The
  scaler is a `T=1` identity until fitted, lives **inside** `EmbeddingClassifierNetwork` (gated by
  `EmbeddingClassifierSpec.temperature_scaling`), divides only the logits (the embedding space / kNN probe
  bypass it), and reverts to `T=1` if the fit doesn't improve NLL. `T` is a non-trainable `Parameter`, so it
  rides in the `state_dict` (weights) and a reloaded model is calibrated automatically — the *flag* is in
  `model.conf.json`, the *value* in `model.weights.pt`. **The reported `test/*` metrics therefore describe
  the calibrated model** (temperature is monotonic, so only confidence-based metrics — `f1_macro@0.8`,
  `HighConfidenceRate`, `ece`, `nll` — move; argmax metrics are unchanged). There is no separate
  uncalibrated test pass: for an uncalibrated baseline, run with `calibrate=False`
  (`EmbeddingClassificationTraining`) or `temperature_scaling=False` (the spec). Enabled by default on the
  classification baselines (`temperature_scaling=True` at the `EmbeddingClassifierSpec` sites in
  `experiment_base.py`) and on `EmbeddingClassificationTraining`.
- **Training styles** (`TrainingBase`, `src/training/styles/`) implement `training_step` /
  `test_step` (+ optional `validation_step`) and own three metric `Tracker`s: `train_metrics`,
  `val_metrics`, `test_metrics`. They also implement `wrap_backbone_spec` (e.g. wrap a backbone spec in
  an `EmbeddingClassifierSpec`), `configure` (build optimizer/schedulers, register extra learnable
  params), and an optional `train_sampler` hook (return a custom sampler, e.g. `MPerClassSampler` for
  metric learning; the Trainer then trains over the *deduplicated* indices to avoid double-balancing
  data the split already oversampled). Examples: `ClassificationTraining`, `EmbeddingClassificationTraining`,
  `EmbeddingKnnTraining` (embedding-only, kNN-probed), `EmbeddingTraining`,
  `SelfSupervisedClassificationTraining`, `SelfSupervisedEmbeddingTraining` (NTXent/InfoNCE contrastive),
  self-supervised (`byol`, `dino`).
- **Callbacks** (`src/training/callbacks/`): `PrintMetricsCallback`, `LogMetricsCallback`
  (TensorBoard + CSV), `SaveModelStateCallback`, `PlotEmbeddingsCallback` (t-SNE of the embedding space).
  The callback hooks are `on_train_start` / `on_train_epoch_end` / `on_validation_epoch_end` /
  `on_test_epoch_end` / `on_train_end` (the old `on_train_epoch_start` / `on_test_epoch_start` stubs were
  removed). `PrintMetricsCallback` skips array-valued metrics (e.g. `confusion_matrix`, `f1_all`).

### Metrics (`src/logging_utils/metrics.py`)

A `Tracker` collects `Metric`s and computes a `{name: value}` dict. Notable: `Accuracy`, `TopKAccuracy`,
`SklearnMetric` (wraps any sklearn metric — `f1_macro`/`precision`/`recall` are tracked for
classification), `F1Score`, `ConfusionMatrix`, `MeanMetric`, `ScalarValue`, and the
**confidence-thresholded** metrics `ConfidentSklearnMetric` (an sklearn metric over only predictions whose
max-softmax confidence ≥ threshold) and `HighConfidenceRate` (both default to threshold **0.8**, lowered
from 0.95 to sit in the populated part of the confidence distribution under `label_smoothing=0.1`), plus
the **calibration** metrics `ExpectedCalibrationError` (`ece`, 15-bin) and `NegativeLogLikelihood` (`nll`)
— both confidence-sensitive, so they move under temperature scaling (see the Trainer calibration note).
A `Tracker` can **compose** other trackers
via `include=(...)` + `prefixes=(...)`: `reset`/`compute` cascade into the included trackers but `update`
does **not** (each is updated at its own source), so a wrapping style re-exposes an inner training's
metrics under e.g. an `embedding/` or `ssl/` prefix without double counting.

### Embedding / metric learning

`src/training/styles/embedding_strategies/` wraps **pytorch-metric-learning** losses (`Siamese`,
`Triplet`, `EasyHardTriplet`, `ArcFace`, `CosFace`, `SoftTriple`, `Margin`, `SNR`, `NormalizedSoftmax`,
`SupCon`). A strategy bundles a loss + miner + distance metric, and is the single source of truth for
whether the embedding head L2-normalizes its output (driven by the strategy's distance metric). **Dynamic
margin** (the `_dyn` variants in experiment configs) scales the margin per class pair using
`class_distances` — a matrix of **cophenetic phylogenetic distances** between species, so taxonomically
closer species get a smaller margin. `class_distances=None` falls back to a uniform margin.

- **VICReg anti-collapse** (`src/training/styles/vicreg.py`): `EmbeddingTraining` and the
  self-supervised methods add a variance (hinge each embedding dimension's batch std above a target) +
  covariance (decorrelate dimensions) regularizer to stop the *encoder* embedding collapsing onto a point
  or a low-rank line. Weighted by `variance_weight` / `covariance_weight` (set both to 0 to disable).
- **kNN probe** (`src/training/styles/knn_evaluation.py`, `knn_probe` / `KnnProbeResult`): a
  label-free probe that fits a kNN on the train embeddings and scores the held-out embeddings —
  `f1_macro_knn` and `knn_neighbor_hit_rate`. It is the eval/selection signal for
  the embedding-only runs (`EmbeddingKnnTraining`), which have no classifier metric, so their Trainer
  selects on `f1_macro_knn`. `ExperimentBase` builds parallel run families to compare these:
  supervised embedding+classifier vs. embedding-only vs. self-supervised (NTXent) embedding-only vs.
  self-supervised+classifier — isolating what the classifier head and the species labels each contribute.

## Data conventions

- **Whole dataset lives on the GPU.** `SnailDataModule.set_device` moves all tensors (and
  `class_distances`) onto the device once; `CustomTensorDataset` keeps everything in a single tensor per
  modality. This is fast but memory-bound — large backbones/datasets can OOM (see README VRAM notes).
- `CustomTensorDataset.__getitems__` (note plural) is implemented for fast **batched** index access;
  `BatchDataLoader` relies on it.
- A sample is `(data, target)` where `data` is a single image tensor (image-only) or a tuple
  `(image, tabular_features)` (multimodal). `apply_multimodal_augs` (`src/datasets/__init__.py`) encodes
  the convention: a *tuple* of augmentations means "augment both modalities"; a single augmentation on a
  tuple input means "augment only the image, pass tabular through".
- **Unlabeled / novel-class convention:** a target is "unknown" iff it is **negative**, encoded as
  `-(original + 1)` (so original `0` becomes `-1`, and it is reversibly restorable via
  `restore_original_targets`). Used to hide held-out samples for the novel-site experiments.
- Tabular preprocessing (passthrough of the 6 numeric measurements `AL,WPW,SL,SW,WBW,AW`, then one-hot of
  the categoricals `country`/`ecoregionID`/`geol_carb`/… ) lives solely in
  `RadomaniolaDataModule._load_processed_values_dataset_df` (a duplicate copy in the old
  `experiments/utils/` was removed). The numeric measurements are the **first 6** tabular
  columns (augmentations and the multimodal BatchNorm reference `range(0, 6)`); `habitattype` was dropped
  (only 2 distinct values). Which columns are categorical is toggled by commented `categorical_features`
  entries — keep the numeric-first ordering if you change them.
- **Image normalization gotcha:** the image pipeline only **resizes** (`default_image_transform` pads
  images then resizes to 224×224; `TrainingRun.image_normalization` resizes to 224×224 with the ImageNet
  `Normalize` step **commented out**). Input normalization is instead delegated to the model's front
  `BatchNorm2d` via `prepend_batch_norm=True` on the backbone. A backbone built *without*
  `prepend_batch_norm` would therefore receive unnormalized images.
- Specimen → class mapping: the class label is the prefix of the `specimen` id before the first `_`.

## Validation / splits

`ValidationStrategy.split(datamodule)` yields
`DataSplit(name, train_indices, test_indices, val_indices=None, unlabeled_indices=None)`
objects. Implementations: `CrossValidation`, `Holdout` (hold out whole **sites** or classes by attribute),
`RetrainingHoldout`, `ReducedSizeFullRetrainingHoldout`. `balance=` ("train"/"test"/"all"/"none")
oversamples minority classes by **repeating their indices** (`balance_indices`); `stratify=`
("target"/"site"/"none"). `CheckedLiteralsMixin` validates that `Literal`-typed constructor args hold
allowed values.

- **`val_indices` / `has_validation` / `eval_indices`.** A split may now carry a validation set; when it
  does, the Trainer model-selects on it and keeps the test set for a single final eval (see the Trainer
  section). `eval_indices` is the per-epoch monitoring set (val if present, else test). `Holdout` and the
  retraining strategies build the validation set by **k-folding the known data** (`_train_val_folds`,
  stratified with a `KFold` fallback) against a fixed test set, so each repeat gets a different disjoint
  validation fold; held-out-class / held-out-site samples reserved for validation are combined in via
  `_combine_validation`. With `repeats < 2` k-fold is undefined, so no validation set is produced and the
  Trainer falls back to last-epoch behaviour. Folding happens **before** balancing so no oversampled
  sample leaks into validation.
- **`unlabeled_indices` / `has_unlabeled` (transductive SSL).** A split may also carry a *deterministic*
  pool of held-out samples a run may train on **unlabeled**. `Holdout` sets it to the held-out class
  (raw, pre-balance); the retraining strategies set it to the not-yet-promoted, not-reserved remainder
  (i.e. `== test_indices`); `CrossValidation` leaves it `None`. It is kept **separate from
  `train_indices`** so the labeled split — and thus the kNN probe / test / val evals, which read
  `split.train_indices` and `state.dataset` — is bit-identical whether or not a run consumes the pool.
  Only a `TrainingRun` flagged `include_unlabeled_train_data` uses it: `Trainer.setup` then builds a
  *train-only* dataset view (`_unlabeled_train_view`) whose 1-D target tensor is cloned and flipped to
  the `-(x+1)` unknown encoding at those indices (feature tensors shared, original dataset untouched) and
  appends them to the train indices. So a supervised run and its `+unlabeled` SSL counterpart share the
  exact same labeled split — a paired comparison of *what the unlabeled target data buys*. This replaced
  an older global-mutation approach; no new RNG is consumed, so labeled splits match the labeled-only
  experiments at the same `--random_state`.

## Results layout

Output paths are built from object `name`s, so they are self-describing. Under each run's timestamp,
**every artifact kind gets its own top-level subtree** (the `*_DIR` constants on `TrainingRun`), all
sharing the same `<run_name>/<model_name>/<split_name>` sub-hierarchy:

```
results/<dataset>/<experiment_name>/<timestamp>/
  model_snapshots/<run_name>/<model_name>/<split_name>/epoch<NN>-model.weights.pt  # SaveModelStateCallback
  logged_metrics/ <run_name>/<model_name>/<split_name>/tracked_metrics.csv         # LogMetricsCallback (CSV)
  embedding_plots/<run_name>/<model_name>/<split_name>/embeddings_epoch<NN>.svg    # PlotEmbeddingsCallback
  run_metadata/   split_info.json                                                  # one per experiment (shared splits)
  run_metadata/   <run_name>/<model_name>/{model.conf.json, test_summary.csv}

# TensorBoard event files go to a SEPARATE tree (TrainingRun.log_root, typically logs/), NOT under
# results/, so the bulky event files need not be downloaded with the results:
logs/<dataset>/<experiment_name>/<timestamp>/<run_name>/<model_name>/<split_name>/  # LogMetricsCallback (TB)
```

`split_name` is `<split_type>=<index>`: `split=3` (`CrossValidation`), `fold=2` (`Holdout`), or the
compound `holdout_class,fold,n_samples=...` (the retraining strategies). `collect_results`
(`experiments/__init__.py`) globs the per-split results CSVs
(`CustomSummaryWriter.RESULTS_FILE_NAME`) under `logged_metrics/` and reconstructs `split_type`,
`split_index`, `network`, `experiment` **by parsing the `<run>/<model>/<split>` path tail** (its
`parents[...]` indices count up from the file, so the `logged_metrics` top level does not shift them) —
keep that tail's depth/structure consistent if you change naming. `model.conf.json` is the **wrapped**
spec (`training_style.wrap_backbone_spec(model_spec)`, i.e. what was actually built and checkpointed,
e.g. a backbone wrapped in an `EmbeddingClassifierSpec` with its temperature layer), not the bare
`model_spec`, so the config can rebuild the saved weights; the **directory** still uses the original
`model_spec.name` for path-parsing. A single `split_info.json` (at the `run_metadata` root, since every
run in an experiment trains on the *same* splits) holds the actual train/test/val indices (so a saved
model's performance can be reproduced later), and per-model `test_summary.csv` is the final test
metrics aggregated as **mean ± std across splits** (array-valued metrics like `confusion_matrix` /
`f1_all` are dropped via `exclude_array_metrics`, and the summary is also logged). `src/training/saved_models.py`
reloads across these subtrees — it reads `model.conf.json`/`split_info.json` from `run_metadata/` and
bridges to the matching `model_snapshots/` weights (with a fallback for the old single-tree layout).

## Conventions & gotchas

- **Implicit-contract docstrings** — the four trickiest, non-local invariants are documented at the
  source. Read these before touching the relevant area: the `Trainer` / `TrainState` docstrings
  (`src/training/trainer.py`, `train_state.py` — hook lifecycle + the per-run state hooks receive), the
  `ModelSpec` class docstring (`src/models/model_spec.py`, "reconstructible from `__init__` args" +
  `name`/class-name as on-disk format), the unlabeled-target convention notes in
  `src/datasets/radomaniola.py`, and the path-parsing note in
  `collect_results` (`experiments/__init__.py`).
- Reproducibility: seeds (`torch`, `cuda`, `numpy`) are set in `ExperimentBase.__init__`;
  `--random_state` overrides, otherwise a random seed is drawn and logged.
- Notebooks: `notebooks/graphs.ipynb` reproduces paper figures (uses **plotnine**);
  `explore_embeddings.ipynb` inspects embedding spaces; `end_to_end.ipynb` walks the full
  train-and-apply pipeline (confidence analysis, t-SNE, Grad-CAM).
- Lots of intentionally **commented-out alternative configs** are kept inline in
  `experiment_base.py` (augmentation variants, loss weighting schemes). They're a menu of
  tried options, not dead code to delete blindly.
- Python 3.13, CUDA ~13.2, PyTorch 2.x, `timm`, `pytorch-metric-learning`, `scikit-learn`,
  `plotnine` (pinned in `requirements.txt`).
- Untracked working files at repo root (`settings.json`, `pretrained_results.tex`, `*.Identifier`)
  are scratch/experiment artifacts, not part of the library.
