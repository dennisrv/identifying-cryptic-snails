import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as transforms

from src.models import ModelSpec
from src.training.callbacks import PlotEmbeddingsCallback, LogMetricsCallback, PrintMetricsCallback, \
    SaveModelStateCallback
from src.training.validation import DataSplit
from .styles import TrainingBase
from .trainer import Trainer

logger = logging.getLogger(__name__)


class TrainingRun:
    MODEL_CONFIG_FILE = "model.conf.json"
    SPLIT_INFO_FILE = "split_info.json"
    # Top-level directories under the run's results root, one per artifact kind. Each callback writes
    # into its own subtree (so e.g. all weight snapshots for an experiment live under one directory),
    # and non-callback artifacts (spec, summaries, split indices) collect under METADATA_DIR. All four
    # mirror the same ``<run>/<model>[/<split>]`` sub-hierarchy. See ``run`` and ``saved_models``.
    SNAPSHOTS_DIR = "model_snapshots"  # SaveModelStateCallback -> epoch<NN>-model.weights.pt
    METRICS_DIR = "logged_metrics"  # LogMetricsCallback -> tracked_metrics.csv + TensorBoard
    PLOTS_DIR = "embedding_plots"  # PlotEmbeddingsCallback -> embeddings_epoch<NN>.svg
    METADATA_DIR = "run_metadata"  # model.conf.json, test_summary.csv, split_info.json
    image_normalization = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        # transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    def __init__(
            self,
            name: str,
            model_specs: list[ModelSpec],
            training_style: TrainingBase,
            trainer: Trainer,
            dataset: Dataset,
            splits: list[DataSplit],
            results_root: Path,
            log_root: Path,
            print_metrics: bool = True,
            log_metrics: bool = True,
            save_model_snapshots: bool = True,
            plot_embeddings: bool = True,
            exclude_array_metrics: bool = True,
            include_unlabeled_train_data: bool = False,
    ):
        self.name = name
        self.model_specs = model_specs
        self.training_style = training_style
        self.trainer = trainer
        self.dataset = dataset
        self.splits = splits
        self.results_root = results_root
        self.log_root = log_root
        self.print_metrics = print_metrics
        self.log_metrics = log_metrics
        self.save_model_snapshots = save_model_snapshots
        self.plot_embeddings = plot_embeddings
        # Array-valued test metrics (e.g. confusion_matrix, f1_all) have no meaningful
        # mean +- std, so they are dropped from the cross-split summary by default.
        self.exclude_array_metrics = exclude_array_metrics
        # When True, each split's held-out ``unlabeled_indices`` are added to the train dataloader
        # (unlabeled, ``-(x + 1)`` encoded) -- the transductive SSL variant. A no-op for splits without
        # an unlabeled pool. The labeled train/test/val split is unchanged, so this run is directly
        # comparable to its labeled-only counterpart (see DataSplit.unlabeled_indices).
        self.include_unlabeled_train_data = include_unlabeled_train_data

    def run(self):
        # Each artifact kind lives under its own top-level directory (see the *_DIR constants), all
        # sharing the ``<run>/<model>/<split>`` sub-hierarchy. Callbacks create their own output dirs.
        metadata_run_dir = self.results_root / self.METADATA_DIR / self.name
        metadata_run_dir.mkdir(parents=True, exist_ok=True)
        # train models on each of the dataset splits
        for model_spec in self.model_specs:
            model_metadata_dir = metadata_run_dir / model_spec.name
            model_metadata_dir.mkdir(parents=True, exist_ok=True)
            test_metrics_per_split: list[dict] = []
            for split in self.splits:
                run_model_split = Path(self.name) / model_spec.name / split.name
                snapshots_dir = self.results_root / self.SNAPSHOTS_DIR / run_model_split
                metrics_dir = self.results_root / self.METRICS_DIR / run_model_split
                plots_dir = self.results_root / self.PLOTS_DIR / run_model_split
                # TensorBoard event files go under the separate ``log_root`` tree (typically ``logs/``),
                # NOT under ``results/`` -- they are bulky and need not be downloaded with the results.
                tensorboard_dir = self.log_root / run_model_split

                callbacks = []
                if self.print_metrics:
                    callbacks.append(PrintMetricsCallback(console=False, logger=True, interval=self.trainer.epochs,
                                                          exclude=["f1_all", "confusion_matrix"]))
                if self.log_metrics:
                    callbacks.append(LogMetricsCallback(log_dir=tensorboard_dir, results_dir=metrics_dir))
                if self.save_model_snapshots:
                    callbacks.append(SaveModelStateCallback(out_dir=snapshots_dir))
                if self.plot_embeddings:
                    callbacks.append(
                        PlotEmbeddingsCallback(transform=self.image_normalization, out_dir=plots_dir))

                self.trainer.train_model(
                    model_spec=model_spec,
                    training_style=self.training_style,
                    dataset=self.dataset,
                    split=split,
                    callbacks=callbacks,
                    include_unlabeled_train_data=self.include_unlabeled_train_data,
                )
                # Snapshot this split's final test metrics. The training style (and its
                # test_metrics tracker) is reused across splits and reset on the next split's
                # test eval, so copy the buffer now while it still holds this split's results.
                test_metrics_per_split.append(dict(self.training_style.test_metrics.compute()))

                torch.cuda.empty_cache()

            self._summarize_test_metrics(model_metadata_dir, test_metrics_per_split)

            # Save the *wrapped* spec -- the one the training style actually builds and trains (e.g. a
            # backbone wrapped in an EmbeddingClassifierSpec, possibly with a temperature layer). This
            # is what the saved weights correspond to, so saving the bare ``model_spec`` instead would
            # produce a model.conf.json that cannot rebuild the checkpointed network. The metadata
            # directory keeps the original ``model_spec.name`` (path-parsing in collect_results).
            wrapped_spec = self.training_style.wrap_backbone_spec(model_spec)
            wrapped_spec.save_to_file(model_metadata_dir / self.MODEL_CONFIG_FILE)

        # Save split info (train/test/val indices) so a saved model's performance can be reproduced
        # later. Every run in an experiment trains on the *same* splits, so this is written once at the
        # run_metadata root and shared across all runs/models (not duplicated per run). The first run to
        # finish writes it; the rest find it already there.
        split_info_path = self.results_root / self.METADATA_DIR / self.SPLIT_INFO_FILE
        if not split_info_path.exists():
            split_info_path.parent.mkdir(parents=True, exist_ok=True)
            with open(split_info_path, mode="w") as f:
                json.dump([split.to_dict() for split in self.splits], f, cls=NumpyEncoder)

    TEST_SUMMARY_FILE = "test_summary.csv"

    def _summarize_test_metrics(self, model_results_dir: Path, test_metrics_per_split: list[dict]):
        """Aggregate the final test metrics across all splits of a model (mean +- std).

        Reads the in-memory per-split test metrics captured during ``run`` rather than the
        on-disk CSVs, so it works regardless of which logging callbacks are enabled. Array-valued
        metrics (confusion_matrix, f1_all) are dropped by default (``exclude_array_metrics``)
        since a mean/std over them is meaningless. The summary is printed and written to
        ``test_summary.csv`` next to ``model.conf.json``."""
        if not test_metrics_per_split:
            return None

        rows = []
        for metrics in test_metrics_per_split:
            row = {
                name: float(value)
                for name, value in metrics.items()
                if not (self.exclude_array_metrics and np.ndim(value) > 0)
            }
            rows.append(row)

        # keep only metrics that ended up numeric across splits (np.ndim(value) > 0 entries
        # are excluded above; any remaining non-scalars would make a column non-numeric)
        per_split = pd.DataFrame(rows).select_dtypes(include="number")
        if per_split.empty:
            return None

        summary = pd.DataFrame({
            "mean": per_split.mean().round(3),
            "std": per_split.std().round(3),
        })
        summary["summary"] = summary.apply(
            lambda r: f"{r['mean']:.3f} +- {r['std']:.3f}", axis=1)

        summary.to_csv(model_results_dir / self.TEST_SUMMARY_FILE, index_label="metric")
        logger.info("Test metrics for %s / %s (mean +- std over %d splits):\n%s",
                    self.name, model_results_dir.name, len(per_split), summary["summary"].to_string())
        return summary


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
