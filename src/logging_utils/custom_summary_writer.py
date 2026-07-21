from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotnine as p9
from torch.utils.tensorboard import SummaryWriter


class CustomSummaryWriter(SummaryWriter):
    RESULTS_FILE_NAME = "tracked_metrics.csv"

    def __init__(
            self,
            log_dir: Path = None,
            results_dir: Path = None,
            comment="",
            purge_step=None,
            max_queue=10,
            flush_secs=120,
            filename_suffix="",
    ):
        super().__init__(log_dir, comment, purge_step, max_queue, flush_secs, filename_suffix)
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        # Long/tidy storage: one record per (global_step, phase, metric). Keyed so a repeated write for
        # the same combination overwrites (matching the previous wide-table .at[] semantics).
        self.tabular_values: dict[tuple[int, str, str], Any] = {}

    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None):
        for tag, scalar_value in tag_scalar_dict.items():
            self.add_scalar(f"{main_tag}/{tag}", scalar_value, global_step, walltime)

    def add_scalar(self,
                   tag: str,
                   scalar_value: Any,
                   global_step: int = None,
                   walltime: float = None,
                   new_style: bool = False,
                   double_precision: bool = False) -> None:
        # The tag is "<phase>/<metric>" (e.g. "train/loss"); the metric part may itself contain "/"
        # (composed trackers add prefixes like "embedding/"), so split on the first "/" only.
        phase, _, metric = tag.partition("/")

        if isinstance(scalar_value, np.ndarray):
            scalar_value = scalar_value.tolist()
        else:
            # don't log arrays to tensorboard
            super().add_scalar(tag, scalar_value, global_step, walltime, new_style, double_precision)
        self.tabular_values[(global_step, phase, metric)] = scalar_value

    def add_figure(
            self, tag: str, image: p9.ggplot, global_step=None, close=True, walltime=None
    ):
        file_name = self.results_dir / f"{tag}-epoch{global_step}.svg"
        image.save(file_name, dpi=300, verbose=False)
        super().add_figure(tag, image.draw(), global_step, close, walltime)

    def close(self) -> None:
        records = [
            {"global_step": global_step, "phase": phase, "metric": metric, "value": value}
            for (global_step, phase, metric), value in self.tabular_values.items()
        ]
        df = pd.DataFrame.from_records(records, columns=["global_step", "phase", "metric", "value"])
        df.to_csv(self.results_dir / self.RESULTS_FILE_NAME, index=False)
        super().close()
