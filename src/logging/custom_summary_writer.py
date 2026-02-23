from pathlib import Path
from typing import Any

import pandas as pd
import plotnine as p9
from torch.utils.tensorboard import SummaryWriter


class CustomSummaryWriter(SummaryWriter):
    INITIAL_TABLE_SIZE = 16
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
        self.tabular_values = pd.DataFrame(index=range(self.INITIAL_TABLE_SIZE))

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
        if tag not in self.tabular_values.columns:
            self.tabular_values[tag] = pd.NA

        while global_step >= len(self.tabular_values.index):
            self.tabular_values = self.tabular_values.reindex(index=range(len(self.tabular_values.index) * 2))
        self.tabular_values[tag][global_step] = scalar_value
        super().add_scalar(tag, scalar_value, global_step, walltime, new_style, double_precision)

    def add_figure(
            self, tag: str, image: p9.ggplot, global_step=None, close=True, walltime=None
    ):
        file_name = self.results_dir / f"{tag}-epoch{global_step}.svg"
        image.save(file_name, dpi=300, verbose=False)
        super().add_figure(tag, image.draw(), global_step, close, walltime)

    def close(self) -> None:
        self.tabular_values.dropna(how='all').to_csv(self.results_dir / self.RESULTS_FILE_NAME, index=True,
                                                     index_label='global_step')
        super().close()
