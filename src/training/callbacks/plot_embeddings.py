from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as p9
import torch
from sklearn.manifold import TSNE
from torch import nn

from src.datasets import apply_multimodal_augs, SnailDataModule
from src.models import EmbeddingNetwork
from src.training.callbacks.callback import Callback, interval_checked
from src.training.train_state import TrainState

logger = logging.getLogger(__name__)


class PlotEmbeddingsCallback(Callback):
    def __init__(self, interval: int = sys.maxsize, transform: nn.Module = None,
                 out_dir: Path = None, image_format: str = "svg", print_image=False, initial_image=False):
        super().__init__(interval)
        self.out_dir = out_dir
        self.transform = transform
        self.format = image_format
        self.print = print_image
        self.initial_image = initial_image
        self.epoch_str_format = None
        out_dir.mkdir(exist_ok=True, parents=True)

    @torch.no_grad()
    def _make_plot(self, state: TrainState, model: EmbeddingNetwork):
        if self.epoch_str_format is None:
            self.epoch_str_format = f"{{:0{len(str(state.total_epochs))}}}"

        # plot train, the validation set (when the split has one) and the test set together, so the
        # held-out test data is always visible regardless of whether a validation set exists.
        set_names = ["train"]
        set_indices = [state.split.train_indices]
        if state.split.has_validation:
            set_names.append("val")
            set_indices.append(state.split.val_indices)
        set_names.append("test")
        set_indices.append(state.split.test_indices)

        model.eval()
        if hasattr(model, "get_embedding"):
            emb_func = model.get_embedding
        else:
            emb_func = model.forward

        embeddings = []
        set_targets = []
        set_labels = []
        with torch.no_grad():
            for set_name, indices in zip(set_names, set_indices):
                unique_indices = np.unique(indices)
                data, targets = state.dataset[unique_indices]
                embeddings.append(emb_func(apply_multimodal_augs(self.transform, data)).cpu().numpy())
                set_targets.append(targets.cpu().numpy())
                set_labels.extend([set_name] * len(unique_indices))

        embeddings = np.concatenate(embeddings, axis=0)

        tsne_embeddings = TSNE(n_components=2).fit_transform(embeddings)
        all_targets = np.concatenate(set_targets)
        all_targets = SnailDataModule.restore_original_targets(all_targets).astype(int)
        plot_data = pd.DataFrame({
            'x': tsne_embeddings[:, 0],
            'y': tsne_embeddings[:, 1],
            'target': all_targets,
            'set': set_labels
        })
        plot_data["target"] = pd.Categorical(plot_data["target"])
        plot_data["set"] = pd.Categorical(
            plot_data["set"], categories=set_names, ordered=False
        )

        size_values = {"train": 2.5, "val": 3.5, "test": 3.5}
        embeddings_plot = (
                p9.ggplot(plot_data)
                + p9.geom_point(p9.aes(x="x", y="y", color="target", shape="set", size="set"))
                + p9.scale_size_manual(values={name: size_values[name] for name in set_names})
                + p9.guides(
            color=p9.guide_legend(ncol=3, byrow=False),
            shape=p9.guide_legend(ncol=1, byrow=False),
        )
                + p9.labs(x="", y="")
                + p9.theme_bw(base_size=14)
                + p9.theme(panel_grid=p9.element_blank(), figure_size=(10, 5))
        )
        plot_name = f"embeddings_epoch{self.epoch_str_format.format(state.current_epoch)}.{self.format}"
        logger.info(f"saving embeddings plot to {self.out_dir / plot_name}")
        embeddings_plot.save(self.out_dir / plot_name, verbose=False)
        if self.print:
            print(embeddings_plot)

    @interval_checked
    def on_train_epoch_end(self, state: TrainState, model: EmbeddingNetwork):
        self._make_plot(state, model)

    def on_train_end(self, state: TrainState, model: EmbeddingNetwork):
        if state.total_epochs % self.interval == 0:
            return
        self._make_plot(state, model)

    def on_train_start(self, state: TrainState, model: nn.Module):
        if self.initial_image:
            self._make_plot(state, model)
