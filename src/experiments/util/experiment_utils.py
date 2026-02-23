from math import ceil

import numpy as np
import pandas as pd
import plotnine as p9
import torch
from torch.nn import Module
from torch.utils.data import Dataset
from torchvision.transforms import Compose
from umap.umap_ import UMAP

from src.datasets import apply_multimodal_augs


def balance_indices(indices: np.array, targets: np.array) -> np.array:
    """
    Create approximately balanced dataset by repeating all indices of underrepresented
    classes until all classes have approximately the same number of samples
    """
    unique_targets = np.unique(targets)
    sample_counts = np.array([len(np.where(targets == t)[0]) for t in unique_targets])
    max_count = max(sample_counts)
    index_list = []

    for target_class, num_samples in zip(unique_targets, sample_counts):
        class_indices = indices[np.argwhere(targets == target_class)]
        # multiplier * num_samples \in [max_count - num_samples/2, max_count + num_samples/2)
        multiplier = ceil((max_count - num_samples / 2) / num_samples)

        index_list.append(np.repeat(class_indices, multiplier))

    balanced_indices = np.concatenate(index_list)
    return balanced_indices


def move_to_device(*tensors, device="cuda"):
    def __move(obj):
        if type(obj) in [list, tuple]:
            return tuple(__move(x) for x in obj)
        else:
            return obj.cuda()

    return tuple(__move(t) for t in tensors)


def plot_embeddings(
        model: Module,
        train_dataset: Dataset,
        test_dataset: Dataset,
        class_names: list[str] = None,
        transform: Compose = None,
):
    assert hasattr(
        model, "get_embedding"
    ), f"model of type {type(model).__name__} does not implement get_embedding method"

    data = {"train": train_dataset, "test": test_dataset}
    dfs = []
    umap_reducer = None
    for phase in ["train", "test"]:
        if len(data[phase]) == 0 or data[phase] is None:
            continue
        model.eval()
        with torch.no_grad():
            model_input = data[phase][:][0]
            if transform is not None:
                model_input = apply_multimodal_augs(model_input, transform)
            embeddings = model.get_embedding(model_input).detach().cpu().numpy()
            targets = data[phase][:][1].detach().cpu().numpy()

        if embeddings.shape[1] > 2:
            if umap_reducer is None:
                umap_reducer = UMAP(n_components=2).fit(embeddings)
            embeddings = umap_reducer.transform(embeddings)
        if class_names is not None:
            labels = class_names[targets]
        else:
            labels = targets
        df = pd.DataFrame(
            {
                "dim1": embeddings[:, 0],
                "dim2": embeddings[:, 1],
                "label": labels,
                "set": phase,
            }
        )
        dfs.append(df)
    data = pd.concat(dfs)
    data["label"] = pd.Categorical(data["label"])
    data["set"] = pd.Categorical(
        data["set"], categories=["train", "test"], ordered=False
    )
    plt = (
            p9.ggplot(data)
            + p9.geom_point(
        p9.aes(x="dim1", y="dim2", color="label", shape="set"), size=2.5
    )
            + p9.guides(
        color=p9.guide_legend(ncol=2, byrow=False),
        shape=p9.guide_legend(ncol=1, byrow=False),
    )
            + p9.labs(color="Species", shape="Dataset")
    )

    return plt
