from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as transforms
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from torch import nn
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from src.datasets import CustomTensorDataset


class SnailDataModule(Dataset, ABC):
    default_image_transform = transforms.Compose([
        transforms.Resize((300, 400), antialias=True),
        transforms.ToImage(),
        transforms.Pad((25, 75)),
        transforms.ToDtype(torch.float32, scale=True)
    ])

    def __init__(self, image_dataset_path: Path, values_dataset_path: Path, transform: nn.Module = None):
        self.image_dataset_path = image_dataset_path
        self.values_dataset_path = values_dataset_path
        self.dataset: CustomTensorDataset | None = None
        self.collection_sites: np.ndarray | None = None
        self.classes: list[str] | None = None
        self.class_to_idx: dict[str, int] | None = None
        self.n_classes = 0
        self.n_values = 0
        self.image_transform = transform or self.default_image_transform

    @abstractmethod
    def setup(self) -> None:
        ...

    def __len__(self):
        return self.dataset.__len__()

    @property
    def targets(self) -> np.ndarray:
        return self.dataset.targets

    def set_device(self, device: str):
        self.dataset = CustomTensorDataset(*(t.to(device) for t in self.dataset.tensors))
        return self

    @property
    def image_dataset(self):
        return CustomTensorDataset(self.dataset.tensors[0], self.dataset.tensors[-1])

    def __getitem__(self, index):
        return self.dataset.__getitem__(index)

    def __getitems__(self, indices):
        return self.dataset.__getitems__(indices)

    # --- Unlabeled / novel-class target convention -------------------------------------------------
    # A target is treated as "unknown" (held out / novel species) iff it is NEGATIVE. To keep the
    # original class recoverable we encode it as -(original + 1): original 0 -> -1, 1 -> -2, etc.
    # (plain negation would make class 0 indistinguishable from a labeled 0). `restore_original_targets`
    # inverts this. Consumers rely on it: SelfSupervisedClassificationTraining masks the
    # classification loss with `target >= 0`, so only labeled samples are supervised while the
    # self-supervised loss still sees every sample.
    def unlabel_site(self, collection_site_ids: int | list[int]):
        """Mark all samples from the given collection site(s) as unknown (see convention above)."""
        self.unlabel_target(mask=torch.isin(torch.tensor(self.collection_sites), torch.tensor(collection_site_ids)))

    def unlabel_class(self, class_ids: int | list[int]):
        self.unlabel_target(mask=torch.isin(torch.tensor(self.collection_sites), torch.tensor(class_ids)))

    def restore_labels(self):
        self.unlabel_target(mask=self.dataset.tensors[-1] < 0)

    def unlabel_target(self, mask: torch.Tensor):
        # Toggles the unknown-encoding on the masked targets: original <-> -(original + 1).
        # Self-inverse, so calling it again on the same (now-negative) entries restores them.
        self.dataset.tensors[-1][mask] = -(self.dataset.tensors[-1][mask] + 1)

    @staticmethod
    def restore_original_targets(targets: np.ndarray):
        # Inverse of the unknown-encoding (-(x + 1)); leaves already-positive (labeled) targets as-is.
        mask = targets < 0
        return np.where(mask, -(targets + 1), targets)


class RadomaniolaDataModule(SnailDataModule):

    def __init__(self, image_dataset_path, values_dataset_path, class_distances_path=None, transform=None):
        super().__init__(image_dataset_path, values_dataset_path, transform)
        self.class_distances_path = class_distances_path
        self.class_distances: Optional[torch.Tensor] = None

    def setup(self):
        image_dataset_df = self._load_image_dataset_df()
        values_dataset_df = self._load_processed_values_dataset_df()
        merged_dataset_df = image_dataset_df.merge(values_dataset_df, on="specimen", how="inner")

        self.dataset = CustomTensorDataset.from_dataframe(
            merged_dataset_df.drop(columns=["collection_site", "specimen"]),
            tensor_columns=["image"],
            target_column="target",
        )
        self.collection_sites = merged_dataset_df["collection_site"].to_numpy()
        self.n_values = self.dataset.tensors[1].size(-1)
        self.n_classes = len(np.unique(self.dataset.targets))

        if self.class_distances_path is not None:
            class_distances = self._load_class_distances()
            present_classes = merged_dataset_df["specimen"].map(lambda s: s.split("_")[0]).unique()
            available_class_names = sorted(list(set(class_distances.columns) & set(present_classes)))
            # ensure values have the default torch float type,
            # pandas is using float64 and the values need to be of the same type as other
            # torch float values
            self.class_distances = torch.tensor(
                class_distances.loc[available_class_names][available_class_names].values,
                dtype=torch.float,
            )

    def set_device(self, device: str):
        if self.class_distances is not None:
            self.class_distances = self.class_distances.to(device)
        return super().set_device(device)

    def _load_image_dataset_df(self) -> pd.DataFrame:
        raw_dataset = ImageFolder(self.image_dataset_path, transform=self.image_transform)
        # Mirror ImageFolder.classes / .class_to_idx: class names indexed by their
        # integer target, and the inverse name -> target mapping.
        self.classes = list(raw_dataset.classes)
        self.class_to_idx = dict(raw_dataset.class_to_idx)

        image_df = pd.DataFrame([{
            "specimen": Path(path).stem,
            "image": raw_dataset.transform(raw_dataset.loader(path)),
            "target": target
        } for path, target in raw_dataset.samples
        ])

        return image_df

    def _load_processed_values_dataset_df(self) -> pd.DataFrame:
        data = pd.read_excel(self.values_dataset_path)

        categorical_features = [
            "country",
            "ecoregionID",
            "geol_carb",
            "geol_silic",
            "geol_volc",
        ]
        categorical_transformer = Pipeline(steps=[("encoder", OneHotEncoder(drop='first', sparse_output=False))])
        numerical_features = ["AL", "WPW", "SL", "SW", "WBW", "AW"]
        other_features = ["specimen", "collection_site"]
        preprocessing = ColumnTransformer(
            transformers=[
                ("other", "passthrough", numerical_features + other_features),
                ("categorical", categorical_transformer, categorical_features),
            ],
            remainder='drop',
            sparse_threshold=0
        ).set_output(transform='pandas')

        processed_data = preprocessing.fit_transform(data)
        processed_data.columns = [c.replace("other__", "") for c in processed_data.columns]

        return processed_data

    def _load_class_distances(self) -> pd.DataFrame:
        return pd.read_csv(self.class_distances_path, sep="\t", index_col=0)
