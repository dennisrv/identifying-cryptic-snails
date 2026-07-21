from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, TensorDataset


class CustomTensorDataset(TensorDataset):
    """
    Dataset with all samples in one tensor for easier access.
    Make sure device has enough memory to contain both the dataset and the model.
    """

    def __init__(self, *tensors: torch.Tensor) -> None:
        super().__init__(*tensors)
        self.num_tensors = len(self.tensors)

    @classmethod
    def from_dataset(cls, dataset: Dataset, device: str = "cpu") -> CustomTensorDataset:
        data = []
        targets = []
        for d in dataset:
            data.append(d[0])
            targets.append(d[1])
        return cls(torch.stack(data, dim=0).to(device), torch.tensor(targets).to(device))

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, tensor_columns: list[str], target_column: str,
                       device: str = "cpu") -> CustomTensorDataset:
        tensor_values = [
            torch.stack(
                [t.detach().clone() for t in df[col].values], dim=0
            ).to(device)
            for col in tensor_columns
        ]
        table_values = torch.tensor(
            df.drop(
                columns=tensor_columns + [target_column]
            ).values.astype(np.float32)
        ).to(device)
        target_values = (
            torch.tensor(df[target_column].values.astype(np.int64)).type(torch.LongTensor).to(device)
        )
        # edge case: table_values is empty, creates tensor of shape (len, 0) that we don't want to include
        return cls(*[t for t in [*tensor_values, table_values, target_values] if t.size(-1) > 0])

    @property
    def targets_tensor(self) -> torch.Tensor:
        return self.tensors[-1]

    @property
    def targets(self) -> np.ndarray:
        return self.tensors[-1].cpu().numpy()

    def __getitem__(self, index):
        """ Get items in format (data, target), where data is possibly a tuple of multiple tensors."""
        data, target = tuple(tensor[index] for tensor in self.tensors[:-1]), self.tensors[-1][index]
        if len(data) == 1:
            data = data[0]
        return data, target

    def __getitems__(self, indices):
        """__getitems__ is used to speedup batch access, see docstring in https://pytorch.org/docs/stable/_modules/torch/utils/data/dataset.html#Dataset"""
        return self.__getitem__(indices)
