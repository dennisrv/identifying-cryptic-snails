import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets import CustomTensorDataset
from src.models import ModelConfig
from ..training import TrainingGoal
from ...logging import CustomSummaryWriter


class ValidationStrategy(ABC):
    MODEL_CONFIG_FILE = "model.conf.json"
    MODEL_WEIGHTS_FILE = "model.weights.pt"

    def __init__(self, random_state=12345):
        self.random_state = random_state

    @abstractmethod
    def validate(self, model_config: ModelConfig, training_goal: TrainingGoal, dataset: CustomTensorDataset,
                 results_dir: Path, log_dir: Path) -> None:
        pass

    def _do_validation(
            self,
            model_config: ModelConfig,
            training_goal: TrainingGoal,
            train_dataset: Dataset,
            test_dataset: Dataset,
            results_dir: Path,
            log_dir: Path,
    ) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        with CustomSummaryWriter(log_dir=log_dir, results_dir=results_dir) as summary_writer:
            model, model_states = training_goal.train_model(
                model_config=model_config,
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                summary_writer=summary_writer,
            )

        for epoch, model_state in model_states.items():
            torch.save(model.state_dict(), results_dir / f"epoch{epoch}-{self.MODEL_WEIGHTS_FILE}")
        del model
        torch.cuda.empty_cache()

    @staticmethod
    def balance_indices(indices: np.array, targets: np.array) -> np.array:
        """
        Create approximately balanced dataset by repeating all indices of underrepresented
        classes until all classes have approximately the same number of samples
        """
        unique_targets, sample_counts = np.unique(targets, return_counts=True)
        max_count = max(sample_counts)

        # for each class $i$ with sample_count $n_i$
        # select multiplier $k_i$, so that k_i*n_i <= max < (k_i+1) * n_i
        # in this way, every class has approximately the same number of elements
        # in the final dataset, and every element in the class is repeated the
        # same number of times as every other element in the same class
        class_multipliers = np.rint(max_count / sample_counts)
        index_list = []

        for target_class, multiplier in zip(unique_targets, class_multipliers):
            class_indices = indices[np.argwhere(targets == target_class)]

            index_list.append(np.repeat(class_indices, multiplier))

        balanced_indices = np.concatenate(index_list)
        return balanced_indices

    @abstractmethod
    def _get_param_dict(self) -> dict:
        pass

    def save_to_file(self, file_path: Path) -> None:
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)

        with open(file_path, "w") as f:
            json.dump(self._get_param_dict(), f, cls=NumpyEncoder)
