from pathlib import Path

from torch.utils.data import Subset

from src.models import ModelConfig
from .retraining_holdout import RetrainingHoldout
from .. import TrainingGoal
from ...datasets import CustomTensorDataset


class FullRetrainHoldout(RetrainingHoldout):
    def validate(
            self,
            model_config: ModelConfig,
            training_goal: TrainingGoal,
            dataset: CustomTensorDataset,
            results_dir: Path,
            log_dir: Path,
    ) -> None:

        for repeat, indices in self.split_indices.items():
            for n_samples, (train_indices, test_indices) in zip(self.n_holdout_samples, indices):
                train_dataset = Subset(dataset, train_indices)
                test_dataset = Subset(dataset, test_indices)
                suffix = f"repeat,n_samples={repeat},{n_samples}"
                self._do_validation(model_config=model_config, training_goal=training_goal, train_dataset=train_dataset,
                                    test_dataset=test_dataset, results_dir=results_dir / suffix,
                                    log_dir=log_dir / suffix)
