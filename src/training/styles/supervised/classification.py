from copy import deepcopy

import sklearn
import torch
import torch.nn as nn
from torchvision import transforms

from src.logging_utils.metrics import Tracker, Accuracy, TopKAccuracy, MeanMetric, F1Score, ConfusionMatrix, \
    SklearnMetric, ConfidentSklearnMetric, HighConfidenceRate, ExpectedCalibrationError, NegativeLogLikelihood
from src.models import ModelSpec
from src.models.temperature import fit_temperature
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler
from src.training.styles.training_base import TrainingBase
from src.training.train_state import TrainState


class ClassificationTraining(TrainingBase):

    def __init__(
            self,
            n_classes: int,
            training_augmentations: transforms.Compose = None,
            test_augmentations: transforms.Compose = None,
    ) -> None:
        super().__init__(
            training_augmentations,
            test_augmentations,
        )
        self.n_classes = n_classes
        self.classification_loss = None
        self.train_metrics = Tracker(
            F1Score("macro"),
            Accuracy(),
            TopKAccuracy(3),
            MeanMetric("loss")
        )
        self.val_metrics = self._make_eval_metrics()
        self.test_metrics = self._make_eval_metrics()

    @staticmethod
    def _make_eval_metrics() -> Tracker:
        return Tracker(
            SklearnMetric("f1_macro", sklearn.metrics.f1_score, average="macro", zero_division=0.),
            SklearnMetric("f1_micro", sklearn.metrics.f1_score, average="micro", zero_division=0.),
            TopKAccuracy(3),
            ConfidentSklearnMetric("f1_macro@0.8", sklearn.metrics.f1_score, threshold=0.8,
                                   average="macro", zero_division=0.),
            HighConfidenceRate(0.8),
            SklearnMetric("precision", sklearn.metrics.precision_score, average="macro", zero_division=0.),
            SklearnMetric("recall", sklearn.metrics.recall_score, average="macro", zero_division=0.),
            ExpectedCalibrationError(),
            NegativeLogLikelihood(),
            Accuracy(),
            F1Score(None),
            ConfusionMatrix(),
        )

    def training_step(self, model, augmented_data, target):
        outputs = model(augmented_data)
        loss = self.classification_loss(outputs, target)

        self.train_metrics.update(
            predictions=outputs.detach(),
            targets=target.detach(),
            loss=loss.detach(),
            batch_size=target.size(0)
        )

        return loss

    def _eval_step(self, model, augmented_data, target, metrics):
        outputs = model(augmented_data)
        metrics.update(
            predictions=outputs.detach(),
            targets=target.detach()
        )

    def validation_step(self, model, augmented_data, target):
        self._eval_step(model, augmented_data, target, self.val_metrics)

    def test_step(self, model, augmented_data, target):
        self._eval_step(model, augmented_data, target, self.test_metrics)

    def fit_calibration(self, state: TrainState, model):
        # no-op unless the model carries a TemperatureScaler (i.e. the spec set temperature_scaling).
        device = next(model.parameters()).device
        fit_temperature(model, state.val_dataloader, self.test_augmentations, device)

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        spec = deepcopy(backbone_spec)
        spec.n_outputs = self.n_classes
        return spec

    def configure(self, model: nn.Module, optmizer_config: OptimizerConfig) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        self.classification_loss = nn.CrossEntropyLoss()
        return super().configure(model, optmizer_config)
