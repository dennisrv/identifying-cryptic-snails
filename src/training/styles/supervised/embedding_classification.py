import torch
import torch.nn as nn
from sklearn import metrics
from torchvision import transforms

from src.logging_utils.metrics import Tracker, TopKAccuracy, MeanMetric, Accuracy, F1Score, ConfusionMatrix, \
    ScalarValue, SklearnMetric, ConfidentSklearnMetric, HighConfidenceRate, ExpectedCalibrationError, \
    NegativeLogLikelihood
from src.models import ModelSpec, EmbeddingClassifierSpec, EmbeddingClassifierNetwork
from src.models.temperature import fit_temperature
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler, \
    filter_param_groups_for_weight_decay
from src.training.styles.knn_evaluation import KnnEvalMixin
from src.training.styles.supervised.embedding import EmbeddingTraining
from src.training.styles.training_base import TrainingBase
from src.training.styles.uncertainty_weighted_loss import UncertaintyWeightedLoss
from src.training.train_state import TrainState


class EmbeddingClassificationTraining(KnnEvalMixin, TrainingBase):
    def __init__(
            self,
            embedding_training: EmbeddingTraining,
            n_classes: int,
            training_augmentations: transforms.Compose = None,
            test_augmentations: transforms.Compose = None,
            calibrate: bool = True,
    ) -> None:
        super().__init__(
            training_augmentations,
            test_augmentations,
        )

        self.embedding_training = embedding_training
        self.n_classes = n_classes
        self.calibrate = calibrate

        self.classification_loss = None
        # learned uncertainty weighting over (embedding, classification) losses; built in configure()
        self.multi_task_loss: UncertaintyWeightedLoss | None = None

        # loss_embedding / loss_variance / loss_covariance come from the inner
        # embedding training's own tracker, re-exposed here under the "embedding"
        # prefix; whatever it tracks is surfaced automatically.
        self.train_metrics = Tracker(
            SklearnMetric("f1_macro", metrics.f1_score, average="macro"),
            Accuracy(),
            TopKAccuracy(3),
            MeanMetric("loss_classification"),
            MeanMetric("loss_combined"),
            ScalarValue("loss_weight_embedding"),
            ScalarValue("loss_weight_classification"),
            include=(embedding_training.train_metrics,),
            prefixes=("embedding",),
        )
        self.val_metrics = self._make_eval_metrics()
        self.test_metrics = self._make_eval_metrics()

    @staticmethod
    def _make_eval_metrics() -> Tracker:
        return Tracker(
            SklearnMetric("f1_macro", metrics.f1_score, average="macro", zero_division=0.),
            SklearnMetric("f1_micro", metrics.f1_score, average="micro", zero_division=0.),
            *KnnEvalMixin.knn_eval_metrics(),
            TopKAccuracy(3),
            ConfidentSklearnMetric("f1_macro@0.8", metrics.f1_score, threshold=0.8,
                                   average="macro", zero_division=0.0),
            HighConfidenceRate(0.8),
            SklearnMetric("precision", metrics.precision_score, average="macro", zero_division=0.0),
            SklearnMetric("recall", metrics.recall_score, average="macro", zero_division=0.0),
            ExpectedCalibrationError(),
            NegativeLogLikelihood(),
            Accuracy(),
            F1Score(None),
            ConfusionMatrix(),
        )

    def configure(
            self,
            model: EmbeddingClassifierNetwork,
            optimizer_config: OptimizerConfig
    ) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        assert isinstance(
            model, EmbeddingClassifierNetwork
        ), f"model of type {type(model).__name__} is not an EmbeddingClassifierNetwork"

        self.classification_loss = nn.CrossEntropyLoss()

        optimizer, lr_scheduler, weight_decay_scheduler = self.embedding_training.configure(model.embedding_network,
                                                                                            optimizer_config)

        device = next(model.parameters()).device
        self.multi_task_loss = UncertaintyWeightedLoss(n_tasks=2).to(device)

        # add the classifier with its norm/bias params excluded from weight decay too
        # (this group otherwise inherits the optimizer's default weight_decay)
        for group in filter_param_groups_for_weight_decay(model.classifier):
            if group["params"]:
                optimizer.add_param_group(group)

        optimizer.add_param_group({
            "params": self.multi_task_loss.parameters(),
            "lr": optimizer_config.optimizer_kwargs['lr'] * 10,
            "weight_decay": 0.0
        })

        learning_rate_scheduler = optimizer_config.make_lr_scheduler(optimizer)
        return optimizer, learning_rate_scheduler, weight_decay_scheduler

    def training_step(self, model: EmbeddingClassifierNetwork, augmented_data, target):
        embedding_loss, embeddings = self.embedding_training.training_step(model.embedding_network, augmented_data,
                                                                           target, return_embeddings=True)

        predictions = model.classifier(embeddings)
        classification_loss = self.classification_loss(predictions, target)

        combined_loss = self.multi_task_loss(embedding_loss, 2 * classification_loss)
        # combined_loss = embedding_loss + classification_loss
        self.train_metrics.update(
            predictions=predictions.detach(),
            targets=target.detach(),
            loss_classification=classification_loss.detach(),
            loss_combined=combined_loss.detach(),
            batch_size=target.size(0)
        )
        return combined_loss

    def on_train_batch_end(self, *args, **kwargs):
        log_vars = self.multi_task_loss.log_vars
        self.train_metrics.update(loss_weight_embedding=log_vars[0],
                                  loss_weight_classification=log_vars[1])

    def _eval_step(self, model, augmented_data, target, eval_metrics):
        predictions = model(augmented_data)
        eval_metrics.update(
            predictions=predictions.detach(),
            targets=target.detach(),
        )

    def validation_step(self, model, augmented_data, target):
        self._eval_step(model, augmented_data, target, self.val_metrics)

    def test_step(self, model, augmented_data, target):
        self._eval_step(model, augmented_data, target, self.test_metrics)

    def train_sampler(self, dataset, train_indices, batch_size: int, target_length: int = None):
        return self.embedding_training.train_sampler(dataset, train_indices, batch_size,
                                                     target_length=target_length)

    def fit_calibration(self, state: TrainState, model):
        # no-op unless the model carries a TemperatureScaler (i.e. calibrate=True built one).
        device = next(model.parameters()).device
        fit_temperature(model, state.val_dataloader, self.test_augmentations, device)

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        return EmbeddingClassifierSpec(
            embedding_spec=self.embedding_training.wrap_backbone_spec(backbone_spec),
            embedding_dim=self.embedding_training.embedding_dim,
            n_outputs=self.n_classes,
            temperature_scaling=self.calibrate,
        )

    @property
    def name(self):
        return f"classification + {self.embedding_training.name}"
