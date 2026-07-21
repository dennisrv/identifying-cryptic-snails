import torch
import torch.nn as nn
from sklearn import metrics
from torchvision import transforms
from torchvision.transforms import v2

from src.logging_utils.metrics import Tracker, TopKAccuracy, MeanMetric, Accuracy, F1Score, \
    ConfusionMatrix, ScalarValue, SklearnMetric, ConfidentSklearnMetric, HighConfidenceRate, \
    ExpectedCalibrationError, NegativeLogLikelihood
from src.models import ModelSpec, EmbeddingClassifierSpec, EmbeddingClassifierNetwork, fit_temperature
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler, \
    filter_param_groups_for_weight_decay
from src.training.styles.knn_evaluation import KnnEvalMixin
from src.training.styles.training_base import TrainingBase
from src.training.styles.uncertainty_weighted_loss import UncertaintyWeightedLoss
from src.training.train_state import TrainState


class SelfSupervisedClassificationTraining(KnnEvalMixin, TrainingBase):
    """Hybrid of a pluggable self-supervised method and supervised classification, sharing one
    encoder. Structured like :class:`EmbeddingClassificationTraining` (which plugs in any embedding
    method) but with a self-supervised *training* (BYOL, DINO, ...) as the inner method: the
    self-supervised loss is computed on **all** samples in the batch while the classification loss is
    computed only on the **labeled** ones (``target >= 0``). The two losses are
    combined with a learned :class:`UncertaintyWeightedLoss`.

    Intended use (transductive / unsupervised domain adaptation): the held-out collection site's images
    stay in training but *unlabeled* (negative targets), so the self-supervised loss sees the target-site
    appearance distribution while the classification loss only uses the labeled (other-site) data,
    improving generalization to the held-out site. The held-out species are still labeled at other sites,
    so their true labels are recovered (via the reversible ``-(x+1)`` encoding) for scoring at evaluation
    time. The unlabeled samples are wired in per-run, via a split's ``unlabeled_indices`` + a
    ``TrainingRun`` flagged ``include_unlabeled_train_data``, so a supervised run can share the exact
    same labeled split -- see ``DataSplit.unlabeled_indices``.
    """

    def __init__(
            self,
            self_supervised_training: TrainingBase,
            n_classes: int,
            embedding_dim: int = None,
            test_augmentations: transforms.Compose = None,
            calibrate: bool = True,
    ) -> None:
        if test_augmentations is None:
            test_augmentations = v2.Compose([
                v2.Resize((224, 224), interpolation=v2.InterpolationMode.BILINEAR),
            ])
        # training_augmentations=None: the self-supervised training applies its own (two-view)
        # augmentations internally and returns the encoder embeddings of those views, which the
        # classifier head reuses -- so there is no separate classifier view (see training_step).
        super().__init__(None, test_augmentations)

        self.self_supervised_training = self_supervised_training
        self.n_classes = n_classes
        # the classifier sits on the encoder output; its width must match the encoder embedding.
        self.embedding_dim = embedding_dim if embedding_dim is not None \
            else self_supervised_training.embedding_dim

        self.classification_loss = None
        # learned uncertainty weighting over (self-supervised, classification) losses; built in configure()
        self.multi_task_loss: UncertaintyWeightedLoss | None = None
        self.calibrate = calibrate

        # the inner self-supervised training tracks its own loss; it is re-exposed here under the
        # "ssl" prefix (whatever it tracks is surfaced automatically).
        self.train_metrics = Tracker(
            SklearnMetric("f1_macro", metrics.f1_score, average="macro"),
            Accuracy(),
            TopKAccuracy(3),
            MeanMetric("loss_classification"),
            MeanMetric("loss_combined"),
            ScalarValue("loss_weight_ssl"),
            ScalarValue("loss_weight_classification"),
            include=(self_supervised_training.train_metrics,),
            prefixes=("ssl",),
        )
        self.val_metrics = self._make_eval_metrics()
        self.test_metrics = self._make_eval_metrics()

    @staticmethod
    def _make_eval_metrics() -> Tracker:
        return Tracker(
            SklearnMetric("f1_macro", metrics.f1_score, average="macro"),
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

        self.classification_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

        # delegate optimizer/scheduler construction over the self-supervised sub-network (the
        # classifier's embedding_network) to the inner training (e.g. BYOL optimizes only its online
        # network), then add the classifier and the multi-task weighting params.
        optimizer, _, weight_decay_scheduler = self.self_supervised_training.configure(
            model.embedding_network, optimizer_config)

        for group in filter_param_groups_for_weight_decay(model.classifier):
            if group["params"]:
                optimizer.add_param_group(group)

        device = next(model.parameters()).device
        self.multi_task_loss = UncertaintyWeightedLoss(n_tasks=2).to(device)
        optimizer.add_param_group({
            "params": self.multi_task_loss.parameters(),
            "lr": optimizer_config.optimizer_kwargs['lr'] * 10,
            "weight_decay": 0.0
        })

        # rebuild the lr scheduler over the full optimizer (now that all param groups are present);
        # the inner training's scheduler only saw its own groups.
        lr_scheduler = optimizer_config.make_lr_scheduler(optimizer)
        return optimizer, lr_scheduler, weight_decay_scheduler

    def training_step(self, model: EmbeddingClassifierNetwork, augmented_data, target):
        # self-supervised loss on all samples in the batch (the inner training builds its own views,
        # operating on the classifier's embedding_network -- the self-supervised network). It also
        # returns the encoder embeddings of those augmented views so the classifier head can reuse them
        # instead of doing a second forward pass.
        ssl_loss, embeddings = self.self_supervised_training.training_step(
            model.embedding_network, augmented_data, target, return_embeddings=True)

        # The inner training stacks one embedding per augmented view ([view1 batch; view2 batch] for
        # BYOL's two views), so repeat the targets to match and supervise every view. Classification uses only the labeled
        # samples (target >= 0); the unlabeled held-out site contributes to the self-supervised loss only.
        n_views = embeddings.size(0) // target.size(0)
        view_targets = target.repeat(n_views)
        label_mask = view_targets >= 0
        logits = model.classifier(embeddings)
        if label_mask.any():
            classification_loss = self.classification_loss(logits[label_mask], view_targets[label_mask])
        else:
            classification_loss = ssl_loss.new_zeros(())

        combined_loss = self.multi_task_loss(ssl_loss, classification_loss)

        self.train_metrics.update(
            loss_classification=classification_loss.detach(),
            loss_combined=combined_loss.detach(),
            batch_size=target.size(0)
        )
        if label_mask.any():
            self.train_metrics.update(
                predictions=logits[label_mask].detach(),
                targets=view_targets[label_mask].detach(),
            )
        return combined_loss

    def on_train_epoch_start(self, state, model: EmbeddingClassifierNetwork):
        self.self_supervised_training.on_train_epoch_start(state, model.embedding_network)

    def on_train_batch_end(self, state, model: EmbeddingClassifierNetwork):
        # delegate per-batch updates of the self-supervised method (e.g. BYOL's EMA target update)
        self.self_supervised_training.on_train_batch_end(state, model.embedding_network)
        log_vars = self.multi_task_loss.log_vars
        self.train_metrics.update(loss_weight_ssl=log_vars[0],
                                  loss_weight_classification=log_vars[1])

    def _eval_step(self, model, augmented_data, target, eval_metrics):
        predictions = model(augmented_data)
        # the held-out site is unlabeled for training (negative targets); restore the true class for
        # scoring (reversible -(x+1) encoding; positive/labeled targets are left unchanged).
        target = torch.where(target < 0, -(target + 1), target)
        eval_metrics.update(
            predictions=predictions.detach(),
            targets=target.detach(),
        )

    def fit_calibration(self, state: TrainState, model):
        # no-op unless the model carries a TemperatureScaler (i.e. calibrate=True built one).
        device = next(model.parameters()).device
        fit_temperature(model, state.val_dataloader, self.test_augmentations, device)

    def validation_step(self, model, augmented_data, target):
        self._eval_step(model, augmented_data, target, self.val_metrics)

    def test_step(self, model, augmented_data, target):
        self._eval_step(model, augmented_data, target, self.test_metrics)

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        # the self-supervised network (a ModelWithEncoder, e.g. ByolNetwork) is the classifier's
        # embedding_network; its default forward returns the encoder embedding, so the classifier
        # head sits directly on the shared encoder.
        return EmbeddingClassifierSpec(
            embedding_spec=self.self_supervised_training.wrap_backbone_spec(backbone_spec),
            embedding_dim=self.embedding_dim,
            n_outputs=self.n_classes,
            temperature_scaling=self.calibrate,
        )

    @property
    def name(self):
        return f"classification + {self.self_supervised_training.name}"
