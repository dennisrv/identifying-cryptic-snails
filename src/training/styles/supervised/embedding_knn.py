import torch
import torch.nn as nn
from torchvision import transforms

from src.logging_utils.metrics import Tracker
from src.models import ModelSpec
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler
from src.training.styles.knn_evaluation import KnnEvalMixin
from src.training.styles.training_base import TrainingBase


class EmbeddingKnnTraining(KnnEvalMixin, TrainingBase):
    """Train embeddings only (metric-learning loss, no classifier head) and evaluate the embedding
    space with a kNN probe at the end of each validation pass and the final test pass.

    Sibling of :class:`EmbeddingClassificationTraining` with the classification branch removed: it
    delegates all training to an inner :class:`EmbeddingTraining` and only adds the kNN evaluation.
    The two share the same inner training, so comparing their ``f1_macro_knn`` isolates the effect of
    the auxiliary classification objective -- whether jointly training a classifier head improves the
    embedding space over pure metric learning.

    The trained model is the bare embedding network (whatever ``EmbeddingTraining.wrap_backbone_spec``
    produces), so its ``forward`` already returns embeddings -- hence ``model`` itself is the embed
    function passed to the kNN probe. There is no classification metric, so a Trainer driving this
    style should select on ``f1_macro_knn`` (the only quality signal an embedding-only run produces)."""

    def __init__(
            self,
            embedding_training: TrainingBase,
            n_classes: int,
            training_augmentations: transforms.Compose = None,
            test_augmentations: transforms.Compose = None,
            n_neighbors: int = 3,
    ) -> None:
        super().__init__(
            training_augmentations,
            test_augmentations,
        )

        self.embedding_training = embedding_training
        self.n_classes = n_classes
        self.n_neighbors = n_neighbors

        # train metrics are the inner embedding training's own tracker (loss / variance / covariance),
        # re-exposed here under the "embedding" prefix; whatever it tracks is surfaced automatically.
        self.train_metrics = Tracker(
            include=(embedding_training.train_metrics,),
            prefixes=("embedding",),
        )
        self.val_metrics = self._make_eval_metrics()
        self.test_metrics = self._make_eval_metrics()

    def _make_eval_metrics(self) -> Tracker:
        return Tracker(*self.knn_eval_metrics())

    def _knn_embed_fn(self, model: nn.Module):
        # the trained model is the bare embedding network, so its forward already returns embeddings.
        return model

    def configure(
            self,
            model: nn.Module,
            optimizer_config: OptimizerConfig
    ) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        return self.embedding_training.configure(model, optimizer_config)

    def training_step(self, model: nn.Module, augmented_data, target):
        return self.embedding_training.training_step(model, augmented_data, target)

    def on_train_epoch_start(self, state, model: nn.Module):
        # The Trainer fires the lifecycle hooks on the *outer* style, so an inner training that does
        # per-epoch/per-batch work (e.g. BYOL's target-net EMA or DINO's teacher EMA + center update,
        # both in on_train_batch_end) only runs if we forward them. The trained model *is* the bare
        # embedding network the inner training built, so pass it through directly (unlike the
        # classification host, which forwards model.embedding_network).
        self.embedding_training.on_train_epoch_start(state, model)

    def on_train_batch_end(self, state, model: nn.Module):
        self.embedding_training.on_train_batch_end(state, model)

    def train_sampler(self, dataset, train_indices, batch_size: int, target_length: int = None):
        return self.embedding_training.train_sampler(dataset, train_indices, batch_size,
                                                     target_length=target_length)

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        return self.embedding_training.wrap_backbone_spec(backbone_spec)

    @property
    def name(self):
        # delegate to the inner training's own name rather than reaching into a strategy attribute,
        # so any embedding-producing TrainingBase works here -- including the unsupervised /
        # self-supervised styles (BYOL/DINO/SelfSupervisedEmbedding), which have no
        # ``embedding_strategy``. The kNN probe needs labels only at eval time, so it doubles as the
        # standard kNN-probe evaluation of a self-supervised embedding space.
        return f"{self.embedding_training.name} (knn-eval)"
