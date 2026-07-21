"""Tests for the embedding-only-with-kNN training style (EmbeddingKnnTraining) and the shared
kNN probe (knn_probe) it reuses with EmbeddingClassificationTraining."""
import numpy as np
import torch
import torch.nn as nn

from src.datasets.custom_tensor_dataset import CustomTensorDataset
from src.logging_utils.metrics import Tracker
from src.models import EmbeddingClassifierSpec, ModelSpec
from src.training.optimizer_config import OptimizerConfig
from src.training.styles import EmbeddingClassificationTraining, EmbeddingKnnTraining
from src.training.styles.embedding_strategies import Siamese
from src.training.styles.knn_evaluation import knn_probe
from src.training.styles.supervised.embedding import EmbeddingTraining
from src.training.styles.training_base import TrainingBase
from src.training.trainer import Trainer
from src.training.validation.validation_strategy import DataSplit


def _identity(x):
    return x


def _clustered_dataset(centers, train_per_class, eval_per_class, jitter=0.01, seed=0):
    """Build a CustomTensorDataset of points tightly clustered around ``centers`` (one cluster per
    class) and return it with the train/eval index arrays."""
    torch.manual_seed(seed)
    rows, targets, train_indices, eval_indices = [], [], [], []
    i = 0
    for class_idx, center in enumerate(centers):
        for _ in range(train_per_class):
            rows.append(center + jitter * torch.randn(len(center)))
            targets.append(class_idx)
            train_indices.append(i)
            i += 1
        for _ in range(eval_per_class):
            rows.append(center + jitter * torch.randn(len(center)))
            targets.append(class_idx)
            eval_indices.append(i)
            i += 1
    dataset = CustomTensorDataset(torch.stack(rows), torch.tensor(targets))
    return dataset, np.array(train_indices), np.array(eval_indices)


def test_knn_macro_f1_is_perfect_on_separable_embeddings():
    # three well-separated clusters; a 3-NN classifier recovers every eval label -> macro-F1 == 1
    centers = torch.tensor([[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]])
    dataset, train_indices, eval_indices = _clustered_dataset(centers, train_per_class=3, eval_per_class=2)

    result = knn_probe(_identity, dataset, train_indices, eval_indices, test_augmentations=None, n_neighbors=3)

    assert result.f1() == 1.0
    # perfectly separated -> the correct class is also the nearest neighborhood for every sample
    assert result.neighbor_hit_rate() == 1.0


def test_knn_macro_f1_is_poor_on_collapsed_embeddings():
    # all classes share a single cluster -> the embedding carries no class information, so the kNN
    # probe cannot separate them and macro-F1 is far from perfect
    centers = torch.zeros(3, 2)
    dataset, train_indices, eval_indices = _clustered_dataset(centers, train_per_class=3, eval_per_class=2)

    result = knn_probe(_identity, dataset, train_indices, eval_indices, test_augmentations=None, n_neighbors=3)

    assert result.f1() < 0.6


def test_neighbor_hit_rate_recovers_when_majority_vote_is_wrong():
    # one eval point sits among neighbors {A, A, B}: 3-NN majority-vote predicts A (wrong), but its
    # true class B *is* present in the neighborhood -> f1 misses it, neighbor_hit_rate catches it.
    # train: two class-0 points near origin, one class-1 point slightly further out
    rows = torch.tensor([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0]])
    targets = torch.tensor([0, 0, 1])
    eval_point = torch.tensor([[0.6, 0.0]])  # nearest 3 = both class-0 + the class-1; majority -> 0
    dataset = CustomTensorDataset(torch.cat([rows, eval_point]), torch.cat([targets, torch.tensor([1])]))

    result = knn_probe(_identity, dataset, np.array([0, 1, 2]), np.array([3]),
                       test_augmentations=None, n_neighbors=3)

    assert result.preds[0] == 0  # majority vote is the wrong class
    assert result.neighbor_hit_rate() == 1.0  # but true class 1 is among the 3 neighbors


class _FakeBackboneSpec(ModelSpec):
    """Minimal spec whose ``n_outputs``/``norm_outputs`` can be rewritten by wrap_backbone_spec
    without building a real (heavy) backbone network."""

    def __init__(self, n_outputs=16, norm_outputs=False, weights_path=None):
        super().__init__(n_outputs=n_outputs, weights_path=weights_path)
        self.norm_outputs = norm_outputs

    @property
    def name(self):
        return "fake_backbone"

    def _build_model(self):
        return torch.nn.Identity()


def _make_embedding_training(embedding_dim=8):
    strategy = Siamese(n_classes=3, embedding_size=embedding_dim, class_distances=None)
    return EmbeddingTraining(embedding_strategy=strategy, embedding_dim=embedding_dim)


def test_wrap_backbone_spec_stays_bare_unlike_classification_variant():
    embedding_dim = 8
    knn_style = EmbeddingKnnTraining(_make_embedding_training(embedding_dim), n_classes=3)
    cls_style = EmbeddingClassificationTraining(_make_embedding_training(embedding_dim), n_classes=3)

    knn_spec = knn_style.wrap_backbone_spec(_FakeBackboneSpec())
    cls_spec = cls_style.wrap_backbone_spec(_FakeBackboneSpec())

    # embedding-only run trains the bare embedding network (forward == embedding), so no classifier
    # head is wrapped around it and its output width is the embedding dim
    assert not isinstance(knn_spec, EmbeddingClassifierSpec)
    assert knn_spec.n_outputs == embedding_dim
    # the classification variant, by contrast, wraps the same backbone in a classifier head
    assert isinstance(cls_spec, EmbeddingClassifierSpec)


def test_eval_trackers_expose_knn_metric():
    knn_style = EmbeddingKnnTraining(_make_embedding_training(), n_classes=3)

    for tracker in (knn_style.val_metrics, knn_style.test_metrics):
        tracker.reset()
        tracker.update(f1_macro_knn=0.73)
        assert tracker.compute()["f1_macro_knn"] == 0.73


# --- B1: lifecycle hooks must reach the inner training (e.g. BYOL/DINO EMA in on_train_batch_end) ----

class _EmbeddingNetSpec(ModelSpec):
    """A tiny embedding network (Linear 4->2) whose forward already returns embeddings, so the kNN
    probe can call ``model`` directly -- mirrors what EmbeddingTraining.wrap_backbone_spec produces."""

    def __init__(self, n_outputs=2, weights_path=None):
        super().__init__(n_outputs=n_outputs, weights_path=weights_path)

    @property
    def name(self):
        return "emb_net"

    def _build_model(self):
        return nn.Linear(4, self.n_outputs)


class _CountingEmbeddingTraining(TrainingBase):
    """Inner embedding training that records its lifecycle-hook calls. Stands in for BYOL/DINO, whose
    target/teacher EMA update lives in ``on_train_batch_end`` and is a silent no-op unless the outer
    EmbeddingKnnTraining forwards the hook."""

    def __init__(self):
        super().__init__(training_augmentations=None, test_augmentations=None)
        self.train_metrics = Tracker()
        self.epoch_starts = 0
        self.batch_ends = 0

    def configure(self, model, optimizer_config):
        return optimizer_config.optimizer_class(model.parameters(),
                                                **optimizer_config.optimizer_kwargs), None, None

    def training_step(self, model, augmented_data, target):
        return model(augmented_data).pow(2).mean()

    def wrap_backbone_spec(self, backbone_spec):
        return backbone_spec

    def on_train_epoch_start(self, state, model):
        self.epoch_starts += 1

    def on_train_batch_end(self, state, model):
        self.batch_ends += 1

    @property
    def name(self):
        return "counting"


def test_embedding_knn_forwards_lifecycle_hooks_to_inner_training():
    # direct forwarding: the outer style must pass the Trainer's lifecycle hooks through to its inner.
    inner = _CountingEmbeddingTraining()
    knn_style = EmbeddingKnnTraining(inner, n_classes=2)
    model = nn.Linear(4, 2)

    knn_style.on_train_epoch_start(state=None, model=model)
    knn_style.on_train_batch_end(state=None, model=model)
    knn_style.on_train_batch_end(state=None, model=model)

    assert inner.epoch_starts == 1
    assert inner.batch_ends == 2


def test_trainer_loop_drives_inner_ema_hook_through_embedding_knn():
    # integration guard: the Trainer fires lifecycle hooks on the *outer* style, so a regression that
    # drops the forwarding (the B1 bug) leaves the inner EMA hook uncalled. Run a real 1-epoch loop and
    # assert the inner's on_train_batch_end fired once per batch.
    inner = _CountingEmbeddingTraining()
    knn_style = EmbeddingKnnTraining(inner, n_classes=2, test_augmentations=None)
    dataset = CustomTensorDataset(torch.randn(8, 4), torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]))
    split = DataSplit(name="s", train_indices=np.arange(6), test_indices=np.array([6, 7]))
    trainer = Trainer(
        epochs=1, batch_size=2,
        optimizer_config=OptimizerConfig(optimizer_class=torch.optim.SGD, optimizer_kwargs={"lr": 0.01}),
        device="cpu", monitor_metric="f1_macro_knn",
    )

    trainer.train_model(_EmbeddingNetSpec(), knn_style, dataset, split)

    assert inner.epoch_starts == 1  # one epoch
    assert inner.batch_ends == 3  # 6 train samples / batch_size 2 = 3 batches


# --- F2: real BYOL/DINO networks stay compatible with the forwarded EMA hook + the kNN probe ---------
# The counting-fake tests above prove the forwarding *contract*, but not that a real ByolNetwork /
# DinoNetwork's attributes (online_network/target_network, student/teacher) and forward() stay
# compatible with the EMA hook and the embed function. These smoke tests lock that in, so a future
# rename of those sub-networks (or get_encoder/forward) is caught rather than silently re-breaking B1.

import types  # noqa: E402  (kept local to this F2 block)

from src.training.styles.unsupervised.byol import ByolTraining  # noqa: E402
from src.training.styles.unsupervised.dino import DinoTraining  # noqa: E402


class _TinyImageBackboneSpec(ModelSpec):
    """A tiny image backbone whose ``build(n_outputs=...)`` yields an encoder mapping any (C,H,W) image
    to an ``n_outputs`` embedding (AdaptiveAvgPool -> Linear), so the BYOL/DINO 224x224 view crops feed
    through without a heavy real backbone."""

    def __init__(self, n_outputs=16, weights_path=None):
        super().__init__(n_outputs=n_outputs, weights_path=weights_path)

    @property
    def name(self):
        return "tiny_img"

    def _build_model(self):
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, self.n_outputs))


def _state_with_optimizer(knn_style, model):
    # configure() delegates to the inner SSL training (BYOL optimizes online_network, DINO the student),
    # exercising the real sub-network attrs; on_train_batch_end reads state.optimizer / state.lr_scheduler.
    optimizer, lr_scheduler, _ = knn_style.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.SGD, optimizer_kwargs={"lr": 0.1}))
    return types.SimpleNamespace(optimizer=optimizer, lr_scheduler=lr_scheduler)


def test_byol_smoke_real_network_through_embedding_knn():
    torch.manual_seed(0)
    embedding_dim = 16
    inner = ByolTraining(embedding_dim=embedding_dim, multimodal=False, normalization=None)
    knn_style = EmbeddingKnnTraining(inner, n_classes=2, test_augmentations=None)
    model = knn_style.wrap_backbone_spec(_TinyImageBackboneSpec(embedding_dim)).build()

    images = torch.randn(6, 3, 32, 32)  # BYOL's view transforms resize these to 224x224
    targets = torch.tensor([0, 1, 0, 1, 0, 1])
    state = _state_with_optimizer(knn_style, model)

    # one real training batch: forward through online + (no-grad) target networks, then optimizer step
    loss = knn_style.training_step(model, images, targets)
    loss.backward()
    state.optimizer.step()
    assert torch.isfinite(loss)

    # the forwarded EMA hook must move the (real) target network toward the now-updated online network
    target_before = [p.clone() for p in model.target_network.parameters()]
    knn_style.on_train_batch_end(state, model)
    assert any(not torch.equal(b, p) for b, p in zip(target_before, model.target_network.parameters()))

    # the kNN probe embeds via model.forward (ModelWithEncoder -> encoder), giving embedding_dim vectors
    model.eval()
    with torch.no_grad():
        embeddings = knn_style._knn_embed_fn(model)(images)
    assert embeddings.shape == (6, embedding_dim)


def test_dino_smoke_real_network_through_embedding_knn():
    torch.manual_seed(0)
    embedding_dim = 16
    inner = DinoTraining(embedding_dim=embedding_dim, multimodal=False, normalization=None)
    knn_style = EmbeddingKnnTraining(inner, n_classes=2, test_augmentations=None)
    model = knn_style.wrap_backbone_spec(_TinyImageBackboneSpec(embedding_dim)).build()
    state = _state_with_optimizer(knn_style, model)

    # perturb the student so the teacher EMA has somewhere to move (robust to whether teacher is a copy
    # of the student at init), then assert the forwarded hook updates the real teacher sub-network.
    with torch.no_grad():
        for p in model.student.parameters():
            p.add_(0.1)
    teacher_before = [p.clone() for p in model.teacher.parameters()]
    knn_style.on_train_batch_end(state, model)
    assert any(not torch.equal(b, p) for b, p in zip(teacher_before, model.teacher.parameters()))

    # probe embed fn through the real DinoNetwork.forward
    model.eval()
    with torch.no_grad():
        embeddings = knn_style._knn_embed_fn(model)(torch.randn(6, 3, 32, 32))
    assert embeddings.shape == (6, embedding_dim)
