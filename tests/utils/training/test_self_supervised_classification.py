"""Tests for the self-supervised + classification hybrid (variant A: transductive SSL for cross-site
generalization). The self-supervised method is pluggable (here BYOL); the self-supervised loss is
computed on all samples while the classification loss only uses labeled (target >= 0) ones."""
import numpy as np
import torch
import torch.nn as nn

from src.datasets.custom_tensor_dataset import CustomTensorDataset
from src.models import ModelSpec, EmbeddingClassifierSpec, EmbeddingClassifierNetwork
from src.training.callbacks.callback import Callback
from src.training.optimizer_config import OptimizerConfig
from src.training.styles.self_supervised_classification import \
    SelfSupervisedClassificationTraining
from src.training.styles.unsupervised.byol import ByolTraining
from src.training.styles.unsupervised.dino import DinoTraining
from src.training.styles.unsupervised.self_supervised_embedding import SelfSupervisedEmbeddingTraining
from src.training.trainer import Trainer
from src.training.validation.validation_strategy import DataSplit


class _TinyBackboneSpec(ModelSpec):
    """A minimal image encoder so the tests need no real backbone (timm)."""

    def __init__(self, n_outputs: int = None, weights_path=None):
        super().__init__(n_outputs, weights_path)

    def _build_model(self) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, self.n_outputs),
        )

    @property
    def name(self):
        return "tiny"


def _make_training(n_classes=5, emb=16):
    byol = ByolTraining(embedding_dim=emb, projection_dim=32, hidden_dim=32)
    return SelfSupervisedClassificationTraining(
        self_supervised_training=byol, n_classes=n_classes)


def test_wrap_backbone_spec_builds_self_supervised_classifier():
    training = _make_training()
    spec = training.wrap_backbone_spec(_TinyBackboneSpec())

    assert isinstance(spec, EmbeddingClassifierSpec)
    assert spec.n_outputs == 5
    assert spec.embedding_dim == 16  # inferred from the inner BYOL training

    model = spec.build()
    assert isinstance(model, EmbeddingClassifierNetwork)

    x = torch.randn(4, 3, 224, 224)
    assert model(x).shape == (4, 5)  # forward -> classification logits
    assert model.get_embedding(x).shape == (4, 16)
    # the inner self-supervised network is the classifier's embedding_network; its EMA target is frozen
    assert all(not p.requires_grad
               for p in model.embedding_network.target_network.parameters())


def test_training_step_runs_and_backprops_with_mixed_labels():
    training = _make_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    optimizer_config = OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3})
    training.configure(model, optimizer_config)
    model.train()

    data = torch.randn(6, 3, 224, 224)
    target = torch.tensor([0, 1, 2, -1, -2, 3])  # some unlabeled (negative) -> SSL only

    loss = training.training_step(model, data, target)
    assert loss.dim() == 0 and torch.isfinite(loss)

    loss.backward()
    # the shared encoder receives gradients (from both losses); the frozen target network does not
    encoder_grad = sum(
        p.grad.abs().sum() for p in model.get_encoder().parameters() if p.grad is not None)
    assert encoder_grad > 0
    assert all(p.grad is None
               for p in model.embedding_network.target_network.parameters())


def test_fully_unlabeled_batch_uses_self_supervised_loss_only():
    training = _make_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    training.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3}))
    model.train()

    data = torch.randn(4, 3, 224, 224)
    target = torch.tensor([-1, -2, -3, -4])  # all unlabeled

    loss = training.training_step(model, data, target)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()  # must not error with an empty classification subset


def test_ema_update_delegates_to_inner_training():
    training = _make_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    optimizer, lr_scheduler, _ = training.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 0.5}))
    model.train()

    # make online != target so the EMA update is observable
    with torch.no_grad():
        for p in model.embedding_network.online_network.encoder.parameters():
            p.add_(1.0)
    target_before = [p.clone()
                     for p in model.embedding_network.target_network.encoder.parameters()]

    class _State:
        pass

    state = _State()
    state.lr_scheduler = lr_scheduler
    state.optimizer = optimizer

    training.training_step(model, torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3]))
    training.on_train_batch_end(state, model)

    moved = any(
        not torch.equal(before, after)
        for before, after in zip(
            target_before, model.embedding_network.target_network.encoder.parameters()))
    assert moved


def test_eval_step_restores_unlabeled_targets():
    training = _make_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build().eval()

    data = torch.randn(3, 3, 224, 224)
    target = torch.tensor([-1, -3, 2])  # restored -> [0, 2, 2]

    training._eval_step(model, data, target, training.test_metrics)
    computed = training.test_metrics.compute()
    assert "accuracy" in computed


def _make_dino_training(n_classes=5, emb=16):
    dino = DinoTraining(embedding_dim=emb, prediction_dim=32, hidden_dim=32, n_local_crops=2)
    return SelfSupervisedClassificationTraining(
        self_supervised_training=dino, n_classes=n_classes)


def test_dino_returns_only_global_view_embeddings_for_reuse():
    # DINO runs the student encoder on both global crops and several small local crops, but only the
    # full-resolution global views match the classifier's eval input, so only those are returned.
    training = _make_dino_training(emb=16)
    dino = training.self_supervised_training
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()

    n = 4
    n_global = len(dino.global_augmentations)
    loss, embeddings = dino.training_step(
        model.embedding_network, torch.randn(n, 3, 224, 224), torch.arange(n), return_embeddings=True)

    assert loss.dim() == 0
    # local crops (n_local_crops=2) are excluded -> only the global views are stacked
    assert embeddings.shape == (n_global * n, 16)
    assert model.classifier(embeddings).shape == (n_global * n, 5)


def test_dino_combined_step_reuses_embeddings_end_to_end():
    training = _make_dino_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    training.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3}))
    model.train()

    target = torch.tensor([0, 1, 2, -1, -2, 3])  # mix of labeled + unlabeled
    loss = training.training_step(model, torch.randn(6, 3, 224, 224), target)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    encoder_grad = sum(
        p.grad.abs().sum() for p in model.get_encoder().parameters() if p.grad is not None)
    assert encoder_grad > 0


def _make_contrastive_training(n_classes=5, emb=16):
    ssl = SelfSupervisedEmbeddingTraining(embedding_dim=emb, temperature=0.1)
    return SelfSupervisedClassificationTraining(
        self_supervised_training=ssl, n_classes=n_classes)


def test_contrastive_embedding_returns_both_views_and_is_pluggable():
    # the contrastive (NTXent) SSL embedding training is a drop-in sibling of BYOL/DINO: it returns
    # the encoder embeddings of its two augmented views, stacked [view1 batch; view2 batch].
    training = _make_contrastive_training(emb=16)
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    assert isinstance(model, EmbeddingClassifierNetwork)

    n = 4
    loss, embeddings = training.self_supervised_training.training_step(
        model.embedding_network, torch.randn(n, 3, 224, 224), torch.arange(n), return_embeddings=True)

    assert loss.dim() == 0
    assert embeddings.shape == (2 * n, 16)
    assert model.classifier(embeddings).shape == (2 * n, 5)


def test_contrastive_combined_step_masks_unlabeled_and_backprops():
    training = _make_contrastive_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    training.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3}))
    model.train()

    target = torch.tensor([0, 1, 2, -1, -2, 3])  # the contrastive loss uses all; classifier labeled only
    loss = training.training_step(model, torch.randn(6, 3, 224, 224), target)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    encoder_grad = sum(
        p.grad.abs().sum() for p in model.get_encoder().parameters() if p.grad is not None)
    assert encoder_grad > 0


def test_byol_returns_both_view_embeddings_for_reuse():
    # the inner BYOL training returns the online-encoder embeddings of its two augmented views,
    # stacked as [view1 batch; view2 batch], so a classifier head can reuse them (no second forward).
    training = _make_training(emb=16)
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()

    n = 4
    loss, embeddings = training.self_supervised_training.training_step(
        model.embedding_network, torch.randn(n, 3, 224, 224), torch.arange(n), return_embeddings=True)

    assert loss.dim() == 0
    assert embeddings.shape == (2 * n, 16)
    # the embeddings match the classifier's input width and feed it directly
    assert model.classifier(embeddings).shape == (2 * n, 5)


def test_classifier_reuses_embeddings_and_supervises_both_views_labeled_only():
    # the supervised loss runs on the same augmented-view features, both views, labeled samples
    # only. We hook the classifier to capture exactly what the supervised head is fed.
    training = _make_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    training.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3}))
    model.train()

    captured = {}

    def _capture(_module, inputs, _output):
        captured["rows"] = inputs[0].shape[0]

    handle = model.classifier.register_forward_hook(_capture)
    try:
        n = 6
        target = torch.tensor([0, 1, 2, -1, -2, 3])  # 4 labeled, 2 unlabeled
        training.training_step(model, torch.randn(n, 3, 224, 224), target)
    finally:
        handle.remove()

    # the classifier sees both views of the whole batch (2 * n) -- no separate clean classifier pass
    assert captured["rows"] == 2 * n
    # but the supervised loss/metric only counts labeled views: 4 labeled x 2 views = 8 rows
    f1 = next(m for m in training.train_metrics.tracked_metrics if m.name == "f1_macro")
    assert torch.concat(f1.targets, dim=0).shape[0] == 8


def test_inner_ssl_metrics_surface_under_ssl_prefix():
    training = _make_training()
    model = training.wrap_backbone_spec(_TinyBackboneSpec()).build()
    training.configure(model, OptimizerConfig(
        optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3}))
    model.train()

    training.training_step(model, torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3]))
    computed = training.train_metrics.compute()
    # the inner BYOL training's "loss" is re-exposed under the "ssl" prefix
    assert "ssl/loss" in computed


class _RecordingCallback(Callback):
    def __init__(self):
        super().__init__()
        self.events = []

    def on_train_epoch_end(self, state, model):
        self.events.append(("train", state.current_epoch))

    def on_validation_epoch_end(self, state, model):
        self.events.append(("val", state.current_epoch))

    def on_test_epoch_end(self, state, model):
        self.events.append(("test", state.current_epoch))


def test_runs_end_to_end_through_trainer_validation_selection():
    # exercises the full Trainer loop for this style: configure, training_step, EMA on_train_batch_end,
    # per-epoch validation, and a single final test pass (validation-selection path).
    torch.manual_seed(0)
    dataset = CustomTensorDataset(torch.randn(9, 3, 32, 32), torch.randint(0, 3, (9,)))
    split = DataSplit(name="fold=0", train_indices=np.arange(5),
                      val_indices=np.array([5, 6]), test_indices=np.array([7, 8]))
    training = SelfSupervisedClassificationTraining(
        self_supervised_training=ByolTraining(embedding_dim=8, projection_dim=16, hidden_dim=16),
        n_classes=3)
    trainer = Trainer(
        epochs=2, batch_size=2,
        optimizer_config=OptimizerConfig(optimizer_class=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-3}),
        device="cpu", monitor_metric="f1_macro", monitor_mode="max")

    cb = _RecordingCallback()
    model = trainer.train_model(_TinyBackboneSpec(), training, dataset, split, callbacks=[cb])

    assert isinstance(model, EmbeddingClassifierNetwork)
    # validation fires every epoch; test fires exactly once, after the loop selects the best-val model
    assert ("val", 1) in cb.events and ("val", 2) in cb.events
    assert cb.events.count(("test", 2)) == 1
    assert "f1_macro" in training.test_metrics.compute()
