import numpy as np
import pytest
import torch
import torch.nn as nn

from src.datasets.custom_tensor_dataset import CustomTensorDataset
from src.models import ModelSpec
from src.training.callbacks.callback import Callback
from src.training.optimizer_config import OptimizerConfig
from src.training.styles.training_base import TrainingBase
from src.training.train_state import TrainState
from src.training.trainer import Trainer
from src.training.validation.validation_strategy import DataSplit


# --- minimal fakes wiring the real Trainer / dataloader / split machinery -------------------------

class TinySpec(ModelSpec):
    def __init__(self, n_outputs=3, weights_path=None):
        super().__init__(n_outputs=n_outputs, weights_path=weights_path)

    @property
    def name(self):
        return "tiny"

    def _build_model(self):
        return nn.Linear(4, self.n_outputs)


class TinyTraining(TrainingBase):
    def __init__(self):
        super().__init__(training_augmentations=None, test_augmentations=None)
        self.loss = nn.CrossEntropyLoss()

    def training_step(self, model, augmented_data, target):
        return self.loss(model(augmented_data), target)


class RecordingCallback(Callback):
    def __init__(self):
        super().__init__()
        self.events = []
        self.first_state = None

    def on_train_start(self, state, model):
        self.first_state = state
        self.events.append("train_start")

    def on_train_epoch_end(self, state, model):
        self.events.append(("train_epoch_end", state.current_epoch))

    def on_test_epoch_end(self, state, model):
        self.events.append(("test_epoch_end", state.current_epoch))

    def on_train_end(self, state, model):
        self.events.append("train_end")


@pytest.fixture
def dataset():
    torch.manual_seed(0)
    return CustomTensorDataset(torch.randn(8, 4), torch.randint(0, 3, (8,)))


@pytest.fixture
def split():
    return DataSplit(name="split=0", train_indices=np.arange(6), test_indices=np.array([6, 7]))


@pytest.fixture
def trainer():
    return Trainer(
        epochs=2,
        batch_size=2,
        optimizer_config=OptimizerConfig(optimizer_class=torch.optim.SGD, optimizer_kwargs={"lr": 0.01}),
        device="cpu",
    )


def test_hooks_receive_a_train_state_not_the_trainer(trainer, dataset, split):
    cb = RecordingCallback()
    trainer.train_model(TinySpec(), TinyTraining(), dataset, split, callbacks=[cb])

    assert isinstance(cb.first_state, TrainState)
    assert not isinstance(cb.first_state, Trainer)
    assert cb.first_state.total_epochs == 2


def test_current_epoch_progresses_and_hooks_fire_in_order(trainer, dataset, split):
    cb = RecordingCallback()
    trainer.train_model(TinySpec(), TinyTraining(), dataset, split, callbacks=[cb])

    assert cb.events == [
        "train_start",
        ("train_epoch_end", 1),
        ("test_epoch_end", 1),
        ("train_epoch_end", 2),
        ("test_epoch_end", 2),
        "train_end",
    ]


def test_static_config_lives_on_trainer_per_run_state_on_train_state(trainer, dataset, split):
    # The model_spec=Optional[ModelSpec] placeholder bug is gone: no per-run state on the trainer.
    assert hasattr(trainer, "epochs") and hasattr(trainer, "device")
    assert not hasattr(trainer, "optimizer")
    assert not hasattr(trainer, "model_spec")
    assert not hasattr(trainer, "current_epoch")

    _model, state = trainer.setup(TinySpec(), TinyTraining(), dataset, split)
    assert isinstance(state, TrainState)
    assert state.optimizer is not None
    assert state.train_dataloader is not None
    assert state.model_spec.name == "tiny"
    assert state.current_epoch == 0


def test_in_place_dataloader_swap_is_visible_to_the_loop(trainer, dataset, split):
    # A hook may replace state.train_dataloader; the loop must iterate the new one
    # (it reads the dataloader from the shared state each epoch, not a captured local).
    class CountingLoader:
        def __init__(self, inner):
            self.inner = inner
            self.iter_count = 0

        def __iter__(self):
            self.iter_count += 1
            return iter(self.inner)

    class SwapLoaderCallback(Callback):
        def __init__(self):
            super().__init__()
            self.counter = None

        def on_train_start(self, state, model):
            self.counter = CountingLoader(state.train_dataloader)
            state.train_dataloader = self.counter

    cb = SwapLoaderCallback()
    trainer.train_model(TinySpec(), TinyTraining(), dataset, split, callbacks=[cb])

    # loop iterates the (swapped) train dataloader once per epoch
    assert cb.counter.iter_count == trainer.epochs
