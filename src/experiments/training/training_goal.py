import logging
from abc import ABC, abstractmethod
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.logging import CustomSummaryWriter
from src.models import ModelConfig

logger = logging.getLogger(__name__)


class TrainingGoal(ABC):
    epochs: int
    batch_size: int
    optimized_criterion: type[nn.Module]
    criterion: nn.Module
    optimizer_class: type[optim.Optimizer]
    optimizer_kwargs: dict
    optimizer: optim.Optimizer
    learning_rate_scheduler_class: type[optim.lr_scheduler.LRScheduler] | None
    learning_rate_scheduler_kwargs: dict | None
    learning_rate_scheduler: optim.lr_scheduler.LRScheduler | None
    snapshot_interval: int
    labels: list[str] | None

    def __init__(
            self,
            optimized_criterion: type[nn.Module],
            epochs: int,
            batch_size: int,
            num_classes: int,
            optimizer_class: type[optim.Optimizer],
            optimizer_kwargs: dict,
            learning_rate_scheduler_class: type[optim.lr_scheduler.LRScheduler],
            learning_rate_scheduler_kwargs: dict,
            additional_train_augs: transforms.Compose | list[transforms.Compose],
            additional_test_augs: transforms.Compose | list[transforms.Compose],
            snapshot_interval: int,
    ) -> None:
        self.optimized_criterion = optimized_criterion
        self.epochs = epochs
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs
        self.learning_rate_scheduler_class = learning_rate_scheduler_class
        self.learning_rate_scheduler_kwargs = learning_rate_scheduler_kwargs
        self.additional_train_augs = additional_train_augs
        self.additional_test_augs = additional_test_augs

        self.criterion = None
        self.optimizer = None
        self.learning_rate_scheduler = None

        self.snapshot_interval = snapshot_interval
        self.labels = None

        self.dataloader_kwargs = {
            'train': {
                'batch_size': self.batch_size,
                'shuffle': True,
            },
            'test': {
                'batch_size': self.batch_size,
                'shuffle': False,
            }
        }

    def train_model(
            self,
            model_config: ModelConfig,
            train_dataset: Dataset,
            test_dataset: Dataset,
            summary_writer: CustomSummaryWriter,
    ) -> tuple[nn.Module, dict[str, OrderedDict[str, torch.Tensor]]]:
        model = model_config.get_model(self.num_classes).cuda()

        self._setup_training_parameters(model)
        data_loader_train, data_loader_test = self._setup_dataloaders(
            train_dataset, test_dataset
        )

        data_loaders = {"train": data_loader_train, "test": data_loader_test}
        train_test = {"train": self._train, "test": self._test}

        model_states = {}
        epoch_str_format = f"{{:0{len(str(self.epochs))}}}"

        for epoch in range(1, self.epochs + 1):
            for phase in ["train", "test"]:
                if len(data_loaders[phase].dataset) == 0:
                    continue
                model, metrics = train_test[phase](model, data_loaders[phase])
                summary_writer.add_scalars(phase, metrics, global_step=epoch)

            if epoch % self.snapshot_interval == 0:
                self._snapshot_log(model, train_dataset, test_dataset, summary_writer, epoch)
                model_states[epoch_str_format.format(epoch)] = self._model_cpu_copy(model)

        logger.info(f"{model_config.name}: {metrics}")
        # we want at least one snapshot
        # log snapshot after training, if we not just did so
        if self.epochs % self.snapshot_interval != 0:
            self._snapshot_log(model, train_dataset, test_dataset, summary_writer, self.epochs)
            model_states[epoch_str_format.format(self.epochs)] = self._model_cpu_copy(model)

        return model, model_states

    @abstractmethod
    def _train(self, model: nn.Module, data_loader: DataLoader) -> tuple[nn.Module, dict[str, float]]:
        raise NotImplementedError()

    @abstractmethod
    def _test(self, model: nn.Module, data_loader: DataLoader) -> tuple[nn.Module, dict[str, float]]:
        raise NotImplementedError()

    def _setup_training_parameters(self, model: nn.Module):
        self.criterion = self.optimized_criterion()
        self.optimizer = self.optimizer_class(
            model.parameters(), **self.optimizer_kwargs
        )
        self.learning_rate_scheduler = self.learning_rate_scheduler_class(
            self.optimizer, **self.learning_rate_scheduler_kwargs
        )

    def _setup_dataloaders(
            self,
            train_dataset: Dataset,
            test_dataset: Dataset,
    ) -> tuple[
        DataLoader,
        DataLoader,
    ]:
        """
        setup internal variables for criterion, optimizer and learning rate scheduler

        :returns: DataLoader for train and test datasets
        """
        # batch norm layers can not be trained with batches containing only 1 sample,
        # so if this would happen, we skip the last batch of size 1
        self.dataloader_kwargs['train']['drop_last'] = (len(train_dataset) % self.batch_size == 1)
        data_loader_train = DataLoader(train_dataset, **self.dataloader_kwargs['train'])
        data_loader_test = DataLoader(test_dataset, **self.dataloader_kwargs['test'])

        return (
            data_loader_train,
            data_loader_test,
        )

    def _snapshot_log(
            self,
            model: nn.Module,
            train_dataset: Dataset,
            test_dataset: Dataset,
            summary_writer: CustomSummaryWriter,
            global_step: int,
    ) -> None:
        pass

    @staticmethod
    def _model_cpu_copy(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict({k: v.cpu() for k, v in model.state_dict().items()})

    @staticmethod
    def _move_to_gpu(*tensors):
        def __move(obj):
            if type(obj) in [list, tuple]:
                return tuple(__move(x) for x in obj)
            else:
                return obj.cuda()

        return tuple(__move(t) for t in tensors)
