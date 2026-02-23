import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from .training_goal import TrainingGoal
from ...datasets import apply_multimodal_augs


class Classification(TrainingGoal):

    def __init__(
            self,
            epochs: int,
            batch_size: int,
            num_classes: int,
            optimized_criterion: type[nn.Module] = nn.CrossEntropyLoss,
            optimizer_class: type[optim.Optimizer] = torch.optim.Adam,
            optimizer_kwargs: dict = None,
            learning_rate_scheduler_class: type[
                optim.lr_scheduler.LRScheduler] = torch.optim.lr_scheduler.CosineAnnealingLR,
            learning_rate_scheduler_kwargs: dict = None,
            additional_train_augs: transforms.Compose = None,
            additional_test_augs: transforms.Compose = None,
            snapshot_interval: int = sys.maxsize
    ) -> None:
        if optimizer_kwargs is None:
            optimizer_kwargs = {"lr": 0.001}

        if learning_rate_scheduler_kwargs is None:
            learning_rate_scheduler_kwargs = {"T_max": epochs, "eta_min": 0.00001}

        if num_classes is None or num_classes <= 0:
            raise ValueError("num_classes must be specified")

        super().__init__(
            optimized_criterion,
            epochs,
            batch_size,
            num_classes,
            optimizer_class,
            optimizer_kwargs,
            learning_rate_scheduler_class,
            learning_rate_scheduler_kwargs,
            additional_train_augs,
            additional_test_augs,
            snapshot_interval
        )

    def _train(self, model: nn.Module, data_loader: DataLoader) -> tuple[nn.Module, dict[str, float]]:
        model.train()

        running_loss = 0.0
        running_corrects = 0
        running_corrects_top3 = 0
        n_obs = 0

        for input, target in data_loader:
            input, target = self._move_to_gpu(input, target)
            input = apply_multimodal_augs(input, self.additional_train_augs)

            self.optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                outputs = model(input)
                loss = self.criterion(outputs, target)
                _, preds = torch.max(outputs.data, 1)

                loss.backward()
                self.optimizer.step()

            batch_size = target.size(0)
            running_loss += loss.item() * batch_size
            running_corrects += (preds == target).sum().item()
            running_corrects_top3 += (torch.sort(outputs.data, 1, descending=True)[1][:, :3] == target[:, None]).any(
                1).sum().item()
            n_obs += batch_size

        if self.learning_rate_scheduler is not None:
            self.learning_rate_scheduler.step()

        epoch_loss = running_loss / n_obs
        epoch_acc = running_corrects / n_obs
        epoch_acc_top3 = running_corrects_top3 / n_obs

        return model, {
            "loss": epoch_loss,
            "accuracy": epoch_acc,
            "top3_accuracy": epoch_acc_top3,
        }

    def _test(self, model: nn.Module, data_loader: DataLoader) -> tuple[nn.Module, dict[str, float]]:
        model.eval()

        running_corrects = 0
        running_corrects_top3 = 0
        n_obs = 0

        for input, target in data_loader:
            input, target = self._move_to_gpu(input, target)
            input = apply_multimodal_augs(input, self.additional_test_augs)

            with torch.no_grad():
                outputs = model(input)
                _, preds = torch.max(outputs.data, 1)

            batch_size = target.size(0)
            running_corrects += (preds == target).sum().item()
            running_corrects_top3 += (torch.sort(outputs.data, 1, descending=True)[1][:, :3] == target[:, None]).any(
                1).sum().item()
            n_obs += batch_size

        epoch_acc = running_corrects / n_obs
        epoch_acc_top3 = running_corrects_top3 / n_obs

        return model, {
            "accuracy": epoch_acc,
            "top3_accuracy": epoch_acc_top3,
        }
