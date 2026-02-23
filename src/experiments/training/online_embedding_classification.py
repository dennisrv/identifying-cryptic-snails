import math
import sys
from abc import abstractmethod

import torch
import torch.nn as nn
import torch.optim as optim
from pytorch_metric_learning import distances
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.datasets import apply_multimodal_augs
from src.logging import CustomSummaryWriter
from .training_goal import TrainingGoal
from ..util.experiment_utils import plot_embeddings
from ...models.embedding_classifier import EmbeddingClassifierNetwork


class GammaScheduler:
    def __init__(self, gamma_start, n_epochs):
        self.gamma_start = gamma_start
        self.current_epoch = 0
        self.n_epochs = max(n_epochs - 1, 1)
        if n_epochs == 1:
            self.gamma = gamma_start / 2.
        else:
            self.gamma = gamma_start

    def step(self):
        self.current_epoch += 1
        self.gamma = self.gamma_start * 1 / 2 * (
                1 + math.cos(self.current_epoch / self.n_epochs * math.pi))

    def reset(self):
        self.gamma = self.gamma_start
        self.current_epoch = 0


class OnlineEmbeddingClassification(TrainingGoal):
    def __init__(
            self,
            epochs: int,
            batch_size: int,
            num_classes: int,
            embedding_size: int = None,
            margin: float = 0.2,
            distance_metric: distances.BaseDistance = distances.LpDistance(p=2, normalize_embeddings=False),
            optimized_criterion: type[nn.Module] = nn.CrossEntropyLoss,
            optimizer_class: type[optim.Optimizer] = torch.optim.Adam,
            optimizer_kwargs: dict = None,
            learning_rate_scheduler_class: type[
                optim.lr_scheduler.LRScheduler] = torch.optim.lr_scheduler.CosineAnnealingLR,
            learning_rate_scheduler_kwargs: dict = None,
            class_distances: torch.Tensor = None,
            additional_train_augs: transforms.Compose = None,
            additional_test_augs: transforms.Compose = None,
            snapshot_interval: int = sys.maxsize,
            print_embeddings: bool = False,
    ) -> None:
        if optimizer_kwargs is None:
            optimizer_kwargs = {'lr': 0.001}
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
            snapshot_interval,
        )
        self.embedding_size = embedding_size

        self.print_embeddings = print_embeddings

        if margin is None:
            margin = self.default_margin
        self.margin = margin
        if class_distances is None:
            class_distances = torch.ones((num_classes, num_classes), device="cuda")
        self.class_distances = class_distances
        self.margin = (self.margin / self.class_distances.mean()).item()
        self.distance_metric = distance_metric
        if self.distance_metric is None:
            self.distance_metric = self.default_distance_metric

        self.miner = None
        self.embedding_loss = None
        # weights for balances multi-objective loss
        self.loss_weights = None
        self.gamma_scheduler = GammaScheduler(1., epochs)

    def _setup_training_parameters(
            self,
            model: EmbeddingClassifierNetwork
    ):
        assert isinstance(
            model, EmbeddingClassifierNetwork
        ), f"model of type {type(model).__name__} is not an EmbeddingClassifierNetwork"

        self.criterion = self.optimized_criterion()

        self.miner = self.get_miner()
        self.embedding_loss = self.get_embedding_loss()

        self.loss_weights = torch.tensor([0.0, 0.0], requires_grad=True, device="cuda")
        params_to_optimize = [
            {"params": model.embedding_network.parameters()},
            {"params": model.classifier.parameters()},
            {"params": self.loss_weights},
        ]
        self.optimizer = self.optimizer_class(
            params_to_optimize, **self.optimizer_kwargs
        )
        self.learning_rate_scheduler = self.learning_rate_scheduler_class(
            self.optimizer, **self.learning_rate_scheduler_kwargs
        )
        self.gamma_scheduler.reset()

    def _train(self, model: nn.Module, data_loader: DataLoader) -> tuple[nn.Module, dict[str, float]]:
        model.train()

        running_loss = 0
        running_loss_embedding = 0.0
        running_loss_classification = 0.0
        running_corrects = 0
        n_obs = 0

        for data, labels in data_loader:
            data, labels = self._move_to_gpu(
                data, labels
            )
            # zero the parameter gradients
            self.optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                augmented_data = apply_multimodal_augs(data, self.additional_train_augs)
                embeddings = model.get_embedding(augmented_data)
                miner_output = self.miner(embeddings, labels)
                embedding_loss = self.embedding_loss(embeddings, labels=labels, indices_tuple=miner_output)

                predictions = model.classifier(embeddings)
                classification_loss = self.criterion(predictions, labels)
                # use CosineLR inspired scheduling to trade off between embedding and classification loss
                # first iterations focus more on embedding loss, at the end focus more on classification loss

                # embedding_loss *= self.gamma_scheduler.gamma
                # classification_loss *= (1 - self.gamma_scheduler.gamma)
                single_task_losses = torch.stack([embedding_loss, 2 * classification_loss], dim=0)
                # automatically learn good loss weights, see https://arxiv.org/pdf/1705.07115.pdf
                # should be the same as exp(-w_l_t) * l_t + exp(-w_l_c) * l_c + w_l_t + w_l_c
                # but written as vector computation
                combined_loss = single_task_losses @ torch.exp(-self.loss_weights) + torch.sum(self.loss_weights)
                # loss = torch.stack(
                #     [embedding_loss, classification_loss], dim=0
                # ) @ torch.exp(-self.loss_weights) + torch.sum(self.loss_weights)
                # combined_loss = self.gamma_scheduler.gamma * embedding_loss + (
                #         1 - self.gamma_scheduler.gamma) * classification_loss
                combined_loss.backward()
                self.optimizer.step()

            _, predicted_class = torch.max(predictions.data, 1)
            batch_size = labels.size(0)
            running_loss += combined_loss.item() * batch_size
            running_loss_embedding += embedding_loss.item() * batch_size
            running_loss_classification += classification_loss.item() * batch_size
            running_corrects += (predicted_class == labels).sum().item()
            n_obs += batch_size

        if self.learning_rate_scheduler is not None:
            self.learning_rate_scheduler.step()
        if self.gamma_scheduler is not None:
            self.gamma_scheduler.step()

        epoch_loss = running_loss / n_obs
        epoch_loss_embedding = running_loss_embedding / n_obs
        epoch_loss_classification = running_loss_classification / n_obs
        epoch_acc = running_corrects / n_obs

        return model, {
            "loss_combined": epoch_loss,
            "loss_embedding": epoch_loss_embedding,
            "loss_classification": epoch_loss_classification,
            "accuracy": epoch_acc,
            "gamma": self.gamma_scheduler.gamma,
            "loss_weight_embedding": self.loss_weights[0].item(),
            "loss_weight_classification": self.loss_weights[1].item(),
        }

    def _test(self, model: nn.Module, data_loader: DataLoader) -> tuple[nn.Module, dict[str, float]]:
        model.eval()

        running_corrects = 0
        running_corrects_top3 = 0
        n_obs = 0

        for data, labels in data_loader:
            data, labels = self._move_to_gpu(
                data, labels
            )

            with torch.no_grad():
                augmented_data = apply_multimodal_augs(data, self.additional_test_augs)
                predictions = model(augmented_data)

            _, predicted_class = torch.max(predictions.data, 1)
            batch_size = labels.size(0)
            running_corrects += (predicted_class == labels).sum().item()
            running_corrects_top3 += (
                    torch.sort(predictions.data, 1, descending=True)[1][:, :3] == labels[:, None]).any(
                1).sum().item()
            n_obs += batch_size

        epoch_acc = running_corrects / n_obs
        epoch_acc_top3 = running_corrects_top3 / n_obs

        return model, {
            "accuracy": epoch_acc,
            "top3_accuracy": epoch_acc_top3,
        }

    def _snapshot_log(
            self,
            model: nn.Module,
            train_dataset: Dataset,
            test_dataset: Dataset,
            summary_writer: CustomSummaryWriter,
            global_step: int,
    ) -> None:
        if not self.print_embeddings:
            return
        embeddings_plot = plot_embeddings(
            model, train_dataset, test_dataset, self.labels, transform=self.additional_test_augs
        )
        summary_writer.add_figure(
            "embeddings", embeddings_plot, global_step=global_step,
        )

    @abstractmethod
    def get_embedding_loss(self):
        pass

    @abstractmethod
    def get_miner(self):
        pass

    @property
    @abstractmethod
    def default_distance_metric(self):
        pass

    @property
    @abstractmethod
    def default_margin(self):
        pass


class DynamicMarginMixin:
    def __init__(self, class_distances=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_distances = class_distances
