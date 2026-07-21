import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import v2

from src.datasets import apply_multimodal_augs
from src.logging_utils.metrics import Tracker, MeanMetric
from src.models import ModelSpec
from src.models.embedding_wrappers.byol_wrapper import ByolNetwork, ByolWrapperSpec
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler
from src.training.styles.training_base import TrainingBase
from src.training.styles.unsupervised import IMAGENET_NORMALIZATION, BYOL_ONLINE_TRANSFORM, \
    BYOL_TARGET_TRANSFORM, VALUE_AUGMENTATION
from src.training.styles.vicreg import VicRegRegularization
from src.training.train_state import TrainState


class ByolTraining(TrainingBase):

    def __init__(
            self,
            embedding_dim: int,
            projection_dim: int = None,
            hidden_dim: int = None,
            normalization: nn.Module | None = IMAGENET_NORMALIZATION,
            multimodal=False,
            variance_weight: float = 0.1,
            covariance_weight: float = 1.0,
            variance_target_std: float = 1.0,
            training_augmentations: transforms.Compose = None,
    ) -> None:
        super().__init__(
            None,
            None,
        )
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim or self.embedding_dim // 8
        self.hidden_dim = hidden_dim or self.embedding_dim * 2

        # VICReg anti-collapse regularization on the online encoder embeddings (set weights to 0 to
        # disable); the BYOL loss alone does not prevent the encoder space collapsing onto a line.
        self.vicreg = VicRegRegularization(variance_weight, covariance_weight, variance_target_std)

        # default (omitted) -> ImageNet normalization; explicit None -> no normalization, e.g. when the
        # network normalizes its inputs itself with a front BatchNorm (as the supervised embedding setup does).
        if normalization is None:
            normalization = nn.Identity()
        self.normalization = normalization
        self.online_transform = v2.Compose([BYOL_ONLINE_TRANSFORM, self.normalization])
        self.target_transform = v2.Compose([BYOL_TARGET_TRANSFORM, self.normalization])

        self.multimodal = multimodal
        self.value_augmentations = VALUE_AUGMENTATION

        if self.multimodal:
            self.online_transform = (self.online_transform, self.value_augmentations)
            self.target_transform = (self.target_transform, self.value_augmentations)

        self.no_augmentations_transform = v2.Compose([
            self.normalization
        ])

        self.train_metrics = Tracker(
            MeanMetric("loss"),
            *VicRegRegularization.metrics(),
        )
        self.test_metrics = Tracker()

    def training_step(self, model: ByolNetwork, augmented_data, target, return_embeddings=False):
        view1 = apply_multimodal_augs(self.online_transform, augmented_data)
        view2 = apply_multimodal_augs(self.target_transform, augmented_data)

        # Split the online Sequential(encoder, projector, predictor) so the encoder embedding is
        # captured for free (identical compute to online_network(view)). When return_embeddings=True a
        # classifier head reuses these embeddings instead of doing a second forward pass.
        online = model.online_network
        embedding1 = online.encoder(view1)
        embedding2 = online.encoder(view2)
        online_pred1 = online.predictor(online.projector(embedding1))
        online_pred2 = online.predictor(online.projector(embedding2))

        with torch.no_grad():
            target_proj1 = model.target_network(view1)
            target_proj2 = model.target_network(view2)

        regression_loss1 = -2 * F.cosine_similarity(online_pred1, target_proj2, dim=-1)
        regression_loss2 = -2 * F.cosine_similarity(online_pred2, target_proj1, dim=-1)
        loss = torch.mean(regression_loss1 + regression_loss2)

        # VICReg anti-collapse on both views' encoder embeddings (stacked [view1 batch; view2 batch]).
        embeddings = torch.cat([embedding1, embedding2], dim=0)
        loss = self.vicreg.apply(loss, embeddings, self.train_metrics, target.size(0))

        # note to self: mean_metric requires batch_size
        self.train_metrics.update(
            loss=loss,
            batch_size=target.size(0)
        )
        if return_embeddings:
            # stacked as [view1 batch; view2 batch]; the consumer repeats the targets to match.
            return loss, embeddings
        return loss

    def on_train_batch_end(self, state: TrainState, model: ByolNetwork):
        # use same lr for weight update and EMA update to target network
        if state.lr_scheduler is not None:
            current_lr = state.lr_scheduler.get_last_lr()[0]
        else:
            current_lr = state.optimizer.param_groups[0]['lr']
        # update target network with exponentially moving average of online parameters
        # note: zipping two lists ends with the end of the shorter list
        with torch.no_grad():
            for online_param, target_param in zip(model.online_network.parameters(),
                                                  model.target_network.parameters()):
                target_param.lerp_(online_param, weight=current_lr)

    def test_step(self, model, augmented_data, target):
        pass

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        return ByolWrapperSpec(
            backbone_spec=backbone_spec,
            embedding_dim=self.embedding_dim,
            projection_dim=self.projection_dim,
            hidden_dim=self.hidden_dim
        )

    def configure(self, model: ByolNetwork, optimizer_config: OptimizerConfig) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        optimizer = optimizer_config.make_optimizer(model.online_network)
        lr_scheduler = optimizer_config.make_lr_scheduler(optimizer)
        weight_decay_scheduler = optimizer_config.make_weight_decay_scheduler(optimizer)
        return optimizer, lr_scheduler, weight_decay_scheduler
