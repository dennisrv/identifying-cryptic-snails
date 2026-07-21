import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2 as transforms

from src.datasets import apply_multimodal_augs
from src.logging_utils.metrics import Tracker, MeanMetric
from src.models import ModelSpec
from src.models.embedding_wrappers.dino_wrapper import DinoNetwork, DinoWrapperSpec
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler
from src.training.styles.training_base import TrainingBase
from src.training.styles.unsupervised import IMAGENET_NORMALIZATION, VALUE_AUGMENTATION
from src.training.styles.vicreg import VicRegRegularization
from src.training.train_state import TrainState


class DinoTraining(TrainingBase):

    def __init__(
            self,
            embedding_dim,
            hidden_dim=None,
            bottleneck_dim=None,
            prediction_dim=None,
            student_temp=0.1,
            teacher_temp=0.04,
            center_momentum=0.9,
            global_crops_scale=(0.85, 1.),
            n_local_crops=4,
            local_crops_scale=(0.04, 0.4),
            variance_weight: float = 0.1,
            covariance_weight: float = 1.0,
            variance_target_std: float = 1.0,
            normalization: nn.Module | None = IMAGENET_NORMALIZATION,
            multimodal=False,
            training_augmentations: transforms.Compose = None,
    ) -> None:
        super().__init__(
            None,
            None,
        )
        self.embedding_dim = embedding_dim
        self.bottleneck_dim = bottleneck_dim or self.embedding_dim // 8
        self.hidden_dim = hidden_dim or self.embedding_dim * 2
        self.prediction_dim = prediction_dim or self.hidden_dim * 2

        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.global_crops_scale = global_crops_scale
        self.n_local_crops = n_local_crops
        self.local_crops_scale = local_crops_scale

        # VICReg anti-collapse on the global-view encoder embeddings (set weights to 0 to disable); the
        # DINO loss acts on the prototype softmax, so the encoder space can still collapse onto a line.
        self.vicreg = VicRegRegularization(variance_weight, covariance_weight, variance_target_std)

        # default (omitted) -> ImageNet normalization; explicit None -> no normalization, e.g. when the
        # network normalizes its inputs itself with a front BatchNorm (as the supervised embedding setup does).
        if normalization is None:
            normalization = nn.Identity()
        self.normalization = normalization
        flip_and_color_jitter = transforms.Compose([
            transforms.RandomRotation((0, 360)),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.01, hue=0.025)],
                p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
        ])
        self.global_augment1 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=self.global_crops_scale,
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            flip_and_color_jitter,
            transforms.GaussianBlur(kernel_size=(23, 23), sigma=(0.1, 0.3)),
            self.normalization,
        ])
        self.global_augment2 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=self.global_crops_scale,
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            flip_and_color_jitter,
            transforms.RandomApply(nn.ModuleList([transforms.GaussianBlur(kernel_size=(23, 23), sigma=(0.1, 0.3))]),
                                   p=0.1),
            transforms.RandomSolarize(threshold=0.5, p=0.2),
            self.normalization,
        ])

        self.multimodal = multimodal
        self.value_augmentations = VALUE_AUGMENTATION

        self.local_augmentation = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_crops_scale,
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            flip_and_color_jitter,
            transforms.RandomApply(nn.ModuleList([transforms.GaussianBlur(kernel_size=(23, 23), sigma=(0.1, 2.0))]),
                                   p=0.5),
            self.normalization,
        ])

        if self.multimodal:
            self.global_augment1 = (self.global_augment1, self.value_augmentations)
            self.global_augment2 = (self.global_augment2, self.value_augmentations)
            self.local_augmentation = (self.local_augmentation, self.value_augmentations)

        self.global_augmentations = [self.global_augment1, self.global_augment1]

        self.no_augmentations_transform = transforms.Compose([
            self.normalization
        ])

        self.center = torch.zeros(self.prediction_dim)

        self.train_metrics = Tracker(
            MeanMetric("loss"),
            *VicRegRegularization.metrics(),
        )
        self.test_metrics = Tracker()

    def training_step(self, model: DinoNetwork, augmented_data, target, return_embeddings=False):
        self.center = self.center.to(target.device)
        # [global_augs], [local_augs], then losses
        global_views = [apply_multimodal_augs(aug, augmented_data) for aug in self.global_augmentations]
        local_views = [apply_multimodal_augs(self.local_augmentation, augmented_data) for _ in
                       range(self.n_local_crops)]

        with torch.no_grad():
            teacher_outs = [model.teacher(view) for view in global_views]
        centered_teacher_outs = [
            F.softmax((out - self.center) / self.teacher_temp, dim=1)
            for out in teacher_outs
        ]
        # Split the student Sequential(encoder, predictor) so the encoder embeddings are captured for
        # free (identical compute to student(view)). When return_embeddings=True the global-view
        # embeddings are reused by a classifier head instead of a second forward pass.
        student = model.student
        student_embeddings = [student.encoder(view) for view in global_views + local_views]
        scaled_student_outs = [
            F.log_softmax(student.predictor(embedding) / self.student_temp, dim=1)
            for embedding in student_embeddings
        ]
        different_view_indices = [(i, j)
                                  for i in range(len(centered_teacher_outs))
                                  for j in range(len(scaled_student_outs))
                                  if i != j]
        total_loss = 0
        for i, j in different_view_indices:
            centered_teacher_out = centered_teacher_outs[i]
            scaled_student_out = scaled_student_outs[j]
            total_loss += -(centered_teacher_out * scaled_student_out).sum(dim=1).mean()
        loss = total_loss / len(different_view_indices)

        # VICReg anti-collapse on the global-view encoder embeddings (the small local crops are excluded
        # as they are scale-mismatched to the classifier's eval input). Stacked [global_1; global_2; ...].
        n_global = len(global_views)
        global_embeddings = torch.cat(student_embeddings[:n_global], dim=0)
        loss = self.vicreg.apply(loss, global_embeddings, self.train_metrics, target.size(0))

        self.update_center(teacher_outs)
        # note to self: mean_metric requires batch_size
        self.train_metrics.update(
            loss=loss,
            batch_size=target.size(0)
        )
        if return_embeddings:
            return loss, global_embeddings
        return loss

    def on_train_batch_end(self, state: TrainState, model: DinoNetwork):
        # use same lr for weight update and EMA update to target network
        if state.lr_scheduler is not None:
            current_lr = state.lr_scheduler.get_last_lr()[0]
        else:
            current_lr = state.optimizer.param_groups[0]['lr']
        # update target network with exponentially moving average of online parameters
        # note: zipping two lists ends with the end of the shorter list
        with torch.no_grad():
            for student_param, teacher_param in zip(model.student.parameters(),
                                                    model.teacher.parameters()):
                teacher_param.lerp_(student_param, weight=current_lr)

    @torch.no_grad()
    def update_center(self, teacher_outputs):
        """
        Update center used for teacher output.
        """
        batch_center = torch.cat(teacher_outputs, dim=0).mean(dim=0)

        # ema update
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

    def test_step(self, model, augmented_data, target):
        pass

    def configure(self, model: DinoNetwork, optimizer_config: OptimizerConfig) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        optimizer = optimizer_config.make_optimizer(model.student)
        lr_scheduler = optimizer_config.make_lr_scheduler(optimizer)
        weight_decay_scheduler = optimizer_config.make_weight_decay_scheduler(optimizer)
        return optimizer, lr_scheduler, weight_decay_scheduler

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        return DinoWrapperSpec(
            backbone_spec=backbone_spec,
            embedding_dim=self.embedding_dim,
            bottleneck_dim=self.bottleneck_dim,
            hidden_dim=self.hidden_dim,
            prediction_dim=self.prediction_dim,
        )
