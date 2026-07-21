import torch

from src.logging_utils.metrics import MeanMetric, Tracker


def vicreg_variance_covariance(embeddings: torch.Tensor, variance_target_std: float = 1.0,
                               eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg variance + covariance anti-collapse regularization.

    Bardes, Ponce & LeCun, "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised
    Learning" (2022, https://arxiv.org/abs/2105.04906).

    Intuition:
      * variance term -- hinge each embedding dimension's batch standard deviation above a target so no
        dimension can shrink to ~0 variance; stops the batch degenerating onto a single point.
      * covariance term -- drive the off-diagonal covariances between dimensions to 0 so the dimensions
        stay decorrelated and each carries independent information; stops the embedding collapsing onto a
        low-rank subspace (the "line" you see in t-SNE).

    Shared by the supervised ``EmbeddingTraining`` and the self-supervised methods (see
    ``VicRegRegularization``).
    """
    z = embeddings - embeddings.mean(dim=0)
    n, d = z.shape
    if n < 2:  # covariance/variance are undefined for a single sample
        zero = embeddings.new_zeros(())
        return zero, zero

    std = torch.sqrt(z.var(dim=0) + eps)
    variance_loss = torch.relu(variance_target_std - std).mean()

    cov = (z.T @ z) / (n - 1)
    # sum of squared off-diagonal covariances, normalized by the embedding dimension
    covariance_loss = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / d
    return variance_loss, covariance_loss


class VicRegRegularization:
    """Reusable VICReg regularizer for the self-supervised embedding trainings, mirroring the
    variance/covariance term ``EmbeddingTraining`` adds in the supervised setting. The self-supervised
    losses (BYOL/DINO/contrastive) do not by themselves stop the *encoder* embedding from collapsing
    onto a point or a low-rank line; this hinges the per-dimension variance up and decorrelates the
    dimensions to prevent that.

    Defaults follow VICReg's published variance:covariance ratio (25:1) normalized to the main loss
    acting at weight 1. Set both weights to 0 to disable.
    """

    def __init__(self, variance_weight: float = 1.0, covariance_weight: float = 0.04,
                 variance_target_std: float = 1.0):
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.variance_target_std = variance_target_std

    @property
    def enabled(self) -> bool:
        return self.variance_weight > 0 or self.covariance_weight > 0

    @staticmethod
    def metrics() -> tuple[MeanMetric, MeanMetric]:
        """Fresh metrics a using training adds to its train ``Tracker`` (updated by ``apply``)."""
        return MeanMetric("loss_variance"), MeanMetric("loss_covariance")

    def apply(self, loss: torch.Tensor, embeddings: torch.Tensor, train_metrics: Tracker,
              batch_size: int) -> torch.Tensor:
        """Add the weighted variance+covariance regularization to ``loss`` (a no-op when disabled) and
        log the two terms into ``train_metrics``; returns the augmented loss."""
        if not self.enabled:
            return loss
        variance_loss, covariance_loss = vicreg_variance_covariance(embeddings, self.variance_target_std)
        train_metrics.update(loss_variance=variance_loss, loss_covariance=covariance_loss,
                             batch_size=batch_size)
        return loss + self.variance_weight * variance_loss + self.covariance_weight * covariance_loss
