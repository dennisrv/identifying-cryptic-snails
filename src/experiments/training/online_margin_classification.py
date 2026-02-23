import torch
from pytorch_metric_learning import losses, miners, distances
from pytorch_metric_learning.utils import common_functions as c_f
from pytorch_metric_learning.utils import loss_and_miner_utils as lmu

from src.experiments.training.online_embedding_classification import OnlineEmbeddingClassification, DynamicMarginMixin
from src.models import EmbeddingClassifierNetwork


class OnlineMarginClassification(OnlineEmbeddingClassification):

    def _setup_training_parameters(
            self,
            model: EmbeddingClassifierNetwork,
    ):
        super()._setup_training_parameters(model)
        self.optimizer.add_param_group({'params': self.embedding_loss.beta})

    def get_embedding_loss(self):
        return DynamicMarginLoss(
            margin=self.margin,
            distance=self.distance_metric,
            learn_beta=True,
            num_classes=self.num_classes,
            class_distances=self.class_distances
        ).cuda()

    def get_miner(self):
        return miners.DistanceWeightedMiner(
            distance=self.distance_metric,
            cutoff=0.5,
            nonzero_loss_cutoff=1.4
        )

    @property
    def default_distance_metric(self):
        return distances.LpDistance(normalize_embeddings=True, p=2, power=1)

    @property
    def default_margin(self):
        return 0.2


class DynamicMarginLoss(DynamicMarginMixin, losses.MarginLoss):
    def compute_loss(self, embeddings, labels, indices_tuple, ref_emb, ref_labels):
        c_f.labels_or_indices_tuple_required(labels, indices_tuple)
        indices_tuple = lmu.convert_to_triplets(
            indices_tuple, labels, ref_labels, self.triplets_per_anchor
        )
        anchor_idx, positive_idx, negative_idx = indices_tuple
        if len(anchor_idx) == 0:
            return self.zero_losses()

        beta = self.beta if len(self.beta) == 1 else self.beta[labels[anchor_idx]]
        beta = c_f.to_device(beta, device=embeddings.device, dtype=embeddings.dtype)

        mat = self.distance(embeddings, ref_emb)

        d_ap = mat[anchor_idx, positive_idx]
        d_an = mat[anchor_idx, negative_idx]

        pos_loss = torch.nn.functional.relu(
            self.distance.margin(d_ap, beta) + self.margin
        )
        neg_loss = torch.nn.functional.relu(
            self.distance.margin(beta, d_an) + self.margin * self.class_distances[
                labels[anchor_idx], labels[negative_idx]]
        )

        num_pos_pairs = torch.sum(pos_loss > 0.0)
        num_neg_pairs = torch.sum(neg_loss > 0.0)

        divisor = num_pos_pairs + num_neg_pairs

        margin_loss = pos_loss + neg_loss

        return {
            "margin_loss": {
                "losses": margin_loss,
                "indices": indices_tuple,
                "reduction_type": "triplet",
                "divisor": divisor,
            },
            "beta_reg_loss": self.compute_reg_loss(beta, anchor_idx, divisor),
        }
