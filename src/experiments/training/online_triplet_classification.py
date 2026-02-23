import torch
from pytorch_metric_learning import distances
from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.miners import TripletMarginMiner
from pytorch_metric_learning.utils import common_functions as c_f
from pytorch_metric_learning.utils import loss_and_miner_utils as lmu

from src.experiments.training.online_embedding_classification import OnlineEmbeddingClassification, DynamicMarginMixin


class OnlineTripletClassification(OnlineEmbeddingClassification):

    def get_miner(self):
        return DynamicTripletMarginMiner(
            type_of_triplets='semihard', margin=self.margin, distance=self.distance_metric,
            class_distances=self.class_distances
        )

    def get_embedding_loss(self):
        return DynamicTripletMarginLoss(
            distance=self.distance_metric,
            margin=self.margin,
            triplets_per_anchor='all',
            class_distances=self.class_distances
        )

    @property
    def default_distance_metric(self):
        return distances.LpDistance(normalize_embeddings=True, p=2, power=1)

    @property
    def default_margin(self):
        return 0.05


class DynamicTripletMarginMiner(DynamicMarginMixin, TripletMarginMiner):

    def mine(self, embeddings, labels, ref_emb, ref_labels):
        anchor_idx, positive_idx, negative_idx = lmu.get_all_triplets_indices(
            labels, ref_labels
        )
        mat = self.distance(embeddings, ref_emb)
        ap_dist = mat[anchor_idx, positive_idx]
        an_dist = mat[anchor_idx, negative_idx]
        triplet_margin = (
            ap_dist - an_dist if self.distance.is_inverted else an_dist - ap_dist
        )

        self.set_stats(ap_dist, an_dist, triplet_margin)

        margin = self.margin * self.class_distances[labels[anchor_idx], labels[negative_idx]]
        if self.type_of_triplets == "easy":
            threshold_condition = triplet_margin > margin
        else:
            threshold_condition = triplet_margin <= margin
            if self.type_of_triplets == "hard":
                threshold_condition &= triplet_margin <= 0
            elif self.type_of_triplets == "semihard":
                threshold_condition &= triplet_margin > 0

        return (
            anchor_idx[threshold_condition],
            positive_idx[threshold_condition],
            negative_idx[threshold_condition],
        )


class DynamicTripletMarginLoss(DynamicMarginMixin, TripletMarginLoss):
    def compute_loss(self, embeddings, labels, indices_tuple, ref_emb, ref_labels):
        c_f.labels_or_indices_tuple_required(labels, indices_tuple)
        indices_tuple = lmu.convert_to_triplets(
            indices_tuple, labels, ref_labels, t_per_anchor=self.triplets_per_anchor
        )
        anchor_idx, positive_idx, negative_idx = indices_tuple
        if len(anchor_idx) == 0:
            return self.zero_losses()
        mat = self.distance(embeddings, ref_emb)
        ap_dists = mat[anchor_idx, positive_idx]
        an_dists = mat[anchor_idx, negative_idx]
        if self.swap:
            pn_dists = mat[positive_idx, negative_idx]
            an_dists = self.distance.smallest_dist(an_dists, pn_dists)

        current_margins = self.distance.margin(ap_dists, an_dists)
        violation = current_margins + self.margin * self.class_distances[labels[anchor_idx], labels[negative_idx]]
        if self.smooth_loss:
            loss = torch.nn.functional.softplus(violation)
        else:
            loss = torch.nn.functional.relu(violation)

        return {
            "loss": {
                "losses": loss,
                "indices": indices_tuple,
                "reduction_type": "triplet",
            }
        }
