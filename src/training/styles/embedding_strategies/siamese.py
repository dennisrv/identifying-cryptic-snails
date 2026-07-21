from __future__ import annotations

from pytorch_metric_learning import losses, distances, miners
from pytorch_metric_learning.utils import common_functions as c_f
from pytorch_metric_learning.utils import loss_and_miner_utils as lmu

from src.training.styles.embedding_strategies.strategy_base import StrategyBase, DynamicMarginMixin


class Siamese(StrategyBase):
    default_margin = 1.0
    default_distance_metric = distances.LpDistance(normalize_embeddings=True, p=2.)

    #
    # default_distance_metric = distances.CosineSimilarity()
    # default_margin = 0.05

    def get_miner(self) -> DynamicPairMarginMiner:
        return DynamicPairMarginMiner(
            distance=self.distance_metric,
            neg_margin=self.margin,
            class_distances=self.class_distances
        )

    def get_embedding_loss(self) -> DynamicContrastiveLoss:
        return DynamicContrastiveLoss(
            distance=self.distance_metric,
            neg_margin=self.margin,
            class_distances=self.class_distances
        )


# slight rewrite of the pytorch metric learning implementation so it also accepts
# an array of margins / class distances
class DynamicPairMarginMiner(DynamicMarginMixin, miners.PairMarginMiner):
    def mine(self, embeddings, labels, ref_emb, ref_labels):
        mat = self.distance(embeddings, ref_emb)
        a1, p, a2, n = lmu.get_all_pairs_indices(labels, ref_labels)
        pos_pair = mat[a1, p]
        neg_pair = mat[a2, n]
        self.set_stats(pos_pair, neg_pair)
        pos_mask = (
            pos_pair < self.pos_margin
            if self.distance.is_inverted
            else pos_pair > self.pos_margin
        )
        neg_margin = self.neg_margin * self.class_distances[labels[a2], labels[n]]
        neg_mask = (
            neg_pair > neg_margin
            if self.distance.is_inverted
            else neg_pair < neg_margin
        )
        return a1[pos_mask], p[pos_mask], a2[neg_mask], n[neg_mask]


class DynamicContrastiveLoss(DynamicMarginMixin, losses.ContrastiveLoss):
    def compute_loss(self, embeddings, labels, indices_tuple, ref_emb, ref_labels):
        c_f.labels_or_indices_tuple_required(labels, indices_tuple)
        indices_tuple = lmu.convert_to_pairs(indices_tuple, labels, ref_labels)
        if all(len(x) <= 1 for x in indices_tuple):
            return self.zero_losses()
        mat = self.distance(embeddings, ref_emb)

        a1, p, a2, n = indices_tuple
        pos_pair_dist, neg_pair_dist = [], []
        if len(a1) > 0:
            pos_pair_dist = mat[a1, p]
        if len(a2) > 0:
            neg_pair_dist = mat[a2, n]

        pos_loss, neg_loss = 0, 0
        if len(pos_pair_dist) > 0:
            pos_loss = self.get_per_pair_loss(pos_pair_dist, "pos", self.pos_margin)
        if len(neg_pair_dist) > 0:
            neg_margin = self.neg_margin * self.class_distances[labels[a2], labels[n]]
            neg_loss = self.get_per_pair_loss(neg_pair_dist, "neg", neg_margin)
        pos_pairs = lmu.pos_pairs_from_tuple(indices_tuple)
        neg_pairs = lmu.neg_pairs_from_tuple(indices_tuple)
        return {
            "pos_loss": {
                "losses": pos_loss,
                "indices": pos_pairs,
                "reduction_type": "pos_pair",
            },
            "neg_loss": {
                "losses": neg_loss,
                "indices": neg_pairs,
                "reduction_type": "neg_pair",
            },
        }

    def get_per_pair_loss(self, pair_dists, pos_or_neg, margin):
        loss_calc_func = self.pos_calc if pos_or_neg == "pos" else self.neg_calc
        per_pair_loss = loss_calc_func(pair_dists, margin)
        return per_pair_loss
