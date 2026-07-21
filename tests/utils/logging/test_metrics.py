import pytest
import torch
from sklearn.metrics import f1_score

from src.logging_utils.metrics import (
    ConfidentSklearnMetric,
    ExpectedCalibrationError,
    HighConfidenceRate,
    MeanMetric,
    NegativeLogLikelihood,
    ScalarValue,
    Tracker,
)


class _FakeTensor:
    """Minimal stand-in for the .item()-able tensors the metrics expect."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


def test_included_metrics_are_merged_into_compute():
    inner = Tracker(ScalarValue("loss"))
    outer = Tracker(ScalarValue("loss_combined"), include=(inner,))

    inner.update(loss=2.0)
    outer.update(loss_combined=6.0)

    result = outer.compute()
    assert result == {"loss_combined": 6.0, "loss": 2.0}


def test_prefix_namespaces_included_metrics():
    inner = Tracker(ScalarValue("loss"))
    outer = Tracker(ScalarValue("loss"), include=(inner,), prefixes=("embedding",))

    inner.update(loss=2.0)
    outer.update(loss=6.0)

    result = outer.compute()
    # the prefix prevents the colliding "loss" name from clobbering the outer metric
    assert result == {"loss": 6.0, "embedding/loss": 2.0}


def test_single_prefix_is_broadcast_to_all_included_trackers():
    inner_a = Tracker(ScalarValue("a"))
    inner_b = Tracker(ScalarValue("b"))
    outer = Tracker(include=(inner_a, inner_b), prefixes=("emb",))

    inner_a.update(a=1.0)
    inner_b.update(b=2.0)

    result = outer.compute()
    assert result == {"emb/a": 1.0, "emb/b": 2.0}


def test_one_prefix_per_included_tracker():
    inner_a = Tracker(ScalarValue("x"))
    inner_b = Tracker(ScalarValue("x"))
    outer = Tracker(include=(inner_a, inner_b), prefixes=("a", "b"))

    inner_a.update(x=1.0)
    inner_b.update(x=2.0)

    result = outer.compute()
    assert result == {"a/x": 1.0, "b/x": 2.0}


def test_mismatched_prefix_count_raises():
    inner_a = Tracker(ScalarValue("x"))
    inner_b = Tracker(ScalarValue("y"))
    with pytest.raises(ValueError):
        Tracker(include=(inner_a, inner_b), prefixes=("only-one", "too", "many"))


def test_reset_clears_the_included_tracker():
    inner = Tracker(ScalarValue("loss"))
    outer = Tracker(ScalarValue("loss_combined"), include=(inner,), prefixes=("embedding",))

    inner.update(loss=2.0)
    outer.update(loss_combined=6.0)

    outer.reset()

    # resetting the parent reset the child back to its default
    assert inner.compute() == {"loss": None}


def test_reset_clears_the_compute_buffer():
    inner = Tracker(ScalarValue("loss"))
    outer = Tracker(ScalarValue("loss_combined"), include=(inner,), prefixes=("embedding",))

    inner.update(loss=2.0)
    outer.update(loss_combined=6.0)
    outer.compute()  # fill the buffer

    outer.reset()

    # after reset the buffer is rebuilt from fresh updates, not served stale
    inner.update(loss=10.0)
    outer.update(loss_combined=20.0)
    assert outer.compute() == {"embedding/loss": 10.0, "loss_combined": 20.0}


def test_update_does_not_cascade_into_included_trackers():
    # the included tracker must be updated at its own source, not via the parent,
    # otherwise metrics fed through both would be double counted.
    inner = Tracker(MeanMetric("loss"))
    outer = Tracker(include=(inner,))

    outer.update(loss=_FakeTensor(5.0), batch_size=4)

    # inner was never updated directly -> still at its empty/default mean
    assert inner.compute()["loss"] == pytest.approx(0.0, abs=1e-6)


def test_key_collision_between_outer_and_included_metric_raises():
    inner = Tracker(ScalarValue("loss"))
    # no prefix -> the included "loss" collides with the outer "loss"
    outer = Tracker(ScalarValue("loss"), include=(inner,))

    inner.update(loss=2.0)
    outer.update(loss=6.0)

    with pytest.raises(ValueError):
        outer.compute()


def test_prefixes_without_any_included_tracker_raises():
    with pytest.raises(ValueError):
        Tracker(ScalarValue("loss"), prefixes=("embedding",))


# logits crafted so that after softmax, rows 0 and 1 are highly confident (>0.95)
# and rows 2 and 3 are not. predicted class is argmax = class 0 for every row.
_CONF_LOGITS = torch.tensor([
    [10.0, 0.0, 0.0],   # conf ~1.00, target 0  -> high-conf, correct
    [10.0, 0.0, 0.0],   # conf ~1.00, target 1  -> high-conf, wrong
    [0.1, 0.0, 0.0],    # conf ~0.36, target 0  -> low-conf, correct
    [0.1, 0.0, 0.0],    # conf ~0.36, target 2  -> low-conf, wrong
])
_CONF_TARGETS = torch.tensor([0, 1, 0, 2])


def test_confident_sklearn_metric_scores_only_high_confidence_predictions():
    metric = ConfidentSklearnMetric("f1_macro@0.95", f1_score, threshold=0.95,
                                    average="macro", zero_division=0.0)
    # fed in two batches to exercise aggregation across update() calls
    metric.update(predictions=_CONF_LOGITS[:2], targets=_CONF_TARGETS[:2])
    metric.update(predictions=_CONF_LOGITS[2:], targets=_CONF_TARGETS[2:])

    # only rows 0 and 1 clear the threshold: preds [0, 0] vs targets [0, 1]
    expected = f1_score([0, 1], [0, 0], average="macro", zero_division=0.0)
    assert metric.compute() == pytest.approx(expected)


def test_confident_sklearn_metric_returns_zero_when_nothing_is_confident():
    metric = ConfidentSklearnMetric("f1_macro@0.95", f1_score, threshold=0.95,
                                    average="macro", zero_division=0.0)
    metric.update(predictions=_CONF_LOGITS[2:], targets=_CONF_TARGETS[2:])
    assert metric.compute() == 0.0


def test_high_confidence_rate_is_fraction_above_threshold():
    metric = HighConfidenceRate(0.95)
    metric.update(predictions=_CONF_LOGITS, targets=_CONF_TARGETS)
    # 2 of 4 predictions clear the threshold
    assert metric.compute() == pytest.approx(0.5)


def test_high_confidence_rate_default_name_encodes_threshold():
    assert HighConfidenceRate(0.95).name == "high_conf_rate@0.95"


def test_confidence_metrics_default_threshold_is_0_8():
    assert HighConfidenceRate().threshold == 0.8
    assert ConfidentSklearnMetric("f1", f1_score).threshold == 0.8


def test_nll_matches_cross_entropy():
    metric = NegativeLogLikelihood()
    # fed in two batches: the mean NLL must match a single cross_entropy over all rows.
    metric.update(predictions=_CONF_LOGITS[:2], targets=_CONF_TARGETS[:2])
    metric.update(predictions=_CONF_LOGITS[2:], targets=_CONF_TARGETS[2:])
    expected = torch.nn.functional.cross_entropy(_CONF_LOGITS, _CONF_TARGETS).item()
    assert metric.compute() == pytest.approx(expected)


def test_nll_empty_is_zero():
    assert NegativeLogLikelihood().compute() == 0.0


def test_ece_zero_for_perfectly_calibrated():
    # two-class logits whose softmax confidence exactly equals the empirical accuracy in each bin:
    # 4 samples at confidence ~0.5 (logit gap 0), half correct -> acc 0.5 == conf -> ECE ~ 0.
    logits = torch.zeros(4, 2)
    targets = torch.tensor([0, 1, 0, 1])  # argmax is class 0 -> 2/4 correct, conf 0.5
    metric = ExpectedCalibrationError(n_bins=15)
    metric.update(predictions=logits, targets=targets)
    assert metric.compute() == pytest.approx(0.0, abs=1e-6)


def test_ece_detects_overconfidence():
    # all predictions ~100% confident but only half correct -> ECE ~ 0.5.
    logits = torch.tensor([[10.0, 0.0]] * 4)
    targets = torch.tensor([0, 0, 1, 1])
    metric = ExpectedCalibrationError(n_bins=15)
    metric.update(predictions=logits, targets=targets)
    assert metric.compute() == pytest.approx(0.5, abs=1e-3)


def test_reset_clears_confidence_aggregation():
    metric = HighConfidenceRate(0.95)
    metric.update(predictions=_CONF_LOGITS, targets=_CONF_TARGETS)
    metric.reset()
    # all confident this time; reset must have dropped the earlier low-conf rows
    metric.update(predictions=_CONF_LOGITS[:2], targets=_CONF_TARGETS[:2])
    assert metric.compute() == pytest.approx(1.0)
