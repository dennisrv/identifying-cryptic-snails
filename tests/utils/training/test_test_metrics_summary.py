"""Tests for TrainingRun._summarize_test_metrics: cross-split mean +- std of the final test
metrics, rounded to 3 decimals, with array-valued metrics (confusion_matrix, f1_all) excluded
from the summary by default."""
import numpy as np

from src.training.training_run import TrainingRun


def make_run(exclude_array_metrics=True):
    # _summarize_test_metrics only needs self.exclude_array_metrics and self.name (used in the
    # summary log line); skip the heavy __init__.
    run = object.__new__(TrainingRun)
    run.exclude_array_metrics = exclude_array_metrics
    run.name = "test_run"
    return run


def test_mean_std_rounded_to_three_decimals(tmp_path):
    run = make_run()
    per_split = [
        {"accuracy": 0.9, "f1_macro": 0.80},
        {"accuracy": 0.8, "f1_macro": 0.60},
    ]
    summary = run._summarize_test_metrics(tmp_path, per_split)

    # mean(0.9, 0.8) = 0.85; sample std = 0.0707... -> 0.071
    assert summary.loc["accuracy", "mean"] == 0.85
    assert summary.loc["accuracy", "std"] == round(np.std([0.9, 0.8], ddof=1), 3)
    assert summary.loc["accuracy", "summary"] == "0.850 +- 0.071"
    assert summary.loc["f1_macro", "mean"] == 0.7


def test_array_metrics_excluded_by_default(tmp_path):
    run = make_run()
    per_split = [
        {"accuracy": 0.9, "confusion_matrix": np.eye(3), "f1_all": np.array([0.1, 0.2])},
        {"accuracy": 0.8, "confusion_matrix": np.eye(3), "f1_all": np.array([0.3, 0.4])},
    ]
    summary = run._summarize_test_metrics(tmp_path, per_split)

    assert list(summary.index) == ["accuracy"]
    assert "confusion_matrix" not in summary.index
    assert "f1_all" not in summary.index


def test_summary_written_to_csv(tmp_path):
    run = make_run()
    run._summarize_test_metrics(tmp_path, [{"accuracy": 0.9}, {"accuracy": 0.8}])
    out = tmp_path / TrainingRun.TEST_SUMMARY_FILE
    assert out.exists()
    assert "metric" in out.read_text().splitlines()[0]


def test_empty_input_returns_none(tmp_path):
    run = make_run()
    assert run._summarize_test_metrics(tmp_path, []) is None


def test_single_split_std_is_nan(tmp_path):
    # one split -> sample std undefined; pandas yields NaN, which we surface rather than fake as 0.
    run = make_run()
    summary = run._summarize_test_metrics(tmp_path, [{"accuracy": 0.9}])
    assert summary.loc["accuracy", "mean"] == 0.9
    assert np.isnan(summary.loc["accuracy", "std"])
