import random

import pandas as pd
import plotnine as p9
import pytest

from src.logging_utils.custom_summary_writer import CustomSummaryWriter


@pytest.fixture
def summary_writer(tmp_path):
    return CustomSummaryWriter(log_dir=tmp_path / "logs", results_dir=tmp_path / "results")


def test_summary_writer_creates_image_file(summary_writer):
    df = pd.DataFrame({
        'x': [1, 2, 3],
        'y': [4, 5, 6],
    })
    plot = p9.ggplot(df) + p9.geom_line(p9.aes(x='x', y='y'))

    step = random.randint(0, 100)
    summary_writer.add_figure('image', plot, global_step=step)

    assert (summary_writer.results_dir / f"image-epoch{step}.svg").exists()


def test_summary_writer_creates_csv_file(summary_writer):
    for i in range(1, 31):
        if i % 10 == 0:
            continue
        if i % 3 == 0:
            summary_writer.add_scalar('test/3tag', i, i)

        summary_writer.add_scalar('test/tag', i, i)
    summary_writer.close()

    res_path = summary_writer.results_dir / summary_writer.RESULTS_FILE_NAME
    assert res_path.exists()

    res = pd.read_csv(res_path)

    assert list(res.columns) == ['global_step', 'phase', 'metric', 'value']
    assert len(res.index) == 27 + 9  # one row per (global_step, metric); we skipped 3 iterations
    assert (res['phase'] == 'test').all()
    assert len(res[res['metric'] == 'tag']) == 27
    assert len(res[res['metric'] == '3tag']) == 9
