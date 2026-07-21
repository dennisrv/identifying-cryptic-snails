import argparse
from pathlib import Path

import pandas as pd

from src.logging_utils import CustomSummaryWriter


def get_commandline_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        dest="device",
        default="cpu",
        help="cuda device to run the experiment on, format 'cuda:<number>'",
    )
    parser.add_argument(
        "--epochs", dest="epochs", default=100, help="training epochs", type=int
    )
    parser.add_argument(
        "--batch_size", dest="batch_size", default=64, help="batch size", type=int
    )
    parser.add_argument(
        "--folds", dest="folds", default=5, type=int,
        help="number of folds k for the train/val/test cross-validation"
    )
    parser.add_argument(
        "--repeats", dest="repeats", default=1, type=int,
        help="number of times to repeat the whole k-fold CV (different shuffle each time); "
             "total splits = repeats * folds"
    )
    parser.add_argument(
        "--collect_results", dest="collect_results", default=True, type=bool
    )
    parser.add_argument(
        "--name", dest="name", default=None, type=str
    )
    parser.add_argument(
        "--random_state", dest="random_state", default=None, type=int
    )

    return parser.parse_args()


def collect_results(base_path: Path, out_file="all_results.csv"):
    # Reconstructs metadata purely from the directory layout TrainingRun produces:
    #     logged_metrics/<run_name>/<model_name>/<split_name>/<RESULTS_FILE_NAME>
    # where <split_name> is "<split_type>=<index>" (e.g. "split=3"). parents[...] count up from the
    # file, so the "logged_metrics" top level does not shift them; only the run/model/split tail
    # matters. If you change how TrainingRun composes result paths, update the indices here.
    result_files = list(base_path.glob(f"*/**/{CustomSummaryWriter.RESULTS_FILE_NAME}"))
    dfs = []
    for file_path in result_files:
        split_type, split_number = file_path.parents[0].name.split("=")
        network = file_path.parents[1].name
        experiment = file_path.parents[2].name
        df = pd.read_csv(file_path)
        df['split_type'] = split_type
        df['split_index'] = split_number
        df['network'] = network
        df['experiment'] = experiment
        dfs.append(df)

    if len(dfs) == 0:
        print("No result files found.")
        return

    results_df = pd.concat(dfs, ignore_index=True)
    results_df.to_csv(base_path / out_file, index=False)
