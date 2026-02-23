import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.logging import CustomSummaryWriter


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
        "--repeats", dest="repeats", default=5, help="repeats / k for crossvalidation", type=int
    )
    parser.add_argument(
        "--collect_results", dest="collect_results", default=True, type=bool
    )
    parser.add_argument(
        "--continue_experiment", dest="continue_experiment", default=None, type=str
    )
    parser.add_argument(
        "--name", dest="name", default=None, type=str
    )
    parser.add_argument(
        "--random_state", dest="random_state", default=None, type=int
    )

    return parser.parse_args()


def load_image_dataset(dataset_path: Path, image_transform=None, normalize=True) -> ImageFolder:
    if image_transform is None:
        image_transform = [transforms.ToTensor(), transforms.Resize((224, 224), antialias=True)]
    if normalize:
        # values computed over the whole dataset
        mean = [0.3186, 0.3038, 0.2925]
        std = [0.1319, 0.1323, 0.1255]
        image_transform.append(transforms.Normalize(mean=mean, std=std))

    dataset_transform = transforms.Compose(image_transform)

    raw_dataset = ImageFolder(dataset_path, transform=dataset_transform)

    return raw_dataset


def load_processed_values_dataset(dataset_path, additional_cols_to_keep=None) -> pd.DataFrame:
    if additional_cols_to_keep is None:
        additional_cols_to_keep = []
    data = pd.read_excel(dataset_path)

    categorical_features = [
        "country",
        "habitattype",
        "ecoregionID",
        "geol_carb",
        "geol_silic",
        "geol_volc",
    ]
    categorical_transformer = Pipeline(steps=[("encoder", OneHotEncoder(drop='first', sparse_output=False))])
    numerical_features = ["AL", "WPW", "SL", "SW", "WBW", "AW"]
    other_features = ["specimen"] + additional_cols_to_keep
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_features),
            ("other", "passthrough", numerical_features + other_features),
        ],
        remainder='drop',
        sparse_threshold=0
    ).set_output(transform='pandas')

    processed_data = preprocessing.fit_transform(data)
    processed_data.columns = [c.replace("other__", "") for c in processed_data.columns]

    return processed_data


def load_class_distances(class_distances_file_path) -> pd.DataFrame:
    return pd.read_csv(class_distances_file_path, sep="\t", index_col=0)


def load_all_data(image_dataset_path, values_dataset_path, class_distances_file_path, image_transform=None,
                  normalize_images=True, additional_value_cols_to_keep=None) -> tuple[
    ImageFolder, pd.DataFrame, pd.DataFrame]:
    image_dataset = load_image_dataset(image_dataset_path, image_transform, normalize_images)
    values_dataset = load_processed_values_dataset(values_dataset_path, additional_value_cols_to_keep)
    class_distances = load_class_distances(class_distances_file_path)

    return image_dataset, values_dataset, class_distances


def merge_images_and_values(image_dataset: ImageFolder, values_dataset: pd.DataFrame, key="specimen") -> pd.DataFrame:
    image_df = pd.DataFrame([{
        key: Path(path).stem,
        "image": image_dataset.transform(image_dataset.loader(path)),
        "target": target
    } for path, target in image_dataset.samples
    ])

    merged = image_df.merge(values_dataset, on=key, how="inner")

    return merged


def process_class_distances(class_distances: pd.DataFrame, present_class_names) -> torch.Tensor:
    available_class_names = sorted(list(set(class_distances.columns) & set(present_class_names)))
    # ensure values have the default torch float type,
    # pandas is using float64 and the values need to be of the same type as other
    # torch float values
    distance_matrix = torch.tensor(
        class_distances.loc[available_class_names][available_class_names].values, dtype=torch.float
    )
    return distance_matrix


def load_merged_dataset_with_distances(
        dataset_path: Path, tabular_data_path: Path, class_distance_file_path: Path,
        additional_cols_to_keep: list[str] = None, image_transform=None, normalize_images=True,
) -> tuple[pd.DataFrame, torch.Tensor]:
    image_dataset, values_dataset, class_distances = load_all_data(dataset_path, tabular_data_path,
                                                                   class_distance_file_path, image_transform,
                                                                   normalize_images, additional_cols_to_keep)
    merged_dataset = merge_images_and_values(image_dataset, values_dataset, key="specimen")
    present_classes = merged_dataset["specimen"].map(lambda s: s.split("_")[0]).unique()
    class_distances_matrix = process_class_distances(class_distances, present_classes)

    merged_dataset = merged_dataset.drop(columns=["specimen"])

    return merged_dataset, class_distances_matrix


def collect_results(base_path: Path, out_file="all_results.csv"):
    result_files = list(base_path.glob(f"*/**/{CustomSummaryWriter.RESULTS_FILE_NAME}"))
    dfs = []
    for file_path in result_files:
        split_type, split_number = file_path.parents[0].name.split("=")
        split_number = split_number
        network = file_path.parents[1].name
        experiment = file_path.parents[2].name
        # network = file_path.parents[0].name
        # experiment = file_path.parents[1].name
        df = pd.read_csv(file_path)
        df['split_type'] = split_type
        df['split_index'] = split_number
        df['network'] = network
        df['experiment'] = experiment
        dfs.append(df)

    results_df = pd.concat(dfs, ignore_index=True)
    results_df.to_csv(base_path / out_file, index=False)
