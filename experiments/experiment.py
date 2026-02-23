import logging
from abc import abstractmethod, ABC
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import transforms

import src.models as mc
from experiments.utils import collect_results, load_merged_dataset_with_distances, get_commandline_args
from src.datasets import CustomTensorDataset
from src.experiments import TrainingConfiguration, Classification
from src.experiments.training.online_siamese_classification import OnlineSiameseClassification
from src.experiments.util.augmentations import Random90DegreeRotations, RandomNumberScaling, GaussianNoise
from src.models import EmbeddingClassifierConfig, MultimodalConfig

logging.basicConfig(
    level=logging.INFO, format="{levelname} {asctime} [{filename}({funcName})] - {message}",
    style='{', datefmt="%Y-%m-%d %H:%M:%S"
)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('umap').setLevel(logging.WARNING)
logging.getLogger('plotnine').setLevel(logging.WARNING)


class Experiment(ABC):
    DEFAULT_EXPERIMENT_NAME = "experiment"

    def __init__(self, data_dir: Path, dataset_name: str, experiment_name: str, device: str, epochs: int,
                 batch_size: int = 64, repeats: int = 5, random_state: int = 12345):
        self.data_dir = data_dir
        self.image_dataset_name = dataset_name
        self.experiment_name = experiment_name
        self.device = device
        self.epochs = epochs
        self.logger = logging.getLogger(self.__class__.__name__)
        # self.repeats = 1
        self.repeats = repeats
        self.batch_size = batch_size
        self.random_state = random_state
        self.image_transform = [
            transforms.Resize((300, 400), antialias=True),
            # note to self: size has format (h,w)
            # transforms.Resize((390, 520), antialias=True),
            transforms.ToTensor()
        ]
        self.constant_aspect_augmentations = transforms.Compose(
            [
                transforms.RandomResizedCrop((192, 256), scale=(0.7, 1.0), ratio=(0.75, 0.75), antialias=True),
                # transforms.RandomChoice([
                #     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                #     transforms.RandomGrayscale()
                # ], p=(0.9, 0.1)),
                transforms.RandomApply([
                    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
                ], p=0.9),
                transforms.RandomApply([
                    GaussianNoise(noise_std=0.05)
                ], p=0.5),
                # transforms.RandomApply([
                #     transforms.GaussianBlur(kernel_size=(7, 7), sigma=(0.1, 1)),
                # ], p=0.3),
                Random90DegreeRotations(),
            ]
        )

        self.no_image_augmentations = transforms.Compose([
            transforms.Resize((192, 256), antialias=True),
        ])
        self.tabular_augmentations = RandomNumberScaling(scale_std=0.025, scale_colum_indices=list(range(13, 19)))

        self.common_training_goal_params = {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "optimizer_class": torch.optim.AdamW,
            "optimizer_kwargs": {'lr': 0.001, 'weight_decay': 0.1, 'betas': (0.9, 0.999)},
            "additional_test_augs": self.no_image_augmentations,
        }

        self.embedding_dim = 128

        torch.manual_seed(self.random_state)
        torch.cuda.manual_seed(self.random_state)
        np.random.seed(self.random_state)

    def generate_experiments(self, experiment_path: Path):
        self.logger.info("Loading Dataset")
        raw_dataset_df, species_distances = self.get_dataset()
        self.logger.info("Processing Dataset and loading to GPU")
        image_dataset, multimodal_dataset, collection_sites = self.process_dataset_df(raw_dataset_df)
        species_distances = species_distances.cuda()
        del raw_dataset_df

        validation = self.get_validation(multimodal_dataset.targets, collection_sites)
        self.logger.info("Creating Training Configurations")
        experiments = self.create_training_configurations(image_dataset, multimodal_dataset, species_distances,
                                                          validation, experiment_path)
        return experiments

    def create_baseline_experiments(self, image_dataset, multimodal_dataset, validation, experiment_path):
        num_classes = len(np.unique(multimodal_dataset.targets))
        image_experiment = TrainingConfiguration(
            name=f"images",
            dataset=image_dataset,
            validation_strategy=validation,
            results_root_dir=Path("results") / experiment_path,
            log_root_dir=Path("logs") / experiment_path,
            training_goal=Classification(
                **self.common_training_goal_params,
                num_classes=num_classes,
                additional_train_augs=self.constant_aspect_augmentations,
            )
        )
        image_experiment.model_configs = [
            EmbeddingClassifierConfig(
                embedding_network_config=pretrained_network,
                embedding_dimension=self.embedding_dim,
                normalize_embeddings=False,
            ) for pretrained_network in self.networks
        ]

        multimodal_experiment = TrainingConfiguration(
            name=f"images+measurements",
            dataset=multimodal_dataset,
            validation_strategy=validation,
            results_root_dir=Path("results") / experiment_path,
            log_root_dir=Path("logs") / experiment_path,
            training_goal=Classification(
                **self.common_training_goal_params,
                num_classes=num_classes,
                additional_train_augs=(self.constant_aspect_augmentations, self.tabular_augmentations),
            )
        )
        normalize_embeddings = False
        num_tab_features = multimodal_dataset.tensors[1].size()[-1]
        multimodal_experiment.model_configs = [
            EmbeddingClassifierConfig(
                embedding_network_config=MultimodalConfig(
                    embedding_network_config=pretrained_network,
                    embedding_dimension=self.embedding_dim,
                    num_tabular_features=num_tab_features,
                ),
                embedding_dimension=self.embedding_dim,
                normalize_embeddings=normalize_embeddings,
            ) for pretrained_network in self.networks
        ]
        return [image_experiment, multimodal_experiment]

    def create_embedding_experiments(self, image_dataset, multimodal_dataset, species_distances, validation,
                                     experiment_path):
        num_classes = len(np.unique(multimodal_dataset.targets))
        num_tabular_features = multimodal_dataset.tensors[1].size()[-1]
        experiments = []
        for name, embedding_class, use_class_distances in self.embedding_models_configs:
            ex = TrainingConfiguration(
                name=name,
                dataset=multimodal_dataset,
                validation_strategy=validation,
                results_root_dir=Path("results") / experiment_path,
                log_root_dir=Path("logs") / experiment_path,
                training_goal=embedding_class(
                    **self.common_training_goal_params,
                    num_classes=num_classes,
                    embedding_size=self.embedding_dim,
                    margin=None,
                    distance_metric=None,
                    class_distances=species_distances if use_class_distances else None,
                    additional_train_augs=(self.constant_aspect_augmentations, self.tabular_augmentations),
                ),
            )
            ex.model_configs = [
                EmbeddingClassifierConfig(
                    embedding_network_config=MultimodalConfig(
                        embedding_network_config=pretrained_network,
                        embedding_dimension=self.embedding_dim,
                        num_tabular_features=num_tabular_features
                    ),
                    embedding_dimension=self.embedding_dim,
                    normalize_embeddings=ex.training_goal.distance_metric.normalize_embeddings,
                ) for pretrained_network in self.networks
            ]
            experiments.append(ex)
        return experiments

    def create_training_configurations(self, image_dataset, multimodal_dataset, species_distances, validation,
                                       experiment_path):
        baseline_experiments = self.create_baseline_experiments(image_dataset, multimodal_dataset, validation,
                                                                experiment_path)
        embedding_experiments = self.create_embedding_experiments(image_dataset, multimodal_dataset, species_distances,
                                                                  validation, experiment_path)

        return baseline_experiments + embedding_experiments

    @property
    def networks(self):
        return [
            mc.MobileNetConfig(mc.MobileNetConfig.Size.small, use_batch_norm=True)
        ]

    @property
    def embedding_models_configs(self):
        return [
            ("siamese", OnlineSiameseClassification, False),
            ("siamese_dyn", OnlineSiameseClassification, True),
        ]

    @abstractmethod
    def get_validation(self, targets, collection_sites):
        pass

    def process_dataset_df(self, raw_dataset_df: pd.DataFrame):
        collection_sites = raw_dataset_df['collection_site'].to_numpy()
        multimodal_dataset = CustomTensorDataset.from_dataframe(
            raw_dataset_df.drop(columns=["collection_site"]), tensor_columns=["image"], target_column="target",
            device=self.device
        )
        image_dataset = CustomTensorDataset(multimodal_dataset.tensors[0], multimodal_dataset.tensors[-1])
        return image_dataset, multimodal_dataset, collection_sites

    def get_dataset(self):
        raw_dataset_df, species_distances = load_merged_dataset_with_distances(
            self.data_dir / self.image_dataset_name,
            self.data_dir / "Radomaniola_ValuesTotal_20231221_site_processed.xlsx",
            self.data_dir / "Radomaniola_cophenetic_distances_processed.txt",
            additional_cols_to_keep=["collection_site"],
            image_transform=self.image_transform,
            normalize_images=False,
        )
        return raw_dataset_df, species_distances

    def run(self, continue_experiment: str = None, skip_result_collection: bool = False):
        self.logger.info(f"running on device: {self.device}")
        torch.cuda.set_device(self.device)

        if continue_experiment is None:
            experiment_time = datetime.now().strftime("%Y%m%d-%H%M%S")
        else:
            experiment_time = continue_experiment
        experiment_path = Path(self.image_dataset_name) / self.experiment_name / f"{experiment_time}"

        experiments = self.generate_experiments(
            experiment_path=experiment_path
        )
        for experiment in experiments:
            self.logger.info(f"running experiment {experiment.name}")
            if continue_experiment is not None:
                split_info_file = Path(experiment.results_root_dir) / "split_info.json"
                if split_info_file.exists():
                    self.logger.info(f"found existing split_info.json, skipping experiment")
                    continue
            start = datetime.now()
            experiment.run()
            diff = (datetime.now() - start).total_seconds()
            self.logger.info(f"finished experiment in {diff // 3600:.0f}h {(diff // 60) % 60:.0f}m {diff % 60:.1f}s")

        if not skip_result_collection:
            self.logger.info("collecting results...")
            collect_results(Path("results") / experiment_path, out_file="all_results.csv")
            self.logger.info("done")

    @classmethod
    def run_experiment(cls):
        parsed_args = get_commandline_args()

        experiment_name = parsed_args.name or cls.DEFAULT_EXPERIMENT_NAME
        random_state = parsed_args.random_state or np.random.randint(low=0, high=2.5e9)
        experiment_run = cls(
            data_dir=Path("/home/data2") / "radomaniola",
            dataset_name="cropped",
            experiment_name=experiment_name,
            device=parsed_args.device,
            epochs=parsed_args.epochs,
            batch_size=parsed_args.batch_size,
            repeats=parsed_args.repeats,
            random_state=random_state,
        )
        experiment_run.run(continue_experiment=parsed_args.continue_experiment)
