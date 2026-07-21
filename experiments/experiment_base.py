import logging
from abc import abstractmethod, ABC
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2 as transforms

from experiments import collect_results, get_commandline_args
from src.datasets import RadomaniolaDataModule, SnailDataModule
from src.models import EmbeddingClassifierSpec, MultimodalSpec
from src.models.backbone.cnn.mobilenet import MobileNetTimmSpec
from src.training import OptimizerConfig, TrainingRun, Trainer
from src.training.styles import ClassificationTraining, EmbeddingClassificationTraining, EmbeddingKnnTraining, \
    TrainingBase
from src.training.styles import SelfSupervisedClassificationTraining
from src.training.styles import embedding_strategies as strats
from src.training.styles.supervised.embedding import EmbeddingTraining
from src.training.styles.unsupervised.self_supervised_embedding import SelfSupervisedEmbeddingTraining
from src.training.util.augmentations import RandomNumberScaling, RandomDropout
from src.training.validation import ValidationStrategy, DataSplit

logging.basicConfig(
    level=logging.INFO,
    format="{levelname} {asctime} [{filename}({funcName})] - {message}",
    style='{', datefmt="%Y-%m-%d %H:%M:%S"
)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('plotnine').setLevel(logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('timm').setLevel(logging.WARNING)
logging.getLogger('huggingface_hub').setLevel(logging.CRITICAL)


@dataclass(frozen=True)
class ExperimentSettings:
    baseline: bool = False
    sup_embeddings: bool = False
    sup_embeddings_classification: bool = False
    ssl_embeddings: bool = False
    ssl_embeddings_classification: bool = False


class ExperimentBase(ABC):
    DEFAULT_EXPERIMENT_NAME = "experiment"
    n_classes = 20
    embedding_dim = 128
    # Model-selection criterion for validation strategies that produce a validation set (e.g.
    # CrossValidation). For strategies without one the Trainer keeps the last-epoch model and these
    # are ignored. Override in a subclass to select on a different tracked metric.
    monitor_metric = "f1_macro"
    monitor_mode = "max"
    # Modality dropout for the multimodal (image+measurements) specs: per-sample, randomly zero one
    # modality during training so neither branch is allowed to atrophy. Asymmetric by default —
    # dropping the image more often than the (site-invariant) measurements biases the model toward
    # shape features that generalize across collection sites. 0.0 / 0.0 disables it. No-op at inference.
    p_drop_image = 0.3
    p_drop_tabular = 0.1
    # networks = [
    #     MobileNetSpec(size="large")
    # ]
    networks = [
        MobileNetTimmSpec(size="small", prepend_batch_norm=True, train_from_layer="blocks.5")
    ]
    embedding_strategies_supervised: list[tuple[str, type[strats.StrategyBase], bool]] = [
        ("siamese", strats.Siamese, False),
        ("siamese_dyn", strats.Siamese, True),
    ]
    embedding_strategies_unsupervised: list[tuple[str, type[TrainingBase]]] = [
        ("info_nce", SelfSupervisedEmbeddingTraining, True)
    ]

    run_settings = ExperimentSettings(
        baseline=True,
        sup_embeddings=True,
        sup_embeddings_classification=True,
        ssl_embeddings=True,
        ssl_embeddings_classification=True,
    )
    run_options = {
        'print_metrics': True,
        'log_metrics': True,
        'save_model_snapshots': False,
        'plot_embeddings': False,
    }

    constant_aspect_augmentations = transforms.Compose(
        [
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            ], p=0.9),
            transforms.RandomApply([
                transforms.GaussianNoise(mean=0, sigma=0.05)
            ], p=0.5),
            transforms.RandomRotation(degrees=(0, 360)),
            transforms.RandomResizedCrop((224, 224), scale=(0.7, 1.0), ratio=(0.98, 1.02),
                                         interpolation=transforms.InterpolationMode.BILINEAR),
        ]
    )

    no_image_augmentations = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
    ])
    tabular_augmentations = transforms.Compose([
        RandomNumberScaling(scale_std=0.025, scale_colum_indices=list(range(0, 6))),
        RandomDropout(p=0.1)
    ])
    vicreg_params = {
        'variance_weight': 0.1,
        'covariance_weight': 1.0,
    }

    def __init__(self, data_dir: Path, dataset_name: str, experiment_name: str, device: str, epochs: int,
                 batch_size: int = 64, repeats: int = 1, folds: int = 5, random_state: int = 12345):
        self.data_dir = data_dir
        self.image_dataset_name = dataset_name
        self.experiment_name = experiment_name
        self.device = device
        self.epochs = epochs
        self.logger = logging.getLogger(self.__class__.__name__)
        # ``folds`` is the k of the train/val/test cross-validation; ``repeats`` re-runs the whole
        # k-fold CV that many times with a different shuffle (orthogonal -- see ValidationStrategy).
        self.repeats = repeats
        self.folds = folds
        self.batch_size = batch_size
        self.random_state = random_state

        # self.run_options = {
        #     'print_metrics': False,
        #     'log_metrics': False,
        #     'save_model_snapshots': False,
        #     'plot_embeddings': False,
        # }
        # self.tabular_augmentations = None

        self.optimizer_config: OptimizerConfig = OptimizerConfig(
            optimizer_class=torch.optim.AdamW,
            optimizer_kwargs={'lr': 1e-3, 'weight_decay': 0.1, 'betas': (0.9, 0.999)},
            # lr_scheduler_class=None,
            # lr_scheduler_kwargs={},
            lr_scheduler_class=torch.optim.lr_scheduler.CosineAnnealingLR,
            lr_scheduler_kwargs={'T_max': self.epochs, 'eta_min': 1e-8},
            warmup=self.epochs // 10,
        )
        self.trainer = Trainer(
            epochs=self.epochs,
            batch_size=self.batch_size,
            optimizer_config=self.optimizer_config,
            device=self.device,
            monitor_metric=self.monitor_metric,
            monitor_mode=self.monitor_mode,
        )
        # Embedding-only runs produce no classifier metric, so model selection happens on the kNN
        # probe instead -- the only quality signal a pure metric-learning run emits.
        self.knn_trainer = Trainer(
            epochs=self.epochs,
            batch_size=self.batch_size,
            optimizer_config=self.optimizer_config,
            device=self.device,
            monitor_metric="f1_macro_knn",
            monitor_mode="max",
        )

        torch.manual_seed(self.random_state)
        torch.cuda.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.results_root_dir = Path("results")
        self.logs_root_dir = Path("logs")

    def generate_trainings(self, experiment_path: Path):
        self.logger.info("Loading Dataset")
        datamodule = self.initialize_data_module()
        datamodule.setup()
        datamodule = datamodule.set_device(self.device)

        validation = self.get_validation()
        splits = list(validation.split(datamodule))
        self.logger.info("Creating Training Configurations")
        experiments = self.create_training_runs(datamodule, splits, experiment_path)
        return experiments

    def create_baseline_runs(self, datamodule: SnailDataModule, splits, experiment_path):
        results_root = self.results_root_dir / experiment_path
        log_root = self.logs_root_dir / experiment_path
        image_classification = TrainingRun(
            name="images",
            model_specs=[
                # Use EmbeddingClassifier here as well, so model sizes are
                # comparable across experiments
                # With classification training the model is trained only
                # with classification loss, regardless of the exact spec
                # of the model
                EmbeddingClassifierSpec(
                    embedding_spec=MultimodalSpec(
                        image_backbone=pretrained_network,
                        image_embedding_dim=self.embedding_dim,
                        num_tabular_features=0,
                    ),
                    embedding_dim=self.embedding_dim,
                    n_outputs=self.n_classes,
                    temperature_scaling=True,
                ) for pretrained_network in self.networks
            ],
            training_style=ClassificationTraining(
                n_classes=self.n_classes,
                training_augmentations=self.constant_aspect_augmentations,
                test_augmentations=self.no_image_augmentations
            ),
            trainer=self.trainer,
            dataset=datamodule.image_dataset,
            splits=splits,
            results_root=results_root,
            log_root=log_root,
            **self.run_options
        )
        image_emb_experiment = TrainingRun(
            name="images+emb",
            model_specs=[
                MultimodalSpec(
                    image_backbone=pretrained_network,
                    image_embedding_dim=self.embedding_dim,
                    num_tabular_features=0,
                )
                for pretrained_network in self.networks],
            training_style=EmbeddingClassificationTraining(
                embedding_training=EmbeddingTraining(
                    embedding_strategy=strats.Siamese(),
                    embedding_dim=self.embedding_dim,
                    samples_per_class=4,
                    **self.vicreg_params,
                ),
                n_classes=self.n_classes,
                training_augmentations=self.constant_aspect_augmentations,
                test_augmentations=self.no_image_augmentations
            ),
            trainer=self.trainer,
            dataset=datamodule.image_dataset,
            splits=splits,
            results_root=results_root,
            log_root=log_root,
            **self.run_options
        )
        multimodal_classification = TrainingRun(
            name="images+measurements",
            model_specs=[
                EmbeddingClassifierSpec(
                    embedding_spec=MultimodalSpec(
                        image_backbone=pretrained_network,
                        image_embedding_dim=self.embedding_dim,
                        num_tabular_features=datamodule.n_values,
                        p_drop_image=self.p_drop_image,
                        p_drop_tabular=self.p_drop_tabular,
                    ),
                    embedding_dim=self.embedding_dim,
                    n_outputs=self.n_classes,
                    temperature_scaling=True,
                ) for pretrained_network in self.networks
            ],
            training_style=ClassificationTraining(
                n_classes=self.n_classes,
                training_augmentations=(self.constant_aspect_augmentations, self.tabular_augmentations),
                test_augmentations=self.no_image_augmentations
            ),
            trainer=self.trainer,
            dataset=datamodule.dataset,
            splits=splits,
            results_root=results_root,
            log_root=log_root,
            **self.run_options
        )
        return [image_classification, multimodal_classification]
        # return [multimodal_classification]

    def create_sup_embeddings_classification_runs(self, datamodule: RadomaniolaDataModule, splits,
                                                  experiment_path):
        results_root = self.results_root_dir / experiment_path
        log_root = self.logs_root_dir / experiment_path
        embedding_classifications = []
        for name, embedding_strategy_cls, use_class_distances in self.embedding_strategies_supervised:
            embedding_strategy = embedding_strategy_cls(
                n_classes=self.n_classes,
                embedding_size=self.embedding_dim,
                class_distances=datamodule.class_distances if use_class_distances else None
            )
            ex = TrainingRun(
                name=f"emb({name})+classification",
                model_specs=[
                    # norm_outputs is set uniformly by EmbeddingTraining.wrap_backbone_spec,
                    # derived from the strategy's distance metric (single source of truth).
                    MultimodalSpec(
                        image_backbone=pretrained_network,
                        image_embedding_dim=self.embedding_dim,
                        num_tabular_features=datamodule.n_values,
                        p_drop_image=self.p_drop_image,
                        p_drop_tabular=self.p_drop_tabular,
                    ) for pretrained_network in self.networks
                ],
                training_style=EmbeddingClassificationTraining(
                    embedding_training=EmbeddingTraining(
                        embedding_strategy=embedding_strategy,
                        embedding_dim=self.embedding_dim,
                        samples_per_class=4,
                        **self.vicreg_params,
                    ),
                    n_classes=self.n_classes,
                    training_augmentations=(self.constant_aspect_augmentations, self.tabular_augmentations),
                    test_augmentations=self.no_image_augmentations
                ),
                trainer=self.trainer,
                dataset=datamodule.dataset,
                splits=splits,
                results_root=results_root,
                log_root=log_root,
                **self.run_options
            )
            embedding_classifications.append(ex)
        return embedding_classifications

    def create_sup_embeddings_runs(self, datamodule: RadomaniolaDataModule, splits,
                                   experiment_path):
        """Embedding-only counterpart of ``create_sup_embeddings_classification_runs``: identical inner EmbeddingTraining
        but no classifier head, evaluated with the same kNN probe. Comparing the ``f1_macro_knn`` of
        these runs against the classification+embedding runs isolates whether the auxiliary
        classification objective helps the embedding space."""
        results_root = self.results_root_dir / experiment_path
        log_root = self.logs_root_dir / experiment_path
        embedding_only_runs = []
        for name, embedding_strategy_cls, use_class_distances in self.embedding_strategies_supervised:
            embedding_strategy = embedding_strategy_cls(
                n_classes=self.n_classes,
                embedding_size=self.embedding_dim,
                class_distances=datamodule.class_distances if use_class_distances else None
            )
            ex = TrainingRun(
                name=f"{name}_emb_only",
                model_specs=[
                    MultimodalSpec(
                        image_backbone=pretrained_network,
                        image_embedding_dim=self.embedding_dim,
                        num_tabular_features=datamodule.n_values,
                        p_drop_image=self.p_drop_image,
                        p_drop_tabular=self.p_drop_tabular,
                    ) for pretrained_network in self.networks
                ],
                training_style=EmbeddingKnnTraining(
                    embedding_training=EmbeddingTraining(
                        embedding_strategy=embedding_strategy,
                        embedding_dim=self.embedding_dim,
                        samples_per_class=4,
                        **self.vicreg_params,
                    ),
                    n_classes=self.n_classes,
                    training_augmentations=(self.constant_aspect_augmentations, self.tabular_augmentations),
                    test_augmentations=self.no_image_augmentations
                ),
                trainer=self.knn_trainer,
                dataset=datamodule.dataset,
                splits=splits,
                results_root=results_root,
                log_root=log_root,
                **self.run_options
            )
            embedding_only_runs.append(ex)
        return embedding_only_runs

    def create_ssl_embeddings_runs(self, datamodule: RadomaniolaDataModule, splits,
                                   experiment_path):
        """Unsupervised counterpart of ``create_sup_embeddings_runs``: the embedding space is learned
        with a self-supervised contrastive objective (NTXent over two augmented views, no labels) and
        probed with the same kNN evaluation. Comparing its ``f1_macro_knn`` against the supervised
        embedding-only runs shows how much the species labels buy over purely self-supervised
        representations.

        When the splits carry a held-out unlabeled pool (Holdout / retraining strategies), a second
        ``+unlabeled`` run per method additionally trains the encoder on that pool (transductively),
        isolating the value of the unlabeled target data against the labeled-only run."""
        results_root = self.results_root_dir / experiment_path
        log_root = self.logs_root_dir / experiment_path
        ssl_runs = []
        for name, training, include_unlabeled in self.embedding_strategies_unsupervised:
            suffix = "+unlabeled" if include_unlabeled else ""
            ssl_run = TrainingRun(
                name=f"{name}_emb_only{suffix}",
                model_specs=[
                    MultimodalSpec(
                        image_backbone=pretrained_network,
                        image_embedding_dim=self.embedding_dim,
                        num_tabular_features=datamodule.n_values,
                        p_drop_image=self.p_drop_image,
                        p_drop_tabular=self.p_drop_tabular,
                    ) for pretrained_network in self.networks
                ],
                training_style=EmbeddingKnnTraining(
                    # The SSL training builds its own two contrastive views internally, so the outer
                    # training_augmentations stay None (the Trainer would otherwise pre-augment the data);
                    # normalization=None defers input normalization to the backbone's front BatchNorm
                    # (prepend_batch_norm), matching the supervised embedding setup.
                    embedding_training=training(
                        embedding_dim=self.embedding_dim,
                        multimodal=True,
                        normalization=None,
                        **self.vicreg_params,
                    ),
                    n_classes=self.n_classes,
                    training_augmentations=None,
                    test_augmentations=self.no_image_augmentations,
                ),
                trainer=self.knn_trainer,
                dataset=datamodule.dataset,
                splits=splits,
                results_root=results_root,
                log_root=log_root,
                include_unlabeled_train_data=include_unlabeled,
                **self.run_options
            )
            ssl_runs.append(ssl_run)
        return ssl_runs

    def create_ssl_embeddings_classification_runs(self, datamodule: RadomaniolaDataModule, splits,
                                                  experiment_path):
        """Self-supervised counterpart of ``create_sup_embeddings_classification_runs``: an identical classifier
        head trained jointly on a *self-supervised* embedding instead of a *supervised* metric-learning embedding.

        Uses ``self.trainer`` (model selection on the classifier ``f1_macro``), exactly as the
        supervised embedding+classification runs, so the two are selected on the same criterion. As with
        ``create_ssl_embeddings_runs``, a ``+unlabeled`` variant is emitted when the splits carry a
        held-out unlabeled pool (the classification loss masks the unlabeled samples; the SSL loss sees
        them)."""
        results_root = self.results_root_dir / experiment_path
        log_root = self.logs_root_dir / experiment_path
        ssl_classifications = []
        for name, training, include_unlabeled in self.embedding_strategies_unsupervised:
            suffix = "+unlabeled" if include_unlabeled else ""
            ssl_classification = TrainingRun(
                name=f"ssl({name})+classification{suffix}",
                model_specs=[
                    MultimodalSpec(
                        image_backbone=pretrained_network,
                        image_embedding_dim=self.embedding_dim,
                        num_tabular_features=datamodule.n_values,
                        p_drop_image=self.p_drop_image,
                        p_drop_tabular=self.p_drop_tabular,
                    ) for pretrained_network in self.networks
                ],
                training_style=SelfSupervisedClassificationTraining(
                    # SSL embedding (two-view NTXent) shared with create_ssl_embeddings_runs; the class
                    # handles the doubled per-view embeddings the classifier head sits on. normalization=None
                    # defers input normalization to the backbone's front BatchNorm, matching the other runs.
                    self_supervised_training=training(
                        embedding_dim=self.embedding_dim,
                        multimodal=True,
                        normalization=None,
                        **self.vicreg_params,
                    ),
                    n_classes=self.n_classes,
                    embedding_dim=self.embedding_dim,
                    test_augmentations=self.no_image_augmentations,
                ),
                trainer=self.trainer,
                dataset=datamodule.dataset,
                splits=splits,
                results_root=results_root,
                log_root=log_root,
                include_unlabeled_train_data=include_unlabeled,
                **self.run_options
            )
            ssl_classifications.append(ssl_classification)
        return ssl_classifications

    def create_training_runs(self, datamodule: RadomaniolaDataModule, splits: list[DataSplit],
                             experiment_path):
        all_runs = []
        if self.run_settings.baseline:
            all_runs += self.create_baseline_runs(datamodule, splits, experiment_path)
        if self.run_settings.sup_embeddings:
            all_runs += self.create_sup_embeddings_runs(datamodule, splits, experiment_path)
        if self.run_settings.sup_embeddings_classification:
            all_runs += self.create_sup_embeddings_classification_runs(datamodule, splits, experiment_path)
        if self.run_settings.ssl_embeddings:
            all_runs += self.create_ssl_embeddings_runs(datamodule, splits, experiment_path)
        if self.run_settings.ssl_embeddings_classification:
            all_runs += self.create_ssl_embeddings_classification_runs(datamodule, splits, experiment_path)

        return all_runs

    @abstractmethod
    def get_validation(self) -> ValidationStrategy:
        ...

    def initialize_data_module(self) -> RadomaniolaDataModule:
        return RadomaniolaDataModule(
            image_dataset_path=self.data_dir / self.image_dataset_name,
            values_dataset_path=self.data_dir / "Radomaniola_ValuesTotal_20231221_site_processed.xlsx",
            class_distances_path=self.data_dir / "Radomaniola_cophenetic_distances_processed.txt",
        )

    def run(self, skip_result_collection: bool = False):
        self.logger.info(f"starting experiment {self.experiment_name} on dataset {self.image_dataset_name}")
        self.logger.info(f"running on device: {self.device}")
        torch.cuda.set_device(self.device)

        experiment_time = datetime.now().strftime("%Y%m%d-%H%M%S")
        experiment_path = Path(self.image_dataset_name) / self.experiment_name / f"{experiment_time}"

        training_runs = self.generate_trainings(
            experiment_path=experiment_path
        )
        for training in training_runs:
            self.logger.info(f"running {training.name}")
            start = datetime.now()
            training.run()
            diff = (datetime.now() - start).total_seconds()
            self.logger.info(f"finished run in {diff // 3600:.0f}h {(diff // 60) % 60:.0f}m {diff % 60:.1f}s")

        if not skip_result_collection:
            self.logger.info("collecting results...")
            collect_results(Path("results") / experiment_path,
                            out_file=f"all_results_{self.experiment_name}.csv")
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
            folds=parsed_args.folds,
            random_state=random_state,
        )
        experiment_run.run()
