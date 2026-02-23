import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torchvision.datasets import FakeData
from torchvision.transforms import v2, transforms

from src.datasets import CustomTensorDataset
from src.experiments.util.augmentations import GaussianNoise, Random90DegreeRotations
from src.models.pretrained import PretrainedConvModelConfig


@pytest.fixture(scope="session")
def num_classes():
    return 10


@pytest.fixture(scope="session")
def dataset(num_classes):
    # taken from https://pytorch.org/vision/main/auto_examples/transforms/plot_cutmix_mixup.html#sphx-glr-auto-examples-transforms-plot-cutmix-mixup-py
    preproc = v2.Compose(
        [
            v2.PILToTensor(),
            v2.ToDtype(torch.float32),  # to float32 in [0, 1]
            v2.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),  # typically from ImageNet
        ]
    )
    # triplet embeddings only supported on gpu at the moment
    test_dataset = CustomTensorDataset.from_dataset(
        FakeData(
            size=100,
            num_classes=num_classes,
            image_size=(3, 224, 224),
            transform=preproc,
        ), device="cuda"
    )
    return test_dataset


@pytest.fixture(scope="session")
def multimodal_dataset(num_classes):
    tabular_data = pd.DataFrame({
        'image': [np.random.randn(3, 224, 224).astype(np.float32) for _ in range(100)],
        'label': np.random.randint(num_classes, size=100).astype(np.int32),
        'float_value': np.random.randn(100).astype(np.float32),
        'int_value': np.random.randint(25, size=100).astype(np.int32),
    })
    return CustomTensorDataset.from_dataframe(tabular_data, tensor_columns=['image'], target_column='label',
                                              device='cuda')


@pytest.fixture(scope="session")
def augmentations():
    train_augmentations = transforms.Compose(
        [
            GaussianNoise(noise_std=0.05),
            Random90DegreeRotations(),
        ]
    )

    test_augmentations = GaussianNoise(noise_std=0.01)
    return train_augmentations, test_augmentations


@pytest.fixture
def monkeypatch_resnet(monkeypatch):
    class MockModel(nn.Module):
        def __init__(self):
            super(MockModel, self).__init__()
            self.embedding = torch.nn.Sequential(
                torch.nn.Conv2d(3, 16, kernel_size=15, stride=15, padding=1),
                torch.nn.BatchNorm2d(num_features=16),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 512, kernel_size=7, stride=3, padding=1),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = torch.nn.Linear(512, 64)

        def forward(self, x):
            x = self.embedding(x)
            return self.classifier(x)

        def __repr__(self):
            return "MockModel"

        def __str__(self):
            return "MockModel"

    def mock_resnet(*args, **kwargs):
        return MockModel()

    monkeypatch.setattr(PretrainedConvModelConfig, "_get_pretrained_model", mock_resnet)
