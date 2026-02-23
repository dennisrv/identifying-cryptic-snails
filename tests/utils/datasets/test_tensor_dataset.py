import pytest
import torch
from torchvision.datasets import FakeData
from torchvision.transforms import v2

from src.datasets import CustomTensorDataset


@pytest.fixture
def num_classes():
    return 10


@pytest.fixture
def num_samples():
    return 100


@pytest.fixture
def preproc():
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
    return preproc


def test_dataset_creation(num_classes, num_samples, preproc):
    import os
    print("\n\nCurrent workdir is: " + os.getcwd() + "\n\n")
    test_dataset = CustomTensorDataset.from_dataset(
        FakeData(
            size=num_samples,
            num_classes=num_classes,
            image_size=(3, 224, 224),
            transform=preproc,
        )
    )
    assert test_dataset.tensors[0].size() == torch.Size((num_samples, 3, 224, 224))
    assert len(test_dataset.targets) == num_samples

    data, target = test_dataset[0]
    assert data.size() == torch.Size((3, 224, 224))
    assert target.size() == torch.Size([])
