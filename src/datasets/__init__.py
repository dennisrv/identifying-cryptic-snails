from pathlib import Path

import torch
from torchvision import datasets, transforms


def apply_multimodal_augs(augs, x):
    if augs is None:
        return x
    # assumptions:
    # if 2 augs are provided we are working on a multimodal input, therefore x has 2 elements
    # if 1 aug is provided we may be working on a multimodal input, but only images are augmented
    if type(augs) in [list, tuple]:
        x = (augs[0](x[0]), augs[1](x[1]))
    elif type(x) in [list, tuple]:
        x = (augs(x[0]), x[1])
    else:
        x = augs(x)
    return x


from .custom_tensor_dataset import CustomTensorDataset
from .radomaniola import SnailDataModule, RadomaniolaDataModule


def compute_mean_std_for_dataset(dataset_dir: Path, transform=None):
    if transform is None:
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((224, 224), antialias=True),
            ]
        )
    raw_dataset = datasets.ImageFolder(dataset_dir, transform=transform)
    all_images_tensor = torch.stack([t[0] for t in raw_dataset], dim=0)

    mean = all_images_tensor.mean(dim=[2, 3]).mean(dim=0)
    std = torch.sqrt(all_images_tensor.var(dim=[2, 3]).mean(dim=0))
    print(f"Dataset: {dataset_dir}")
    print(f"mean: {mean}")
    print(f"std: {std}")

    return mean, std
