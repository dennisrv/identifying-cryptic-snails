import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianNoise(nn.Module):
    def __init__(self, noise_std: float) -> None:
        super().__init__()
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn(x.size(), device=x.device) * self.noise_std


class Random90DegreeRotations(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.aff_mats_tensor = torch.stack(
            [
                torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),  # no rotation
                torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]),  # 90 degrees
                torch.tensor([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),  # 180 degrees
                torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),  # 270 degrees
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # rotate each image in the batch by 90 degrees 0-3 times
        # taken from https://discuss.pytorch.org/t/how-to-rotate-batch-of-images-by-a-batch-of-angles/187482/2

        times = torch.randint(low=0, high=4, size=x.size()[:1])
        # copy aff_mats_tensor to device first, so it can be cached
        aff_mat = self.aff_mats_tensor.to(x.device)[times]
        grid = F.affine_grid(aff_mat, x.size(), align_corners=True)
        x = F.grid_sample(x, grid, align_corners=True)
        return x


class RandomNumberScaling(nn.Module):
    def __init__(self, scale_std: float, scale_colum_indices=None) -> None:
        super().__init__()
        self.scale_std = scale_std
        self.scale_colum_indices = scale_colum_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        columns_to_scale = self.scale_colum_indices or list(range(x.size(1)))
        scale = self.scale_std * torch.randn(x[:, columns_to_scale].size(), device=x.device) + 1
        x[:, columns_to_scale] = x[:, columns_to_scale] * scale
        return x


class RandomDropout(nn.Module):
    def __init__(self, p: float, colum_indices=None) -> None:
        super().__init__()
        self.p = p
        self.column_indices = colum_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        columns_to_process = self.column_indices or list(range(x.size(1)))
        drop_mask = torch.rand(x[:, columns_to_process].size(), device=x.device) > self.p
        x[:, columns_to_process] = x[:, columns_to_process] * drop_mask
        return x
