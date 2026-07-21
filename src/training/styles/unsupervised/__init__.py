from torch import nn
from torchvision import transforms
from torchvision.transforms import v2

from src.training.util.augmentations import RandomNumberScaling, RandomDropout

IMAGENET_NORMALIZATION = v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

# Standard tabular ("measurement") augmentation shared by the self-supervised methods (BYOL, DINO
# and the contrastive embedding training): jitter the 6 numeric measurement
# columns and randomly drop features. The first 6 tabular columns are the numeric measurements -- see
# the data conventions in CLAUDE.md / RadomaniolaDataModule. Stateless, so a single shared instance is
# safe (same as IMAGENET_NORMALIZATION above).
VALUE_AUGMENTATION = transforms.Compose([
    RandomNumberScaling(scale_std=0.1, scale_colum_indices=list(range(0, 6))),
    RandomDropout(p=0.1),
])

common_transforms = [
    # note to self: BYOL paper uses BICUBIC interpolation, this sometimes causes nan values in images on our dataset
    # we therefore use BILINEAR interpolation
    v2.RandomResizedCrop((224, 224), scale=(0.85, 1.), ratio=(7. / 8., 9. / 8.), antialias=True,
                         interpolation=v2.InterpolationMode.BILINEAR),
    transforms.RandomRotation((0, 360)),
    v2.RandomChoice([
        v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.025),
        v2.RandomGrayscale()
    ], p=(0.8, 0.2)),
]
BYOL_ONLINE_TRANSFORM = v2.Compose(
    common_transforms +
    [
        v2.GaussianBlur(kernel_size=(23, 23), sigma=(0.1, 0.3)),
    ]
)
BYOL_TARGET_TRANSFORM = v2.Compose(
    common_transforms +
    [
        v2.RandomApply(nn.ModuleList([v2.GaussianBlur(kernel_size=(23, 23), sigma=(0.1, 0.3))]), p=0.1),
        v2.RandomSolarize(threshold=0.5, p=0.2),
    ]
)
