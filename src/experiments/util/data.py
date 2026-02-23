from torch.utils.data import DataLoader

from src.datasets import EmbeddingDataset


class CustomDataLoader(DataLoader):
    dataset: EmbeddingDataset

    def __init__(self, dataset: EmbeddingDataset, *args, **kwargs):
        if hasattr(dataset, "__getitems__"):
            def custom_collate(batch):
                return batch

            super().__init__(dataset, *args, **kwargs, collate_fn=custom_collate)
        else:
            super().__init__(dataset, *args, **kwargs)
