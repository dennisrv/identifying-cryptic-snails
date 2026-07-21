from torch.utils.data import DataLoader, Dataset


class BatchDataLoader(DataLoader):
    dataset: Dataset

    def __init__(self, dataset: Dataset, *args, **kwargs):
        if hasattr(dataset, "__getitems__"):
            def custom_collate(batch):
                return batch

            super().__init__(dataset, *args, **kwargs, collate_fn=custom_collate)
        else:
            super().__init__(dataset, *args, **kwargs)
