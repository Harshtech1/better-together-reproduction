"""Adapt the clinical static and time-series inputs to the Table 1 learner."""
import numpy as np
import torch


class ClinicalSplit:
    def __init__(self, rows, device):
        x, y, labels = zip(*rows)
        self.features = [torch.as_tensor(np.stack(x),dtype=torch.float32,device=device).unsqueeze(1),
                         torch.as_tensor(np.stack(y),dtype=torch.float32,device=device)]
        self.labels = np.asarray(labels,dtype=int).reshape(-1)
        if not set(np.unique(self.labels)).issubset({0,1}):
            raise ValueError("Expected binary ICD-9 task 7 labels")

    def batch(self, modality, indices):
        data=self.features[modality]
        return data.index_select(0,indices.to(data.device))

    def __len__(self):
        return len(self.labels)


def load_clinical(path, device, legacy_normalization=False):
    from datasets.mimic.get_data import get_dataloader
    if not path.exists():
        raise FileNotFoundError(f"Authorized MultiBench MIMIC-III features are required at {path}")
    loaders=get_dataloader(7,batch_size=128,num_workers=0,train_shuffle=False,imputed_path=path,
                           clean_test=True,train_statistics=not legacy_normalization)
    return [ClinicalSplit(loader.dataset,device) for loader in loaders]
