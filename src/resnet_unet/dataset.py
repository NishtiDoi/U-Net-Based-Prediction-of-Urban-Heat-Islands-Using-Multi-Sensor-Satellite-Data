import os
import numpy as np
import torch
from torch.utils.data import Dataset

class UHIDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.file_ids = sorted([
            f.split("_input.npy")[0]
            for f in os.listdir(data_dir)
            if f.endswith("_input.npy")
        ])

    def __len__(self):
        return len(self.file_ids)

    def __getitem__(self, idx):
        file_id = self.file_ids[idx]

        input_path = os.path.join(self.data_dir, f"{file_id}_input.npy")
        target_path = os.path.join(self.data_dir, f"{file_id}_target.npy")
        mask_path = os.path.join(self.data_dir, f"{file_id}_mask.npy")
        minmax_path = os.path.join(self.data_dir, f"{file_id}_minmax.npy")

        # Load files
        inputs = np.load(input_path).astype(np.float32)
        target = np.load(target_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.float32)
        minmax = np.load(minmax_path).astype(np.float32)  # shape: (2,) [min, max]

        # Clean
        inputs = np.nan_to_num(inputs)
        target = np.nan_to_num(target)
        mask = np.nan_to_num(mask)

        assert inputs.shape == (8, 558, 669)
        assert target.shape == (1, 558, 669)
        assert mask.shape == (1, 558, 669)

        return torch.tensor(inputs), torch.tensor(target), torch.tensor(mask), file_id, torch.tensor(minmax)

