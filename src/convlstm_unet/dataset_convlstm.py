import os
import numpy as np
import torch
from torch.utils.data import Dataset

class UHITemporalDataset(Dataset):
    def __init__(self, data_dir, sequence_length=5):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.file_ids = sorted([
            f.split("_input.npy")[0]
            for f in os.listdir(data_dir)
            if f.endswith("_input.npy")
        ])
        self.file_ids = self.file_ids[sequence_length:]  # Skip initial frames

    def __len__(self):
        return len(self.file_ids)

    def __getitem__(self, idx):
        seq_inputs = []
        input_file_ids = []  # New
    
        for i in range(self.sequence_length):
            file_id = self.file_ids[idx - self.sequence_length + i]
            input_file_ids.append(file_id)  # New
            input_path = os.path.join(self.data_dir, f"{file_id}_input.npy")
            inputs = np.load(input_path).astype(np.float32)
            inputs = np.nan_to_num(inputs, nan=0.0, posinf=0.0, neginf=0.0)
            seq_inputs.append(inputs)
    
        current_file_id = self.file_ids[idx]
        target_path = os.path.join(self.data_dir, f"{current_file_id}_target.npy")
        mask_path = os.path.join(self.data_dir, f"{current_file_id}_mask.npy")
    
        target = np.load(target_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.float32)
    
        target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        mask = np.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)
    
        seq_inputs = np.stack(seq_inputs, axis=0)
    
        return (
            torch.tensor(seq_inputs),
            torch.tensor(target),
            torch.tensor(mask),
            current_file_id,
            input_file_ids  # New
        )
