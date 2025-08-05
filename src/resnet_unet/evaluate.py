import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from resnet_unet.model import ResNetUNet
from resnet_unet.dataset import UHIDataset

# Setup
test_dir = "/kaggle/working/test_processed_d"
output_dir = "/kaggle/working/uhi_predictions_resnet1"
os.makedirs(output_dir, exist_ok=True)

batch_size = 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
test_dataset = UHIDataset(test_dir)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Load model
model = ResNetUNet().to(device)
model.load_state_dict(torch.load("/kaggle/input/trainedresnetunet/pytorch/default/1/uhi_model.pth"))
model.eval()

# Metrics
def compute_metrics(outputs, targets, mask):
    valid_pixels = (mask > 0)

    if valid_pixels.sum() == 0:
        return None

    outputs = outputs[valid_pixels]
    targets = targets[valid_pixels]

    mse = F.mse_loss(outputs, targets).item()
    mae = F.l1_loss(outputs, targets).item()
    r2_score = 1 - torch.sum((outputs - targets) ** 2) / (torch.sum((targets - targets.mean()) ** 2) + 1e-8)
    return mse, mae, r2_score.item()

# Denormalize using per-image minmax
def denormalize_batch(norm, minmax_batch):
    min_vals = minmax_batch[:, 0].view(-1, 1, 1)
    max_vals = minmax_batch[:, 1].view(-1, 1, 1)
    return norm * (max_vals - min_vals) + min_vals

# Evaluation loop
total_mse, total_mae, total_r2 = 0.0, 0.0, 0.0
total_mae_c, total_rmse_c = 0.0, 0.0
valid_batches = 0
image_count = 0

with torch.no_grad():
    for i, (inputs, targets, masks, file_ids, minmax) in enumerate(test_loader):
        inputs, targets, masks, minmax = inputs.to(device), targets.to(device), masks.to(device), minmax.to(device)
        outputs = model(inputs)

        # Clamp and clean
        outputs = torch.clamp(outputs, min=0.0, max=1.0)
        outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1.0, neginf=0.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=0.0)

        # Normalized error metrics
        metrics = compute_metrics(outputs, targets, masks)
        if metrics is None:
            continue
        mse, mae, r2 = metrics
        total_mse += mse
        total_mae += mae
        total_r2 += r2
        valid_batches += 1

        # Denormalize (Celsius)
        preds_np = outputs.squeeze(1).cpu().numpy()
        targets_np = targets.squeeze(1).cpu().numpy()
        minmax_np = minmax.cpu().numpy()  # shape [B, 2]
        preds_c = preds_np * (minmax_np[:, 1][:, None, None] - minmax_np[:, 0][:, None, None]) + minmax_np[:, 0][:, None, None]
        targets_c = targets_np * (minmax_np[:, 1][:, None, None] - minmax_np[:, 0][:, None, None]) + minmax_np[:, 0][:, None, None]

        # Compute Celsius error per sample
        masks_np = masks.squeeze(1).cpu().numpy()
        for j in range(preds_np.shape[0]):
            mask_valid = masks_np[j] > 0
            if np.any(mask_valid):
                err = preds_c[j] - targets_c[j]
                total_mae_c += np.mean(np.abs(err[mask_valid]))
                total_rmse_c += np.sqrt(np.mean((err[mask_valid]) ** 2))

            # Save plots (up to 4 per batch)
            if image_count < 100:  # Save up to 100 images
                plt.figure(figsize=(12, 4))

                plt.subplot(1, 2, 1)
                plt.imshow(targets_c[j], cmap="hot")
                plt.colorbar(label="LST (°C)")
                plt.title("Ground Truth LST")
                plt.axis("off")

                plt.subplot(1, 2, 2)
                plt.imshow(preds_c[j], cmap="hot")
                plt.colorbar(label="LST (°C)")
                plt.title("Predicted LST")
                plt.axis("off")

                # Get file name without extension for date label
                file_name = file_ids[j]
                if isinstance(file_name, bytes):  # Just in case
                    file_name = file_name.decode("utf-8")
                date_str = os.path.splitext(os.path.basename(file_name))[0]  # e.g., '2021-01'
                
                plt.suptitle(f"Sample {image_count + 1} | Date: {date_str}")
                plt.tight_layout()
                plt.savefig(f"{output_dir}/sample_{image_count + 1}_{date_str}.png")

                plt.close()

                np.save(f"{output_dir}/pred_sample_{image_count + 1}.npy", preds_c[j])
                np.save(f"{output_dir}/target_sample_{image_count + 1}.npy", targets_c[j])

            image_count += 1

# Final Results
if valid_batches > 0:
    print(f"\nEvaluation Metrics:")
    print(f"  MSE  (Normalized): {total_mse / valid_batches:.4f}")
    print(f"  MAE  (Normalized): {total_mae / valid_batches:.4f}")
    print(f"  MAE  (Celsius):    {total_mae_c / image_count:.4f}")
    print(f"  RMSE (Celsius):    {total_rmse_c / image_count:.4f}")
    print(f"Saved {image_count} visualizations to {output_dir}")
else:
    print("No valid batches found to evaluate.")
