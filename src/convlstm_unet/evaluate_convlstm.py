#testing for lstm
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ==== CONFIG ====
test_dir = "/kaggle/working/test_processed_d"
output_dir = "predictions_convlstm_final"
os.makedirs(output_dir, exist_ok=True)

batch_size = 8
sequence_length = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== Helper ====
def denormalize_sample(x, min_val, max_val):
    return x * (max_val - min_val) + min_val

def compute_metrics(outputs, targets, mask):
    valid = mask > 0
    if valid.sum() == 0:
        return None
    outputs = outputs[valid]
    targets = targets[valid]
    mse = F.mse_loss(outputs, targets).item()
    mae = F.l1_loss(outputs, targets).item()
    r2 = 1 - torch.sum((outputs - targets) ** 2) / (torch.sum((targets - targets.mean()) ** 2) + 1e-8)
    return mse, mae, r2.item()

# ==== Load model ====
model = ConvLSTMUNet().to(device)
model.load_state_dict(torch.load("/kaggle/input/convlstmunettrained/pytorch/default/1/uhi_convlstm_model.pth", map_location=device))
model.eval()

# ==== Load dataset ====
test_dataset = UHITemporalDataset(test_dir, sequence_length=sequence_length)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ==== Evaluation ====
total_mse_norm, total_mae_norm, total_r2 = 0.0, 0.0, 0.0
total_mse_c, total_mae_c = 0.0, 0.0
valid_batches, image_count = 0, 0

with torch.no_grad():
    for i, (inputs, targets, masks, target_file_ids, input_file_ids) in enumerate(test_loader):
        inputs, targets, masks = inputs.to(device), targets.to(device), masks.to(device)
        outputs = model(inputs)

        outputs = torch.clamp(outputs, 0.0, 1.0)
        outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1.0, neginf=0.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=0.0)

        # ==== Normalized metrics ====
        metrics = compute_metrics(outputs, targets, masks)
        if metrics is None:
            continue

        mse_norm, mae_norm, r2 = metrics
        total_mse_norm += mse_norm
        total_mae_norm += mae_norm
        total_r2 += r2

        # ==== Celsius metrics ====
        outputs_np = outputs.squeeze(1).cpu().numpy()
        targets_np = targets.squeeze(1).cpu().numpy()
        masks_np = masks.squeeze(1).cpu().numpy()

        for j in range(outputs_np.shape[0]):
            date_str = target_file_ids[j].split("_")[0]
            input_dates = [fid.split("_")[0] for fid in input_file_ids[j]]
            print(f"📅 Predicting {date_str} using inputs from {input_dates}")

            minmax_path = os.path.join(test_dir, f"{target_file_ids[j]}_minmax.npy")
            min_val, max_val = np.load(minmax_path)

            pred_c = denormalize_sample(outputs_np[j], min_val, max_val) 
            true_c = denormalize_sample(targets_np[j], min_val, max_val) 
            mask_valid = masks_np[j] > 0

            mse_c = np.mean((pred_c[mask_valid] - true_c[mask_valid]) ** 2)
            mae_c = np.mean(np.abs(pred_c[mask_valid] - true_c[mask_valid]))

            total_mse_c += mse_c
            total_mae_c += mae_c
            valid_batches += 1

            # Save visuals in celcius for standard colormap
            pred_k = pred_c 
            true_k = true_c 

            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.imshow(true_k, cmap="hot")
            plt.colorbar(label="LST (C)")
            plt.title("Ground Truth")
            plt.axis("off")

            plt.subplot(1, 2, 2)
            plt.imshow(pred_k, cmap="hot")
            plt.colorbar(label="LST (C)")
            plt.title("Prediction")
            plt.axis("off")

            plt.suptitle(f"Date: {date_str}")
            plt.tight_layout()
            plt.savefig(f"{output_dir}/sample_{date_str}.png")
            plt.close()

            np.save(f"{output_dir}/pred_{date_str}.npy", pred_k)
            np.save(f"{output_dir}/target_{date_str}.npy", true_k)

            image_count += 1

# ==== Final Report ====
if valid_batches > 0:
    print("\n✅ Evaluation Results:")
    print(f"🔹 Normalized MSE: {total_mse_norm / valid_batches:.4f}")
    print(f"🔹 Normalized MAE: {total_mae_norm / valid_batches:.4f}")
    print(f"🔹 R² (Normalized): {total_r2 / valid_batches:.4f}")
    print(f"🌡️ Celsius MSE: {total_mse_c / valid_batches:.4f}")
    print(f"🌡️ Celsius MAE: {total_mae_c / valid_batches:.4f}")
    print(f"📁 Saved {image_count} visualizations and .npy files in '{output_dir}'")
else:
    print("⚠️ No valid batches found for evaluation.")
